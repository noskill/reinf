"""Train a Gaussian PPO policy on a multimodal continuous-output toy task.
!/usr/bin/env python3

The observation is an integer x in [0, 10]. The policy samples a continuous
action from Normal(mu(x, z), sigma(x, z)), where z is independent standard
Gaussian noise. Successful actions lie within +/- 0.2 of one of the nine
integers 4*x + {-4, -3, ..., 3, 4}. Optional pairwise rewards encourage distant
noise values to produce distinguishable actions for the same input.
"""

import argparse
import math
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal


MODE_OFFSETS = tuple(float(offset) for offset in range(-4, 5))
SUCCESS_TOLERANCE = 0.2
MODE_BALANCE_NOISE_SAMPLES = 32
MODE_ASSIGNMENT_TEMPERATURE = 0.5
MODE_SHARPNESS_WEIGHT = 0.25
MODE_COMMITMENT_WEIGHT = 0.1
SEPARATION_LATENT_SCALE = 1.0
SEPARATION_STATE_SCALE = 1.5
SEPARATION_HINGE_MARGIN = 1.5
INTERVAL_STATE_SPAN = 8.0
INTERVAL_TOLERANCE = 1.0
INTERVAL_SOFTNESS = 0.1
LOCAL_LATENT_THRESHOLD = 0.05
LOCAL_STATE_MAX_DISTANCE = 0.5
FAR_LATENT_THRESHOLD = 0.25
FAR_STATE_MIN_DISTANCE = 1.5
LOCAL_FAR_WEIGHT_SOFTNESS = 0.02
LOCAL_FAR_TOP_FRACTION = 0.1
KL_DIVERSITY_NOISE_SAMPLES = 32
KL_CLOSE_MAX_DISTANCE = 2.0
KL_CLOSE_MAX = 0.5 * KL_CLOSE_MAX_DISTANCE**2
KL_FAR_TARGET = 5.0
KL_FAR_MIN_MEAN_DISTANCE = math.sqrt(2.0 * KL_FAR_TARGET)


@dataclass(frozen=True)
class PPOConfig:
    updates: int = 300
    batch_size: int = 256
    minibatch_size: int = 256
    epochs: int = 4
    learning_rate: float = 3e-4
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.5
    target_entropy: float = -0.5
    diversity_coef: float = 0.0
    mode_reward_coef: float = 0.0
    mode_reward_final_coef: float = 0.0
    mode_reward_decay_start: int = 0
    mode_reward_decay_updates: int = 0
    mode_reward_distance_scale: float = 2.0
    mode_reward_log_clip: float = 10.0
    exploration_fraction: float = 0.1
    exploration_std: float = 3.0
    separation_reward_coef: float = 0.0
    hinge_penalty_coef: float = 0.0
    interval_hinge_coef: float = 0.0
    local_far_hinge_coef: float = 0.0
    kl_diversity_coef: float = 0.0
    sigma_stability_coef: float = 0.0
    initial_mean: float = 20.0
    normalize_advantages: bool = True
    normalize_policy_inputs: bool = True
    actor_loss: str = "ppo"
    exp_adv_beta: float = 0.3
    max_grad_norm: float = 1.0


class GaussianActorCritic(nn.Module):
    def __init__(
        self,
        hidden_size: int = 64,
        exploration_std: float = 3.0,
        initial_mean: float = 20.0,
        normalize_policy_inputs: bool = True,
    ):
        super().__init__()
        if exploration_std <= 0.0:
            raise ValueError("exploration std must be positive")
        if not math.isfinite(initial_mean):
            raise ValueError("initial mean must be finite")
        self.exploration_std = exploration_std
        self.initial_mean = initial_mean
        self.normalize_policy_inputs = normalize_policy_inputs
        self.encoder = nn.Sequential(
            nn.Linear(3, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden_size, 1)
        self.log_std_head = nn.Linear(hidden_size, 1)
        self.value_head = nn.Linear(hidden_size, 1)
        self.exploration_value_head = nn.Linear(hidden_size, 1)
        self._reset_parameters()

    def _reset_parameters(self):
        for module in self.encoder:
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.constant_(self.mean_head.bias, self.initial_mean)
        nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
        nn.init.constant_(self.log_std_head.bias, math.log(8.0))
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)
        nn.init.orthogonal_(self.exploration_value_head.weight, gain=1.0)
        nn.init.zeros_(self.exploration_value_head.bias)

    def forward(self, observations: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        if observations.ndim != 2 or observations.shape[1] != 3:
            raise ValueError(
                f"Expected [input, noise, exploration] observations with shape [B, 3], "
                f"got {observations.shape}"
            )
        if not torch.isfinite(observations).all():
            raise ValueError("Observations must be finite")
        policy_input = observations[:, :1]
        if self.normalize_policy_inputs:
            policy_input = policy_input / 5.0 - 1.0
        noise = observations[:, 1:2]
        exploration = observations[:, 2:3]
        if not torch.all((exploration == 0.0) | (exploration == 1.0)):
            raise ValueError("Exploration flag must contain only zeroes and ones")
        interaction = policy_input * noise
        features = self.encoder(torch.cat((policy_input, noise, interaction), dim=1))
        exploration_mask = exploration.bool()
        mean = self.mean_head(features)
        policy_log_std = self.log_std_head(features).clamp(
            min=math.log(0.05),
            max=math.log(15.0),
        )
        log_std = torch.where(
            exploration_mask,
            torch.full_like(policy_log_std, math.log(self.exploration_std)),
            policy_log_std,
        )
        value = torch.where(
            exploration_mask,
            self.exploration_value_head(features),
            self.value_head(features),
        ).squeeze(-1)
        return Normal(mean, log_std.exp()), value


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_observations(
    batch_size: int,
    device: torch.device,
    exploration_fraction: float,
) -> torch.Tensor:
    if not 0.0 <= exploration_fraction < 1.0:
        raise ValueError("exploration fraction must be in [0, 1)")
    input_indices = torch.arange(batch_size, device=device) % 11
    input_indices = input_indices[torch.randperm(batch_size, device=device)]
    inputs = input_indices[:, None].float()
    noise = torch.randn((batch_size, 1), device=device)
    exploration_count = round(batch_size * exploration_fraction)
    exploration = torch.zeros((batch_size, 1), device=device)
    if exploration_count > 0:
        exploration[:exploration_count] = 1.0
        exploration = exploration[torch.randperm(batch_size, device=device)]
    return torch.cat((inputs, noise, exploration), dim=1)


def score_actions(inputs: torch.Tensor, latent_actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if inputs.ndim != 2 or inputs.shape[1] != 1 or inputs.shape != latent_actions.shape:
        raise ValueError(
            f"Inputs and latent actions must have equal [B, 1] shapes, got "
            f"{inputs.shape} and {latent_actions.shape}"
        )
    if not torch.isfinite(inputs).all() or not torch.isfinite(latent_actions).all():
        raise ValueError("Inputs and latent actions must be finite")
    if torch.any(inputs != inputs.round()) or torch.any((inputs < 0.0) | (inputs > 10.0)):
        raise ValueError("Inputs must be integers in [0, 10]")

    offsets = inputs.new_tensor(MODE_OFFSETS).unsqueeze(0)
    centers = 4.0 * inputs + offsets
    distance_to_nearest_center = torch.abs(latent_actions - centers).amin(dim=1)
    success = distance_to_nearest_center <= SUCCESS_TOLERANCE
    reward = success.to(latent_actions.dtype)
    return reward, success


@torch.no_grad()
def compute_batch_diversity_reward(
    inputs: torch.Tensor,
    latent_actions: torch.Tensor,
    task_rewards: torch.Tensor,
    coefficient: float,
    distance_scale: float,
    log_clip: float,
) -> torch.Tensor:
    if coefficient < 0.0:
        raise ValueError("batch diversity reward coefficient must be non-negative")
    if distance_scale <= 0.0 or log_clip <= 0.0:
        raise ValueError("batch diversity distance scale and log clip must be positive")
    if inputs.ndim != 2 or inputs.shape[1] != 1 or inputs.shape != latent_actions.shape:
        raise ValueError("Inputs and latent actions must have equal [B, 1] shapes")
    if task_rewards.shape != (inputs.shape[0],):
        raise ValueError(
            f"Expected task rewards with shape [{inputs.shape[0]}], got {task_rewards.shape}"
        )

    actions = latent_actions.squeeze(-1)
    if coefficient == 0.0:
        return torch.zeros_like(actions)

    input_indices = inputs.squeeze(-1).long()
    raw_bonus = torch.zeros_like(actions)
    normalizer = math.log1p(log_clip)
    for input_value in range(11):
        indices = torch.where(
            (input_indices == input_value) & (task_rewards > 0.0)
        )[0]
        if indices.numel() < 2:
            raw_bonus[indices] = 0.0
            continue
        group_actions = actions[indices]
        normalized_distances = torch.abs(
            group_actions[:, None] - group_actions[None, :]
        ) / distance_scale
        pair_bonuses = torch.log1p(normalized_distances.clamp(max=log_clip))
        raw_bonus[indices] = pair_bonuses.sum(dim=1) / (
            (indices.numel() - 1) * normalizer
        )
    return coefficient * raw_bonus


def top_fraction_pair_mean(
    pair_scores: torch.Tensor,
    inputs: torch.Tensor,
    fraction: float,
) -> torch.Tensor:
    if pair_scores.ndim != 2 or pair_scores.shape[0] != pair_scores.shape[1]:
        raise ValueError(f"Expected square pair scores, got {pair_scores.shape}")
    if inputs.shape != (pair_scores.shape[0],):
        raise ValueError(f"Expected inputs with shape [B], got {inputs.shape}")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("top pair fraction must be in (0, 1]")

    result = pair_scores.new_empty((pair_scores.shape[0],))
    for input_value in range(11):
        indices = torch.where(inputs == input_value)[0]
        if indices.numel() == 0:
            continue
        if indices.numel() < 2:
            raise RuntimeError("Each input needs at least two samples for top-k pair aggregation")
        group_scores = pair_scores[indices][:, indices]
        pair_count = indices.numel() - 1
        top_count = max(1, math.ceil(fraction * pair_count))
        result[indices] = group_scores.topk(top_count, dim=1).values.mean(dim=1)
    return result


@torch.no_grad()
def compute_pairwise_rewards(
    observations: torch.Tensor,
    latent_actions: torch.Tensor,
    separation_coefficient: float,
    hinge_coefficient: float,
    interval_coefficient: float,
    local_far_coefficient: float,
    latent_scale: float = SEPARATION_LATENT_SCALE,
    state_scale: float = SEPARATION_STATE_SCALE,
    hinge_margin: float = SEPARATION_HINGE_MARGIN,
    interval_state_span: float = INTERVAL_STATE_SPAN,
    interval_tolerance: float = INTERVAL_TOLERANCE,
    interval_softness: float = INTERVAL_SOFTNESS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if (
        separation_coefficient < 0.0
        or hinge_coefficient < 0.0
        or interval_coefficient < 0.0
        or local_far_coefficient < 0.0
    ):
        raise ValueError("pairwise reward coefficients must be non-negative")
    if latent_scale <= 0.0 or state_scale <= 0.0 or hinge_margin <= 0.0:
        raise ValueError("separation latent scale, state scale, and hinge margin must be positive")
    if interval_state_span <= 0.0 or interval_tolerance <= 0.0 or interval_softness <= 0.0:
        raise ValueError("interval state span, tolerance, and softness must be positive")
    if interval_tolerance >= interval_state_span:
        raise ValueError("interval tolerance must be smaller than state span")
    if not 0.0 < LOCAL_LATENT_THRESHOLD < FAR_LATENT_THRESHOLD < 1.0:
        raise ValueError("local and far latent thresholds must satisfy 0 < local < far < 1")
    if LOCAL_STATE_MAX_DISTANCE <= 0.0 or FAR_STATE_MIN_DISTANCE <= 0.0:
        raise ValueError("local maximum and far minimum state distances must be positive")
    if LOCAL_FAR_WEIGHT_SOFTNESS <= 0.0:
        raise ValueError("local/far weight softness must be positive")
    if observations.ndim != 2 or observations.shape[1] != 3:
        raise ValueError(f"Expected observations with shape [B, 3], got {observations.shape}")
    if latent_actions.shape != (observations.shape[0], 1):
        raise ValueError(f"Expected latent actions with shape [B, 1], got {latent_actions.shape}")
    if not torch.isfinite(observations).all() or not torch.isfinite(latent_actions).all():
        raise ValueError("Separation observations and actions must be finite")
    if (
        separation_coefficient == 0.0
        and hinge_coefficient == 0.0
        and interval_coefficient == 0.0
        and local_far_coefficient == 0.0
    ):
        zeros = latent_actions.new_zeros((latent_actions.shape[0],))
        return zeros, zeros, zeros, zeros

    inputs = observations[:, 0]
    if torch.any(inputs != inputs.round()) or torch.any((inputs < 0.0) | (inputs > 10.0)):
        raise ValueError("Separation inputs must be integers in [0, 10]")

    pair_mask = inputs[:, None] == inputs[None, :]
    pair_mask.fill_diagonal_(False)
    pair_counts = pair_mask.sum(dim=1)
    if torch.any(pair_counts == 0):
        raise RuntimeError("Each sample needs another sample with the same input for separation reward")

    noise = observations[:, 1]
    actions = latent_actions.squeeze(-1)
    latent_distances = torch.abs(noise[:, None] - noise[None, :])
    state_distances = torch.abs(actions[:, None] - actions[None, :])
    latent_weights = 1.0 - torch.exp(-0.5 * (latent_distances / latent_scale).square())
    state_separation = 1.0 - torch.exp(-0.5 * (state_distances / state_scale).square())
    separation_pair_scores = latent_weights * state_separation * pair_mask
    separation_rewards = (
        separation_coefficient * separation_pair_scores.sum(dim=1) / pair_counts
    )

    hinge_violation = ((hinge_margin - state_distances) / hinge_margin).clamp_min(0.0)
    hinge_pair_scores = latent_weights * hinge_violation * pair_mask
    hinge_penalties = -hinge_coefficient * hinge_pair_scores.sum(dim=1) / pair_counts

    uniform_latents = 0.5 * (1.0 + torch.erf(noise / math.sqrt(2.0)))
    uniform_distances = torch.abs(uniform_latents[:, None] - uniform_latents[None, :])
    target_distances = interval_state_span * uniform_distances
    lower_distances = (target_distances - interval_tolerance).clamp_min(0.0)
    upper_distances = (target_distances + interval_tolerance).clamp_max(interval_state_span)
    lower_violations = F.softplus(
        (lower_distances - state_distances) / interval_softness
    ) * interval_softness
    upper_violations = F.softplus(
        (state_distances - upper_distances) / interval_softness
    ) * interval_softness
    normalized_violations = ((lower_violations + upper_violations) / interval_state_span).clamp_max(1.0)
    interval_pair_scores = normalized_violations * pair_mask
    interval_penalties = -interval_coefficient * interval_pair_scores.sum(dim=1) / pair_counts

    close_weights = torch.sigmoid(
        (LOCAL_LATENT_THRESHOLD - uniform_distances) / LOCAL_FAR_WEIGHT_SOFTNESS
    ) * pair_mask
    far_weights = torch.sigmoid(
        (uniform_distances - FAR_LATENT_THRESHOLD) / LOCAL_FAR_WEIGHT_SOFTNESS
    ) * uniform_distances * pair_mask
    close_violations = (
        (state_distances - LOCAL_STATE_MAX_DISTANCE) / LOCAL_STATE_MAX_DISTANCE
    ).clamp(min=0.0, max=1.0)
    far_violations = (
        (FAR_STATE_MIN_DISTANCE - state_distances) / FAR_STATE_MIN_DISTANCE
    ).clamp(min=0.0, max=1.0)
    close_penalties = top_fraction_pair_mean(
        close_weights * close_violations,
        inputs,
        LOCAL_FAR_TOP_FRACTION,
    )
    far_penalties = top_fraction_pair_mean(
        far_weights * far_violations,
        inputs,
        LOCAL_FAR_TOP_FRACTION,
    )
    local_far_penalties = -0.5 * local_far_coefficient * (close_penalties + far_penalties)
    return separation_rewards, hinge_penalties, interval_penalties, local_far_penalties


def collect_batch(
    model: GaussianActorCritic,
    batch_size: int,
    device: torch.device,
    exploration_fraction: float,
    mode_reward_coef: float,
    mode_reward_distance_scale: float,
    mode_reward_log_clip: float,
    separation_reward_coef: float,
    hinge_penalty_coef: float,
    interval_hinge_coef: float,
    local_far_hinge_coef: float,
    normalize_advantages: bool,
) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        observations = sample_observations(batch_size, device, exploration_fraction)
        distribution, values = model(observations)
        latent_actions = distribution.sample()
        old_log_probs = distribution.log_prob(latent_actions).squeeze(-1)
        old_sigmas = distribution.stddev.squeeze(-1)
        task_rewards, successes = score_actions(observations[:, :1], latent_actions)
        mode_reward_bonus = compute_batch_diversity_reward(
            observations[:, :1],
            latent_actions,
            task_rewards,
            coefficient=mode_reward_coef,
            distance_scale=mode_reward_distance_scale,
            log_clip=mode_reward_log_clip,
        )
        (
            separation_reward_bonus,
            hinge_penalty,
            interval_hinge_penalty,
            local_far_hinge_penalty,
        ) = compute_pairwise_rewards(
            observations,
            latent_actions,
            separation_coefficient=separation_reward_coef,
            hinge_coefficient=hinge_penalty_coef,
            interval_coefficient=interval_hinge_coef,
            local_far_coefficient=local_far_hinge_coef,
        )
        rewards = (
            task_rewards
            + mode_reward_bonus
            + separation_reward_bonus
            + hinge_penalty
            + interval_hinge_penalty
            + local_far_hinge_penalty
        )
        raw_advantages = rewards - values
        advantages = raw_advantages
        exploration_mask = observations[:, 2].bool()
        if normalize_advantages:
            normalized_advantages = torch.empty_like(advantages)
            for mode_mask in (~exploration_mask, exploration_mask):
                if not mode_mask.any():
                    continue
                mode_advantages = advantages[mode_mask]
                normalized_advantages[mode_mask] = (
                    mode_advantages - mode_advantages.mean()
                ) / (mode_advantages.std(unbiased=False) + 1e-8)
            advantages = normalized_advantages

    return {
        "observations": observations,
        "latent_actions": latent_actions,
        "old_log_probs": old_log_probs,
        "old_sigmas": old_sigmas,
        "returns": rewards,
        "task_rewards": task_rewards,
        "mode_reward_bonus": mode_reward_bonus,
        "separation_reward_bonus": separation_reward_bonus,
        "hinge_penalty": hinge_penalty,
        "interval_hinge_penalty": interval_hinge_penalty,
        "local_far_hinge_penalty": local_far_hinge_penalty,
        "raw_advantages": raw_advantages,
        "advantages": advantages,
        "successes": successes,
    }


def compute_mode_balancing_loss(
    model: GaussianActorCritic,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    input_values = torch.arange(11, device=device, dtype=torch.float32)
    inputs = input_values[:, None, None].expand(-1, MODE_BALANCE_NOISE_SAMPLES, -1)
    noise = torch.randn_like(inputs)
    exploration = torch.ones_like(inputs)
    observations = torch.cat((inputs, noise, exploration), dim=-1).reshape(-1, 3)

    distribution, _ = model(observations)
    means = distribution.mean.reshape(11, MODE_BALANCE_NOISE_SAMPLES, 1)
    offsets = means.new_tensor(MODE_OFFSETS)
    centers = 4.0 * input_values[:, None, None] + offsets[None, None, :]
    distances = torch.abs(means - centers)
    assignments = torch.softmax(-distances / MODE_ASSIGNMENT_TEMPERATURE, dim=-1)

    assignment_entropy = -(assignments * torch.log(assignments + 1e-8)).sum(dim=-1)
    sharpness_loss = assignment_entropy.mean()

    marginal_assignments = assignments.mean(dim=1)
    mode_count = len(MODE_OFFSETS)
    balance_loss = (
        marginal_assignments * (torch.log(marginal_assignments + 1e-8) + math.log(mode_count))
    ).sum(dim=-1).mean()

    nearest_distance = distances.amin(dim=-1)
    distance_outside = (nearest_distance - SUCCESS_TOLERANCE).clamp_min(0.0)
    commitment_loss = (distance_outside / SUCCESS_TOLERANCE).square().mean()
    diversity_loss = (
        balance_loss
        + MODE_SHARPNESS_WEIGHT * sharpness_loss
        + MODE_COMMITMENT_WEIGHT * commitment_loss
    )
    return diversity_loss, {
        "balance": balance_loss.detach(),
        "sharpness": sharpness_loss.detach(),
        "commitment": commitment_loss.detach(),
    }


def compute_gaussian_kl_diversity_loss(
    model: GaussianActorCritic,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    input_values = torch.arange(11, device=device, dtype=torch.float32)
    inputs = input_values[:, None, None].expand(-1, KL_DIVERSITY_NOISE_SAMPLES, -1)
    noise = torch.randn_like(inputs)
    exploration = torch.ones_like(inputs)
    observations = torch.cat((inputs, noise, exploration), dim=-1).reshape(-1, 3)
    distribution, _ = model(observations)
    means = distribution.mean.reshape(11, KL_DIVERSITY_NOISE_SAMPLES)

    uniform_latents = 0.5 * (1.0 + torch.erf(noise.squeeze(-1) / math.sqrt(2.0)))
    uniform_differences = uniform_latents[:, :, None] - uniform_latents[:, None, :]
    uniform_distances = torch.abs(uniform_differences)
    mean_differences = means[:, :, None] - means[:, None, :]
    mean_distances = torch.abs(mean_differences)
    fixed_std_symmetric_kl = 0.5 * mean_distances.square()

    pair_mask = ~torch.eye(KL_DIVERSITY_NOISE_SAMPLES, device=device, dtype=torch.bool)[None, :, :]
    close_weights = torch.sigmoid(
        (LOCAL_LATENT_THRESHOLD - uniform_distances) / LOCAL_FAR_WEIGHT_SOFTNESS
    ) * pair_mask
    far_weights = torch.sigmoid(
        (uniform_distances - FAR_LATENT_THRESHOLD) / LOCAL_FAR_WEIGHT_SOFTNESS
    ) * pair_mask
    close_weight_sum = close_weights.sum()
    far_weight_sum = far_weights.sum()
    if close_weight_sum <= 0.0 or far_weight_sum <= 0.0:
        raise RuntimeError("KL diversity requires non-zero close and far pair weights")

    close_violations = (fixed_std_symmetric_kl - KL_CLOSE_MAX).clamp_min(0.0)
    required_far_distances = KL_FAR_MIN_MEAN_DISTANCE * uniform_distances
    directed_mean_distances = torch.sign(uniform_differences) * mean_differences
    far_violations = (required_far_distances - directed_mean_distances).clamp_min(0.0)
    close_loss = (close_weights * close_violations).sum() / close_weight_sum
    far_loss = (far_weights * far_violations).sum() / far_weight_sum
    loss = 0.5 * (close_loss + far_loss)
    return loss, {
        "close": close_loss.detach(),
        "far": far_loss.detach(),
        "mean_kl": fixed_std_symmetric_kl.mean().detach(),
    }


def ppo_update(
    model: GaussianActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    config: PPOConfig,
) -> dict[str, float]:
    batch_size = batch["observations"].shape[0]
    if batch_size % config.minibatch_size != 0:
        raise ValueError("batch-size must be divisible by minibatch-size")

    exp_adv_weights = None
    if config.actor_loss == "exp-adv":
        exp_adv_weights = torch.empty_like(batch["raw_advantages"])
        exploration_mask = batch["observations"][:, 2].bool()
        for mode_mask in (~exploration_mask, exploration_mask):
            if not mode_mask.any():
                continue
            logits = batch["raw_advantages"][mode_mask] / config.exp_adv_beta
            exp_adv_weights[mode_mask] = torch.softmax(logits, dim=0) * logits.numel()

    policy_losses = []
    exploitation_policy_losses = []
    exploration_policy_losses = []
    value_losses = []
    entropies = []
    entropy_losses = []
    diversity_losses = []
    balance_losses = []
    sharpness_losses = []
    commitment_losses = []
    kl_diversity_losses = []
    kl_close_losses = []
    kl_far_losses = []
    mean_fixed_kls = []
    sigma_stability_losses = []
    clip_fractions = []
    exploitation_mean_grad_norms = []
    exploration_mean_grad_norms = []
    mean_grad_ratios = []

    for _ in range(config.epochs):
        indices = torch.randperm(batch_size, device=batch["observations"].device)
        for start in range(0, batch_size, config.minibatch_size):
            minibatch_indices = indices[start : start + config.minibatch_size]
            observations = batch["observations"][minibatch_indices]
            latent_actions = batch["latent_actions"][minibatch_indices]
            old_log_probs = batch["old_log_probs"][minibatch_indices]
            old_sigmas = batch["old_sigmas"][minibatch_indices]
            returns = batch["returns"][minibatch_indices]
            advantages = batch["advantages"][minibatch_indices]
            minibatch_exp_adv_weights = (
                None
                if exp_adv_weights is None
                else exp_adv_weights[minibatch_indices]
            )

            distribution, values = model(observations)
            log_probs = distribution.log_prob(latent_actions).squeeze(-1)
            entropy = distribution.entropy().squeeze(-1)
            log_ratio = log_probs - old_log_probs
            ratio = log_ratio.exp()
            clipped_ratio = ratio.clamp(1.0 - config.clip_ratio, 1.0 + config.clip_ratio)
            clipped_surrogate = torch.minimum(
                ratio * advantages,
                clipped_ratio * advantages,
            )
            exploration_mask = observations[:, 2] == 1.0
            exploitation_mask = ~exploration_mask
            if not exploitation_mask.any():
                raise RuntimeError("Each PPO minibatch must contain exploitation samples")
            if config.actor_loss == "ppo":
                exploitation_policy_loss = -clipped_surrogate[exploitation_mask].mean()
            else:
                exploitation_policy_loss = -(
                    minibatch_exp_adv_weights[exploitation_mask]
                    * log_probs[exploitation_mask]
                ).mean()
            mean_parameters = tuple(model.mean_head.parameters())
            exploitation_mean_gradients = torch.autograd.grad(
                exploitation_policy_loss,
                mean_parameters,
                retain_graph=True,
            )
            exploitation_mean_grad_norm = torch.sqrt(
                sum(gradient.square().sum() for gradient in exploitation_mean_gradients)
            )
            if config.exploration_fraction > 0.0:
                if not exploration_mask.any():
                    raise RuntimeError(
                        "Balanced actor loss requires exploration samples in every PPO minibatch"
                    )
                if config.actor_loss == "ppo":
                    exploration_policy_loss = -clipped_surrogate[exploration_mask].mean()
                else:
                    exploration_policy_loss = -(
                        minibatch_exp_adv_weights[exploration_mask]
                        * log_probs[exploration_mask]
                    ).mean()
                exploration_mean_gradients = torch.autograd.grad(
                    exploration_policy_loss,
                    mean_parameters,
                    retain_graph=True,
                )
                exploration_mean_grad_norm = torch.sqrt(
                    sum(gradient.square().sum() for gradient in exploration_mean_gradients)
                )
                mean_grad_ratio = exploration_mean_grad_norm / (
                    exploitation_mean_grad_norm + 1e-12
                )
                policy_loss = 0.5 * (
                    exploitation_policy_loss
                    + exploration_policy_loss
                )
            else:
                exploration_policy_loss = exploitation_policy_loss.new_zeros(())
                exploration_mean_grad_norm = exploitation_mean_grad_norm.new_zeros(())
                mean_grad_ratio = exploitation_mean_grad_norm.new_zeros(())
                policy_loss = exploitation_policy_loss
            value_loss = 0.5 * (values - returns).square().mean()
            exploitation_entropy = entropy[exploitation_mask]
            entropy_mean = exploitation_entropy.mean()
            entropy_loss = (
                config.target_entropy - exploitation_entropy
            ).clamp_min(0.0).mean()
            sigma_stability_loss = (
                distribution.stddev.squeeze(-1) - old_sigmas
            ).square().mean()
            if config.diversity_coef > 0.0:
                diversity_loss, diversity_parts = compute_mode_balancing_loss(
                    model,
                    observations.device,
                )
            else:
                diversity_loss = policy_loss.new_zeros(())
                diversity_parts = {
                    "balance": policy_loss.new_zeros(()),
                    "sharpness": policy_loss.new_zeros(()),
                    "commitment": policy_loss.new_zeros(()),
                }
            if config.kl_diversity_coef > 0.0:
                kl_diversity_loss, kl_diversity_parts = compute_gaussian_kl_diversity_loss(
                    model,
                    observations.device,
                )
            else:
                kl_diversity_loss = policy_loss.new_zeros(())
                kl_diversity_parts = {
                    "close": policy_loss.new_zeros(()),
                    "far": policy_loss.new_zeros(()),
                    "mean_kl": policy_loss.new_zeros(()),
                }
            loss = (
                policy_loss
                + config.value_coef * value_loss
                + config.entropy_coef * entropy_loss
                + config.diversity_coef * diversity_loss
                + config.kl_diversity_coef * kl_diversity_loss
                + config.sigma_stability_coef * sigma_stability_loss
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()

            policy_losses.append(float(policy_loss.detach()))
            exploitation_policy_losses.append(float(exploitation_policy_loss.detach()))
            exploration_policy_losses.append(float(exploration_policy_loss.detach()))
            value_losses.append(float(value_loss.detach()))
            entropies.append(float(entropy_mean.detach()))
            entropy_losses.append(float(entropy_loss.detach()))
            diversity_losses.append(float(diversity_loss.detach()))
            balance_losses.append(float(diversity_parts["balance"]))
            sharpness_losses.append(float(diversity_parts["sharpness"]))
            commitment_losses.append(float(diversity_parts["commitment"]))
            kl_diversity_losses.append(float(kl_diversity_loss.detach()))
            kl_close_losses.append(float(kl_diversity_parts["close"]))
            kl_far_losses.append(float(kl_diversity_parts["far"]))
            mean_fixed_kls.append(float(kl_diversity_parts["mean_kl"]))
            sigma_stability_losses.append(float(sigma_stability_loss.detach()))
            clip_fractions.append(float(((ratio - 1.0).abs() > config.clip_ratio).float().mean()))
            exploitation_mean_grad_norms.append(float(exploitation_mean_grad_norm.detach()))
            exploration_mean_grad_norms.append(float(exploration_mean_grad_norm.detach()))
            mean_grad_ratios.append(float(mean_grad_ratio.detach()))

    return {
        "policy_loss": float(np.mean(policy_losses)),
        "exploitation_policy_loss": float(np.mean(exploitation_policy_losses)),
        "exploration_policy_loss": float(np.mean(exploration_policy_losses)),
        "value_loss": float(np.mean(value_losses)),
        "entropy": float(np.mean(entropies)),
        "entropy_loss": float(np.mean(entropy_losses)),
        "diversity_loss": float(np.mean(diversity_losses)),
        "mode_balance": float(np.mean(balance_losses)),
        "mode_sharpness": float(np.mean(sharpness_losses)),
        "mode_commitment": float(np.mean(commitment_losses)),
        "kl_diversity_loss": float(np.mean(kl_diversity_losses)),
        "kl_close_loss": float(np.mean(kl_close_losses)),
        "kl_far_loss": float(np.mean(kl_far_losses)),
        "mean_fixed_kl": float(np.mean(mean_fixed_kls)),
        "sigma_stability_loss": float(np.mean(sigma_stability_losses)),
        "clip_fraction": float(np.mean(clip_fractions)),
        "exploitation_mean_grad_norm": float(np.mean(exploitation_mean_grad_norms)),
        "exploration_mean_grad_norm": float(np.mean(exploration_mean_grad_norms)),
        "mean_grad_ratio": float(np.mean(mean_grad_ratios)),
    }


def format_mode_probabilities(input_value: int, latent_actions: torch.Tensor) -> str:
    actions = latent_actions.squeeze(-1)
    probabilities = []
    for offset in MODE_OFFSETS:
        center = 4.0 * input_value + offset
        probability = float((torch.abs(actions - center) <= SUCCESS_TOLERANCE).float().mean())
        probabilities.append((center, probability))
    invalid_probability = max(0.0, 1.0 - sum(probability for _, probability in probabilities))
    modes = " ".join(f"{center:g}:{probability:.2f}" for center, probability in probabilities)
    return f"{modes} invalid:{invalid_probability:.2f}"


@torch.no_grad()
def evaluate(
    model: GaussianActorCritic,
    samples_per_input: int,
    device: torch.device,
) -> float:
    model.eval()
    exploitation_success_rates = []
    for exploration_value, label in ((0.0, "Exploitation"), (1.0, "Exploration")):
        success_rates = []
        print(f"\n{label} evaluation (entries are mode_center:probability):")
        print(
            " x | mu mean |  mu std |   sigma | success | "
            f"{len(MODE_OFFSETS)} valid modes and invalid mass"
        )
        print("---+---------+---------+---------+---------+------------------------------------------------------")
        for input_value in range(11):
            inputs = torch.full((samples_per_input, 1), float(input_value), device=device)
            noise = torch.randn((samples_per_input, 1), device=device)
            exploration = torch.full_like(inputs, exploration_value)
            observations = torch.cat((inputs, noise, exploration), dim=1)
            distribution, _ = model(observations)
            latent_actions = distribution.sample()
            _, successes = score_actions(inputs, latent_actions)
            success_rate = float(successes.float().mean())
            success_rates.append(success_rate)
            print(
                f"{input_value:2d} | {float(distribution.mean.mean()):7.2f} | "
                f"{float(distribution.mean.std(unbiased=False)):7.2f} | "
                f"{float(distribution.stddev.mean()):7.2f} | {success_rate:7.3f} | "
                f"{format_mode_probabilities(input_value, latent_actions)}"
            )
        mean_success = float(np.mean(success_rates))
        print(f"Mean {label.lower()} success: {mean_success:.3f}")
        if exploration_value == 0.0:
            exploitation_success_rates = success_rates
    model.train()
    return float(np.mean(exploitation_success_rates))


def train(
    config: PPOConfig,
    seed: int,
    device: torch.device,
    print_every: int,
    writer=None,
) -> GaussianActorCritic:
    if config.batch_size <= 0 or config.minibatch_size <= 0:
        raise ValueError("Batch sizes must be positive")
    if config.updates <= 0 or config.epochs <= 0:
        raise ValueError("updates and epochs must be positive")
    if config.mode_reward_distance_scale <= 0.0 or config.mode_reward_log_clip <= 0.0:
        raise ValueError("mode reward distance scale and log clip must be positive")
    if config.mode_reward_coef > 0.0 and config.batch_size < 22:
        raise ValueError("batch diversity reward requires batch-size >= 22")
    if config.mode_reward_decay_start < 0 or config.mode_reward_decay_updates < 0:
        raise ValueError("mode reward decay start and updates must be non-negative")
    if not 0.0 <= config.exploration_fraction < 1.0:
        raise ValueError("exploration fraction must be in [0, 1)")
    if config.exploration_std <= 0.0:
        raise ValueError("exploration std must be positive")
    if config.actor_loss not in {"ppo", "exp-adv"}:
        raise ValueError("actor loss must be 'ppo' or 'exp-adv'")
    if config.exp_adv_beta <= 0.0:
        raise ValueError("exp-adv beta must be positive")
    if (
        config.entropy_coef < 0.0
        or config.diversity_coef < 0.0
        or config.mode_reward_coef < 0.0
        or config.mode_reward_final_coef < 0.0
        or config.separation_reward_coef < 0.0
        or config.hinge_penalty_coef < 0.0
        or config.interval_hinge_coef < 0.0
        or config.local_far_hinge_coef < 0.0
        or config.kl_diversity_coef < 0.0
        or config.sigma_stability_coef < 0.0
    ):
        raise ValueError("all reward and loss coefficients must be non-negative")

    set_seed(seed)
    model = GaussianActorCritic(
        exploration_std=config.exploration_std,
        initial_mean=config.initial_mean,
        normalize_policy_inputs=config.normalize_policy_inputs,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    for update in range(1, config.updates + 1):
        mode_reward_coef = config.mode_reward_coef
        if config.mode_reward_decay_updates > 0 and update > config.mode_reward_decay_start:
            decay_progress = min(
                (update - config.mode_reward_decay_start) / config.mode_reward_decay_updates,
                1.0,
            )
            mode_reward_coef += decay_progress * (
                config.mode_reward_final_coef - config.mode_reward_coef
            )
        batch = collect_batch(
            model,
            config.batch_size,
            device,
            config.exploration_fraction,
            mode_reward_coef,
            config.mode_reward_distance_scale,
            config.mode_reward_log_clip,
            config.separation_reward_coef,
            config.hinge_penalty_coef,
            config.interval_hinge_coef,
            config.local_far_hinge_coef,
            config.normalize_advantages,
        )
        stats = ppo_update(model, optimizer, batch, config)
        success_rate = float(batch["successes"].float().mean())
        exploration_mask = batch["observations"][:, 2].bool()
        exploitation_success_rate = float(
            batch["successes"][~exploration_mask].float().mean()
        )
        exploration_success_rate = None
        if exploration_mask.any():
            exploration_success_rate = float(
                batch["successes"][exploration_mask].float().mean()
            )
        successful_exploitation_mask = ~exploration_mask & batch["successes"]
        successful_exploitation_bonus = None
        if successful_exploitation_mask.any():
            successful_exploitation_bonus = float(
                batch["mode_reward_bonus"][successful_exploitation_mask].mean()
            )
        successful_exploration_mask = exploration_mask & batch["successes"]
        successful_exploration_bonus = None
        if successful_exploration_mask.any():
            successful_exploration_bonus = float(
                batch["mode_reward_bonus"][successful_exploration_mask].mean()
            )
        mean_reward = float(batch["returns"].mean())
        mean_task_reward = float(batch["task_rewards"].mean())
        mean_mode_bonus = float(batch["mode_reward_bonus"].mean())

        if writer is not None:
            writer.add_scalar("reward/total", mean_reward, update)
            writer.add_scalar("reward/task", mean_task_reward, update)
            writer.add_scalar("reward/mode_bonus", mean_mode_bonus, update)
            writer.add_scalar("success/all", success_rate, update)
            writer.add_scalar("success/exploitation", exploitation_success_rate, update)
            if exploration_success_rate is not None:
                writer.add_scalar("success/exploration", exploration_success_rate, update)
            if successful_exploitation_bonus is not None:
                writer.add_scalar(
                    "reward/exploitation_success_bonus",
                    successful_exploitation_bonus,
                    update,
                )
            if successful_exploration_bonus is not None:
                writer.add_scalar(
                    "reward/exploration_success_bonus",
                    successful_exploration_bonus,
                    update,
                )
            writer.add_scalar("loss/policy", stats["policy_loss"], update)
            writer.add_scalar(
                "loss/exploitation_policy",
                stats["exploitation_policy_loss"],
                update,
            )
            writer.add_scalar(
                "loss/exploration_policy",
                stats["exploration_policy_loss"],
                update,
            )
            writer.add_scalar("loss/value", stats["value_loss"], update)
            writer.add_scalar("policy/entropy", stats["entropy"], update)
            writer.add_scalar(
                "loss/sigma_stability",
                stats["sigma_stability_loss"],
                update,
            )
            writer.add_scalar("policy/clip_fraction", stats["clip_fraction"], update)
            writer.add_scalar(
                "gradient/exploitation_mean_head_norm",
                stats["exploitation_mean_grad_norm"],
                update,
            )
            writer.add_scalar(
                "gradient/exploration_mean_head_norm",
                stats["exploration_mean_grad_norm"],
                update,
            )
            writer.add_scalar(
                "gradient/exploration_to_exploitation_ratio",
                stats["mean_grad_ratio"],
                update,
            )

        if update == 1 or update % print_every == 0 or update == config.updates:
            mode_successes = f" exploit_success={exploitation_success_rate:6.3f}"
            if successful_exploitation_bonus is not None:
                mode_successes += f" exploit_bonus={successful_exploitation_bonus:6.3f}"
            if exploration_success_rate is not None:
                mode_successes += f" explore_success={exploration_success_rate:6.3f}"
            if successful_exploration_bonus is not None:
                mode_successes += f" explore_bonus={successful_exploration_bonus:6.3f}"
            mean_separation_bonus = float(batch["separation_reward_bonus"].mean())
            separation_bonus_std = float(batch["separation_reward_bonus"].std(unbiased=False))
            mean_hinge_penalty = float(batch["hinge_penalty"].mean())
            hinge_penalty_std = float(batch["hinge_penalty"].std(unbiased=False))
            mean_interval_penalty = float(batch["interval_hinge_penalty"].mean())
            interval_penalty_std = float(batch["interval_hinge_penalty"].std(unbiased=False))
            mean_local_far_penalty = float(batch["local_far_hinge_penalty"].mean())
            local_far_penalty_std = float(batch["local_far_hinge_penalty"].std(unbiased=False))
            print(
                f"update={update:4d} reward={mean_reward:7.3f} task={mean_task_reward:7.3f} "
                f"mode_coef={mode_reward_coef:6.3f} mode_bonus={mean_mode_bonus:7.3f} "
                f"sep_bonus={mean_separation_bonus:7.3f} "
                f"sep_std={separation_bonus_std:7.3f} "
                f"hinge={mean_hinge_penalty:7.3f} hinge_std={hinge_penalty_std:7.3f} "
                f"interval={mean_interval_penalty:7.3f} interval_std={interval_penalty_std:7.3f} "
                f"local_far={mean_local_far_penalty:7.3f} "
                f"local_far_std={local_far_penalty_std:7.3f} "
                f"kl_loss={stats['kl_diversity_loss']:7.3f} "
                f"kl_close={stats['kl_close_loss']:7.3f} kl_far={stats['kl_far_loss']:7.3f} "
                f"mean_kl={stats['mean_fixed_kl']:7.3f} "
                f"success={success_rate:6.3f}{mode_successes} "
                f"policy_loss={stats['policy_loss']:8.4f} "
                f"exploit_pi={stats['exploitation_policy_loss']:8.4f} "
                f"explore_pi={stats['exploration_policy_loss']:8.4f} "
                f"value_loss={stats['value_loss']:8.4f} "
                f"entropy={stats['entropy']:6.3f} entropy_loss={stats['entropy_loss']:6.3f} "
                f"sigma_stability={stats['sigma_stability_loss']:7.4f} "
                f"diversity={stats['diversity_loss']:6.3f} balance={stats['mode_balance']:6.3f} "
                f"sharp={stats['mode_sharpness']:6.3f} commit={stats['mode_commitment']:6.3f} "
                f"clip_frac={stats['clip_fraction']:6.3f}",
                flush=True,
            )
            if writer is not None:
                writer.flush()
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy-coef", type=float, default=0.5)
    parser.add_argument("--target-entropy", type=float, default=-0.5)
    parser.add_argument("--diversity-coef", type=float, default=0.0)
    parser.add_argument("--mode-reward-coef", type=float, default=0.0)
    parser.add_argument("--mode-reward-final-coef", type=float, default=0.0)
    parser.add_argument("--mode-reward-decay-start", type=int, default=0)
    parser.add_argument("--mode-reward-decay-updates", type=int, default=0)
    parser.add_argument("--mode-reward-distance-scale", type=float, default=2.0)
    parser.add_argument("--mode-reward-log-clip", type=float, default=10.0)
    parser.add_argument("--exploration-fraction", type=float, default=0.1)
    parser.add_argument("--exploration-std", type=float, default=3.0)
    parser.add_argument("--separation-reward-coef", type=float, default=0.0)
    parser.add_argument("--hinge-penalty-coef", type=float, default=0.0)
    parser.add_argument("--interval-hinge-coef", type=float, default=0.0)
    parser.add_argument("--local-far-hinge-coef", type=float, default=0.0)
    parser.add_argument("--kl-diversity-coef", type=float, default=0.0)
    parser.add_argument("--sigma-stability-coef", type=float, default=0.0)
    parser.add_argument("--initial-mean", type=float, default=20.0)
    parser.add_argument(
        "--no-input-normalization",
        action="store_false",
        dest="normalize_policy_inputs",
    )
    parser.add_argument("--actor-loss", choices=("ppo", "exp-adv"), default="ppo")
    parser.add_argument("--exp-adv-beta", type=float, default=0.3)
    parser.add_argument(
        "--no-advantage-normalization",
        action="store_false",
        dest="normalize_advantages",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--print-every", type=int, default=25)
    parser.add_argument("--eval-samples", type=int, default=5000)
    parser.add_argument("--tensorboard-dir", type=str, default=None)
    parser.add_argument("--save", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.print_every <= 0 or args.eval_samples <= 0:
        raise ValueError("print-every and eval-samples must be positive")
    device = torch.device(args.device)
    config = PPOConfig(
        updates=args.updates,
        batch_size=args.batch_size,
        minibatch_size=args.minibatch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        entropy_coef=args.entropy_coef,
        target_entropy=args.target_entropy,
        diversity_coef=args.diversity_coef,
        mode_reward_coef=args.mode_reward_coef,
        mode_reward_final_coef=args.mode_reward_final_coef,
        mode_reward_decay_start=args.mode_reward_decay_start,
        mode_reward_decay_updates=args.mode_reward_decay_updates,
        mode_reward_distance_scale=args.mode_reward_distance_scale,
        mode_reward_log_clip=args.mode_reward_log_clip,
        exploration_fraction=args.exploration_fraction,
        exploration_std=args.exploration_std,
        separation_reward_coef=args.separation_reward_coef,
        hinge_penalty_coef=args.hinge_penalty_coef,
        interval_hinge_coef=args.interval_hinge_coef,
        local_far_hinge_coef=args.local_far_hinge_coef,
        kl_diversity_coef=args.kl_diversity_coef,
        sigma_stability_coef=args.sigma_stability_coef,
        initial_mean=args.initial_mean,
        normalize_advantages=args.normalize_advantages,
        normalize_policy_inputs=args.normalize_policy_inputs,
        actor_loss=args.actor_loss,
        exp_adv_beta=args.exp_adv_beta,
    )
    print(f"device={device} seed={args.seed} config={config}")
    writer = None
    if args.tensorboard_dir is not None:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as error:
            raise RuntimeError(
                "TensorBoard logging requires the tensorboard package"
            ) from error
        writer = SummaryWriter(log_dir=args.tensorboard_dir)
        writer.add_text("config", str(config), 0)
        print(f"TensorBoard log directory: {args.tensorboard_dir}")

    try:
        model = train(config, args.seed, device, args.print_every, writer=writer)
        mean_success = evaluate(model, args.eval_samples, device)
        print(f"\nMean success across inputs: {mean_success:.3f}")
        if writer is not None:
            writer.add_scalar("evaluation/mean_exploitation_success", mean_success, config.updates)

        if args.save is not None:
            torch.save(
                {"model": model.state_dict(), "config": config.__dict__, "seed": args.seed},
                args.save,
            )
            print(f"Saved checkpoint to {args.save}")
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    main()
