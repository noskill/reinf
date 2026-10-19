"""Local world-model variants with fixed map context in every transition."""

from contextlib import nullcontext

import torch
from torch import nn

from baselines import RNNPredictor, TransformerBaseline
from rssm import RSSMDiscretePredictor
from transformer import LlamaConfig
from transformer_cached import CachedTransformer
from tssm import TSSMDiscretePredictor
from util import tree_index


class MapTokenEncoder(nn.Module):
    """Encode MAP bytes as an addressable sequence instead of one pooled vector."""

    def __init__(self, *, vocab_size: int, padding_idx: int, hidden_size: int, heads: int,
                 intermediate: int, layers: int, max_tokens: int, dropout: float):
        super().__init__()
        if layers < 1 or max_tokens < 1:
            raise ValueError("MAP encoder layers and max_tokens must be positive")
        self.max_tokens = max_tokens
        self.byte_embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=padding_idx)
        self.position_embedding = nn.Embedding(max_tokens, hidden_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=heads, dim_feedforward=intermediate, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers,
                                             norm=nn.LayerNorm(hidden_size),
                                             enable_nested_tensor=False)

    def forward(self, context) -> tuple[torch.Tensor, torch.Tensor]:
        if set(context) != {"tokens", "lengths"}:
            raise ValueError("MAP token context requires exactly tokens and lengths")
        tokens = context["tokens"]
        lengths = context["lengths"]
        if tokens.ndim != 2 or lengths.ndim != 1 or tokens.shape[0] != lengths.shape[0]:
            raise ValueError("MAP tokens must be [B,L] and lengths must be [B]")
        if tokens.shape[1] > self.max_tokens:
            raise ValueError(f"MAP has {tokens.shape[1]} tokens, maximum is {self.max_tokens}")
        if not ((lengths > 0) & (lengths <= tokens.shape[1])).all():
            raise ValueError("Cross-attention Transformer requires a non-empty MAP")

        positions = torch.arange(tokens.shape[1], device=tokens.device)
        padding_mask = positions.unsqueeze(0) >= lengths.unsqueeze(1)
        memory = self.byte_embedding(tokens) + self.position_embedding(positions).unsqueeze(0)
        memory = self.encoder(memory, src_key_padding_mask=padding_mask)
        return memory, padding_mask


class MapCrossAttentionBlock(nn.Module):
    def __init__(self, *, hidden_size: int, heads: int, intermediate: int, dropout: float):
        super().__init__()
        self.query_norm = nn.LayerNorm(hidden_size)
        self.memory_norm = nn.LayerNorm(hidden_size)
        self.attention = nn.MultiheadAttention(hidden_size, heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, intermediate), nn.GELU(), nn.Linear(intermediate, hidden_size))

    def forward(self, hidden: torch.Tensor, memory: torch.Tensor,
                memory_padding_mask: torch.Tensor) -> torch.Tensor:
        query = self.query_norm(hidden)
        value = self.memory_norm(memory)
        attended, _ = self.attention(query, value, value, key_padding_mask=memory_padding_mask,
                                     need_weights=False)
        hidden = hidden + attended
        return hidden + self.ffn(self.ffn_norm(hidden))


class FixedContextMixin:
    def _init_context_encoder(self, context_encoder: nn.Module) -> None:
        context_dim = getattr(context_encoder, "latent_dim", None)
        if not isinstance(context_dim, int) or context_dim <= 0:
            raise ValueError("context_encoder.latent_dim must be a positive integer")
        self.context_encoder = context_encoder
        self.context_dim = context_dim

    def _encode_fixed_context(self, obs, *, batch_size: int) -> torch.Tensor:
        context = obs.get("context")
        context_latent = obs.get("context_latent")
        if (context is None) == (context_latent is None):
            raise ValueError("Exactly one of context or context_latent must be provided")
        if context_latent is None:
            context_latent = self.context_encoder(context)
        if context_latent.ndim != 2 or context_latent.shape != (batch_size, self.context_dim):
            raise ValueError(f"Fixed context must be [B,{self.context_dim}], got {tuple(context_latent.shape)}")
        return context_latent

    def _init_context_state_projection(self, *, observation_dim: int,
                                       hidden_size: int, layers: int = 1) -> None:
        self.context_state_hidden_size = hidden_size
        self.context_state_layers = layers
        self.context_state_projection = nn.Sequential(
            nn.Linear(self.context_dim + observation_dim, hidden_size * layers), nn.Tanh())

    def _context_initial_state(self, context: torch.Tensor,
                               initial_observation: torch.Tensor) -> torch.Tensor:
        if context.ndim != 2 or initial_observation.ndim != 2:
            raise ValueError("Context and initial observation must be [B,D]")
        if context.shape[0] != initial_observation.shape[0]:
            raise ValueError("Context and initial observation batch sizes must match")
        state = self.context_state_projection(torch.cat([context, initial_observation], dim=-1))
        state = state.view(context.shape[0], self.context_state_layers, self.context_state_hidden_size)
        return state.transpose(0, 1).contiguous()


class ContextBaselineMixin(FixedContextMixin):
    def _forward_core(self, obs, *, episode_start=None):
        sensor, sensor_latent, actions, prev_actions, key_padding_mask, _ = self._validate_obs_contract(
            obs, episode_start=episode_start)
        batch_size, sequence_length = sensor_latent.shape[:2]
        context = self._encode_fixed_context(obs, batch_size=batch_size)
        context_steps = context[:, None, :].expand(-1, sequence_length, -1)
        prev_action_latent = self.action_encoder(prev_actions)
        x = torch.cat([sensor_latent, prev_action_latent, context_steps], dim=-1)
        if x.shape[-1] != self.input_size:
            raise ValueError(f"Expected input_size {self.input_size}, got {x.shape[-1]}")

        h = self.backbone(x, key_padding_mask=key_padding_mask, reset_mask=episode_start)
        preds, aux_inputs = self.forward_preds(h, actions, sensor_latent, episode_start)
        aux_inputs["sensor_target"] = sensor
        aux_inputs["fixed_context"] = context
        return preds, aux_inputs, h, h[:, -1, :]


class ContextTransformerBaseline(ContextBaselineMixin, TransformerBaseline):
    def __init__(self, config: LlamaConfig, *, context_encoder: nn.Module, **kwargs):
        super().__init__(config, **kwargs)
        self._init_context_encoder(context_encoder)


class MapCrossAttentionTransformerBaseline(TransformerBaseline):
    """Temporal Transformer whose states cross-attend to unpooled MAP bytes."""

    def __init__(self, config: LlamaConfig, *, map_vocab_size: int, map_padding_idx: int,
                 map_encoder_layers: int, map_cross_attention_layers: int,
                 map_max_tokens: int, **kwargs):
        super().__init__(config, **kwargs)
        self.map_encoder = MapTokenEncoder(
            vocab_size=map_vocab_size, padding_idx=map_padding_idx, hidden_size=config.hidden_size,
            heads=config.num_attention_heads, intermediate=config.intermediate_size,
            layers=map_encoder_layers, max_tokens=map_max_tokens, dropout=config.attention_dropout)
        self.map_cross_attention = nn.ModuleList([
            MapCrossAttentionBlock(hidden_size=config.hidden_size, heads=config.num_attention_heads,
                                   intermediate=config.intermediate_size,
                                   dropout=config.attention_dropout)
            for _ in range(map_cross_attention_layers)
        ])
        if not self.map_cross_attention:
            raise ValueError("At least one MAP cross-attention layer is required")

    def _forward_core(self, obs, *, episode_start=None):
        sensor, sensor_latent, actions, prev_actions, key_padding_mask, _ = self._validate_obs_contract(
            obs, episode_start=episode_start)
        context = obs.get("context")
        if context is None or "context_latent" in obs:
            raise ValueError("Cross-attention Transformer requires raw MAP context")

        prev_action_latent = self.action_encoder(prev_actions)
        x = torch.cat([sensor_latent, prev_action_latent], dim=-1)
        if x.shape[-1] != self.input_size:
            raise ValueError(f"Expected input_size {self.input_size}, got {x.shape[-1]}")

        hidden = self.backbone(x, key_padding_mask=key_padding_mask, reset_mask=episode_start)
        memory, memory_padding_mask = self.map_encoder(context)
        for block in self.map_cross_attention:
            hidden = block(hidden, memory, memory_padding_mask)
        preds, aux_inputs = self.forward_preds(hidden, actions, sensor_latent, episode_start)
        aux_inputs["sensor_target"] = sensor
        return preds, aux_inputs, hidden, hidden[:, -1, :]


class ContextRNNPredictor(ContextBaselineMixin, RNNPredictor):
    def __init__(self, config: LlamaConfig, *, context_encoder: nn.Module, **kwargs):
        super().__init__(config, **kwargs)
        self._init_context_encoder(context_encoder)


class InitialStateRNNPredictor(FixedContextMixin, RNNPredictor):
    """RNN whose hidden state is initialized from MAP and START exactly once."""

    def __init__(self, config: LlamaConfig, *, context_encoder: nn.Module, **kwargs):
        super().__init__(config, **kwargs)
        self._init_context_encoder(context_encoder)
        self._init_context_state_projection(observation_dim=self.sensor_latent_dim,
                                            hidden_size=self.hidden_size,
                                            layers=config.num_hidden_layers)

    def _forward_core(self, obs, *, episode_start=None):
        sensor, sensor_latent, actions, prev_actions, key_padding_mask, _ = self._validate_obs_contract(
            obs, episode_start=episode_start)
        batch_size, sequence_length = sensor_latent.shape[:2]
        context = self._encode_fixed_context(obs, batch_size=batch_size)
        initial_state = self._context_initial_state(context, sensor_latent[:, 0, :])
        prev_action_latent = self.action_encoder(prev_actions)
        x = torch.cat([sensor_latent, prev_action_latent], dim=-1)
        if x.shape[-1] != self.input_size:
            raise ValueError(f"Expected input_size {self.input_size}, got {x.shape[-1]}")

        self.backbone.backbone.flatten_parameters()
        if episode_start is None:
            initial_output = initial_state[-1].unsqueeze(1)
            if sequence_length > 1:
                if self.backbone.attention_window is not None and self.backbone.attention_window > 0:
                    following, _ = self.backbone.window_iterate(x[:, 1:, :], initial_state)
                else:
                    following, _ = self.backbone.backbone(x[:, 1:, :], initial_state)
                hidden = torch.cat([initial_output, following], dim=1)
            else:
                hidden = initial_output
        else:
            reset_mask = episode_start.to(torch.bool).view(-1)
            if self.backbone._state_h is None or self.backbone._state_h.shape[1] != batch_size:
                self.backbone.init_cache(batch_size)
            previous_state = self.backbone._state_h
            transitioned, next_state = self.backbone.backbone(x, previous_state)
            hidden = torch.where(reset_mask[:, None, None],
                                 initial_state[-1].unsqueeze(1), transitioned)
            next_state = torch.where(reset_mask[None, :, None], initial_state, next_state)
            self.backbone._state_h = next_state.detach()

        preds, aux_inputs = self.forward_preds(hidden, actions, sensor_latent, episode_start)
        aux_inputs["sensor_target"] = sensor
        aux_inputs["initial_context"] = context
        return preds, aux_inputs, hidden, hidden[:, -1, :]


class ContextDiscreteMixin(FixedContextMixin):
    def predict_next_sensor(self, obs, next_sensor):
        assert not self.training
        sensor_latent = torch.cat([
            self.observation_encoder.encode(tree_index(obs["sensor"], (slice(None), slice(0, 1)))),
            self.observation_encoder.encode(next_sensor),
        ], dim=1)
        actions = obs["actions"]
        padding = obs["key_padding_mask"]
        prior_obs = {"sensor_latent": sensor_latent,
                     "actions": None,
                     "prev_actions": torch.cat([torch.zeros_like(actions[:, :1]), actions], dim=1),
                     "key_padding_mask": torch.cat([padding[:, :1], padding], dim=1)}
        if "context_latent" in obs:
            prior_obs["context_latent"] = obs["context_latent"]
        else:
            prior_obs["context"] = obs["context"]
        _, aux, _, _ = self._forward_core(prior_obs, need_aux=False)
        return tree_index(aux["prior_sensor_pred"], (slice(None), slice(1, None)))


class ContextRSSMDiscretePredictor(ContextDiscreteMixin, RSSMDiscretePredictor):
    def __init__(self, *, context_encoder: nn.Module, context_in_h0: bool = False, **kwargs):
        super().__init__(**kwargs)
        self._init_context_encoder(context_encoder)
        self.context_in_h0 = context_in_h0
        if context_in_h0:
            self._init_context_state_projection(observation_dim=self.observation_encoder.latent_dim,
                                                hidden_size=self.hidden_size)
            self.rnn = nn.GRUCell(self.stoch_flat + self.action_dim, self.hidden_size)
        else:
            self.rnn = nn.GRUCell(self.stoch_flat + self.action_dim + self.context_dim, self.hidden_size)

    def _forward_core(self, obs, *, attention_window=None, episode_start=None, need_aux: bool = False):
        del attention_window
        obs_features, obs_embed, actions, a_prev, key_padding_mask, _ = self._validate_obs_contract(
            obs, episode_start=episode_start)
        batch_size, sequence_length = obs_embed.shape[:2]
        context = self._encode_fixed_context(obs, batch_size=batch_size)
        h_prev = obs_embed.new_zeros((batch_size, self.hidden_size))
        z_prev_flat = obs_embed.new_zeros((batch_size, self.stoch_flat))
        initial_state = None
        if self.context_in_h0:
            initial_state = self._context_initial_state(context, obs_embed[:, 0, :]).squeeze(0)
            if episode_start is None:
                h_prev = initial_state
        if episode_start is not None:
            self.reset_cache(episode_start)
            if self._state is not None:
                assert self._state.shape == (batch_size, self.feat_dim)
                h_prev, z_prev_flat = self._state.split([self.hidden_size, self.stoch_flat], dim=-1)
        h_init = h_prev
        z_init_flat = z_prev_flat

        prior_logits_steps = []
        post_logits_steps = []
        feat_steps = []
        feat_prior_steps = []
        z_only_steps = []
        h_only_steps = []
        for t in range(sequence_length):
            if self.bptt_horizon > 0 and t > 0 and (t % self.bptt_horizon) == 0:
                h_prev = h_prev.detach()
                z_prev_flat = z_prev_flat.detach()
            transition_parts = [z_prev_flat, a_prev[:, t, :]]
            if not self.context_in_h0:
                transition_parts.append(context)
            transitioned = self._rssm_step(torch.cat(transition_parts, dim=-1), h_prev)
            if self.context_in_h0 and episode_start is None and t == 0:
                h_t = h_prev
            elif self.context_in_h0 and episode_start is not None:
                h_t = torch.where(episode_start[:, None], initial_state, transitioned)
            else:
                h_t = transitioned
            prior_logits_t = self.prior_head(h_t).view(batch_size, self.stoch_size, self.stoch_classes)
            z_prior_t = self._sample_stoch(prior_logits_t.unsqueeze(1), self.training).squeeze(1)
            z_prior_flat = z_prior_t.reshape(batch_size, self.stoch_flat)
            post_logits_t = self.post_head(torch.cat([h_t.detach(), obs_embed[:, t, :]], dim=-1)).view(
                batch_size, self.stoch_size, self.stoch_classes)
            z_t = self._sample_stoch(post_logits_t.unsqueeze(1), self.training).squeeze(1)
            z_t_flat = z_t.reshape(batch_size, self.stoch_flat)

            feat_steps.append(torch.cat([h_t, z_t_flat], dim=-1))
            feat_prior_steps.append(torch.cat([h_t, z_prior_flat], dim=-1))
            z_only_steps.append(z_t_flat)
            h_only_steps.append(h_t)
            prior_logits_steps.append(prior_logits_t)
            post_logits_steps.append(post_logits_t)
            h_prev = h_t
            z_prev_flat = z_t_flat

        feat = torch.stack(feat_steps, dim=1)
        feat_prior = torch.stack(feat_prior_steps, dim=1)
        prior_logits = torch.stack(prior_logits_steps, dim=1)
        post_logits = torch.stack(post_logits_steps, dim=1)
        z_post = torch.stack(z_only_steps, dim=1)
        h_post = torch.stack(h_only_steps, dim=1)

        outputs = self._decode_feat(feat)
        prior_sensor_pred = self._decode_sensor_from_feat(feat_prior)
        z_only_pred = self._decode_sensor_from_z(z_post)
        h_only_pred = self._decode_sensor_from_h(h_post)
        prior_roll_sensor_pred = None
        if need_aux and self.prior_rollout_weight > 0:
            h_roll = h_init
            z_roll_flat = z_init_flat
            feat_roll_steps = []
            roll_length = sequence_length if self.prior_rollout_steps <= 0 \
                else min(sequence_length, self.prior_rollout_steps)
            for t in range(roll_length):
                if self.bptt_horizon > 0 and t > 0 and (t % self.bptt_horizon) == 0:
                    h_roll = h_roll.detach()
                    z_roll_flat = z_roll_flat.detach()
                transition_parts = [z_roll_flat, a_prev[:, t, :]]
                if not self.context_in_h0:
                    transition_parts.append(context)
                if not (self.context_in_h0 and episode_start is None and t == 0):
                    h_roll = self._rssm_step(torch.cat(transition_parts, dim=-1), h_roll)
                prior_logits_roll_t = self.prior_head(h_roll).view(
                    batch_size, self.stoch_size, self.stoch_classes)
                z_roll_t = self._sample_stoch(prior_logits_roll_t.unsqueeze(1), self.training).squeeze(1)
                z_roll_flat = z_roll_t.reshape(batch_size, self.stoch_flat)
                feat_roll_steps.append(torch.cat([h_roll, z_roll_flat], dim=-1))
            if feat_roll_steps:
                prior_roll_sensor_pred = self._decode_sensor_from_feat(torch.stack(feat_roll_steps, dim=1))

        aux_inputs = self.compute_cpc_aux(feat_prior, z_post, actions, obs_embed, episode_start)
        aux_inputs["prior_sensor_pred"] = prior_sensor_pred
        aux_inputs["initial_context" if self.context_in_h0 else "fixed_context"] = context
        if need_aux:
            aux_inputs.update({"prior_logits": prior_logits,
                               "post_logits": post_logits,
                               "feat": feat,
                               "sensor_target": obs_features,
                               "prior_roll_sensor_pred": prior_roll_sensor_pred,
                               "z_only_pred": z_only_pred,
                               "h_only_pred": h_only_pred})
        state_seq = feat
        last_state = torch.cat([h_prev, z_prev_flat], dim=-1)
        if episode_start is not None:
            self._state = last_state.detach()
        return outputs, aux_inputs, state_seq, last_state


class ContextTSSMDiscretePredictor(ContextDiscreteMixin, TSSMDiscretePredictor):
    def __init__(self, *, context_encoder: nn.Module, layers: int, heads: int, head_dim: int,
                 intermediate: int, attention_window, **kwargs):
        super().__init__(layers=layers, heads=heads, head_dim=head_dim, intermediate=intermediate,
                         attention_window=attention_window, **kwargs)
        self._init_context_encoder(context_encoder)
        config = LlamaConfig(input_size=self.stoch_flat + self.action_dim + self.context_dim,
                             hidden_size=self.hidden_size, intermediate_size=int(intermediate),
                             num_hidden_layers=int(layers), num_attention_heads=int(heads),
                             num_key_value_heads=int(heads), head_dim=int(head_dim),
                             attention_window=attention_window, use_rope=True)
        self.backbone = CachedTransformer(config)

    def _forward_core(self, obs, *, attention_window=None, episode_start=None, need_aux: bool = False):
        obs_features, obs_embed, actions, a_prev, key_padding_mask, _ = self._validate_obs_contract(
            obs, episode_start=episode_start)
        batch_size, sequence_length = obs_embed.shape[:2]
        context = self._encode_fixed_context(obs, batch_size=batch_size)
        z_prev_flat = obs_embed.new_zeros((batch_size, self.stoch_flat))
        if episode_start is not None:
            self.reset_cache(episode_start)
            if self._z is not None:
                assert self._z.shape == (batch_size, self.stoch_flat)
                z_prev_flat = self._z
        z_init_flat = z_prev_flat

        if attention_window is None:
            attention_window = self.attention_window
        detach_every = self.bptt_horizon if self.training else 0
        reset_mask = torch.zeros(batch_size, dtype=torch.bool, device=obs_embed.device)
        if episode_start is None:
            cache_context = self.backbone.temporary_cache(
                batch_size, attention_window=attention_window, detach_every=detach_every)
        else:
            assert attention_window == self.backbone.attention_window, \
                "Online attention_window must match the configured cache window"
            cache_context = nullcontext()

        prior_logits_steps = []
        post_logits_steps = []
        feat_steps = []
        feat_prior_steps = []
        z_only_steps = []
        h_only_steps = []
        with cache_context:
            for t in range(sequence_length):
                if self.bptt_horizon > 0 and t > 0 and (t % self.bptt_horizon) == 0:
                    z_prev_flat = z_prev_flat.detach()
                transition_input = torch.cat([z_prev_flat, a_prev[:, t, :], context], dim=-1).unsqueeze(1)
                h_t = self.backbone(
                    transition_input, key_padding_mask=None, reset_mask=reset_mask)[:, -1, :]
                prior_logits_t = self.prior_head(h_t).view(batch_size, self.stoch_size, self.stoch_classes)
                z_prior_t = self._sample_stoch(prior_logits_t.unsqueeze(1), self.training).squeeze(1)
                z_prior_flat = z_prior_t.reshape(batch_size, self.stoch_flat)
                post_logits_t = self.post_head(torch.cat([h_t.detach(), obs_embed[:, t, :]], dim=-1)).view(
                    batch_size, self.stoch_size, self.stoch_classes)
                z_t = self._sample_stoch(post_logits_t.unsqueeze(1), self.training).squeeze(1)
                z_t_flat = z_t.reshape(batch_size, self.stoch_flat)

                feat_steps.append(torch.cat([h_t, z_t_flat], dim=-1))
                feat_prior_steps.append(torch.cat([h_t, z_prior_flat], dim=-1))
                z_only_steps.append(z_t_flat)
                h_only_steps.append(h_t)
                prior_logits_steps.append(prior_logits_t)
                post_logits_steps.append(post_logits_t)
                z_prev_flat = z_t_flat

        feat = torch.stack(feat_steps, dim=1)
        feat_prior = torch.stack(feat_prior_steps, dim=1)
        prior_logits = torch.stack(prior_logits_steps, dim=1)
        post_logits = torch.stack(post_logits_steps, dim=1)
        z_post = torch.stack(z_only_steps, dim=1)
        h_post = torch.stack(h_only_steps, dim=1)

        outputs = self._decode_feat(feat)
        prior_sensor_pred = self._decode_sensor_from_feat(feat_prior)
        z_only_pred = self._decode_sensor_from_z(z_post)
        h_only_pred = self._decode_sensor_from_h(h_post)
        prior_roll_sensor_pred = None
        if need_aux and self.prior_rollout_weight > 0:
            z_roll_flat = z_init_flat
            feat_roll_steps = []
            roll_length = sequence_length if self.prior_rollout_steps <= 0 \
                else min(sequence_length, self.prior_rollout_steps)
            with self.backbone.temporary_cache(
                    batch_size, attention_window=attention_window, detach_every=detach_every):
                for t in range(roll_length):
                    if self.bptt_horizon > 0 and t > 0 and (t % self.bptt_horizon) == 0:
                        z_roll_flat = z_roll_flat.detach()
                    transition_input = torch.cat([z_roll_flat, a_prev[:, t, :], context], dim=-1).unsqueeze(1)
                    h_roll = self.backbone(
                        transition_input, key_padding_mask=None, reset_mask=reset_mask)[:, -1, :]
                    prior_logits_roll_t = self.prior_head(h_roll).view(
                        batch_size, self.stoch_size, self.stoch_classes)
                    z_roll_t = self._sample_stoch(prior_logits_roll_t.unsqueeze(1), self.training).squeeze(1)
                    z_roll_flat = z_roll_t.reshape(batch_size, self.stoch_flat)
                    feat_roll_steps.append(torch.cat([h_roll, z_roll_flat], dim=-1))
            if feat_roll_steps:
                prior_roll_sensor_pred = self._decode_sensor_from_feat(torch.stack(feat_roll_steps, dim=1))

        aux_inputs = self.compute_cpc_aux(feat_prior, z_post, actions, obs_embed, episode_start)
        aux_inputs["prior_sensor_pred"] = prior_sensor_pred
        aux_inputs["fixed_context"] = context
        if need_aux:
            aux_inputs.update({"prior_logits": prior_logits,
                               "post_logits": post_logits,
                               "feat": feat,
                               "sensor_target": obs_features,
                               "prior_roll_sensor_pred": prior_roll_sensor_pred,
                               "z_only_pred": z_only_pred,
                               "h_only_pred": h_only_pred})
        state_seq = feat
        last_state = feat[:, -1, :]
        if episode_start is not None:
            self._z = z_prev_flat.detach()
        return outputs, aux_inputs, state_seq, last_state
