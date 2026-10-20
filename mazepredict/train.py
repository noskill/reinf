#!/usr/bin/env python3
"""Train the existing world models on AGI Maze sequential TXT observations.

The dataset is adapted to a fixed-context world-model timeline::

    c = MAP
    o_0 = START
    (c, o_0, a_1) -> o_1 = TXT_1
    (c, o_1, a_2) -> o_2 = TXT_2
    ...

TXT observations are the finite event vocabulary used by the prepared 3x3-key
datasets.  MAP is supplied to every model transition as either a fixed vector or
an addressable byte sequence; START and later TXT observations use a separate
observation encoder.  RSSM and TSSM train their shared decoder from both
posterior ``[h, z_post]`` and teacher-forced prior ``[h, z_prior]`` features.
The prior observation loss directly optimises the branch used for
next-observation prediction.
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter


REPO_ROOT = Path(__file__).resolve().parents[1]
WM_ROOT = REPO_ROOT / "wm"
if str(WM_ROOT) not in sys.path:
    sys.path.insert(0, str(WM_ROOT))

from context_models import (  # noqa: E402
    ContextRNNPredictor, ContextRSSMDiscretePredictor, InitialStateRNNPredictor,
    MapCrossAttentionTransformerBaseline,
    ContextTransformerBaseline, ContextTSSMDiscretePredictor,
)
from observation import ObservationDecoder, ObservationEncoder  # noqa: E402
from rssm import RSSMDiscretePredictor  # noqa: E402
from transformer import LlamaConfig  # noqa: E402
from tssm import TSSMDiscretePredictor  # noqa: E402


PAD_BYTE = 256
ACTION_NAMES = ("up", "right", "down", "left")
ACTION_TO_INDEX = {name: index for index, name in enumerate(ACTION_NAMES)}
EVENT_NAMES = (
    "empty", "monolith_blocked", "wall_blocked", "key_collected",
    "chest_without_key", "chest_opened", "exit_without_treasure", "exit_with_treasure",
)
EVENT_TO_INDEX = {name: index for index, name in enumerate(EVENT_NAMES)}

OBS_PAD = 0
OBS_INITIAL = 1
OBS_EVENT = 2
IGNORE_INDEX = -100
STEP_METRIC_INTERVAL = 10


def event_from_text(text: str) -> int:
    if text == "You leave the labyrinth with the treasure.":
        return EVENT_TO_INDEX["exit_with_treasure"]
    if "stepped on an empty tile" in text:
        return EVENT_TO_INDEX["empty"]
    if "monolith blocks the way" in text:
        return EVENT_TO_INDEX["monolith_blocked"]
    if "wall blocks the way" in text:
        return EVENT_TO_INDEX["wall_blocked"]
    if "tile with a key" in text and "pick up the key" in text:
        return EVENT_TO_INDEX["key_collected"]
    if "tile with a chest" in text and "don't have a key" in text:
        return EVENT_TO_INDEX["chest_without_key"]
    if "tile with a chest" in text and "take the treasure" in text:
        return EVENT_TO_INDEX["chest_opened"]
    if "found the exit" in text and "stay to find the treasure" in text:
        return EVENT_TO_INDEX["exit_without_treasure"]
    raise ValueError(f"Unrecognised TXT observation: {text!r}")


def render_event(event_index: int, action: str) -> str:
    if action not in ACTION_TO_INDEX:
        raise ValueError(f"Unknown action: {action!r}")
    event = EVENT_NAMES[event_index]
    if event == "empty":
        return f"You went {action} and stepped on an empty tile."
    if event == "monolith_blocked":
        return f"You tried to go {action}, but a monolith blocks the way."
    if event == "wall_blocked":
        return f"You tried to go {action}, but a wall blocks the way."
    if event == "key_collected":
        return f"You went {action} and stepped on a tile with a key. You pick up the key."
    if event == "chest_without_key":
        return f"You went {action} and stepped on a tile with a chest. But you don't have a key."
    if event == "chest_opened":
        return (
            f"You went {action} and stepped on a tile with a chest. "
            "You open the chest with your key and take the treasure."
        )
    if event == "exit_without_treasure":
        return f"You went {action} and found the exit, but you stay to find the treasure."
    if event == "exit_with_treasure":
        return "You leave the labyrinth with the treasure."
    raise AssertionError(f"Unhandled event: {event}")


@dataclass(frozen=True)
class EventTrajectory:
    map_input: str | None
    full_map: str
    initial_observation: str | None
    actions: tuple[int, ...]
    events: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.full_map:
            raise ValueError("A trajectory needs a non-empty MAP reconstruction target")
        if self.map_input is None and self.initial_observation is None:
            raise ValueError("A trajectory needs MAP context, START observation, or both")
        if not self.actions or len(self.actions) != len(self.events):
            raise ValueError("A trajectory needs equally sized, non-empty action and event sequences")


@dataclass(frozen=True)
class MapProbeSpec:
    map_length: int
    variable_positions: tuple[int, ...]
    target_bytes: tuple[int, ...]
    byte_majority_acc: float
    exact_majority_acc: float


def build_map_probe_spec(trajectories: Sequence[EventTrajectory]) -> MapProbeSpec:
    encoded_maps = [trajectory.full_map.encode("utf-8") for trajectory in trajectories]
    map_lengths = {len(encoded_map) for encoded_map in encoded_maps}
    if len(map_lengths) != 1:
        raise ValueError(f"MAP reconstruction probe requires one fixed byte length, got {sorted(map_lengths)}")

    map_length = map_lengths.pop()
    maps = torch.tensor([list(encoded_map) for encoded_map in encoded_maps], dtype=torch.long)
    variable = (maps != maps[:1]).any(dim=0)
    variable_positions = torch.nonzero(variable, as_tuple=False).squeeze(1)
    if variable_positions.numel() == 0:
        raise ValueError("MAP reconstruction probe found no variable byte positions")
    targets = maps.index_select(1, variable_positions)
    target_bytes = torch.unique(targets, sorted=True)
    majority_targets = torch.mode(targets, dim=0).values
    byte_majority_acc = float((targets == majority_targets).float().mean())
    exact_majority_acc = float((targets == majority_targets).all(dim=1).float().mean())
    return MapProbeSpec(map_length=map_length,
                        variable_positions=tuple(variable_positions.tolist()),
                        target_bytes=tuple(target_bytes.tolist()),
                        byte_majority_acc=byte_majority_acc,
                        exact_majority_acc=exact_majority_acc)


class EventTrajectoryDataset(Dataset):
    def __init__(self, trajectories: Sequence[EventTrajectory]):
        if not trajectories:
            raise ValueError("Trajectory dataset must not be empty")
        self.trajectories = tuple(trajectories)

    def __len__(self) -> int:
        return len(self.trajectories)

    def __getitem__(self, index: int) -> EventTrajectory:
        return self.trajectories[index]


def perimeter_map(map_text: str) -> str:
    """Keep only a closed outer perimeter and the initial agent position."""
    prefix = "\n" if map_text.startswith("\n") else ""
    suffix = "\n" if map_text.endswith("\n") else ""
    lines = map_text.removeprefix(prefix).removesuffix(suffix).split("\n")
    if not lines or len(lines) % 2 != 1:
        raise ValueError("MAP must contain an odd, non-empty number of ASCII grid rows")
    widths = {len(line) for line in lines}
    if len(widths) != 1:
        raise ValueError(f"MAP rows must have one fixed width, got {sorted(widths)}")
    width = widths.pop()
    if width < 5 or width % 4 != 1:
        raise ValueError(f"MAP width must be 4 * columns + 1, got {width}")
    if sum(line.count("S") for line in lines) != 1:
        raise ValueError("MAP must contain exactly one initial agent marker S")

    masked = []
    for row, line in enumerate(lines):
        if row == 0 or row == len(lines) - 1:
            masked.append("".join("+" if column % 4 == 0 else "-" for column in range(width)))
        elif row % 2 == 0:
            masked.append("".join("+" if column % 4 == 0 else " " for column in range(width)))
        else:
            cells = [" "] * width
            cells[0] = cells[-1] = "|"
            start_column = line.find("S")
            if start_column >= 0:
                cells[start_column] = "S"
            masked.append("".join(cells))
    return prefix + "\n".join(masked) + suffix


def _contexts(trace, selection: str, map_input: str) -> tuple[str | None, str, str | None]:
    full_map_block = f"<MAP>{trace.map_text}</MAP>"
    if map_input == "full":
        input_map_block = full_map_block
    elif map_input == "perimeter":
        input_map_block = f"<MAP>{perimeter_map(trace.map_text)}</MAP>"
    else:
        raise ValueError(f"Unknown MAP input mode: {map_input}")
    start_block = f"<START>{trace.start_text}</START>"
    if selection == "map":
        return input_map_block, full_map_block, None
    if selection == "start":
        return None, full_map_block, start_block
    if selection == "both":
        return input_map_block, full_map_block, start_block
    raise ValueError(f"Unknown initial context selection: {selection}")


def load_trajectories(paths: Sequence[Path], *, initial_context: str, map_input: str,
                      depth: int) -> list[EventTrajectory]:
    if depth < 0:
        raise ValueError("depth must be non-negative")
    if not paths:
        raise ValueError("At least one dataset path is required")

    dataset_root = paths[0].resolve().parent.parent
    package_src = dataset_root.parent / "src"
    if not package_src.is_dir():
        raise FileNotFoundError(f"Cannot find agimaze-predict sources at {package_src}")
    if str(package_src) not in sys.path:
        sys.path.insert(0, str(package_src))
    from agimaze_predict.data.txt_trace import read_txt_trace_jsonl

    result: list[EventTrajectory] = []
    for path in paths:
        for trace in read_txt_trace_jsonl(path):
            transitions = trace.transitions if depth == 0 else trace.transitions[:depth]
            actions: list[int] = []
            events: list[int] = []
            for transition in transitions:
                if transition.action not in ACTION_TO_INDEX:
                    raise ValueError(f"{path}: unsupported action {transition.action!r}")
                event = event_from_text(transition.text)
                rendered = render_event(event, transition.action)
                if rendered != transition.text:
                    raise ValueError(f"{path}: TXT is not exactly represented by the event renderer: "
                                     f"expected {transition.text!r}, rendered {rendered!r}")
                actions.append(ACTION_TO_INDEX[transition.action])
                events.append(event)
            input_map, full_map, initial_observation = _contexts(trace, initial_context, map_input)
            result.append(EventTrajectory(map_input=input_map, full_map=full_map,
                                          initial_observation=initial_observation,
                                          actions=tuple(actions), events=tuple(events)))
    if not result:
        raise ValueError("No trajectories were loaded")
    return result


def collate_trajectories(batch: Sequence[EventTrajectory]) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    batch_size = len(batch)
    max_steps = max(len(item.events) for item in batch)
    max_states = max_steps + 1
    map_input_bytes = [b"" if item.map_input is None else item.map_input.encode("utf-8") for item in batch]
    full_map_bytes = [item.full_map.encode("utf-8") for item in batch]
    initial_bytes = [
        b"" if item.initial_observation is None else item.initial_observation.encode("utf-8") for item in batch
    ]
    max_map_input_bytes = max(1, max(len(value) for value in map_input_bytes))
    max_full_map_bytes = max(len(value) for value in full_map_bytes)
    max_initial_bytes = max(1, max(len(value) for value in initial_bytes))

    kind = torch.full((batch_size, max_states), OBS_PAD, dtype=torch.long)
    initial_tokens = torch.full((batch_size, max_states, max_initial_bytes), PAD_BYTE, dtype=torch.long)
    initial_lengths = torch.zeros((batch_size, max_states), dtype=torch.long)
    map_input_tokens = torch.full((batch_size, max_map_input_bytes), PAD_BYTE, dtype=torch.long)
    map_input_lengths = torch.zeros(batch_size, dtype=torch.long)
    full_map_tokens = torch.full((batch_size, max_full_map_bytes), PAD_BYTE, dtype=torch.long)
    full_map_lengths = torch.zeros(batch_size, dtype=torch.long)
    event_ids = torch.full((batch_size, max_states), IGNORE_INDEX, dtype=torch.long)
    actions = torch.zeros((batch_size, max_states, len(ACTION_NAMES)), dtype=torch.float32)
    key_padding_mask = torch.ones((batch_size, max_states), dtype=torch.bool)
    next_event_targets = torch.full((batch_size, max_states), IGNORE_INDEX, dtype=torch.long)

    batch_values = zip(batch, map_input_bytes, full_map_bytes, initial_bytes)
    for batch_index, (item, encoded_map_input, encoded_full_map, encoded_initial) in enumerate(batch_values):
        state_count = len(item.events) + 1
        kind[batch_index, 0] = OBS_INITIAL
        kind[batch_index, 1:state_count] = OBS_EVENT
        if encoded_map_input:
            map_input_tokens[batch_index, : len(encoded_map_input)] = torch.tensor(
                list(encoded_map_input), dtype=torch.long)
            map_input_lengths[batch_index] = len(encoded_map_input)
        full_map_tokens[batch_index, : len(encoded_full_map)] = torch.tensor(
            list(encoded_full_map), dtype=torch.long)
        full_map_lengths[batch_index] = len(encoded_full_map)
        if encoded_initial:
            initial_tokens[batch_index, 0, : len(encoded_initial)] = torch.tensor(
                list(encoded_initial), dtype=torch.long)
            initial_lengths[batch_index, 0] = len(encoded_initial)
        event_ids[batch_index, 1:state_count] = torch.tensor(item.events, dtype=torch.long)
        action_indices = torch.tensor(item.actions, dtype=torch.long)
        actions[batch_index, : len(item.actions)] = F.one_hot(action_indices,
                                                               num_classes=len(ACTION_NAMES)).to(torch.float32)
        next_event_targets[batch_index, : len(item.events)] = torch.tensor(item.events, dtype=torch.long)
        key_padding_mask[batch_index, :state_count] = False

    sensor = {"kind": kind,
              "initial_tokens": initial_tokens,
              "initial_lengths": initial_lengths,
              "event_ids": event_ids}
    return {"sensor": sensor,
            "map_input_data": {"tokens": map_input_tokens, "lengths": map_input_lengths},
            "full_map_data": {"tokens": full_map_tokens, "lengths": full_map_lengths},
            "actions": actions,
            "key_padding_mask": key_padding_mask,
            "event_targets": event_ids,
            "next_event_targets": next_event_targets}


class EventObservationEncoder(ObservationEncoder):
    """Encode the initial textual context and subsequent discrete TXT events."""

    def __init__(self, *, latent_dim: int, byte_embedding_dim: int, context_hidden_dim: int):
        super().__init__()
        if latent_dim <= 0 or byte_embedding_dim <= 0 or context_hidden_dim <= 0:
            raise ValueError("Encoder dimensions must be positive")
        self._latent_dim = latent_dim
        self.byte_embedding = nn.Embedding(PAD_BYTE + 1, byte_embedding_dim, padding_idx=PAD_BYTE)
        self.context_encoder = nn.GRU(byte_embedding_dim, context_hidden_dim, batch_first=True)
        self.context_projection = nn.Linear(context_hidden_dim, latent_dim)
        self.event_embedding = nn.Embedding(len(EVENT_NAMES), latent_dim)
        self.initial_embedding = nn.Parameter(torch.zeros(latent_dim))
        self.context_norm = nn.LayerNorm(latent_dim)
        self.event_norm = nn.LayerNorm(latent_dim)

    @property
    def latent_dim(self) -> int:
        return self._latent_dim

    def encode(self, observation: Mapping[str, torch.Tensor]) -> torch.Tensor:
        required = {"kind", "initial_tokens", "initial_lengths", "event_ids"}
        if set(observation) != required:
            raise ValueError(f"Text observation requires exactly {sorted(required)}, got {sorted(observation)}")
        kind = observation["kind"]
        tokens = observation["initial_tokens"]
        lengths = observation["initial_lengths"]
        event_ids = observation["event_ids"]
        if kind.ndim != 2:
            raise ValueError(f"kind must be [B,T], got {tuple(kind.shape)}")
        if lengths.shape != kind.shape or event_ids.shape != kind.shape:
            raise ValueError("initial_lengths and event_ids must match kind [B,T]")
        if tokens.ndim != 3 or tokens.shape[:2] != kind.shape:
            raise ValueError("initial_tokens must be [B,T,L]")
        if not ((lengths >= 0) & (lengths <= tokens.shape[2])).all():
            raise ValueError("Initial observation lengths are out of bounds")
        if not ((kind >= OBS_PAD) & (kind <= OBS_EVENT)).all():
            raise ValueError("kind contains an invalid observation type")

        initial_mask = kind == OBS_INITIAL
        event_mask = kind == OBS_EVENT
        if not (lengths[~initial_mask] == 0).all():
            raise ValueError("Only initial observations may contain initial-observation bytes")
        if not ((event_ids[event_mask] >= 0) & (event_ids[event_mask] < len(EVENT_NAMES))).all():
            raise ValueError("Event observations contain invalid event IDs")
        if not (event_ids[~event_mask] == IGNORE_INDEX).all():
            raise ValueError("Only event observations may contain event IDs")

        batch_size, sequence_length = kind.shape
        latent = self.byte_embedding.weight.new_zeros((batch_size, sequence_length, self.latent_dim))
        latent[initial_mask] = self.initial_embedding
        textual_initial_mask = initial_mask & (lengths > 0)
        if textual_initial_mask.any():
            textual_initial_tokens = tokens[textual_initial_mask]
            textual_initial_lengths = lengths[textual_initial_mask]
            embedded = self.byte_embedding(textual_initial_tokens)
            packed = pack_padded_sequence(embedded, textual_initial_lengths.detach().cpu(),
                                          batch_first=True, enforce_sorted=False)
            _, hidden = self.context_encoder(packed)
            latent[textual_initial_mask] = self.context_norm(self.context_projection(hidden[-1]))
        if event_mask.any():
            latent[event_mask] = self.event_norm(self.event_embedding(event_ids[event_mask]))
        return latent


class FixedMapEncoder(nn.Module):
    """Encode one MAP block into a context vector shared by every transition."""

    def __init__(self, *, latent_dim: int, byte_embedding_dim: int, hidden_dim: int):
        super().__init__()
        if latent_dim <= 0 or byte_embedding_dim <= 0 or hidden_dim <= 0:
            raise ValueError("Map encoder dimensions must be positive")
        self.latent_dim = latent_dim
        self.byte_embedding = nn.Embedding(PAD_BYTE + 1, byte_embedding_dim, padding_idx=PAD_BYTE)
        self.encoder = nn.GRU(byte_embedding_dim, hidden_dim, batch_first=True)
        self.projection = nn.Linear(hidden_dim, latent_dim)
        self.no_map_context = nn.Parameter(torch.zeros(latent_dim))
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, context: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if set(context) != {"tokens", "lengths"}:
            raise ValueError("Fixed map context requires exactly tokens and lengths")
        tokens = context["tokens"]
        lengths = context["lengths"]
        if tokens.ndim != 2 or lengths.ndim != 1 or tokens.shape[0] != lengths.shape[0]:
            raise ValueError("Map tokens must be [B,L] and lengths must be [B]")
        if not ((lengths >= 0) & (lengths <= tokens.shape[1])).all():
            raise ValueError("Map context lengths are out of bounds")

        result = self.no_map_context.unsqueeze(0).expand(tokens.shape[0], -1).clone()
        present = lengths > 0
        if present.any():
            embedded = self.byte_embedding(tokens[present])
            packed = pack_padded_sequence(embedded, lengths[present].detach().cpu(),
                                          batch_first=True, enforce_sorted=False)
            _, hidden = self.encoder(packed)
            result[present] = self.norm(self.projection(hidden[-1]))
        return result


class EventObservationDecoder(ObservationDecoder):
    """Decode an eight-way event class from a model feature vector."""

    def __init__(self, feature_dim: int):
        super().__init__()
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        self.head = nn.Linear(feature_dim, len(EVENT_NAMES))

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3:
            raise ValueError(f"Decoder features must be [B,T,F], got {tuple(features.shape)}")
        return self.head(features)

    def compute_loss(self, prediction: torch.Tensor, target: torch.Tensor,
                     key_padding_mask: torch.Tensor, config=None) -> torch.Tensor:
        del config
        if prediction.shape[:2] != target.shape or target.shape != key_padding_mask.shape:
            raise ValueError("Event prediction, target, and padding shapes do not align")
        valid = (~key_padding_mask) & (target != IGNORE_INDEX)
        if not valid.any():
            raise ValueError("Event loss has no valid targets")
        return F.cross_entropy(prediction[valid], target[valid])

    def compute_metrics(self, prediction: torch.Tensor, target: torch.Tensor,
                        key_padding_mask: torch.Tensor, config=None,
                        auxiliary_prediction=None) -> Mapping[str, torch.Tensor]:
        del config
        if auxiliary_prediction is not None:
            prediction = auxiliary_prediction
        valid = (~key_padding_mask) & (target != IGNORE_INDEX)
        if not valid.any():
            raise ValueError("Event metrics have no valid targets")
        accuracy = (prediction[valid].argmax(dim=-1) == target[valid]).float().mean()
        return {"event_acc": accuracy, "txt_exact_acc": accuracy}

    def compute_step_error(self, prediction: torch.Tensor, target: torch.Tensor,
                           key_padding_mask: torch.Tensor, config=None) -> torch.Tensor:
        del config
        if prediction.shape[:2] != target.shape or target.shape != key_padding_mask.shape:
            raise ValueError("Event prediction, target, and padding shapes do not align")
        valid = (~key_padding_mask) & (target != IGNORE_INDEX)
        safe_target = target.masked_fill(~valid, 0)
        error = F.cross_entropy(prediction.transpose(1, 2), safe_target, reduction="none")
        return error.masked_fill(~valid, 0.0)

    def sequence_length(self, prediction: torch.Tensor) -> int:
        if prediction.ndim != 3 or prediction.shape[-1] != len(EVENT_NAMES):
            raise ValueError("Event prediction must be [B,T,num_events]")
        return prediction.shape[1]


class MapReconstructionProbe(nn.Module):
    """Position-specific linear or shallow nonlinear readout of MAP bytes from detached h_t."""

    def __init__(self, *, state_dim: int, spec: MapProbeSpec, hidden_dim: int | None = None):
        super().__init__()
        if state_dim <= 0:
            raise ValueError("MAP probe state_dim must be positive")
        if hidden_dim is not None and hidden_dim <= 0:
            raise ValueError("MAP probe hidden_dim must be positive")
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.map_length = spec.map_length
        self.byte_majority_acc = spec.byte_majority_acc
        self.exact_majority_acc = spec.exact_majority_acc
        self.register_buffer("variable_positions", torch.tensor(spec.variable_positions, dtype=torch.long))
        self.register_buffer("target_bytes", torch.tensor(spec.target_bytes, dtype=torch.long))
        byte_to_class = torch.full((PAD_BYTE + 1,), IGNORE_INDEX, dtype=torch.long)
        byte_to_class[self.target_bytes] = torch.arange(len(spec.target_bytes))
        self.register_buffer("byte_to_class", byte_to_class)
        feature_dim = state_dim if hidden_dim is None else hidden_dim
        self.projector = None if hidden_dim is None else nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.GELU())
        self.weight = nn.Parameter(torch.empty(len(spec.variable_positions), len(spec.target_bytes), feature_dim))
        self.bias = nn.Parameter(torch.zeros(len(spec.variable_positions), len(spec.target_bytes)))
        nn.init.normal_(self.weight, std=feature_dim ** -0.5)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.ndim != 3 or hidden.shape[-1] != self.state_dim:
            raise ValueError(f"MAP probe hidden state must be [B,T,{self.state_dim}], got {tuple(hidden.shape)}")
        features = hidden.detach()
        if self.projector is not None:
            features = self.projector(features)
        return torch.einsum("bth,pch->btpc", features, self.weight) + self.bias

    def targets(self, full_map_data: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if set(full_map_data) != {"tokens", "lengths"}:
            raise ValueError("MAP probe context requires exactly tokens and lengths")
        tokens = full_map_data["tokens"]
        lengths = full_map_data["lengths"]
        if tokens.ndim != 2 or lengths.ndim != 1 or tokens.shape[0] != lengths.shape[0]:
            raise ValueError("MAP probe tokens must be [B,L] and lengths must be [B]")
        if tokens.shape[1] != self.map_length or not (lengths == self.map_length).all():
            raise ValueError(f"MAP probe expects every MAP to contain {self.map_length} bytes")
        target_bytes = tokens.index_select(1, self.variable_positions)
        targets = self.byte_to_class[target_bytes]
        if (targets == IGNORE_INDEX).any():
            unknown = torch.unique(target_bytes[targets == IGNORE_INDEX]).tolist()
            raise ValueError(f"MAP probe targets contain bytes absent from training: {unknown}")
        return targets

    def hidden_positions(self, map_input_data: Mapping[str, torch.Tensor],
                         full_map_data: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Mark bytes absent from the model's input MAP but present in the full probe-only MAP target.

        The returned [B,P] mask is fixed for the trajectory and excludes S; it does not track which
        locations the agent has discovered by a particular step.
        """
        target_tokens = full_map_data["tokens"]
        target_lengths = full_map_data["lengths"]
        if target_tokens.ndim != 2 or target_lengths.ndim != 1:
            raise ValueError("MAP target tokens must be [B,L] and lengths must be [B]")
        if target_tokens.shape[1] != self.map_length or not (target_lengths == self.map_length).all():
            raise ValueError(f"MAP probe expects every target MAP to contain {self.map_length} bytes")
        target_bytes = target_tokens.index_select(1, self.variable_positions)

        input_tokens = map_input_data["tokens"]
        input_lengths = map_input_data["lengths"]
        if input_tokens.ndim != 2 or input_lengths.ndim != 1 or input_lengths.shape != target_lengths.shape:
            raise ValueError("Input MAP tokens must be [B,L] and lengths must match MAP targets")
        if (input_lengths == 0).all():
            hidden = torch.ones_like(target_bytes, dtype=torch.bool)
        elif (input_lengths == self.map_length).all() and input_tokens.shape[1] == self.map_length:
            input_bytes = input_tokens.index_select(1, self.variable_positions)
            hidden = input_bytes != target_bytes
        else:
            raise ValueError("Input MAPs must be either absent or have the same byte length as target MAPs")
        return hidden & (target_bytes != ord("S"))

    def metadata(self) -> dict[str, object]:
        return {"map_length": self.map_length,
                "variable_positions": self.variable_positions.detach().cpu(),
                "target_bytes": self.target_bytes.detach().cpu(),
                "hidden_dim": self.hidden_dim,
                "byte_majority_acc": self.byte_majority_acc,
                "exact_majority_acc": self.exact_majority_acc}


def build_model(args: argparse.Namespace) -> nn.Module:
    encoder = EventObservationEncoder(latent_dim=args.obs_latent_dim,
                                      byte_embedding_dim=args.byte_embedding_dim,
                                      context_hidden_dim=args.context_hidden_dim)
    context_encoder = FixedMapEncoder(latent_dim=args.map_context_dim,
                                      byte_embedding_dim=args.byte_embedding_dim,
                                      hidden_dim=args.context_hidden_dim)
    action_dim = len(ACTION_NAMES)
    common_probes = {"loc_x_bins": 3,
                     "loc_y_bins": 3,
                     "heading_dim": len(ACTION_NAMES),
                     "turn_bins": len(ACTION_NAMES),
                     "step_bins": 1}

    if args.model_type in {"rssm", "rssm_h0", "tssm"}:
        feature_dim = args.hidden_size + args.stoch_size * args.stoch_classes
        common = {"observation_encoder": encoder,
                  "context_encoder": context_encoder,
                  "observation_decoder": EventObservationDecoder(feature_dim),
                  "z_observation_decoder": None,
                  "h_observation_decoder": None,
                  "cpc_sensor_probe_decoder": None,
                  "hidden_size": args.hidden_size,
                  "sensor_mode": "categorical",
                  "action_dim": action_dim,
                  "stoch_size": args.stoch_size,
                  "stoch_classes": args.stoch_classes,
                  "stoch_temp": args.stoch_temp,
                  "kl_dyn_beta": args.kl_dyn_beta,
                  "kl_rep_beta": args.kl_rep_beta,
                  "kl_free_nats": args.kl_free_nats,
                  "prior_rollout_weight": 0.0,
                  "bptt_horizon": args.bptt_horizon,
                  "z_only_weight": 0.0,
                  "h_only_weight": 0.0,
                  "prior_rollout_steps": 0,
                  "probe_hidden_dim": args.probe_hidden_dim,
                  "probe_layers": args.probe_layers,
                  "contrastive_dim": 0,
                  "contrastive_steps": 1,
                  "logger": None,
                  **common_probes}

        if args.model_type in {"rssm", "rssm_h0"}:
            return ContextRSSMDiscretePredictor(context_in_h0=args.model_type == "rssm_h0", **common)
        return ContextTSSMDiscretePredictor(layers=args.layers, heads=args.heads, head_dim=args.head_dim,
                                            intermediate=args.intermediate,
                                            attention_window=args.attention_window, **common)

    baseline_input_size = args.obs_latent_dim + args.action_latent_dim
    if args.model_type not in {"rnn_h0", "transformer_xattn"}:
        baseline_input_size += args.map_context_dim
    config = LlamaConfig(input_size=baseline_input_size,
                         hidden_size=args.hidden_size, intermediate_size=args.intermediate,
                         num_hidden_layers=args.layers, num_attention_heads=args.heads,
                         num_key_value_heads=args.heads, head_dim=args.head_dim,
                         attention_dropout=args.attention_dropout, attention_window=args.attention_window)
    baseline_common = {"observation_encoder": encoder,
                       "observation_decoder": EventObservationDecoder(args.hidden_size),
                       "cpc_sensor_probe_decoder": EventObservationDecoder(args.obs_latent_dim),
                       "sensor_mode": "categorical",
                       "action_dim": action_dim,
                       "action_latent_dim": args.action_latent_dim,
                       "probe_hidden_dim": args.probe_hidden_dim,
                       "probe_layers": args.probe_layers,
                       "contrastive_dim": args.baseline_contrastive_dim,
                       "contrastive_steps": 1,
                       "logger": None,
                       **common_probes}

    if args.model_type == "transformer":
        return ContextTransformerBaseline(config, context_encoder=context_encoder, **baseline_common)
    if args.model_type == "transformer_xattn":
        return MapCrossAttentionTransformerBaseline(
            config, map_vocab_size=PAD_BYTE + 1, map_padding_idx=PAD_BYTE,
            map_encoder_layers=args.map_encoder_layers,
            map_cross_attention_layers=args.map_cross_attention_layers,
            map_max_tokens=args.map_max_tokens, **baseline_common)
    if args.model_type == "rnn":
        return ContextRNNPredictor(config, context_encoder=context_encoder,
                                   state_norm=args.rnn_state_norm, **baseline_common)
    if args.model_type == "rnn_h0":
        return InitialStateRNNPredictor(config, context_encoder=context_encoder,
                                        state_norm=args.rnn_state_norm, **baseline_common)
    raise ValueError(f"Unknown model type: {args.model_type}")


def move_batch(batch, device: torch.device):
    sensor = {name: tensor.to(device) for name, tensor in batch["sensor"].items()}
    map_input_data = {name: tensor.to(device) for name, tensor in batch["map_input_data"].items()}
    full_map_data = {name: tensor.to(device) for name, tensor in batch["full_map_data"].items()}
    return {"sensor": sensor,
            "map_input_data": map_input_data,
            "full_map_data": full_map_data,
            "actions": batch["actions"].to(device),
            "key_padding_mask": batch["key_padding_mask"].to(device),
            "event_targets": batch["event_targets"].to(device),
            "next_event_targets": batch["next_event_targets"].to(device)}


def prediction_stats(logits: torch.Tensor, targets: torch.Tensor) -> tuple[int, int, int, int]:
    if logits.shape[:2] != targets.shape:
        raise ValueError("Prediction and target shapes do not align")
    valid = targets != IGNORE_INDEX
    if not valid.any():
        raise ValueError("Batch has no next-observation targets")
    correct_steps = (logits.argmax(dim=-1) == targets) & valid
    step_correct = int(correct_steps.sum().item())
    step_total = int(valid.sum().item())
    trace_correct = int((correct_steps.sum(dim=1) == valid.sum(dim=1)).sum().item())
    trace_total = targets.shape[0]
    return step_correct, step_total, trace_correct, trace_total


def prediction_stats_by_step(logits: torch.Tensor, targets: torch.Tensor) -> list[tuple[int, int]]:
    valid = targets != IGNORE_INDEX
    correct = (logits.argmax(dim=-1) == targets) & valid
    ordinal = valid.long().cumsum(dim=1) - 1
    result = []
    for step in range(int(valid.sum(dim=1).max().item())):
        selected = valid & (ordinal == step)
        result.append((int(correct[selected].sum().item()), int(selected.sum().item())))
    return result


def hidden_state_sequence(model: nn.Module, output: Mapping[str, object]) -> torch.Tensor:
    hidden_size = getattr(model, "hidden_size", None)
    state_seq = output["state_seq"]
    if not isinstance(hidden_size, int) or hidden_size <= 0:
        raise ValueError("Model must expose a positive hidden_size for the MAP probe")
    if not isinstance(state_seq, torch.Tensor) or state_seq.ndim != 3:
        raise ValueError("Model state_seq must be a [B,T,D] tensor for the MAP probe")
    if state_seq.shape[-1] < hidden_size:
        raise ValueError(f"Model state_seq has {state_seq.shape[-1]} features, expected at least {hidden_size}")
    return state_seq[..., :hidden_size]


def map_probe_stats(logits: torch.Tensor, targets: torch.Tensor,
                    key_padding_mask: torch.Tensor) -> tuple[int, int, int, int, list[tuple[int, int, int, int]]]:
    if logits.ndim != 4 or targets.ndim != 2:
        raise ValueError("MAP probe logits must be [B,T,P,C] and targets must be [B,P]")
    if logits.shape[0] != targets.shape[0] or logits.shape[2] != targets.shape[1]:
        raise ValueError("MAP probe prediction and target shapes do not align")
    if logits.shape[:2] != key_padding_mask.shape:
        raise ValueError("MAP probe sequence and padding shapes do not align")
    valid_states = ~key_padding_mask
    correct_bytes = logits.argmax(dim=-1) == targets[:, None, :]
    exact_maps = correct_bytes.all(dim=-1)
    byte_correct = int(correct_bytes[valid_states].sum())
    byte_total = int(valid_states.sum()) * targets.shape[1]
    exact_correct = int((exact_maps & valid_states).sum())
    exact_total = int(valid_states.sum())
    by_step = []
    for step in range(logits.shape[1]):
        valid = valid_states[:, step]
        if not valid.any():
            break
        by_step.append((int(correct_bytes[valid, step].sum()), int(valid.sum()) * targets.shape[1],
                        int(exact_maps[valid, step].sum()), int(valid.sum())))
    return byte_correct, byte_total, exact_correct, exact_total, by_step


def masked_map_probe_byte_stats(logits: torch.Tensor, targets: torch.Tensor,
                                key_padding_mask: torch.Tensor,
                                byte_mask: torch.Tensor) -> tuple[int, int, list[tuple[int, int]]]:
    if byte_mask.shape != targets.shape:
        raise ValueError("MAP probe byte mask must match targets [B,P]")
    if logits.shape[:2] != key_padding_mask.shape or logits.shape[0] != targets.shape[0]:
        raise ValueError("MAP probe logits, targets, and padding shapes do not align")
    correct_bytes = logits.argmax(dim=-1) == targets[:, None, :]
    selected = (~key_padding_mask)[:, :, None] & byte_mask[:, None, :]
    correct = int(correct_bytes[selected].sum())
    total = int(selected.sum())
    by_step = []
    for step in range(logits.shape[1]):
        step_selected = selected[:, step]
        if not (~key_padding_mask[:, step]).any():
            break
        by_step.append((int(correct_bytes[:, step][step_selected].sum()), int(step_selected.sum())))
    return correct, total, by_step


def run_epoch(model: nn.Module, loader: DataLoader, *, device: torch.device,
              optimizer: torch.optim.Optimizer | None, grad_clip: float,
              prior_obs_weight: float, map_probes: Mapping[str, MapReconstructionProbe] | None = None,
              map_probe_weight: float = 0.0) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    map_probes = {} if map_probes is None else map_probes
    for map_probe in map_probes.values():
        map_probe.train(training)
    totals = {"loss": 0.0,
              "reconstruction": 0.0,
              "prior_observation": 0.0,
              "kl_dyn": 0.0,
              "kl_rep": 0.0,
              "posterior_correct": 0,
              "posterior_total": 0,
              "next_correct": 0,
              "next_total": 0,
              "trace_correct": 0,
              "trace_total": 0,
              "step_correct": [],
              "step_total": [],
              "batches": 0}
    for name in map_probes:
        totals.update({f"{name}_loss": 0.0,
                       f"{name}_byte_correct": 0,
                       f"{name}_byte_total": 0,
                       f"{name}_hidden_byte_correct": 0,
                       f"{name}_hidden_byte_total": 0,
                       f"{name}_exact_correct": 0,
                       f"{name}_exact_total": 0,
                       f"{name}_step_byte_correct": [],
                       f"{name}_step_byte_total": [],
                       f"{name}_step_hidden_byte_correct": [],
                       f"{name}_step_hidden_byte_total": [],
                       f"{name}_step_exact_correct": [],
                       f"{name}_step_exact_total": []})

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            obs = {"sensor": batch["sensor"],
                   "context": batch["map_input_data"],
                   "actions": batch["actions"],
                   "key_padding_mask": batch["key_padding_mask"]}
            output = model(obs)
            posterior_or_next_logits = output["preds"][0]
            map_probe_losses = []
            if map_probes:
                hidden_states = hidden_state_sequence(model, output)
            for name, map_probe in map_probes.items():
                map_probe_logits = map_probe(hidden_states)
                map_probe_targets = map_probe.targets(batch["full_map_data"])
                valid_states = ~batch["key_padding_mask"]
                expanded_targets = map_probe_targets[:, None, :].expand(-1, map_probe_logits.shape[1], -1)
                valid_logits = map_probe_logits[valid_states]
                map_probe_loss = F.cross_entropy(valid_logits.reshape(-1, valid_logits.shape[-1]),
                                                 expanded_targets[valid_states].reshape(-1))
                map_probe_losses.append(map_probe_loss)
                probe_stats = map_probe_stats(map_probe_logits, map_probe_targets, batch["key_padding_mask"])
                hidden_positions = map_probe.hidden_positions(batch["map_input_data"], batch["full_map_data"])
                hidden_stats = masked_map_probe_byte_stats(map_probe_logits, map_probe_targets,
                                                           batch["key_padding_mask"], hidden_positions)
                totals[f"{name}_byte_correct"] += probe_stats[0]
                totals[f"{name}_byte_total"] += probe_stats[1]
                totals[f"{name}_hidden_byte_correct"] += hidden_stats[0]
                totals[f"{name}_hidden_byte_total"] += hidden_stats[1]
                totals[f"{name}_exact_correct"] += probe_stats[2]
                totals[f"{name}_exact_total"] += probe_stats[3]
                for step, stats in enumerate(probe_stats[4]):
                    if step == len(totals[f"{name}_step_byte_correct"]):
                        totals[f"{name}_step_byte_correct"].append(0)
                        totals[f"{name}_step_byte_total"].append(0)
                        totals[f"{name}_step_exact_correct"].append(0)
                        totals[f"{name}_step_exact_total"].append(0)
                    totals[f"{name}_step_byte_correct"][step] += stats[0]
                    totals[f"{name}_step_byte_total"][step] += stats[1]
                    totals[f"{name}_step_exact_correct"][step] += stats[2]
                    totals[f"{name}_step_exact_total"][step] += stats[3]
                for step, stats in enumerate(hidden_stats[2]):
                    if step == len(totals[f"{name}_step_hidden_byte_correct"]):
                        totals[f"{name}_step_hidden_byte_correct"].append(0)
                        totals[f"{name}_step_hidden_byte_total"].append(0)
                    totals[f"{name}_step_hidden_byte_correct"][step] += stats[0]
                    totals[f"{name}_step_hidden_byte_total"][step] += stats[1]
                totals[f"{name}_loss"] += float(map_probe_loss.detach())

            if isinstance(model, (RSSMDiscretePredictor, TSSMDiscretePredictor)):
                reconstruction = model.observation_decoder.compute_loss(posterior_or_next_logits,
                                                                         batch["event_targets"],
                                                                         batch["key_padding_mask"])
                aux = output["aux"]
                kl_dyn, kl_rep = model._compute_kl_losses(aux["prior_logits"], aux["post_logits"],
                                                          batch["key_padding_mask"])
                next_logits = aux["prior_sensor_pred"]
                next_targets = batch["event_targets"]
                prior_observation = model.observation_decoder.compute_loss(next_logits, next_targets,
                                                                            batch["key_padding_mask"])
                loss = reconstruction + prior_obs_weight * prior_observation + kl_dyn + kl_rep
                posterior_stats = prediction_stats(posterior_or_next_logits, batch["event_targets"])
                totals["posterior_correct"] += posterior_stats[0]
                totals["posterior_total"] += posterior_stats[1]
                totals["kl_dyn"] += float(kl_dyn.detach())
                totals["kl_rep"] += float(kl_rep.detach())
            else:
                next_targets = batch["next_event_targets"]
                reconstruction = model.observation_decoder.compute_loss(posterior_or_next_logits,
                                                                         next_targets,
                                                                         next_targets == IGNORE_INDEX)
                loss = reconstruction
                next_logits = posterior_or_next_logits
                prior_observation = reconstruction.new_zeros(())

            if training:
                optimizer.zero_grad(set_to_none=True)
                backward_loss = loss + map_probe_weight * sum(map_probe_losses) if map_probe_losses else loss
                backward_loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                for map_probe in map_probes.values():
                    nn.utils.clip_grad_norm_(map_probe.parameters(), grad_clip)
                optimizer.step()

            next_stats = prediction_stats(next_logits, next_targets)
            totals["next_correct"] += next_stats[0]
            totals["next_total"] += next_stats[1]
            totals["trace_correct"] += next_stats[2]
            totals["trace_total"] += next_stats[3]
            for step, (correct, total) in enumerate(prediction_stats_by_step(next_logits, next_targets)):
                if step == len(totals["step_correct"]):
                    totals["step_correct"].append(0)
                    totals["step_total"].append(0)
                totals["step_correct"][step] += correct
                totals["step_total"][step] += total
            totals["loss"] += float(loss.detach())
            totals["reconstruction"] += float(reconstruction.detach())
            totals["prior_observation"] += float(prior_observation.detach())
            totals["batches"] += 1

    if totals["batches"] == 0:
        raise RuntimeError("DataLoader produced no batches")
    batches = totals["batches"]
    metrics = {"loss": totals["loss"] / batches,
               "reconstruction": totals["reconstruction"] / batches,
               "prior_observation": totals["prior_observation"] / batches,
               "kl_dyn": totals["kl_dyn"] / batches,
               "kl_rep": totals["kl_rep"] / batches,
               "next_event_acc": totals["next_correct"] / totals["next_total"],
               "next_txt_exact_acc": totals["next_correct"] / totals["next_total"],
               "trace_all_txt_exact_acc": totals["trace_correct"] / totals["trace_total"]}
    for step, (correct, total) in enumerate(zip(totals["step_correct"], totals["step_total"]), start=1):
        if step == 1 or step % STEP_METRIC_INTERVAL == 0:
            metrics[f"next_event_acc_step_{step}"] = correct / total

    if totals["posterior_total"]:
        metrics["posterior_event_acc"] = totals["posterior_correct"] / totals["posterior_total"]
    for name, map_probe in map_probes.items():
        metrics.update({f"{name}_loss": totals[f"{name}_loss"] / batches,
                        f"{name}_byte_acc": totals[f"{name}_byte_correct"] / totals[f"{name}_byte_total"],
                        f"{name}_exact_acc": totals[f"{name}_exact_correct"] / totals[f"{name}_exact_total"],
                        f"{name}_byte_majority_acc": map_probe.byte_majority_acc,
                        f"{name}_exact_majority_acc": map_probe.exact_majority_acc})
        probe_steps = zip(totals[f"{name}_step_byte_correct"], totals[f"{name}_step_byte_total"],
                          totals[f"{name}_step_exact_correct"], totals[f"{name}_step_exact_total"])
        for step, (byte_correct, byte_total, exact_correct, exact_total) in enumerate(probe_steps):
            if step % STEP_METRIC_INTERVAL == 0:
                metrics[f"{name}_byte_acc_step_{step}"] = byte_correct / byte_total
                metrics[f"{name}_exact_acc_step_{step}"] = exact_correct / exact_total
        hidden_total = totals[f"{name}_hidden_byte_total"]
        if hidden_total:
            metrics[f"{name}_hidden_byte_acc"] = totals[f"{name}_hidden_byte_correct"] / hidden_total
        hidden_steps = zip(totals[f"{name}_step_hidden_byte_correct"],
                           totals[f"{name}_step_hidden_byte_total"])
        for step, (hidden_correct, hidden_total) in enumerate(hidden_steps):
            if step % STEP_METRIC_INTERVAL == 0 and hidden_total:
                metrics[f"{name}_hidden_byte_acc_step_{step}"] = hidden_correct / hidden_total
    return metrics


def resolve_dataset_paths(dataset_root: Path, values: Sequence[str]) -> list[Path]:
    paths = []
    for value in values:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = dataset_root / path
        if not path.is_file():
            raise FileNotFoundError(f"Dataset does not exist: {path}")
        paths.append(path.resolve())
    return paths


def save_checkpoint(path: Path, *, model: nn.Module, map_probes: Mapping[str, MapReconstructionProbe],
                    optimizer: torch.optim.Optimizer, args: argparse.Namespace, epoch: int,
                    validation_metrics: Mapping[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {"model_state": model.state_dict(),
                  "optimizer_state": optimizer.state_dict(),
                  "epoch": epoch,
                  "validation_metrics": dict(validation_metrics),
                  "event_names": EVENT_NAMES,
                  "action_names": ACTION_NAMES,
                  "config": vars(args)}
    for name, map_probe in map_probes.items():
        checkpoint[f"{name}_state"] = map_probe.state_dict()
        checkpoint[f"{name}_metadata"] = map_probe.metadata()
    torch.save(checkpoint, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path,
                        default=Path("~/projects/agimaze-predict/datasets").expanduser())
    parser.add_argument("--train-files", nargs="+", default=["txt/3x3-keys-rational-train1.jsonl"])
    parser.add_argument("--validation-files", nargs="+", default=["txt/3x3-keys-rational-valid.jsonl"])
    parser.add_argument("--initial-context", choices=("map", "start", "both"), default="both")
    parser.add_argument("--map-input", choices=("full", "perimeter"), default="full",
                        help="MAP supplied to the model; probes always target the original full MAP")
    parser.add_argument("--validation-maps", choices=("all", "unseen"), default="all",
                        help="Optionally evaluate only exact MAPs absent from the training set")
    parser.add_argument("--depth", type=int, default=0,
                        help="Maximum transitions per trace; 0 uses all")
    parser.add_argument("--max-train-trajectories", type=int, default=0)
    parser.add_argument("--max-validation-trajectories", type=int, default=0)
    parser.add_argument("--model-type",
                        choices=("rssm", "rssm_h0", "tssm", "rnn", "rnn_h0",
                                 "transformer", "transformer_xattn"), default="rssm")
    parser.add_argument("--hidden-size", type=int, default=176)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=44)
    parser.add_argument("--intermediate", type=int, default=704)
    parser.add_argument("--attention-window", type=int, default=None)
    parser.add_argument("--attention-dropout", type=float, default=0.0)
    parser.add_argument("--rnn-state-norm", choices=("none", "rmsnorm", "layernorm"), default="none")
    parser.add_argument("--obs-latent-dim", type=int, default=64)
    parser.add_argument("--action-latent-dim", type=int, default=16)
    parser.add_argument("--byte-embedding-dim", type=int, default=32)
    parser.add_argument("--context-hidden-dim", type=int, default=128)
    parser.add_argument("--map-context-dim", type=int, default=128)
    parser.add_argument("--map-encoder-layers", type=int, default=2)
    parser.add_argument("--map-cross-attention-layers", type=int, default=1)
    parser.add_argument("--map-max-tokens", type=int, default=512)
    parser.add_argument("--stoch-size", type=int, default=32)
    parser.add_argument("--stoch-classes", type=int, default=32)
    parser.add_argument("--stoch-temp", type=float, default=1.0)
    parser.add_argument("--kl-dyn-beta", type=float, default=1.0)
    parser.add_argument("--kl-rep-beta", type=float, default=0.1)
    parser.add_argument("--kl-free-nats", type=float, default=1.0)
    parser.add_argument("--prior-obs-weight", type=float, default=1.0,
                        help="Weight for teacher-forced prior [h,z] -> current TXT prediction loss")
    parser.add_argument("--map-probe-weight", type=float, default=0.0,
                        help="Detached h_t -> MAP probe weight; 0 disables the probe")
    parser.add_argument("--map-probe-mlp-hidden-dim", type=int, default=64,
                        help="Hidden width of the shallow nonlinear MAP probe")
    parser.add_argument("--bptt-horizon", type=int, default=0)
    parser.add_argument("--probe-hidden-dim", type=int, default=128)
    parser.add_argument("--probe-layers", type=int, default=2)
    parser.add_argument("--baseline-contrastive-dim", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-dir", type=Path, default=REPO_ROOT / "mazepredict/logs/rssm_txt")
    parser.add_argument("--save-path", type=Path, default=REPO_ROOT / "mazepredict/outputs/rssm_txt.pt")
    args = parser.parse_args()

    if args.depth < 0:
        parser.error("--depth must be non-negative")
    if args.max_train_trajectories < 0 or args.max_validation_trajectories < 0:
        parser.error("trajectory limits must be non-negative")
    if args.batch_size < 1 or args.epochs < 1 or args.num_workers < 0:
        parser.error("batch size and epochs must be positive; workers must be non-negative")
    if args.map_context_dim < 1:
        parser.error("--map-context-dim must be positive")
    if args.hidden_size != args.heads * args.head_dim and args.model_type in {
            "tssm", "transformer", "transformer_xattn"}:
        parser.error("TSSM/Transformer requires hidden-size == heads * head-dim")
    if args.baseline_contrastive_dim <= 0 and args.model_type in {
            "rnn", "rnn_h0", "transformer", "transformer_xattn"}:
        parser.error("baseline-contrastive-dim must be positive for RNN/Transformer")
    if args.map_encoder_layers < 1 or args.map_cross_attention_layers < 1 or args.map_max_tokens < 1:
        parser.error("MAP encoder layers, cross-attention layers, and max tokens must be positive")
    if args.prior_obs_weight < 0:
        parser.error("--prior-obs-weight must be non-negative")
    if args.map_probe_weight < 0:
        parser.error("--map-probe-weight must be non-negative")
    if args.map_probe_mlp_hidden_dim < 1:
        parser.error("--map-probe-mlp-hidden-dim must be positive")
    return args


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)

    dataset_root = args.dataset_root.expanduser().resolve()
    train_paths = resolve_dataset_paths(dataset_root, args.train_files)
    validation_paths = resolve_dataset_paths(dataset_root, args.validation_files)
    train_trajectories = load_trajectories(train_paths, initial_context=args.initial_context,
                                           map_input=args.map_input, depth=args.depth)
    validation_trajectories = load_trajectories(validation_paths, initial_context=args.initial_context,
                                                map_input=args.map_input, depth=args.depth)
    if args.max_train_trajectories:
        train_trajectories = train_trajectories[: args.max_train_trajectories]
    if args.validation_maps == "unseen":
        train_maps = {trajectory.full_map for trajectory in train_trajectories}
        validation_trajectories = [trajectory for trajectory in validation_trajectories
                                   if trajectory.full_map not in train_maps]
        if not validation_trajectories:
            raise ValueError("Validation has no exact MAPs absent from the training set")
    if args.max_validation_trajectories:
        validation_trajectories = validation_trajectories[: args.max_validation_trajectories]

    train_loader = DataLoader(EventTrajectoryDataset(train_trajectories), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, collate_fn=collate_trajectories)
    validation_loader = DataLoader(EventTrajectoryDataset(validation_trajectories), batch_size=args.batch_size,
                                   shuffle=False, num_workers=args.num_workers, collate_fn=collate_trajectories)

    model = build_model(args).to(device)
    map_probes = nn.ModuleDict()
    if args.map_probe_weight > 0:
        map_probe_spec = build_map_probe_spec(train_trajectories)
        map_probes["map_probe"] = MapReconstructionProbe(state_dim=model.hidden_size, spec=map_probe_spec)
        map_probes["map_probe_mlp"] = MapReconstructionProbe(state_dim=model.hidden_size, spec=map_probe_spec,
                                                              hidden_dim=args.map_probe_mlp_hidden_dim)
        map_probes.to(device)
    parameters = list(model.parameters())
    parameters.extend(map_probes.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(args.log_dir)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"model={args.model_type} parameters={parameter_count:,} train={len(train_trajectories)} "
          f"validation={len(validation_trajectories)} device={device}", flush=True)
    for name, map_probe in map_probes.items():
        probe_parameter_count = sum(parameter.numel() for parameter in map_probe.parameters())
        print(f"{name} parameters={probe_parameter_count:,} map_bytes={map_probe.map_length} "
              f"variable_bytes={map_probe.variable_positions.numel()} classes={map_probe.target_bytes.numel()} "
              f"hidden_dim={map_probe.hidden_dim} "
              f"byte_majority={map_probe.byte_majority_acc:.4f} "
              f"exact_majority={map_probe.exact_majority_acc:.4f}", flush=True)

    best_accuracy = -1.0
    try:
        for epoch in range(1, args.epochs + 1):
            train_metrics = run_epoch(model, train_loader, device=device,
                                      optimizer=optimizer, grad_clip=args.grad_clip,
                                      prior_obs_weight=args.prior_obs_weight,
                                      map_probes=map_probes, map_probe_weight=args.map_probe_weight)
            validation_metrics = run_epoch(model, validation_loader, device=device,
                                           optimizer=None, grad_clip=args.grad_clip,
                                           prior_obs_weight=args.prior_obs_weight,
                                           map_probes=map_probes, map_probe_weight=args.map_probe_weight)
            for split, metrics in ("train", train_metrics), ("validation", validation_metrics):
                for name, value in metrics.items():
                    writer.add_scalar(f"{split}/{name}", value, epoch)
            writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)
            probe_summary = "" if not map_probes else (
                f" val_map_byte={validation_metrics['map_probe_byte_acc']:.4f}"
                f" val_map_exact={validation_metrics['map_probe_exact_acc']:.4f}"
                f" val_map_mlp_byte={validation_metrics['map_probe_mlp_byte_acc']:.4f}"
                f" val_map_mlp_exact={validation_metrics['map_probe_mlp_exact_acc']:.4f}")
            if "map_probe_hidden_byte_acc" in validation_metrics:
                probe_summary += (
                    f" val_map_hidden={validation_metrics['map_probe_hidden_byte_acc']:.4f}"
                    f" val_map_mlp_hidden={validation_metrics['map_probe_mlp_hidden_byte_acc']:.4f}")
            print(f"epoch={epoch:03d} "
                  f"train_loss={train_metrics['loss']:.4f} "
                  f"train_next={train_metrics['next_event_acc']:.4f} "
                  f"val_loss={validation_metrics['loss']:.4f} "
                  f"val_next={validation_metrics['next_event_acc']:.4f} "
                  f"val_trace={validation_metrics['trace_all_txt_exact_acc']:.4f}"
                  f"{probe_summary}", flush=True)
            if validation_metrics["next_event_acc"] > best_accuracy:
                best_accuracy = validation_metrics["next_event_acc"]
                save_checkpoint(args.save_path, model=model, map_probes=map_probes, optimizer=optimizer,
                                args=args, epoch=epoch, validation_metrics=validation_metrics)
                print(f"saved best checkpoint to {args.save_path}", flush=True)
    finally:
        writer.close()


if __name__ == "__main__":
    main()
