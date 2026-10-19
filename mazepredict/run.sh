#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET_ROOT="${MAZEPREDICT_DATASET_ROOT:-${HOME}/projects/agimaze-predict/datasets}"
MODEL_TYPE="${MODEL_TYPE:-rssm}"
DEVICE="${DEVICE:-cuda:0}"
RUN_NAME="${RUN_NAME:-${MODEL_TYPE}_txt_random_8step_fixed_context}"
MAP_INPUT="${MAP_INPUT:-full}"
VALIDATION_MAPS="${VALIDATION_MAPS:-all}"

DEPTH="${DEPTH:-8}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-3e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
PRIOR_OBS_WEIGHT="${PRIOR_OBS_WEIGHT:-1.0}"
MAP_PROBE_WEIGHT="${MAP_PROBE_WEIGHT:-1.0}"
MAP_PROBE_MLP_HIDDEN_DIM="${MAP_PROBE_MLP_HIDDEN_DIM:-64}"
SEED="${SEED:-42}"

HIDDEN_SIZE="${HIDDEN_SIZE:-176}"
LAYERS="${LAYERS:-3}"
HEADS="${HEADS:-4}"
HEAD_DIM="${HEAD_DIM:-44}"
INTERMEDIATE="${INTERMEDIATE:-704}"
OBS_LATENT_DIM="${OBS_LATENT_DIM:-64}"
ACTION_LATENT_DIM="${ACTION_LATENT_DIM:-16}"
STOCH_SIZE="${STOCH_SIZE:-32}"
STOCH_CLASSES="${STOCH_CLASSES:-32}"
CONTEXT_HIDDEN_DIM="${CONTEXT_HIDDEN_DIM:-128}"
MAP_CONTEXT_DIM="${MAP_CONTEXT_DIM:-128}"
MAP_ENCODER_LAYERS="${MAP_ENCODER_LAYERS:-2}"
MAP_CROSS_ATTENTION_LAYERS="${MAP_CROSS_ATTENTION_LAYERS:-1}"
MAP_MAX_TOKENS="${MAP_MAX_TOKENS:-512}"
BYTE_EMBEDDING_DIM="${BYTE_EMBEDDING_DIM:-32}"

LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs/${RUN_NAME}}"
SAVE_PATH="${SAVE_PATH:-${SCRIPT_DIR}/outputs/${RUN_NAME}.pt}"

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/train.py" \
    --dataset-root "${DATASET_ROOT}" \
    --train-files \
        txt/3x3-keys-rnd-train1.jsonl \
        txt/3x3-keys-rnd-train2.jsonl \
    --validation-files txt/3x3-keys-rnd-valid.jsonl \
    --initial-context both \
    --map-input "${MAP_INPUT}" \
    --validation-maps "${VALIDATION_MAPS}" \
    --depth "${DEPTH}" \
    --model-type "${MODEL_TYPE}" \
    --hidden-size "${HIDDEN_SIZE}" \
    --layers "${LAYERS}" \
    --heads "${HEADS}" \
    --head-dim "${HEAD_DIM}" \
    --intermediate "${INTERMEDIATE}" \
    --obs-latent-dim "${OBS_LATENT_DIM}" \
    --action-latent-dim "${ACTION_LATENT_DIM}" \
    --byte-embedding-dim "${BYTE_EMBEDDING_DIM}" \
    --context-hidden-dim "${CONTEXT_HIDDEN_DIM}" \
    --map-context-dim "${MAP_CONTEXT_DIM}" \
    --map-encoder-layers "${MAP_ENCODER_LAYERS}" \
    --map-cross-attention-layers "${MAP_CROSS_ATTENTION_LAYERS}" \
    --map-max-tokens "${MAP_MAX_TOKENS}" \
    --stoch-size "${STOCH_SIZE}" \
    --stoch-classes "${STOCH_CLASSES}" \
    --batch-size "${BATCH_SIZE}" \
    --epochs "${EPOCHS}" \
    --lr "${LR}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --prior-obs-weight "${PRIOR_OBS_WEIGHT}" \
    --map-probe-weight "${MAP_PROBE_WEIGHT}" \
    --map-probe-mlp-hidden-dim "${MAP_PROBE_MLP_HIDDEN_DIM}" \
    --grad-clip 1.0 \
    --seed "${SEED}" \
    --device "${DEVICE}" \
    --log-dir "${LOG_DIR}" \
    --save-path "${SAVE_PATH}" \
    "$@"
