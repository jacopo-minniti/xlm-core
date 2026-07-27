#!/usr/bin/env bash
# Shared Sakana-cluster environment for Dream rebuttal jobs.

set -euo pipefail

DREAM_REPO_ROOT="${DREAM_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export DREAM_REPO_ROOT
export PROJECT_ROOT="$DREAM_REPO_ROOT"
# Dream is part of xlm-models' built-in package set on this branch. Explicit
# XLM_MODELS_PATH/PACKAGES values duplicate the standard discovery root.
unset XLM_MODELS_PATH
unset XLM_MODELS_PACKAGES
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

# Keep caches and generated data inside the repository.
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$DREAM_REPO_ROOT/.cache/xdg}"
export HF_HOME="${HF_HOME:-$DREAM_REPO_ROOT/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$DREAM_REPO_ROOT/.cache/huggingface/datasets}"
export TORCH_HOME="${TORCH_HOME:-$DREAM_REPO_ROOT/.cache/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$DREAM_REPO_ROOT/.cache/triton}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$DREAM_REPO_ROOT/.cache/uv}"
export DATA_DIR="${DATA_DIR:-$DREAM_REPO_ROOT/.cache/data}"
export LOG_DIR="${LOG_DIR:-$DREAM_REPO_ROOT/logs}"
export WANDB_DIR="${WANDB_DIR:-$DREAM_REPO_ROOT/.cache/wandb}"
export TMPDIR="${TMPDIR:-$DREAM_REPO_ROOT/.cache/tmp}"

export DREAM_C40M60_PARQUET="${DREAM_C40M60_PARQUET:-$DATA_DIR/relay/c40m60_dream/train.parquet}"
export WANDB_ENTITY="${WANDB_ENTITY:-ilm-extensions}"
export WANDB_PROJECT="${WANDB_PROJECT:-relay-llada}"

mkdir -p \
  "$XDG_CACHE_HOME" \
  "$HF_HOME" \
  "$HF_DATASETS_CACHE" \
  "$TORCH_HOME" \
  "$TRITON_CACHE_DIR" \
  "$UV_CACHE_DIR" \
  "$DATA_DIR" \
  "$LOG_DIR" \
  "$WANDB_DIR" \
  "$TMPDIR" \
  "$DREAM_REPO_ROOT/logs/slurm"
