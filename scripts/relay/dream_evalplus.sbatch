#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

set -euo pipefail

DREAM_REPO_ROOT="${DREAM_REPO_ROOT:-${SLURM_SUBMIT_DIR:?}}"
source "$DREAM_REPO_ROOT/scripts/relay/dream_cluster_env.sh"
cd "$DREAM_REPO_ROOT"

: "${DREAM_LABEL:?set DREAM_LABEL}"
: "${DREAM_EVALPLUS_DATASET:?set DREAM_EVALPLUS_DATASET}"
DREAM_USE_RELAY="${DREAM_USE_RELAY:-0}"
DREAM_NUM_GPUS="${DREAM_NUM_GPUS:-2}"
DREAM_PER_DEVICE_BATCH_SIZE="${DREAM_PER_DEVICE_BATCH_SIZE:-1}"
DREAM_CONFIDENCE_THRESHOLD="${DREAM_CONFIDENCE_THRESHOLD:-}"
DREAM_EVAL_ROOT="${DREAM_EVAL_ROOT:-$DREAM_REPO_ROOT/logs/relay_dream/evalplus}"
mkdir -p "$DREAM_EVAL_ROOT"
if [[ "$DREAM_NUM_GPUS" -le 0 || "$DREAM_PER_DEVICE_BATCH_SIZE" -le 0 ]]; then
  echo "DREAM_NUM_GPUS and DREAM_PER_DEVICE_BATCH_SIZE must be positive" >&2
  exit 2
fi

output="$DREAM_EVAL_ROOT/${DREAM_LABEL}__${DREAM_EVALPLUS_DATASET}__dream512.jsonl"
args=(
  --dataset "$DREAM_EVALPLUS_DATASET"
  --output "$output"
  --max-new-tokens 512
  --steps 512
  --block-size 512
  --batch-size "$DREAM_PER_DEVICE_BATCH_SIZE"
)
if [[ -n "$DREAM_CONFIDENCE_THRESHOLD" ]]; then
  args+=(--threshold "$DREAM_CONFIDENCE_THRESHOLD")
fi
if [[ -n "${DREAM_CHECKPOINT:-}" ]]; then
  if [[ ! -f "$DREAM_CHECKPOINT" ]]; then
    echo "Missing consolidated checkpoint: $DREAM_CHECKPOINT" >&2
    exit 2
  fi
  args+=(--checkpoint "$DREAM_CHECKPOINT")
fi
if [[ "$DREAM_USE_RELAY" == "1" ]]; then
  args+=(--use-relay)
fi

mkdir -p "$DREAM_REPO_ROOT/.cache"
flock "$DREAM_REPO_ROOT/.cache/dream_evalplus_dataset.lock" \
  "$DREAM_REPO_ROOT/.venv/bin/python" \
    scripts/relay/generate_dream_evalplus.py \
    "${args[@]}" \
    --prepare-only

srun \
  --kill-on-bad-exit=1 \
  --label \
  --ntasks="$DREAM_NUM_GPUS" \
  --gpus-per-task=1 \
  "$DREAM_REPO_ROOT/.venv/bin/python" \
    scripts/relay/generate_dream_evalplus.py \
    "${args[@]}"

"$DREAM_REPO_ROOT/.venv/bin/python" \
  scripts/relay/merge_dream_evalplus_shards.py \
  --dataset "$DREAM_EVALPLUS_DATASET" \
  --output "$output" \
  --world-size "$DREAM_NUM_GPUS"

"$DREAM_REPO_ROOT/.venv/bin/python" -m evalplus.evaluate \
  "$DREAM_EVALPLUS_DATASET" \
  --samples "$output" \
  --parallel "${SLURM_CPUS_PER_TASK:-32}"
