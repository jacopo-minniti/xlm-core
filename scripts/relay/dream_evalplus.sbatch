#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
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
DREAM_EVAL_ROOT="${DREAM_EVAL_ROOT:-$DREAM_REPO_ROOT/logs/relay_dream/evalplus}"
mkdir -p "$DREAM_EVAL_ROOT"

output="$DREAM_EVAL_ROOT/${DREAM_LABEL}__${DREAM_EVALPLUS_DATASET}__dream512.jsonl"
args=(
  --dataset "$DREAM_EVALPLUS_DATASET"
  --output "$output"
  --max-new-tokens 512
  --steps 512
  --block-size 512
)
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

"$DREAM_REPO_ROOT/.venv/bin/python" \
  scripts/relay/generate_dream_evalplus.py \
  "${args[@]}"

"$DREAM_REPO_ROOT/.venv/bin/python" -m evalplus.evaluate \
  "$DREAM_EVALPLUS_DATASET" \
  --samples "$output" \
  --parallel "${SLURM_CPUS_PER_TASK:-32}"
