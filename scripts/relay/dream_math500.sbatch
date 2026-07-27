#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

set -euo pipefail

DREAM_REPO_ROOT="${DREAM_REPO_ROOT:-${SLURM_SUBMIT_DIR:?}}"
source "$DREAM_REPO_ROOT/scripts/relay/dream_cluster_env.sh"
cd "$DREAM_REPO_ROOT"

: "${DREAM_LABEL:?set DREAM_LABEL}"
DREAM_USE_RELAY="${DREAM_USE_RELAY:-0}"

overrides=(
  "model.use_relay=false"
  "predictor.with_relay=false"
)
if [[ "$DREAM_USE_RELAY" == "1" ]]; then
  overrides=(
    "model.use_relay=true"
    "predictor.with_relay=true"
  )
fi

weights=()
if [[ -n "${DREAM_CHECKPOINT:-}" ]]; then
  if [[ ! -f "$DREAM_CHECKPOINT" ]]; then
    echo "Missing consolidated checkpoint: $DREAM_CHECKPOINT" >&2
    exit 2
  fi
  weights=(
    "hub.repo_id=null"
    "++eval.model_only_checkpoint_path=$DREAM_CHECKPOINT"
  )
fi

"$DREAM_REPO_ROOT/.venv/bin/xlm" \
  "job_type=eval" \
  "job_name=dream_math500_${DREAM_LABEL}" \
  "experiment=math500_dream_eval" \
  "trainer.devices=1" \
  "++trainer.precision=bf16-mixed" \
  "${weights[@]}" \
  "${overrides[@]}"
