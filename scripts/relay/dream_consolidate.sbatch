#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

set -euo pipefail

DREAM_REPO_ROOT="${DREAM_REPO_ROOT:-${SLURM_SUBMIT_DIR:?}}"
source "$DREAM_REPO_ROOT/scripts/relay/dream_cluster_env.sh"
cd "$DREAM_REPO_ROOT"

: "${DREAM_SHARDED_CHECKPOINT:?set DREAM_SHARDED_CHECKPOINT}"
: "${DREAM_CONSOLIDATED_DIR:?set DREAM_CONSOLIDATED_DIR}"

"$DREAM_REPO_ROOT/.venv/bin/python" \
  scripts/relay/consolidate_dream_checkpoint.py \
  "$DREAM_SHARDED_CHECKPOINT" \
  "$DREAM_CONSOLIDATED_DIR" \
  --max-shard-size 5GB
