#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

set -euo pipefail

DREAM_REPO_ROOT="${DREAM_REPO_ROOT:-${SLURM_SUBMIT_DIR:?}}"
source "$DREAM_REPO_ROOT/scripts/relay/dream_cluster_env.sh"
cd "$DREAM_REPO_ROOT"

: "${DREAM_C40M60_SOURCE:?set DREAM_C40M60_SOURCE to the original c40m60 directory}"
output_dir="$(dirname "$DREAM_C40M60_PARQUET")"

"$DREAM_REPO_ROOT/.venv/bin/python" \
  xlm-models/dream/scripts/convert_c40m60_for_dream.py \
  --in_dir "$DREAM_C40M60_SOURCE" \
  --out_dir "$output_dir" \
  --expected-rows 60000

"$DREAM_REPO_ROOT/.venv/bin/xlm" \
  "job_type=prepare_data" \
  "job_name=dream_c40m60_prepare" \
  "experiment=opencode_openmath_dream_sft" \
  "num_dataset_workers=${SLURM_CPUS_PER_TASK:-32}" \
  "num_dataloader_workers=4"
