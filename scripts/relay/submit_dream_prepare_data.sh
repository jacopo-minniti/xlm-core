#!/usr/bin/env bash
# Submit conversion and Dream tokenization/cache preparation.

set -euo pipefail

source "$(dirname "$0")/dream_cluster_env.sh"
cd "$DREAM_REPO_ROOT"

source_dir="${1:-}"
if [[ -z "$source_dir" || ! -d "$source_dir/train_conversation" ]]; then
  echo "Usage: $0 /path/to/opencode_openmath_60k_c40m60" >&2
  exit 2
fi
source_dir="$(realpath "$source_dir")"

sbatch \
  --partition="${SLURM_CPU_PARTITION:-cpu}" \
  --job-name="dream_c40m60_prepare" \
  --export="ALL,DREAM_C40M60_SOURCE=$source_dir" \
  scripts/relay/dream_prepare_data.sbatch
