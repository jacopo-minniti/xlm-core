#!/usr/bin/env bash
# Submit one or all four trainable Dream rebuttal rows.

set -euo pipefail

source "$(dirname "$0")/dream_cluster_env.sh"
cd "$DREAM_REPO_ROOT"

selection="${1:-all}"
mode="${2:-full}"
partition="${SLURM_PARTITION:-a3}"

if [[ ! -f "$DREAM_C40M60_PARQUET" ]]; then
  echo "Missing DREAM_C40M60_PARQUET=$DREAM_C40M60_PARQUET" >&2
  echo "Run the conversion and prepare-data commands first." >&2
  exit 2
fi

case "$selection" in
  all) rows=(vanilla rollout relay_sg relay) ;;
  vanilla|rollout|relay_sg|relay) rows=("$selection") ;;
  *)
    echo "Usage: $0 [all|vanilla|rollout|relay_sg|relay] [full|smoke]" >&2
    exit 2
    ;;
esac

case "$mode" in
  full) smoke=0 ;;
  smoke) smoke=1 ;;
  *)
    echo "Usage: $0 [all|vanilla|rollout|relay_sg|relay] [full|smoke]" >&2
    exit 2
    ;;
esac

for row in "${rows[@]}"; do
  run_name="dream_c40m60_${row}"
  if [[ "$smoke" == "1" ]]; then
    run_name="${run_name}_smoke20"
  fi
  sbatch \
    --partition="$partition" \
    --job-name="$run_name" \
    --export="ALL,DREAM_ROW=$row,DREAM_RUN_NAME=$run_name,DREAM_SMOKE=$smoke" \
    scripts/relay/dream_train.sbatch
done
