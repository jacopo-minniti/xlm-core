#!/usr/bin/env bash
# Submit MATH-500, HumanEval+, and MBPP+ for one Dream row.

set -euo pipefail

source "$(dirname "$0")/dream_cluster_env.sh"
cd "$DREAM_REPO_ROOT"

row="${1:-}"
source_path="${2:-base}"
label="${3:-$row}"
partition="${SLURM_PARTITION:-a3}"

case "$row" in
  base|vanilla|rollout|relay_sg|relay) ;;
  *)
    echo "Usage: $0 ROW [base|FSDP_CKPT_DIR|MODEL_INDEX] [LABEL]" >&2
    echo "ROW: base, vanilla, rollout, relay_sg, relay" >&2
    exit 2
    ;;
esac
if [[ ! "$label" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "LABEL may contain only letters, digits, dot, underscore, and dash." >&2
  exit 2
fi

use_relay=0
if [[ "$row" == "relay_sg" || "$row" == "relay" ]]; then
  use_relay=1
fi

checkpoint=""
dependency=()
if [[ "$source_path" != "base" ]]; then
  if [[ -f "$source_path" ]]; then
    checkpoint="$(realpath "$source_path")"
  elif [[ -d "$source_path" ]]; then
    source_path="$(realpath "$source_path")"
    consolidated_dir="${DREAM_CONSOLIDATED_ROOT:-$DREAM_REPO_ROOT/.cache/consolidated/dream}/$label/$(basename "$source_path")"
    mkdir -p "$consolidated_dir"
    consolidate_id="$(
      sbatch \
        --parsable \
        --partition="$partition" \
        --job-name="dream_extract_${label}_$(basename "$source_path")" \
        --export="ALL,DREAM_SHARDED_CHECKPOINT=$source_path,DREAM_CONSOLIDATED_DIR=$consolidated_dir" \
        scripts/relay/dream_consolidate.sbatch
    )"
    dependency=("--dependency=afterok:$consolidate_id")
    checkpoint="$consolidated_dir/model.safetensors.index.json"
    echo "consolidate $label: $consolidate_id -> $checkpoint"
  else
    echo "Checkpoint source does not exist: $source_path" >&2
    exit 2
  fi
elif [[ "$row" != "base" ]]; then
  echo "Only the base row may use source_path=base." >&2
  exit 2
fi

common_export="ALL,DREAM_LABEL=$label,DREAM_CHECKPOINT=$checkpoint,DREAM_USE_RELAY=$use_relay"

math_id="$(
  sbatch \
    --parsable \
    --partition="$partition" \
    "${dependency[@]}" \
    --job-name="dream_math500_$label" \
    --export="$common_export" \
    scripts/relay/dream_math500.sbatch
)"
echo "MATH-500 $label: $math_id"

for dataset in humaneval mbpp; do
  eval_id="$(
    sbatch \
      --parsable \
      --partition="$partition" \
      "${dependency[@]}" \
      --job-name="dream_${dataset}_$label" \
      --export="$common_export,DREAM_EVALPLUS_DATASET=$dataset" \
      scripts/relay/dream_evalplus.sbatch
  )"
  echo "$dataset $label: $eval_id"
done
