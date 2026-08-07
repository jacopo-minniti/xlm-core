cd /home/jacopominniti_sakana_ai/xlm-core

source_ckpt="$PWD/logs/dream_c40m60_relay/checkpoints/0-600.ckpt"
model_index="$PWD/.cache/consolidated/dream/relay_600/0-600.ckpt/model.safetensors.index.json"
mkdir -p "$(dirname "$model_index")"

dependency=()
if [[ ! -f "$model_index" ]]; then
  extract_id="$(squeue -h -u "$USER" -n dream_extract_relay_600 -o '%A' | head -n1)"
  if [[ -z "$extract_id" ]]; then
    extract_id="$(
      sbatch --parsable \
        --partition=a3 \
        --job-name=dream_extract_relay_600 \
        --export="ALL,DREAM_SHARDED_CHECKPOINT=$source_ckpt,DREAM_CONSOLIDATED_DIR=$(dirname "$model_index")" \
        scripts/relay/dream_consolidate.sbatch
    )"
  fi
  dependency=(--dependency="afterok:$extract_id")
fi

unset DREAM_CONFIDENCE_THRESHOLD

sbatch --parsable \
  --partition=a3 \
  --nodes=1 \
  --ntasks-per-node=6 \
  --gres=gpu:6 \
  "${dependency[@]}" \
  --job-name=dream_math500_relay_600_bs8_g6 \
  --export="ALL,DREAM_LABEL=relay_600_bs8_g6,DREAM_CHECKPOINT=$model_index,DREAM_USE_RELAY=1,DREAM_NUM_GPUS=6,DREAM_PER_DEVICE_BATCH_SIZE=8,DREAM_EXACT_EVAL_SHARDING=0" \
  scripts/relay/dream_math500.sbatch