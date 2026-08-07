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
DREAM_USE_RELAY="${DREAM_USE_RELAY:-0}"
DREAM_NUM_GPUS="${DREAM_NUM_GPUS:-2}"
DREAM_PER_DEVICE_BATCH_SIZE="${DREAM_PER_DEVICE_BATCH_SIZE:-2}"
DREAM_NUM_DATASET_WORKERS="${DREAM_NUM_DATASET_WORKERS:-${SLURM_CPUS_PER_TASK:-4}}"
if [[ ! "$DREAM_NUM_GPUS" =~ ^[1-9][0-9]*$ ]]; then
  echo "DREAM_NUM_GPUS must be a positive integer" >&2
  exit 2
fi
if [[ ! "$DREAM_PER_DEVICE_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
  echo "DREAM_PER_DEVICE_BATCH_SIZE must be a positive integer" >&2
  exit 2
fi
if [[ ! "$DREAM_NUM_DATASET_WORKERS" =~ ^[0-9]+$ ]]; then
  echo "DREAM_NUM_DATASET_WORKERS must be a non-negative integer" >&2
  exit 2
fi
global_batch_size=$((DREAM_NUM_GPUS * DREAM_PER_DEVICE_BATCH_SIZE))
force_flash_attn=false
if [[ "$DREAM_PER_DEVICE_BATCH_SIZE" == "1" ]]; then
  force_flash_attn=true
fi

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
if [[ -n "${DREAM_LIMIT_TEST_BATCHES:-}" ]]; then
  overrides+=("++trainer.limit_test_batches=$DREAM_LIMIT_TEST_BATCHES")
fi
if [[ -n "${DREAM_CONFIDENCE_THRESHOLD:-}" ]]; then
  overrides+=("predictor.threshold=$DREAM_CONFIDENCE_THRESHOLD")
fi
if [[ "${DREAM_EXACT_EVAL_SHARDING:-0}" == "1" ]]; then
  overrides+=(
    "++trainer.use_distributed_sampler=false"
    "datamodule.dataset_managers.test.math500_prediction.shard_by_rank=true"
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

command=(
  "$DREAM_REPO_ROOT/.venv/bin/xlm"
  "job_type=eval"
  "job_name=dream_math500_${DREAM_LABEL}"
  "experiment=math500_dream_eval"
  "trainer_strategy=ddp"
  "trainer.devices=$DREAM_NUM_GPUS"
  "trainer.num_nodes=1"
  "per_device_batch_size=$DREAM_PER_DEVICE_BATCH_SIZE"
  "global_batch_size=$global_batch_size"
  "num_dataset_workers=$DREAM_NUM_DATASET_WORKERS"
  "model.force_flash_attn=$force_flash_attn"
  "++trainer.precision=bf16-mixed"
  "${weights[@]}"
  "${overrides[@]}"
)

echo "num_gpus=$DREAM_NUM_GPUS per_device_batch_size=$DREAM_PER_DEVICE_BATCH_SIZE global_batch_size=$global_batch_size num_dataset_workers=$DREAM_NUM_DATASET_WORKERS force_flash_attn=$force_flash_attn confidence_threshold=${DREAM_CONFIDENCE_THRESHOLD:-none} exact_eval_sharding=${DREAM_EXACT_EVAL_SHARDING:-0}"
srun --kill-on-bad-exit=1 --label "${command[@]}"
