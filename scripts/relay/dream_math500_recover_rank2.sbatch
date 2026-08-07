#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

set -euo pipefail

DREAM_REPO_ROOT="${DREAM_REPO_ROOT:-${SLURM_SUBMIT_DIR:?}}"
source "$DREAM_REPO_ROOT/scripts/relay/dream_cluster_env.sh"
cd "$DREAM_REPO_ROOT"

: "${DREAM_CHECKPOINT:?set DREAM_CHECKPOINT}"
: "${DREAM_TARGET_PREDICTION_DIR:?set DREAM_TARGET_PREDICTION_DIR}"

if [[ ! -f "$DREAM_CHECKPOINT" ]]; then
  echo "Missing consolidated checkpoint: $DREAM_CHECKPOINT" >&2
  exit 2
fi
if [[ ! -d "$DREAM_TARGET_PREDICTION_DIR" ]]; then
  echo "Missing target prediction directory: $DREAM_TARGET_PREDICTION_DIR" >&2
  exit 2
fi

label="${DREAM_LABEL:-relay_200_tau085_recover_rank2_45_bs8_g4}"
recovery_run_dir="${DREAM_RECOVERY_RUN_DIR:-$DREAM_REPO_ROOT/logs/dream_math500_${label}/runs/job-${SLURM_JOB_ID}}"
recovery_prediction_dir="$recovery_run_dir/predictions/test/math500_prediction"

# Original DDP rank 2 owns indices 2,6,...,498. Cancellation finished
# after its shard reached 80 rows (through index 318), leaving these 45.
indices="[322,326,330,334,338,342,346,350,354,358,362,366,370,374,378,382,386,390,394,398,402,406,410,414,418,422,426,430,434,438,442,446,450,454,458,462,466,470,474,478,482,486,490,494,498]"

command=(
  "$DREAM_REPO_ROOT/.venv/bin/xlm"
  "job_type=eval"
  "job_name=dream_math500_${label}"
  "hydra.run.dir=$recovery_run_dir"
  "experiment=math500_dream_eval"
  "trainer_strategy=ddp"
  "trainer.devices=4"
  "trainer.num_nodes=1"
  "++trainer.use_distributed_sampler=false"
  "per_device_batch_size=8"
  "global_batch_size=32"
  "model.force_flash_attn=false"
  "++trainer.precision=bf16-mixed"
  "hub.repo_id=null"
  "++eval.model_only_checkpoint_path=$DREAM_CHECKPOINT"
  "model.use_relay=true"
  "predictor.with_relay=true"
  "predictor.threshold=0.85"
  "datamodule.dataset_managers.test.math500_prediction.select_indices=$indices"
  "datamodule.dataset_managers.test.math500_prediction.shard_by_rank=true"
  "post_hoc_evaluator.evaluators.math500_prediction.expected_num_predictions=45"
)

echo "recovering 45 rank-2 outputs with 4 H100s; run_dir=$recovery_run_dir"
srun --kill-on-bad-exit=1 --label "${command[@]}"

"$DREAM_REPO_ROOT/.venv/bin/python" \
  "$DREAM_REPO_ROOT/scripts/relay/merge_dream_math500_recovery.py" \
  --target-prediction-dir "$DREAM_TARGET_PREDICTION_DIR" \
  --recovery-prediction-dir "$recovery_prediction_dir"
