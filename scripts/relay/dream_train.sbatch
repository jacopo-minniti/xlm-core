#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=12
#SBATCH --mem=300G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

set -euo pipefail

DREAM_REPO_ROOT="${DREAM_REPO_ROOT:-${SLURM_SUBMIT_DIR:?}}"
source "$DREAM_REPO_ROOT/scripts/relay/dream_cluster_env.sh"
cd "$DREAM_REPO_ROOT"

: "${DREAM_ROW:?set DREAM_ROW to vanilla, rollout, relay_sg, or relay}"
DREAM_RUN_NAME="${DREAM_RUN_NAME:-dream_c40m60_${DREAM_ROW}}"
DREAM_SMOKE="${DREAM_SMOKE:-0}"

row_overrides=()
case "$DREAM_ROW" in
  vanilla)
    row_overrides+=(
      "model_type=dream_sft"
      "model.use_relay=false"
    )
    ;;
  rollout)
    row_overrides+=(
      "model_type=dream_relay_bptt"
      "model.use_relay=false"
      "loss.stop_grad_h_s=false"
    )
    ;;
  relay_sg)
    row_overrides+=(
      "model_type=dream_relay_bptt"
      "model.use_relay=true"
      "loss.stop_grad_h_s=true"
    )
    ;;
  relay)
    row_overrides+=(
      "model_type=dream_relay_bptt"
      "model.use_relay=true"
      "loss.stop_grad_h_s=false"
    )
    ;;
  *)
    echo "Unknown DREAM_ROW=$DREAM_ROW" >&2
    exit 2
    ;;
esac

smoke_overrides=()
if [[ "$DREAM_SMOKE" == "1" ]]; then
  smoke_overrides+=(
    "trainer.max_steps=20"
    "callbacks.checkpoint_every_n_steps.every_n_train_steps=10"
    "callbacks.checkpoint_every_n_steps.keep_multiple=1"
  )
fi

command=(
  "$DREAM_REPO_ROOT/.venv/bin/xlm"
  "job_type=train"
  "job_name=$DREAM_RUN_NAME"
  "experiment=[opencode_openmath_dream_sft,fsdp_dream]"
  "trainer_strategy=fsdp"
  "trainer.devices=4"
  "trainer.num_nodes=1"
  "loggers.wandb.project=$WANDB_PROJECT"
  "loggers.wandb.entity=$WANDB_ENTITY"
)

echo "row=$DREAM_ROW run=$DREAM_RUN_NAME smoke=$DREAM_SMOKE"
echo "data=$DREAM_C40M60_PARQUET"

watcher_pid=""
stop_watcher() {
  if [[ -n "$watcher_pid" ]] && kill -0 "$watcher_pid" 2>/dev/null; then
    kill "$watcher_pid" 2>/dev/null || true
    wait "$watcher_pid" 2>/dev/null || true
  fi
}
trap stop_watcher EXIT

# Preserve the full 2812-step cosine schedule, but stop full runs once the
# final evaluation checkpoint is complete and stable. Running the watcher
# inside the allocation avoids relying on a long-lived login-shell process.
if [[ "$DREAM_SMOKE" == "0" ]]; then
  bash "$DREAM_REPO_ROOT/scripts/relay/watch_dream_until_600.sh" \
    "$SLURM_JOB_ID" "$DREAM_RUN_NAME" &
  watcher_pid=$!
  echo "step-600 watcher pid=$watcher_pid"
fi

srun --kill-on-bad-exit=1 --label \
  "${command[@]}" \
  "${row_overrides[@]}" \
  "${smoke_overrides[@]}"
