#!/usr/bin/env bash
# Wait for a stable step-600 FSDP checkpoint, then cancel that exact train job.

set -euo pipefail

source "$(dirname "$0")/dream_cluster_env.sh"
cd "$DREAM_REPO_ROOT"

job_id="${1:-}"
run_name="${2:-}"
poll_seconds="${DREAM_WATCH_POLL_SECONDS:-60}"

if [[ ! "$job_id" =~ ^[0-9]+$ || -z "$run_name" ]]; then
  echo "Usage: $0 SLURM_JOB_ID DREAM_RUN_NAME" >&2
  exit 2
fi

checkpoint="$LOG_DIR/$run_name/checkpoints/0-600.ckpt"
previous_signature=""
stable_polls=0

echo "Watching job=$job_id checkpoint=$checkpoint"
while squeue -h -j "$job_id" | grep -q .; do
  if [[ -f "$checkpoint/meta.pt" ]]; then
    shard_count="$(find "$checkpoint" -maxdepth 1 -name '*.distcp' -type f | wc -l)"
    total_bytes="$(du -sb "$checkpoint" | awk '{print $1}')"
    signature="$shard_count:$total_bytes"
    if [[ "$shard_count" -gt 0 && "$signature" == "$previous_signature" ]]; then
      stable_polls=$((stable_polls + 1))
    else
      stable_polls=0
    fi
    previous_signature="$signature"
    echo "step-600 signature=$signature stable_polls=$stable_polls"
    if [[ "$stable_polls" -ge 2 ]]; then
      echo "Checkpoint is stable; cancelling train job $job_id."
      scancel "$job_id"
      exit 0
    fi
  fi
  sleep "$poll_seconds"
done

echo "Job $job_id left the queue before a stable step-600 checkpoint appeared." >&2
exit 1
