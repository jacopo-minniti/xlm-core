# Dream-7B + RELAY rebuttal commands

This is the Sakana-cluster runbook for the five rows:

1. Base (no training)
2. Vanilla SFT
3. Rollout (K=2 BPTT, relay channel off)
4. RELAY (sg)
5. RELAY

The scored benchmarks are MATH-500, HumanEval+, and MBPP+. GSM8K is not part
of this matrix.

Run every command from the `xlm-core` repository root.

## 1. Environment

The repository-local environment is already installed in `.venv`. To recreate
it:

```bash
UV_CACHE_DIR="$PWD/.cache/uv" \
UV_PYTHON_INSTALL_DIR="$PWD/.cache/uv-python" \
uv venv --python 3.11 .venv

UV_CACHE_DIR="$PWD/.cache/uv" \
uv pip install --python .venv/bin/python \
  -e . -e ./xlm-models -r requirements/test_requirements.txt

UV_CACHE_DIR="$PWD/.cache/uv" \
uv pip install --python .venv/bin/python \
  -r requirements/relay_requirements.txt
```

Load the common environment before interactive commands:

```bash
source scripts/relay/dream_cluster_env.sh
```

It keeps Hugging Face, Torch, Triton, W&B, EvalPlus, temporary, and dataset
caches under the repository's `.cache/`. W&B defaults to
`ilm-extensions/relay-llada`; override `WANDB_ENTITY` or `WANDB_PROJECT` before
submission if needed.

## 2. Prepare the identical c40m60 data

The conversion requires exactly 60,000 usable rows and writes plain
`prompt`/`answer` parquet without ChatML.

```bash
.venv/bin/hf download \
  brozonoyer/opencode_openmath_60k_c40m60 \
  --repo-type dataset \
  --local-dir "$PWD/.cache/data/relay/source/opencode_openmath_60k_c40m60"

bash scripts/relay/submit_dream_prepare_data.sh \
  "$PWD/.cache/data/relay/source/opencode_openmath_60k_c40m60"
```

Expected output:

```text
.cache/data/relay/c40m60_dream/train.parquet
.cache/data/relay/c40m60_dream/manifest.json
.cache/data/local/opencode_openmath_60k_c40m60_dream_nonempty/train/
```

Inspect the manifest before training:

```bash
sed -n '1,160p' .cache/data/relay/c40m60_dream/manifest.json
```

It must report `n_rows: 60000`; verify that the source counts reproduce the
24k OpenCode / 36k OpenMath mix. The tokenized cache contains 64 Arrow shards;
the completed Sakana preparation run retained all 60,000 rows.

## 3. Mandatory 20-step smoke

Submit RELAY first because it exercises Dream, K=2 BPTT, the carry hooks,
FSDP, activation checkpointing, and the non-stop-gradient path:

```bash
bash scripts/relay/submit_dream_train.sh relay smoke
```

The smoke intentionally uses `trainer.max_steps=20`; it is an implementation
check, not a result. Confirm:

- loss and gradient metrics remain finite (20 stochastic steps are too short
  to require monotonic loss);
- all four ranks enter training;
- no FSDP empty/sharded embedding errors;
- no fatal CUDA OOM (non-fatal caching-allocator retry warnings can appear
  near the 80 GB HBM limit);
- `logs/dream_c40m60_relay_smoke20/checkpoints/0-10.ckpt` is written;
- W&B reports the intended resolved row.

The completed RELAY smoke is Slurm job `102154` / W&B run `39kpjf6x`. It
finished 20 optimizer steps with exit code 0 and wrote valid step-10 and
step-20 FSDP checkpoints. Peak host RSS was 76.14 GB under a 300 GB request.
Python finalizer tracebacks mentioning NFS `.nfs*` files at shutdown are noisy
worker-temp cleanup messages; use the Slurm exit code and checkpoint metadata
to distinguish them from a training failure.

Then smoke the non-relay BPTT row:

```bash
bash scripts/relay/submit_dream_train.sh rollout smoke
```

## 4. Submit the four trainable rows

Each row requests four H100s for four hours without exclusive-node allocation.
Effective batch remains `2 per GPU × 8 accumulation × 4 GPUs = 64`.

```bash
bash scripts/relay/submit_dream_train.sh all full
```

The row overrides are:

| Row | Model type | `model.use_relay` | `loss.stop_grad_h_s` |
|---|---|---:|---:|
| Vanilla SFT | `dream_sft` | false | N/A |
| Rollout | `dream_relay_bptt` | false | false |
| RELAY (sg) | `dream_relay_bptt` | true | true |
| RELAY | `dream_relay_bptt` | true | false |

All real rows retain `trainer.max_steps=2812`, so the cosine schedule always
means approximately three epochs. Do not override it to 600. Checkpoints are
saved at 200, 400, and 600 with `keep_multiple: 1`; `last.ckpt` is a symlink
to the newest numbered checkpoint so auto-resume does not duplicate the full
FSDP state.

Each full training allocation starts its own lightweight watcher. It waits for
the step-600 FSDP directory size to be stable across two polls before calling
`scancel`, so the job keeps the full 2812-step LR schedule but does not train
past the final evaluation checkpoint.

The watcher can also be run manually if an older job was submitted without
one:

```bash
bash scripts/relay/watch_dream_until_600.sh JOB_ID dream_c40m60_vanilla
bash scripts/relay/watch_dream_until_600.sh JOB_ID dream_c40m60_rollout
bash scripts/relay/watch_dream_until_600.sh JOB_ID dream_c40m60_relay_sg
bash scripts/relay/watch_dream_until_600.sh JOB_ID dream_c40m60_relay
```

The expected checkpoint pattern is:

```text
logs/dream_c40m60_ROW/checkpoints/0-{200,400,600}.ckpt/
```

If a four-hour allocation ends before step 600, submit the same row again with
the same command and run name. xLM's enabled auto-resume selects the newest
complete checkpoint from that run directory while retaining the original
2812-step cosine schedule.

## 5. Calibrate the untouched Base row first

This submits three independent 1-GPU, 4-hour jobs:

```bash
bash scripts/relay/submit_dream_eval_row.sh base base base
```

Do not submit the full trained matrix until the Base generations and scores
look plausible. Inspect the raw generations, prompt format, parsed MATH
answers, EvalPlus syntax failures, NFE, and runtimes.

Protocols:

- MATH-500: 4-shot raw Base prompt, batch 1, 256 generated tokens, 256
  denoising steps, one global 256-token block, greedy token selection, greedy
  low-confidence position selection. The model uses
  `force_flash_attn=true`: at batch size 1 the padding mask is all true, so
  omitting it preserves full bidirectional attention while allowing SDPA to
  dispatch to Flash Attention. Keep this enabled; an explicit 4-D all-true
  mask is dramatically slower.
- HumanEval+/MBPP+: EvalPlus task prompt as a raw continuation, 512 generated
  tokens, 512 denoising steps, one global 512-token block, greedy selection,
  stop only at `<|endoftext|>`.
- EvalPlus scoring is pinned to `evalplus==0.3.1`.

## 6. Submit all trained checkpoints

The submission helper accepts either an FSDP checkpoint directory or an
already-consolidated model index. For an FSDP directory, it first submits a
200 GB CPU consolidation job, then makes all three GPU eval jobs depend on it.

To submit only MATH-500, without also launching EvalPlus:

```bash
for row in vanilla rollout relay_sg relay; do
  bash scripts/relay/submit_dream_math500_row.sh \
    "$row" \
    "logs/dream_c40m60_${row}/checkpoints/0-200.ckpt" \
    "${row}_200"
done
```

Each MATH-500 job requests two H100s, 100 GB of host memory, and four hours.
The two DDP workers split the evaluation examples between them. The rows run
independently, so submitting the loop evaluates all four checkpoints
concurrently when eight GPUs are available.

One step-600 example:

```bash
bash scripts/relay/submit_dream_eval_row.sh \
  relay \
  logs/dream_c40m60_relay/checkpoints/0-600.ckpt \
  relay_600
```

Full 200/400/600 matrix:

```bash
for step in 200 400 600; do
  bash scripts/relay/submit_dream_eval_row.sh \
    vanilla \
    "logs/dream_c40m60_vanilla/checkpoints/0-${step}.ckpt" \
    "vanilla_${step}"

  bash scripts/relay/submit_dream_eval_row.sh \
    rollout \
    "logs/dream_c40m60_rollout/checkpoints/0-${step}.ckpt" \
    "rollout_${step}"

  bash scripts/relay/submit_dream_eval_row.sh \
    relay_sg \
    "logs/dream_c40m60_relay_sg/checkpoints/0-${step}.ckpt" \
    "relay_sg_${step}"

  bash scripts/relay/submit_dream_eval_row.sh \
    relay \
    "logs/dream_c40m60_relay/checkpoints/0-${step}.ckpt" \
    "relay_${step}"
done
```

This is 12 trained model states × 3 benchmarks, plus the three Base jobs.
Because each benchmark is a separate 1-GPU job, available H100s are used in
parallel without wasting a 4-GPU allocation on a serial evaluator. One row
uses three H100s concurrently; submitting another row lets Slurm fill a fourth
available H100.

## 7. Outputs

Consolidated checkpoints:

```text
.cache/consolidated/dream/LABEL/0-STEP.ckpt/
  model.safetensors.index.json
  model-*.safetensors
```

MATH-500:

```text
logs/dream_math500_LABEL/
```

HumanEval+/MBPP+:

```text
logs/relay_dream/evalplus/LABEL__humaneval__dream512.jsonl
logs/relay_dream/evalplus/LABEL__humaneval__dream512.raw.jsonl
logs/relay_dream/evalplus/LABEL__humaneval__dream512_nfe.json
logs/relay_dream/evalplus/LABEL__humaneval__dream512_eval_results.json

logs/relay_dream/evalplus/LABEL__mbpp__dream512.jsonl
logs/relay_dream/evalplus/LABEL__mbpp__dream512.raw.jsonl
logs/relay_dream/evalplus/LABEL__mbpp__dream512_nfe.json
logs/relay_dream/evalplus/LABEL__mbpp__dream512_eval_results.json
```

The generator resumes by skipping task IDs already present in its scored
JSONL. Use a new label for every model/checkpoint; reusing a label intentionally
resumes the previous output.

## 8. Useful monitoring

```bash
squeue -u "$USER" -o "%.18i %.9P %.36j %.2t %.10M %.6D %R"
tail -f logs/slurm/JOB_NAME-JOB_ID.out
tail -f logs/slurm/JOB_NAME-JOB_ID.err
```

The a3 partition currently exposes 15 nodes with 8 GPUs and about 1.86 TB RAM
per node, with a five-day limit. Queue pressure changes; check `sinfo` and
`squeue` immediately before the full submission.
