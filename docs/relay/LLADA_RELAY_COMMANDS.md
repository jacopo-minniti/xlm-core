# LLaDA-8B + RELAY row set (c40m60 → MATH-500 + EvalPlus)

Run from `double-backprop/` with `conda activate venv_xlm`.
xlm-core submodule branch: `llada-relay`.
W&B: `ilm-extensions/relay-llada`.

Rows: **Original (base)** / **Vanilla SFT** / **Rollout** / **RELAY (sg)** / **RELAY**.

## Data (once)

Conversation mix lives at
`relay/fast-dllm-v2/v2/data/opencode_openmath_60k_c40m60`
(symlink to the Fast-dLLM c40m60 instance set: 24k code / 36k math, seed 42).

```bash
# Plain prompt/answer parquet (no ChatML)
python xlm-core/xlm-models/llada/scripts/convert_c40m60_for_llada.py \
  --in_dir /work/pi_mccallum_umass_edu/brozonoyer_umass_edu/relay/fast-dllm-v2/v2/data/opencode_openmath_60k_c40m60 \
  --out_dir /work/pi_mccallum_umass_edu/brozonoyer_umass_edu/relay/fast-dllm-v2/v2/data/opencode_openmath_60k_c40m60_llada

# Tokenize + manual cache
export XLM_MODELS_PACKAGES=dream:llada XLM_MODELS_PATH=./xlm-core/xlm-models
xlm job_type=prepare_data job_name=c40m60_llada_prep \
  experiment=opencode_openmath_llada_sft num_dataset_workers=8
```

## M3 — FSDP 20-step RELAY smoke (8×A100)

```bash
python slurm_scripts/submit_train.py \
  "do=print" \
  "job_name=c40m60_llada_relay_fsdp_smoke20" \
  "train.experiment=[opencode_openmath_llada_sft,fsdp_llada]" \
  "train.batch_size=2" \
  "train.compile=false" \
  "train.precision=bf16-mixed" \
  "hardware=fsdp_1_node_8_gpu" \
  "slurm.time=2:00:00" \
  "use_job_name_as_id=false" \
  "---" \
  "model.use_relay=true" \
  "model_type=llada_relay_bptt" \
  "loss.stop_grad_h_s=false" \
  "++trainer.max_steps=20" \
  "++callbacks.checkpoint_every_n_steps.every_n_train_steps=10"
# flip do=print → do=submit
```

## M4 — four train rows to ckpt-600 (save every 200)

Scheduler stays at `max_steps=2812`; stop after the 600 checkpoint (scancel).

```bash
# Vanilla SFT
python slurm_scripts/submit_train.py \
  "do=print" \
  "job_name=c40m60_llada_vanilla_ep3" \
  "train.experiment=[opencode_openmath_llada_sft,fsdp_llada]" \
  "train.batch_size=2" \
  "train.compile=false" \
  "train.precision=bf16-mixed" \
  "hardware=fsdp_1_node_8_gpu" \
  "use_job_name_as_id=false"

# Rollout (K=2 BPTT schedule, relay channel off)
python slurm_scripts/submit_train.py \
  "do=print" \
  "job_name=c40m60_llada_rollout_ep3" \
  "train.experiment=[opencode_openmath_llada_sft,fsdp_llada]" \
  "train.batch_size=2" \
  "train.compile=false" \
  "train.precision=bf16-mixed" \
  "hardware=fsdp_1_node_8_gpu" \
  "use_job_name_as_id=false" \
  "---" \
  "model_type=llada_relay_bptt"

# RELAY (sg)
python slurm_scripts/submit_train.py \
  "do=print" \
  "job_name=c40m60_llada_relay_sg_ep3" \
  "train.experiment=[opencode_openmath_llada_sft,fsdp_llada]" \
  "train.batch_size=2" \
  "train.compile=false" \
  "train.precision=bf16-mixed" \
  "hardware=fsdp_1_node_8_gpu" \
  "use_job_name_as_id=false" \
  "---" \
  "model.use_relay=true" \
  "model_type=llada_relay_bptt" \
  "loss.stop_grad_h_s=true"

# RELAY
python slurm_scripts/submit_train.py \
  "do=print" \
  "job_name=c40m60_llada_relay_ep3" \
  "train.experiment=[opencode_openmath_llada_sft,fsdp_llada]" \
  "train.batch_size=2" \
  "train.compile=false" \
  "train.precision=bf16-mixed" \
  "hardware=fsdp_1_node_8_gpu" \
  "use_job_name_as_id=false" \
  "---" \
  "model.use_relay=true" \
  "model_type=llada_relay_bptt" \
  "loss.stop_grad_h_s=false"
```

### MATH-500 eval (base + each ckpt)

```bash
# Hub base (Original)
unset SQUEUE_FORMAT
python slurm_scripts/submit_eval.py \
  "do=submit" \
  "job_name=math500_llada_base" \
  "experiment=math500_llada_eval" \
  "hardware=1_node_1_gpu" \
  "slurm.mem=200G" \
  "eval.checkpoint_path=null" \
  "eval.precision=bf16-mixed" \
  "---" \
  "++trainer.precision=bf16-mixed" \
  "++per_device_batch_size=1" \
  "++global_batch_size=1"
```

### GSM8K eval (Hub base first — target ~70.8% at 512/512/512)

```bash
unset SQUEUE_FORMAT
python slurm_scripts/submit_eval.py \
  "do=submit" \
  "job_name=gsm8k_llada_base" \
  "experiment=gsm8k_llada_eval" \
  "hardware=1_node_1_gpu" \
  "slurm.mem=200G" \
  "slurm.time=1-12:00:00" \
  "eval.checkpoint_path=null" \
  "eval.precision=bf16-mixed" \
  "eval.dms_to_remove=[]" \
  "---" \
  "++trainer.precision=bf16-mixed" \
  "++per_device_batch_size=1" \
  "++global_batch_size=1"
```

Table stub: `relay/rebuttal_llada_gsm8k.md`. Do not matrix finetuned ckpts until Hub ~70%.
(`eval.dms_to_remove=[]` is required — default removes `val.lm`/`test.lm`, which GSM8K does not have.)

**Auto watch (preferred for finetuned rows):** archives `0-{200,400,600}.ckpt` as soon
as each FSDP dir is stable, submits extract+MATH-500 (36h / 200G), and `scancel`s
the train job after ckpt-600.

```bash
bash slurm_scripts/run_llada_math500_watch.sh
# log: logs/llada_math500_watch.log
# state: logs/llada_math500_watch_state.json
```

Results: `relay/rebuttal_llada_math500.md`, `relay/rebuttal_llada_evalplus.md`.

### EvalPlus (HumanEval+ / MBPP+)

Thin generator on `LLaDAPredictor`. **Protocol = LLaDA EVAL.md base gen** (not
Fast-dLLM instruct): raw task-prompt continuation, single global block
`max_new_tokens=max_steps=block_size=512`, stop on `<|endoftext|>` only.
Target Hub HE ~32.9%. Score with `evalplus==0.3.1` in `venv_xlm`.

```bash
# 1) Calibrate Hub HumanEval first (do not matrix until ~33%)
DO=sbatch python slurm_scripts/submit_llada_evalplus_matrix.py \
  --rows original --steps 0 --datasets humaneval --tag llada512

# 2) After Hub HE looks right, submit the full matrix
DO=sbatch python slurm_scripts/submit_llada_evalplus_matrix.py --tag llada512

# Outputs: logs/llada_evalplus/<label>__<dataset>__llada512.{jsonl,_nfe.json,_eval_results.json}
# Bad first wave archived: logs/llada_evalplus/_bad_protocol_mnt2048_bd32/
# Table stub: relay/rebuttal_llada_evalplus.md
```