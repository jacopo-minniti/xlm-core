# Dream RELAY pre-run report

## Status

The Dream port is implemented for the complete rebuttal matrix:

- untouched Dream Base;
- Vanilla SFT;
- Rollout (all K=2 BPTT changes, relay channel disabled);
- RELAY (sg);
- RELAY.

The benchmark scope is MATH-500, HumanEval+, and MBPP+. No GSM8K integration is
included.

CPU unit tests and Hydra composition checks pass. Sakana job 102154 completed
the 20-step RELAY smoke on four H100s with exit code 0, including the full 7.6B
download/load, K=2 forward/backward, optimizer updates, W&B logging, and FSDP
checkpoint writes. Scored benchmark runs have not yet been executed.

## What changed

### Model and relay channel

`xlm-models/dream/dream_model.py` now provides `DreamRelayModel`.

- Relay injection is a forward hook on Dream's input embedding.
- The carry is added only at current Dream mask-token positions.
- A zero-initialized LayerNorm makes the new channel an exact zero delta at
  initialization.
- `h_s` is captured from the selected decoder layer before the final backbone
  RMSNorm.
- `relay_layer=-1` selects the final decoder layer.
- `use_relay=false` follows the vanilla Dream path without installing hooks or
  adding parameters.

The checked Hub configuration is Dream-org/Dream-v0-Base-7B: 28 layers,
hidden size 3584, vocabulary 152064, mask ID 151666, and approximately 7.6B
parameters. Despite some experiment shorthand calling it “Dream-8B”, the Hub
model itself is named 7B.

### Dream-specific loss alignment

Dream was converted from an autoregressive model, so raw logit position
`i - 1` predicts target token `i`. `loss_dream.py` applies the same shift used
by inference before:

- SFT cross-entropy;
- BPTT cross-entropy;
- confidence thresholding and teacher forcing.

The first target position is irrelevant in these seq2seq batches because the
supervised answer follows a prompt.

### SFT and BPTT

`DreamSFTLoss` supervises only currently masked, valid answer targets and keeps
the LLaDA recipe's optional inverse mask-rate weighting.

`DreamRelayBPTTLoss` mirrors the LLaDA K=2 rollout:

1. start from the collator-masked answer and zero carry;
2. compute shifted CE on current masks;
3. teacher-force all positions above confidence 0.85, with one per-row fallback;
4. run the second step on the partially revealed sequence;
5. average the two losses.

`stop_grad_h_s` is the only RELAY-vs-RELAY-(sg) recurrence difference.
Rollout uses the same K=2 loss with `use_relay=false`, so it measures the BPTT
training change without the hidden carry.

### Prediction and NFE

`DreamPredictor` can carry detached `h_s` between denoising forwards when
`with_relay=true`. It reports per-sample `nfe`, `steps_taken`, mean NFE, and
generation time. Non-relay inference remains the existing Dream path.

### Data and optimization

The Dream converter consumes the same c40m60 conversation shards and emits
plain prompt/answer parquet. It now fails unless 60,000 usable rows are found.
Tokenization uses the Dream Base tokenizer and a 2048-token total prompt/answer
budget.

Training keeps the LLaDA recipe:

- four H100s per job with a four-hour wall-clock limit;
- effective batch 64 from batch 2/GPU and gradient accumulation 8;
- AdamW, learning rate `5e-6`, weight decay `0.01`;
- cosine decay with 3% warmup;
- bf16 mixed precision;
- gradient clipping at 1.0;
- activation checkpointing per Dream decoder layer;
- full-shard FSDP with original parameters;
- 2812-step schedule;
- saves every 200 steps and retains every saved multiple;
- keeps `last.ckpt` as a symlink to avoid duplicating each full FSDP state.

The jobs must be cancelled only after a stable step-600 checkpoint. Keeping
`max_steps=2812` is essential because changing it to 600 changes the cosine
schedule. Each full Slurm allocation now runs the stable-checkpoint watcher
itself, so stopping at step 600 does not depend on a login shell remaining
alive.

### Evaluation

The old Dream MATH config used Dream Instruct, batch 4, 512 tokens, and 16-token
semi-autoregressive blocks. It has been replaced with the controlled Base-model
comparison protocol:

- MATH-500: 4-shot, 256/256/256 generation/steps/global block, greedy, batch 1.
- HumanEval+/MBPP+: raw EvalPlus prompt, 512/512/512, greedy,
  `evalplus==0.3.1`.

Relay checkpoints enable both the model hooks and predictor carry. Vanilla and
Rollout checkpoints load the same relay-capable class with the channel
disabled. FSDP directories are consolidated into 5 GB safetensor shards before
single-GPU evaluation.

## Validation completed

- Eight new Dream unit tests pass:
  - relay forward shape and BPTT gradient;
  - disabled-relay equality with vanilla Dream;
  - zero-initialized relay equality under nonzero carry;
  - one-token SFT logit alignment;
  - ignored padding targets are never teacher-forced;
  - full BPTT carry gradient;
  - stopped carry gradient;
  - predictor carry and per-sample NFE.
- The targeted checkpoint/export suite passes.
- The combined targeted run reports 36 passed tests.
- Train config composition resolves:
  - global batch 64;
  - four devices and gradient accumulation 8;
  - max/scheduler steps 2812;
  - correct row flags;
  - Dream FSDP wrapping/checkpointing.
- Base and relay MATH config composition resolves:
  - correct Hub vs model-only weight source;
  - batch 1;
  - 256 generated tokens/steps/global block;
  - confidence temperature 0;
  - relay disabled/enabled consistently.
- All Bash submission files pass `bash -n`.
- EvalPlus 0.3.1 imports successfully.
- A two-minute a3 job initialized CUDA 13.0 on an H100 80GB and passed a bf16
  matmul finite-value check.
- The four-H100 RELAY smoke (Slurm 102154, W&B `39kpjf6x`) completed all 20
  optimizer steps:
  - final W&B loss `1.0553`, pre-clip gradient norm `10.9144`, and finite
    metrics (configured clipping remains 1.0);
  - complete, consolidatable four-shard checkpoints at steps 10 and 20;
  - peak host RSS `76.14G` under the new `300G` request;
  - all four H100s active, with observed peak usage near 77--80 GiB each;
  - Slurm state `COMPLETED`, exit code `0:0`, elapsed time 17m24s.

The smoke emitted CUDA caching-allocator retry warnings when HBM was nearly
full, but the allocator recovered and training/checkpointing completed. It also
emitted harmless Python multiprocessing finalizer tracebacks when temporary
worker directories on NFS still contained `.nfs*` handles during shutdown.
Neither warning changed the Slurm exit code or W&B completion state.

The live smoke exposed two avoidable inefficiencies that are fixed for future
jobs: dataloader workers increased from 4 to 8 to match the 16 shards per rank,
and `save_last: link` prevents a second full 82 GiB FSDP write per checkpoint.
The completed smoke used the older instantiated values, so its 17m24s elapsed
time is dominated by four full checkpoint writes and is not representative of
future training throughput.

## Full training launch

The four full rows were submitted on 2026-07-27:

| Row | Slurm job | W&B run | Initial state |
|---|---:|---|---|
| Vanilla SFT | 102158 | `b27aadw5` | running |
| Rollout | 102159 | `hs6s1slc` | running |
| RELAY (sg) | 102160 | `z02ickij` | running |
| RELAY | 102161 | assigned when started | pending on the 12-GPU per-user QoS cap |

The first three jobs started with the intended four H100s, 300 GB host-memory
request, 2812-step scheduler, 84-step warmup, effective batch 64, and correct
row flags. Early W&B health checks were:

| Row | Step | Loss | Pre-clip gradient norm | LR |
|---|---:|---:|---:|---:|
| Vanilla SFT | 9 | 0.3400 | 17.9288 | 5.357e-7 |
| Rollout | 9 | 1.6312 | 12.2257 | 5.357e-7 |
| RELAY (sg) | 9 | 1.6190 | 13.3063 | 5.357e-7 |
| Rollout | 19 | 0.2025 | 16.6231 | 1.131e-6 |
| RELAY (sg) | 19 | 0.2032 | 15.8788 | 1.131e-6 |

All metrics were finite. The matching early Rollout and RELAY-(sg) losses are
the expected zero-initialized relay sanity check. All allocated H100s were
99--100% utilized; host RSS remained below 37 GB in the initial sample. The
BPTT rows again emitted recoverable caching-allocator warnings near the HBM
limit but had no fatal CUDA, NCCL, or worker errors.

Each row saves only steps 200, 400, and 600, keeps `last.ckpt` as a symlink,
and has an in-allocation watcher that cancels after step 600 is stable. This
retains exactly the three requested evaluation states per trained row.

## Environment and cluster snapshot

The current `.venv` is Python 3.11 with:

- Torch 2.13.0 + CUDA 13.0 runtime;
- Transformers 4.57.6;
- Lightning 2.5.2;
- TensorBoard 2.20.0;
- EvalPlus 0.3.1.

Transformers is constrained to `>=4.46,<5` because the xLM CLI imports an API
removed in Transformers 5. TensorBoard is constrained below 2.21 so its
Protobuf requirement remains compatible with EvalPlus 0.3.1's Google clients.
`uv pip check` reports that all 231 installed packages are compatible.

At the 2026-07-27 snapshot, a3 is up with 15 eight-GPU nodes, about 1.86 TB RAM
per node, and a five-day time limit. The queue had 83 running and 8 pending
jobs. Dream training now requests four GPUs without exclusive-node allocation
so two compatible jobs can share one a3 node.

## Remaining gates before the full matrix

Completed: the data manifest contains exactly 60,000 rows with 24k OpenCode
and 36k OpenMath examples, and the four-H100 RELAY smoke passed.

1. Calibrate untouched Dream Base on all three benchmark paths.
2. Inspect raw Base code completions and EvalPlus syntax failures before
   launching the 36 trained-checkpoint eval jobs.
3. Verify each step-600 checkpoint is stable before cancellation.

The exact commands and output paths are in `DREAM_RELAY_COMMANDS.md`.
