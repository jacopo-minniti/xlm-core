#!/usr/bin/env python3
"""Generate HumanEval+/MBPP+ solutions with the xLM Dream predictor.

The protocol intentionally mirrors the LLaDA rebuttal runs: raw Base-model
prompt continuation, one global 512-token block, 512 denoising steps, greedy
token and position selection, and no chat template.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Sequence, TypeVar

import torch
from evalplus.data import get_human_eval_plus, get_mbpp_plus
from evalplus.sanitize import sanitize
from transformers.modeling_utils import no_init_weights

from dream import DreamConfig, DreamRelayModel
from dream.predictor_dream import DreamPredictor
from mlm.predictor_mlm import LogitsShiftBy1
from xlm.backbones.dream import DreamTokenizer
from xlm.utils.hf_hub import load_model_weights_into_model

T = TypeVar("T")


def _batches(items: Sequence[T], batch_size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def _dtype(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


@contextlib.contextmanager
def _default_dtype(dtype: torch.dtype):
    original = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(original)


def _load_model(
    model_name: str,
    checkpoint: Path | None,
    *,
    use_relay: bool,
    relay_layer: int,
    dtype: torch.dtype,
    device: torch.device,
) -> DreamRelayModel:
    config = DreamConfig.from_pretrained(model_name)
    config.use_cache = False

    if checkpoint is None:
        model = DreamRelayModel.from_pretrained(
            model_name,
            config=config,
            use_relay=use_relay,
            relay_layer=relay_layer,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
    else:
        with _default_dtype(dtype), no_init_weights():
            model = DreamRelayModel(
                config,
                use_relay=use_relay,
                relay_layer=relay_layer,
            )
        load_model_weights_into_model(
            model,
            str(checkpoint),
            map_location="cpu",
            strict=True,
            weights_only=True,
        )

    model.to(device=device, dtype=dtype)
    model.eval()
    return model


def _problems(dataset: str) -> Dict[str, Dict[str, Any]]:
    if dataset == "humaneval":
        return get_human_eval_plus()
    if dataset == "mbpp":
        return get_mbpp_plus()
    raise ValueError(f"unsupported dataset: {dataset}")


def _completed_task_ids(output: Path) -> set[str]:
    if not output.is_file():
        return set()
    completed = set()
    with output.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                completed.add(str(json.loads(line)["task_id"]))
    return completed


def _append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / max(len(values), 1)


def _existing_nfe_rows(path: Path) -> list[Dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = payload.get("rows", [])
    return list(rows) if isinstance(rows, list) else []


def _rank_output_path(path: Path, rank: int) -> Path:
    return path.with_name(f"{path.stem}.rank{rank}{path.suffix}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("humaneval", "mbpp"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model-name",
        default="Dream-org/Dream-v0-Base-7B",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Consolidated model-only .safetensors file or HF shard index.",
    )
    parser.add_argument("--use-relay", action="store_true")
    parser.add_argument("--relay-layer", type=int, default=-1)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Absolute top-probability threshold for variable-NFE decoding.",
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional protocol smoke-test limit; omit for scored runs.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Populate and validate the EvalPlus dataset cache, then exit.",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=None,
        help="Data-parallel worker rank (defaults to SLURM_PROCID, then 0).",
    )
    parser.add_argument(
        "--world-size",
        type=int,
        default=None,
        help="Number of data-parallel workers (defaults to SLURM_NTASKS, then 1).",
    )
    args = parser.parse_args()

    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"checkpoint is not a file: {args.checkpoint}")
    if args.steps <= 0 or args.max_new_tokens <= 0 or args.batch_size <= 0:
        parser.error("--steps, --max-new-tokens, and --batch-size must be positive")
    if args.max_new_tokens % args.block_size:
        parser.error("--block-size must divide --max-new-tokens")
    if args.threshold is not None and not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")

    if args.prepare_only:
        num_problems = len(_problems(args.dataset))
        expected = {"humaneval": 164, "mbpp": 378}[args.dataset]
        if num_problems != expected:
            raise RuntimeError(
                f"{args.dataset} returned {num_problems} tasks; expected {expected}"
            )
        print(f"prepared {args.dataset} with {num_problems} tasks", flush=True)
        return 0

    rank = (
        args.rank
        if args.rank is not None
        else int(os.environ.get("SLURM_PROCID", "0"))
    )
    world_size = (
        args.world_size
        if args.world_size is not None
        else int(os.environ.get("SLURM_NTASKS", "1"))
    )
    if world_size <= 0:
        parser.error("--world-size must be positive")
    if rank < 0 or rank >= world_size:
        parser.error("--rank must satisfy 0 <= rank < world-size")
    if world_size > 1:
        args.output = _rank_output_path(args.output, rank)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw_output = args.output.with_name(args.output.stem + ".raw.jsonl")
    nfe_output = args.output.with_name(args.output.stem + "_nfe.json")
    completed = _completed_task_ids(args.output)

    dtype = _dtype(args.dtype)
    device = torch.device(args.device)
    tokenizer = DreamTokenizer.from_pretrained(args.model_name)
    model = _load_model(
        args.model_name,
        args.checkpoint,
        use_relay=args.use_relay,
        relay_layer=args.relay_layer,
        dtype=dtype,
        device=device,
    )
    predictor = DreamPredictor(
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=args.max_new_tokens,
        max_steps=args.steps,
        block_size=args.block_size,
        temperature=0.0,
        confidence="top_prob",
        threshold=args.threshold,
        confidence_temperature=0.0,
        logits_hook=LogitsShiftBy1(),
        generate_until=["<|endoftext|>"],
        with_relay=args.use_relay,
    )

    all_problems = list(_problems(args.dataset).items())
    if args.limit is not None:
        all_problems = all_problems[: args.limit]
    problems = [
        item
        for item in all_problems[rank::world_size]
        if str(item[0]) not in completed
    ]

    nfe_rows = _existing_nfe_rows(nfe_output)
    print(
        f"rank={rank}/{world_size} tasks={len(problems)}/{len(all_problems)} "
        f"batch_size={args.batch_size} threshold={args.threshold} "
        f"output={args.output}",
        flush=True,
    )
    started = time.time()
    completed_count = 0
    for problem_batch in _batches(problems, args.batch_size):
        task_ids = [str(task_id) for task_id, _ in problem_batch]
        tasks = [task for _, task in problem_batch]
        prompts = [str(task["prompt"]).strip() + "\n" for task in tasks]
        encoded = tokenizer(
            prompts,
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        )
        batch = {
            "input_ids": encoded["input_ids"].to(device),
            "attention_mask": encoded["attention_mask"].to(device),
        }
        with torch.inference_mode():
            prediction = predictor.predict(batch)
        for batch_index, (task_id, task, prompt) in enumerate(
            zip(task_ids, tasks, prompts)
        ):
            completion = str(prediction["text"][batch_index]).replace("\t", "    ")
            raw_solution = prompt + completion
            solution = sanitize(
                raw_solution,
                entrypoint=str(task["entry_point"]),
            )
            nfe = int(prediction["nfe"][batch_index])
            elapsed = float(prediction["time_taken"][batch_index])

            _append_jsonl(
                args.output,
                {"task_id": task_id, "solution": solution},
            )
            _append_jsonl(
                raw_output,
                {"task_id": task_id, "solution": raw_solution},
            )
            nfe_rows.append(
                {
                    "task_id": task_id,
                    "nfe": nfe,
                    "time_seconds": elapsed,
                }
            )
            completed_count += 1
            print(
                f"[{completed_count}/{len(problems)}] {task_id}: "
                f"nfe={nfe} time={elapsed:.1f}s",
                flush=True,
            )

        nfe_output.write_text(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "rank": rank,
                    "world_size": world_size,
                    "checkpoint": (
                        str(args.checkpoint) if args.checkpoint else None
                    ),
                    "use_relay": args.use_relay,
                    "batch_size": args.batch_size,
                    "max_new_tokens": args.max_new_tokens,
                    "steps": args.steps,
                    "block_size": args.block_size,
                    "threshold": args.threshold,
                    "mean_nfe": _mean(row["nfe"] for row in nfe_rows),
                    "mean_time_seconds": _mean(
                        row["time_seconds"] for row in nfe_rows
                    ),
                    "rows": nfe_rows,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    print(
        f"wrote {args.output} in {(time.time() - started) / 60:.1f} min",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
