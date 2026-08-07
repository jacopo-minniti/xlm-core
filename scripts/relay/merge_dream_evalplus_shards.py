#!/usr/bin/env python3
"""Merge data-parallel Dream EvalPlus generation shards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evalplus.data import get_human_eval_plus, get_mbpp_plus


def _rank_output_path(path: Path, rank: int) -> Path:
    return path.with_name(f"{path.stem}.rank{rank}{path.suffix}")


def _raw_output_path(path: Path) -> Path:
    return path.with_name(path.stem + ".raw.jsonl")


def _nfe_output_path(path: Path) -> Path:
    return path.with_name(path.stem + "_nfe.json")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"missing shard: {path}")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _canonical_task_ids(dataset: str) -> list[str]:
    if dataset == "humaneval":
        return list(get_human_eval_plus())
    if dataset == "mbpp":
        return list(get_mbpp_plus())
    raise ValueError(f"unsupported dataset: {dataset}")


def _index_unique(
    rows: list[dict[str, Any]],
    *,
    source: Path,
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        task_id = str(row["task_id"])
        if task_id in indexed:
            raise ValueError(f"duplicate task_id {task_id!r} in {source}")
        indexed[task_id] = row
    return indexed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("humaneval", "mbpp"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    args = parser.parse_args()
    if args.world_size <= 0:
        parser.error("--world-size must be positive")

    scored_by_id: dict[str, dict[str, Any]] = {}
    raw_by_id: dict[str, dict[str, Any]] = {}
    nfe_by_id: dict[str, dict[str, Any]] = {}
    nfe_metadata: dict[str, Any] | None = None

    for rank in range(args.world_size):
        shard = _rank_output_path(args.output, rank)
        for target, source in (
            (scored_by_id, shard),
            (raw_by_id, _raw_output_path(shard)),
        ):
            indexed = _index_unique(_read_jsonl(source), source=source)
            overlap = target.keys() & indexed.keys()
            if overlap:
                raise ValueError(
                    f"task IDs occur in multiple shards: {sorted(overlap)[:5]}"
                )
            target.update(indexed)

        nfe_source = _nfe_output_path(shard)
        if not nfe_source.is_file():
            raise FileNotFoundError(f"missing shard: {nfe_source}")
        with nfe_source.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        if nfe_metadata is None:
            nfe_metadata = {
                key: value
                for key, value in payload.items()
                if key
                not in {
                    "rank",
                    "world_size",
                    "mean_nfe",
                    "mean_time_seconds",
                    "rows",
                }
            }
        indexed = _index_unique(payload.get("rows", []), source=nfe_source)
        overlap = nfe_by_id.keys() & indexed.keys()
        if overlap:
            raise ValueError(
                f"NFE task IDs occur in multiple shards: {sorted(overlap)[:5]}"
            )
        nfe_by_id.update(indexed)

    task_ids = _canonical_task_ids(args.dataset)
    expected = set(task_ids)
    for name, actual in (
        ("solutions", set(scored_by_id)),
        ("raw solutions", set(raw_by_id)),
        ("NFE rows", set(nfe_by_id)),
    ):
        missing = expected - actual
        extra = actual - expected
        if missing or extra:
            raise ValueError(
                f"{name} mismatch: missing={sorted(missing)[:5]} "
                f"extra={sorted(extra)[:5]}"
            )

    scored_rows = [scored_by_id[task_id] for task_id in task_ids]
    raw_rows = [raw_by_id[task_id] for task_id in task_ids]
    nfe_rows = [nfe_by_id[task_id] for task_id in task_ids]
    _write_jsonl(args.output, scored_rows)
    _write_jsonl(_raw_output_path(args.output), raw_rows)

    assert nfe_metadata is not None
    nfe_metadata.update(
        {
            "world_size": args.world_size,
            "mean_nfe": sum(row["nfe"] for row in nfe_rows) / len(nfe_rows),
            "mean_time_seconds": (
                sum(row["time_seconds"] for row in nfe_rows) / len(nfe_rows)
            ),
            "rows": nfe_rows,
        }
    )
    _nfe_output_path(args.output).write_text(
        json.dumps(nfe_metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"merged {args.world_size} shards with {len(task_ids)} tasks into "
        f"{args.output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
