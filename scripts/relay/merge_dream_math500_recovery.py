#!/usr/bin/env python3
"""Merge a targeted MATH-500 recovery run and write final statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

from xlm.tasks.math500 import Math500Eval


FILE_STEM = "epoch=0_step=0"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary_path = Path(handle.name)
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    temporary_path.replace(path)


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary_path = Path(handle.name)
        json.dump(value, handle, indent=2, default=str)
        handle.write("\n")
    temporary_path.replace(path)


def _rank_path(directory: Path, rank: int) -> Path:
    return directory / f"{FILE_STEM}_rank={rank:03d}.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-prediction-dir", type=Path, required=True)
    parser.add_argument("--recovery-prediction-dir", type=Path, required=True)
    parser.add_argument("--partial-rank", type=int, default=2)
    parser.add_argument("--expected-partial-count", type=int, default=80)
    parser.add_argument("--expected-recovery-count", type=int, default=45)
    parser.add_argument("--expected-total-count", type=int, default=500)
    args = parser.parse_args()

    target_shards = [
        _read_jsonl(_rank_path(args.target_prediction_dir, rank))
        for rank in range(4)
    ]
    partial_rows = target_shards[args.partial_rank]
    if len(partial_rows) not in (
        args.expected_partial_count,
        args.expected_partial_count + args.expected_recovery_count,
    ):
        raise ValueError(
            f"target rank {args.partial_rank} has {len(partial_rows)} rows; "
            f"expected {args.expected_partial_count} partial rows"
        )

    recovery_shards = [
        _read_jsonl(_rank_path(args.recovery_prediction_dir, rank))
        for rank in range(4)
    ]
    recovery_rows = [
        row for shard_rows in recovery_shards for row in shard_rows
    ]
    if len(recovery_rows) != args.expected_recovery_count:
        raise ValueError(
            f"recovery produced {len(recovery_rows)} rows; "
            f"expected {args.expected_recovery_count}"
        )

    target_rank_path = _rank_path(
        args.target_prediction_dir, args.partial_rank
    )
    if len(partial_rows) == args.expected_partial_count:
        backup_path = target_rank_path.with_name(
            f"{FILE_STEM}_rank={args.partial_rank:03d}"
            f".partial-{args.expected_partial_count}.jsonl"
        )
        if not backup_path.exists():
            shutil.copy2(target_rank_path, backup_path)
        target_shards[args.partial_rank] = partial_rows + recovery_rows
        _atomic_write_jsonl(
            target_rank_path, target_shards[args.partial_rank]
        )

    merged_rows = [row for shard in target_shards for row in shard]
    if len(merged_rows) != args.expected_total_count:
        raise ValueError(
            f"merged prediction count is {len(merged_rows)}; "
            f"expected {args.expected_total_count}"
        )

    canonical_path = args.target_prediction_dir / f"{FILE_STEM}.jsonl"
    _atomic_write_jsonl(canonical_path, merged_rows)

    evaluated_rows, aggregated_metrics = Math500Eval(
        expected_num_predictions=args.expected_total_count
    ).eval(merged_rows)
    results_path = (
        args.target_prediction_dir / f"results_{FILE_STEM}.json"
    )
    _atomic_write_json(
        results_path,
        {
            "aggregated_metrics": aggregated_metrics,
            "predictions": evaluated_rows,
        },
    )

    print(
        json.dumps(
            {
                "target_prediction_dir": str(args.target_prediction_dir),
                "recovery_prediction_dir": str(
                    args.recovery_prediction_dir
                ),
                "recovered": len(recovery_rows),
                "total": len(merged_rows),
                "results_path": str(results_path),
                "aggregated_metrics": aggregated_metrics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
