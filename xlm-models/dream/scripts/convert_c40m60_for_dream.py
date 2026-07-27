#!/usr/bin/env python3
"""Convert c40m60 conversation shards to Dream-ready plain parquet.

The output intentionally contains no model-specific tokenization. Dream
tokenization happens during ``prepare_data`` so the same 24k-code/36k-math
source mix remains byte-for-byte comparable with the LLaDA experiments.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def _iter_instances(input_dir: Path):
    conversation_dir = input_dir / "train_conversation"
    if not conversation_dir.is_dir():
        raise FileNotFoundError(
            f"missing train_conversation under {input_dir}"
        )
    shards = sorted(conversation_dir.glob("train_*.json"))
    if not shards:
        raise FileNotFoundError(
            f"no train_*.json under {conversation_dir}"
        )
    for shard in shards:
        with shard.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        yield from payload.get("instances") or []


def _to_row(instance: dict) -> dict | None:
    messages = instance.get("messages") or []
    prompt = next(
        (
            message.get("content")
            for message in messages
            if message.get("role") == "user"
        ),
        None,
    )
    answer = next(
        (
            message.get("content")
            for message in messages
            if message.get("role") == "assistant"
        ),
        None,
    )
    if prompt is None or answer is None:
        return None
    prompt = str(prompt).strip()
    answer = str(answer).strip()
    if not prompt or not answer:
        return None
    for forbidden in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
        if forbidden in prompt or forbidden in answer:
            raise ValueError(
                "ChatML/special markup found in "
                f"source={instance.get('source')}"
            )
    return {
        "prompt": prompt,
        "answer": answer,
        "source": str(instance.get("source") or "unknown"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument(
        "--expected-rows",
        type=int,
        default=60_000,
        help="Fail unless this many usable rows are present; use 0 to disable.",
    )
    args = parser.parse_args()

    rows = []
    skipped = 0
    sources: Counter[str] = Counter()
    for instance in _iter_instances(args.in_dir):
        row = _to_row(instance)
        if row is None:
            skipped += 1
            continue
        rows.append(row)
        sources[row["source"]] += 1

    if not rows:
        print("ERROR: no rows converted", file=sys.stderr)
        return 1
    if args.expected_rows and len(rows) != args.expected_rows:
        print(
            "ERROR: expected "
            f"{args.expected_rows} rows but converted {len(rows)} "
            f"(skipped={skipped}, sources={dict(sources)})",
            file=sys.stderr,
        )
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    output_parquet = args.out_dir / "train.parquet"
    pq.write_table(pa.Table.from_pylist(rows), output_parquet)
    manifest = {
        "n_rows": len(rows),
        "n_skipped": skipped,
        "expected_rows": args.expected_rows,
        "sources": dict(sources),
        "in_dir": str(args.in_dir.resolve()),
        "out_parquet": str(output_parquet.resolve()),
        "note": "plain prompt/answer; tokenize with Dream during prepare_data",
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
