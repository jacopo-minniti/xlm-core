#!/usr/bin/env python3
"""Consolidate one Lightning FSDP checkpoint into sharded safetensors."""

from __future__ import annotations

import argparse
from pathlib import Path

from xlm.utils.consolidate_model_checkpoint import (
    consolidate_model_checkpoint,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--max-shard-size", default="5GB")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = consolidate_model_checkpoint(
        args.checkpoint,
        args.output_dir,
        max_shard_size=args.max_shard_size,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
