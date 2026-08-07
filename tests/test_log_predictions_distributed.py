import json
from types import SimpleNamespace

import pytest

from xlm.log_predictions import FilePredictionWriter
from xlm.tasks.math500 import Math500Eval


def _trainer(rank: int, world_size: int = 2) -> SimpleNamespace:
    return SimpleNamespace(global_rank=rank, world_size=world_size)


def test_distributed_file_predictions_merge_all_rank_shards(tmp_path) -> None:
    writer = FilePredictionWriter()
    module = SimpleNamespace(
        predictions_dir=tmp_path,
        trainer=_trainer(rank=0),
    )

    for rank in range(2):
        writer.write(
            predictions=[{"text": f"rank-{rank}"}],
            ground_truth_text=[f"gold-{rank}"],
            step=0,
            epoch=0,
            split="test",
            dataloader_name="math500_prediction",
            pl_module=module,
            trainer=_trainer(rank),
        )

    predictions = writer.read(
        step=0,
        epoch=0,
        split="test",
        dataloader_name="math500_prediction",
        pl_module=module,
    )

    assert [prediction["text"] for prediction in predictions] == [
        "rank-0",
        "rank-1",
    ]
    assert [prediction["truth"] for prediction in predictions] == [
        "gold-0",
        "gold-1",
    ]

    canonical_path = (
        tmp_path
        / "test/math500_prediction/epoch=0_step=0.jsonl"
    )
    with canonical_path.open() as f:
        merged_rows = [json.loads(line) for line in f]
    assert merged_rows == predictions


def test_distributed_file_predictions_require_every_rank_shard(
    tmp_path,
) -> None:
    writer = FilePredictionWriter()
    module = SimpleNamespace(
        predictions_dir=tmp_path,
        trainer=_trainer(rank=0),
    )
    writer.write(
        predictions=[{"text": "rank-0"}],
        ground_truth_text=["gold-0"],
        step=0,
        epoch=0,
        split="test",
        dataloader_name="math500_prediction",
        pl_module=module,
        trainer=_trainer(rank=0),
    )

    with pytest.raises(
        FileNotFoundError, match="rank=001"
    ):
        writer.read(
            step=0,
            epoch=0,
            split="test",
            dataloader_name="math500_prediction",
            pl_module=module,
        )


def test_math500_expected_prediction_count_is_enforced() -> None:
    evaluator = Math500Eval(expected_num_predictions=500)

    with pytest.raises(
        ValueError, match="expected 500 predictions, got 1"
    ):
        evaluator.eval([{"text": "1", "answer": "1"}])
