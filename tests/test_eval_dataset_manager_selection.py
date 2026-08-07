from unittest.mock import Mock

from datasets import Dataset

from xlm.datamodule import EvalDatasetManager


def _manager(**kwargs) -> EvalDatasetManager:
    return EvalDatasetManager(
        collator=Mock(),
        full_name="example/dataset/test",
        dataloader_kwargs={"batch_size": 8},
        **kwargs,
    )


def test_eval_dataset_manager_selects_exact_source_indices(monkeypatch) -> None:
    source = Dataset.from_dict({"value": list(range(12))})
    monkeypatch.setattr(
        "xlm.datamodule.datasets.load_dataset",
        lambda *args, **kwargs: source,
    )
    manager = _manager(select_indices=[2, 6, 10])

    selected = manager._download()

    assert selected["value"] == [2, 6, 10]


def test_eval_dataset_manager_shards_selected_rows_without_padding(
    monkeypatch,
) -> None:
    manager = _manager(shard_by_rank=True)
    selected = Dataset.from_dict({"value": list(range(69))})
    monkeypatch.setattr(manager, "prepare_data", lambda *args, **kwargs: selected)

    manager.setup(
        stage="test",
        manual_cache_dir="unused",
        tokenizer=Mock(),
        block_size=1,
        is_ddp=True,
        rank=2,
        world_size=4,
    )

    assert manager.dataset is not None
    assert manager.dataset["value"] == list(range(2, 69, 4))
    assert len(manager.dataset) == 17
