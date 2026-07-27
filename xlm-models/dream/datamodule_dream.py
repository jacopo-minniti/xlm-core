"""Dream-specific data utilities for evaluation and c40m60 adaptation."""

from typing import Any, Dict, List

from transformers import PreTrainedTokenizerBase

from xlm.datamodule import Tokenizer
from xlm.utils.rank_zero import RankedLogger

logger = RankedLogger(__name__, rank_zero_only=True)


def print_batch_dream(
    batch: Dict[str, Any],
    split: str,
    tokenizer: Tokenizer,
    dataloader_name: str = "",
) -> None:
    """Debug helper that logs the first example of a Dream / MLM prediction batch."""
    ids = batch["input_ids"][0]
    mask = batch["attention_mask"][0]
    text = tokenizer.decode(ids[mask.bool()], skip_special_tokens=False)
    logger.info(
        f"[Dream] split={split}  dl_name={dataloader_name}  "
        f"shape={tuple(batch['input_ids'].shape)}  "
        f"prompt_preview={text}"
    )


def mix_raw_filter_fn(example: Dict[str, Any]) -> bool:
    """Keep c40m60 rows with non-empty plain prompt and answer fields."""

    return bool(
        str(example.get("prompt") or "").strip()
        and str(example.get("answer") or "").strip()
    )


def mix_preprocess_fn(
    example: Dict[str, Any],
    tokenizer: PreTrainedTokenizerBase,
    *,
    sep: str = "\n",
    max_length: int = 2048,
) -> Dict[str, Any]:
    """Tokenize a plain c40m60 prompt/answer row with the Dream tokenizer."""

    prompt = str(example.get("prompt") or "").strip()
    answer = str(example.get("answer") or "").strip()
    separator_ids = tokenizer.encode(sep, add_special_tokens=False)
    prompt_ids: List[int] = tokenizer.encode(
        prompt, add_special_tokens=False
    )
    answer_ids: List[int] = tokenizer.encode(
        answer, add_special_tokens=False
    )
    prompt_ids += separator_ids

    if len(prompt_ids) >= max_length:
        prompt_ids = prompt_ids[: max(1, max_length - 1)]
        answer_ids = answer_ids[:1]
    else:
        answer_ids = answer_ids[: max_length - len(prompt_ids)]

    example["prompt_token_ids"] = prompt_ids
    example["input_token_ids"] = answer_ids
    return example


def print_batch_mix_dream(
    batch: Dict[str, Any],
    split: str,
    tokenizer: Tokenizer,
    dataloader_name: str = "",
) -> None:
    """Log a compact c40m60 Dream SFT batch preview."""

    ids = batch["input_ids"][0]
    attention = batch["attention_mask"][0].bool()
    masked = (ids == tokenizer.mask_token_id) & attention
    text = tokenizer.decode(ids[attention], skip_special_tokens=False)
    logger.info(
        f"[Dream-c40m60] split={split} dl={dataloader_name} "
        f"shape={tuple(batch['input_ids'].shape)} "
        f"n_masked={int(masked.sum())} preview={text[:240]!r}"
    )
