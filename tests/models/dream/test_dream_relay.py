"""CPU tests for Dream SFT, BPTT, relay carry, and predictor accounting."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn


def tiny_config(**overrides):
    from dream import DreamConfig

    kwargs = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
        "mask_token_id": 63,
        "pad_token_id": 62,
        "bos_token_id": 62,
        "eos_token_id": 62,
        "use_cache": False,
    }
    kwargs.update(overrides)
    return DreamConfig(**kwargs)


class _Tokenizer:
    mask_token_id = 63
    mask_token = "<mask>"

    def batch_decode(self, ids, skip_special_tokens=True):
        return ["decoded" for _ in range(ids.shape[0])]

    def decode(self, ids, skip_special_tokens=True):
        return "decoded"


def _relay_batch(batch_size=2, seq_len=8):
    input_ids = torch.randint(0, 62, (batch_size, seq_len))
    input_ids[:, seq_len // 2 :] = 63
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones(
            batch_size,
            seq_len,
            dtype=torch.bool,
        ),
        "target_ids": torch.randint(0, 62, (batch_size, seq_len)),
    }


def test_relay_forward_and_bptt_gradient():
    from dream import DreamRelayBPTTLoss, DreamRelayModel

    torch.manual_seed(0)
    model = DreamRelayModel(
        tiny_config(),
        use_relay=True,
        relay_layer=-1,
    )
    model.train()
    batch = _relay_batch()
    loss_fn = DreamRelayBPTTLoss(
        model=model,
        tokenizer=_Tokenizer(),
        num_steps=2,
        stop_grad_h_s=False,
    )
    loss_fn.mask_token_id_tensor = torch.tensor(63)
    result = loss_fn.loss_fn(batch)
    result["loss"].backward()

    assert torch.isfinite(result["loss"])
    assert model.relay_layer_norm.weight.grad is not None
    assert model.relay_layer_norm.weight.grad.abs().sum() > 0

    with torch.no_grad():
        positions = torch.arange(8).unsqueeze(0).expand(2, -1)
        logits, h_s = model(
            batch["input_ids"],
            batch["attention_mask"],
            positions,
            h_t=torch.zeros(2, 8, 32),
        )
    assert logits.shape == (2, 8, 64)
    assert h_s.shape == (2, 8, 32)


def test_relay_disabled_matches_vanilla():
    from dream import DreamRelayModel, DreamXLMModel

    torch.manual_seed(0)
    config = tiny_config()
    vanilla = DreamXLMModel(config)
    relay = DreamRelayModel(config, use_relay=False)
    relay.load_state_dict(vanilla.state_dict(), strict=True)
    input_ids = torch.randint(0, 62, (2, 8))
    with torch.no_grad():
        assert torch.equal(vanilla(input_ids), relay(input_ids))


def test_force_flash_attn_flag_is_exposed_to_predictor():
    from dream import DreamRelayModel, DreamXLMModel

    config = tiny_config()
    assert DreamXLMModel(config).force_flash_attn is False
    assert DreamXLMModel(config, force_flash_attn=True).force_flash_attn is True
    assert (
        DreamRelayModel(
            config,
            use_relay=True,
            force_flash_attn=True,
        ).force_flash_attn
        is True
    )


def test_relay_zero_init_is_noop_with_nonzero_carry():
    from dream import DreamRelayModel, DreamXLMModel

    torch.manual_seed(0)
    config = tiny_config()
    vanilla = DreamXLMModel(config).eval()
    relay = DreamRelayModel(config, use_relay=True).eval()
    relay.load_state_dict(vanilla.state_dict(), strict=False)
    input_ids = torch.randint(0, 62, (2, 8))
    input_ids[:, 4:] = config.mask_token_id
    carry = torch.randn(2, 8, config.hidden_size)
    with torch.no_grad():
        expected = vanilla(input_ids)
        actual, _ = relay(input_ids, h_t=carry)
    assert torch.equal(expected, actual)


def test_sft_loss_uses_next_token_alignment():
    from dream.loss_dream import DreamSFTLoss

    class AlignedToyModel:
        def __call__(
            self,
            input_ids,
            attention_mask,
            positions,
            h_t=None,
        ):
            logits = torch.full((*input_ids.shape, 5), -20.0)
            logits[:, 0, 1] = 20.0
            logits[:, 1, 2] = 20.0
            return logits

    loss_fn = DreamSFTLoss(
        model=AlignedToyModel(),
        tokenizer=SimpleNamespace(mask_token_id=4),
        use_time_weighting=False,
    )
    loss_fn.mask_token_id_tensor = torch.tensor(4)
    result = loss_fn.loss_fn(
        {
            "input_ids": torch.tensor([[0, 4, 4, 0]]),
            "attention_mask": torch.ones(1, 4, dtype=torch.bool),
            "target_ids": torch.tensor([[0, 1, 2, 0]]),
        }
    )
    assert result["loss"] < 1e-6


def test_bptt_does_not_teacher_force_ignore_index():
    from dream import DreamRelayBPTTLoss, DreamRelayModel

    model = DreamRelayModel(tiny_config(), use_relay=True)
    batch = _relay_batch()
    batch["target_ids"][:, -2:] = -100
    loss_fn = DreamRelayBPTTLoss(
        model=model,
        tokenizer=_Tokenizer(),
        num_steps=2,
    )
    loss_fn.mask_token_id_tensor = torch.tensor(63)
    result = loss_fn.loss_fn(batch)
    assert torch.isfinite(result["loss"])


class _CarryOnlyModel(nn.Module):
    """Expose a parameter only through h_s to test the BPTT cut."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=3)
        self.source = nn.Parameter(torch.tensor(1.0))
        self.receiver = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        input_ids,
        attention_mask,
        positions,
        h_t=None,
    ):
        logits = h_t * self.receiver
        template = torch.zeros(
            *input_ids.shape,
            3,
            device=input_ids.device,
        )
        # After Dream's shift, raw position 1 predicts masked position 2.
        template[:, 1, 2] = 4.0
        return logits, template * self.source


@pytest.mark.parametrize(
    ("stop_grad", "expect_source_grad"),
    [(False, True), (True, False)],
)
def test_stop_grad_h_s_is_the_only_bptt_cut(
    stop_grad,
    expect_source_grad,
):
    from dream.loss_dream import DreamRelayBPTTLoss

    model = _CarryOnlyModel()
    loss_fn = DreamRelayBPTTLoss(
        model=model,
        tokenizer=SimpleNamespace(mask_token_id=3),
        num_steps=2,
        stop_grad_h_s=stop_grad,
        threshold=0.85,
    )
    loss_fn.mask_token_id_tensor = torch.tensor(3)
    result = loss_fn.loss_fn(
        {
            "input_ids": torch.tensor([[0, 3, 3]]),
            "attention_mask": torch.ones(1, 3, dtype=torch.bool),
            "target_ids": torch.tensor([[0, 1, 2]]),
        }
    )
    result["loss"].backward()
    has_source_grad = (
        model.source.grad is not None
        and bool(model.source.grad.abs().sum() > 0)
    )
    assert has_source_grad is expect_source_grad


def test_predictor_carries_h_and_reports_per_sample_nfe():
    from dream.predictor_dream import DreamPredictor
    from mlm.predictor_mlm import LogitsShiftBy1

    class PredictorToyModel(nn.Module):
        force_flash_attn = False

        def forward(
            self,
            input_ids,
            attention_mask,
            positions,
            h_t=None,
        ):
            logits = torch.zeros(*input_ids.shape, 64)
            logits[..., 1] = 10.0
            h_s = torch.ones(*input_ids.shape, 2, requires_grad=True)
            return logits, h_s

    predictor = DreamPredictor(
        max_steps=2,
        max_new_tokens=2,
        block_size=2,
        tokenizer=_Tokenizer(),
        model=PredictorToyModel(),
        temperature=0.0,
        confidence="top_prob",
        confidence_temperature=0.0,
        logits_hook=LogitsShiftBy1(),
        with_relay=True,
    )
    predictions = predictor.predict(
        {
            "input_ids": torch.tensor([[5], [6]]),
            "attention_mask": torch.ones(2, 1, dtype=torch.bool),
        }
    )
    assert predictions["nfe"] == [2, 2]
    assert predictions["steps_taken"] == predictions["nfe"]
    assert predictions["mean_nfe"] == 2.0


def test_predictor_absolute_confidence_threshold_with_argmax_fallback():
    from dream.predictor_dream import DreamPredictor

    predictor = DreamPredictor(
        max_steps=4,
        max_new_tokens=4,
        block_size=4,
        tokenizer=_Tokenizer(),
        temperature=0.0,
        confidence="top_prob",
        threshold=0.85,
        confidence_temperature=0.0,
    )
    allowed = torch.tensor(
        [
            [True, True, True, False],
            [True, True, False, False],
            [False, False, False, False],
        ]
    )
    score = torch.tensor(
        [
            [0.90, 0.86, 0.40, float("-inf")],
            [0.80, 0.70, float("-inf"), float("-inf")],
            [float("-inf")] * 4,
        ]
    )

    selected = predictor._select_above_confidence_threshold(score, allowed)

    assert torch.equal(
        selected,
        torch.tensor(
            [
                [True, True, False, False],
                [True, False, False, False],
                [False, False, False, False],
            ]
        ),
    )
