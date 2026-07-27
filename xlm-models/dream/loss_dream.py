"""Dream SFT and RELAY BPTT losses with next-token logit alignment."""

from typing import Any, Dict, Optional, cast

import torch
import torch.nn.functional as F

from xlm.datamodule import Tokenizer
from xlm.harness import Harness, LossFunction
from xlm.utils.nn import masked_mean

MLMBatch = Dict[str, Any]
MLMLossDict = Dict[str, Any]


def align_dream_logits(logits: torch.Tensor) -> torch.Tensor:
    """Align Dream's AR-converted logits with the tokens they predict.

    Dream backbone position ``i - 1`` predicts token ``i``. Position zero has
    no predecessor, so it keeps the first backbone logit just like the
    inference-time ``LogitsShiftBy1`` hook.
    """

    return torch.cat([logits[:, :1], logits[:, :-1]], dim=1)


class DreamSFTLoss(LossFunction[MLMBatch, MLMLossDict]):
    """Masked answer-span CE with Dream's one-position logit shift."""

    def __init__(
        self,
        model: Optional[Any] = None,
        tokenizer: Optional[Tokenizer] = None,
        use_time_weighting: bool = True,
        min_t: float = 1e-3,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.use_time_weighting = bool(use_time_weighting)
        self.min_t = float(min_t)
        self.mask_token_id_tensor = None

    def configure(self, pl_module: Harness) -> None:
        self.mask_token_id_tensor = torch.tensor(
            self.tokenizer.mask_token_id,
            dtype=torch.long,
            device=pl_module.device,
        )

    def __call__(
        self,
        batch: MLMBatch,
        batch_idx: Optional[int] = None,
        dataloader_idx: Optional[int] = None,
        dataloader_name: Optional[str] = None,
    ) -> MLMLossDict:
        return self.loss_fn(batch, batch_idx, dataloader_idx, dataloader_name)

    def _forward_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        positions: torch.Tensor,
        h_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = self.model(input_ids, attention_mask, positions, h_t=h_t)
        logits = out[0] if isinstance(out, tuple) else out
        return align_dream_logits(logits)

    def loss_fn(
        self,
        batch: MLMBatch,
        batch_idx: Optional[int] = None,
        dataloader_idx: Optional[int] = None,
        dataloader_name: Optional[str] = None,
    ) -> MLMLossDict:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"].to(dtype=torch.bool)
        targets = batch["target_ids"]
        assert targets is not None

        positions = (attention_mask.long().cumsum(dim=1) - 1).clamp(min=0)
        positions = positions * attention_mask.long()

        logits = self._forward_logits(input_ids, attention_mask, positions)
        masked = (
            (input_ids == self.mask_token_id_tensor)
            & attention_mask
            & targets.ne(-100)
        )
        if not masked.any():
            return {"loss": logits.sum() * 0.0}

        aligned_targets = targets.clone()
        aligned_targets[~masked] = -100
        ce = F.cross_entropy(
            logits.transpose(1, 2),
            aligned_targets,
            reduction="none",
            ignore_index=-100,
        )
        if self.use_time_weighting:
            answer_mask = batch.get("answer_mask")
            if answer_mask is not None:
                denom = (
                    answer_mask.to(dtype=torch.bool)
                    .logical_and(targets.ne(-100))
                    .sum(dim=-1)
                    .clamp(min=1)
                )
            else:
                denom = attention_mask.logical_and(targets.ne(-100)).sum(
                    dim=-1
                )
                denom = denom.clamp(min=1)
            t = (
                masked.sum(dim=-1).to(dtype=ce.dtype)
                / denom.to(dtype=ce.dtype)
            ).clamp(min=self.min_t)
            ce = ce * (1.0 / t).unsqueeze(-1)

        loss = masked_mean(ce.flatten(), masked.flatten(), dim=-1)
        return {"loss": loss + 0.0 * logits.sum()}


class DreamRelayBPTTLoss(DreamSFTLoss):
    """K-step on-policy rollout loss with optional relay stop-gradient."""

    def __init__(
        self,
        model: Optional[Any] = None,
        tokenizer: Optional[Tokenizer] = None,
        use_time_weighting: bool = False,
        min_t: float = 1e-3,
        num_steps: int = 2,
        stop_grad_h_s: bool = False,
        threshold: float = 0.85,
    ):
        super().__init__(
            model=model,
            tokenizer=tokenizer,
            use_time_weighting=use_time_weighting,
            min_t=min_t,
        )
        self.num_steps = int(num_steps)
        self.stop_grad_h_s = bool(stop_grad_h_s)
        self.threshold = float(threshold)

    def _compute_ce(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        masked: torch.Tensor,
    ) -> torch.Tensor:
        aligned_targets = targets.clone()
        aligned_targets[~masked] = -100
        if not masked.any():
            return logits.sum() * 0.0
        ce = F.cross_entropy(
            logits.transpose(1, 2),
            aligned_targets,
            reduction="none",
            ignore_index=-100,
        )
        return masked_mean(ce.flatten(), masked.flatten(), dim=-1)

    @torch.no_grad()
    def _select_unmask(
        self,
        logits: torch.Tensor,
        masked: torch.Tensor,
    ) -> torch.Tensor:
        probs = torch.softmax(logits, dim=-1)
        confidence = probs.max(dim=-1).values
        confidence = torch.where(
            masked,
            confidence,
            torch.full_like(confidence, float("-inf")),
        )
        unmask = (confidence > self.threshold) & masked

        has_mask = masked.any(dim=-1)
        if has_mask.any():
            argmax_pos = confidence.argmax(dim=-1)
            batch_idx = torch.arange(logits.shape[0], device=logits.device)
            unmask[batch_idx[has_mask], argmax_pos[has_mask]] = True
            unmask = unmask & masked
        return unmask

    def _forward_relay(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        positions: torch.Tensor,
        h_t: Optional[torch.Tensor],
    ):
        model = cast(Any, self.model)
        out = model(input_ids, attention_mask, positions, h_t=h_t)
        if isinstance(out, tuple):
            return align_dream_logits(out[0]), out[1]
        return align_dream_logits(out), None

    def loss_fn(
        self,
        batch: MLMBatch,
        batch_idx: Optional[int] = None,
        dataloader_idx: Optional[int] = None,
        dataloader_name: Optional[str] = None,
    ) -> MLMLossDict:
        x = batch["input_ids"].clone()
        attention_mask = batch["attention_mask"].to(dtype=torch.bool)
        targets = batch["target_ids"]
        assert targets is not None

        positions = (attention_mask.long().cumsum(dim=1) - 1).clamp(min=0)
        positions = positions * attention_mask.long()

        config = cast(Any, self.model).config
        d_model = int(getattr(config, "hidden_size"))
        h = torch.zeros(
            x.shape[0],
            x.shape[1],
            d_model,
            device=x.device,
            dtype=torch.float32,
        )
        valid_target = targets.ne(-100)

        loss_terms = []
        for _step in range(self.num_steps):
            masked = (
                (x == self.mask_token_id_tensor)
                & attention_mask
                & valid_target
            )
            logits, h_s = self._forward_relay(
                x,
                attention_mask,
                positions,
                h_t=h,
            )
            loss_terms.append(
                self._compute_ce(logits, targets, masked)
                + 0.0 * logits.sum()
            )

            unmask = self._select_unmask(logits.detach(), masked)
            x = x.clone()
            x[unmask] = targets[unmask]

            if h_s is not None:
                h = h_s.detach() if self.stop_grad_h_s else h_s

        return {"loss": torch.stack(loss_terms).mean()}
