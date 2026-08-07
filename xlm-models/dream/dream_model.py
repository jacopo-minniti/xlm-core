"""Dream backbone adapters, including the optional RELAY carry channel."""

from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn

from xlm.backbones.dream.modeling_dream import DreamModelCore

from .configuration_dream import DreamConfig


class DreamModel(DreamModelCore):
    """Dream decoder — a pure forward-pass model (input_ids -> logits)."""

    config_class = DreamConfig


class DreamXLMModel(DreamModel):
    """Same weights as ``DreamModel``; ``forward`` matches the MLM predictor protocol.

    Accepts 2D ``attention_mask``, converts to 4D for Dream attention, and returns
    logits only (no ``MaskedLMOutput``). HF checkpoints load without key prefixing.
    """

    def __init__(
        self,
        config: DreamConfig,
        force_flash_attn: bool = False,
    ):
        super().__init__(config=config)
        # DreamPredictor omits an all-true padding mask when this is enabled.
        # That lets SDPA select its Flash Attention kernel for batch-size-one
        # generation without changing bidirectional attention semantics.
        self.force_flash_attn = bool(force_flash_attn)

    def forward(
        self,
        x_t: Tensor,
        attention_mask: Optional[Tensor] = None,
        positions: Optional[Tensor] = None,
        h_t: Optional[Tensor] = None,
    ) -> Tensor:
        del h_t  # vanilla path ignores carry
        attn_mask_4d = self._expand_attention_mask(attention_mask)
        output = super().forward(
            input_ids=x_t,
            attention_mask=attn_mask_4d,
            position_ids=positions,
        )
        return output.logits

    @staticmethod
    def _expand_attention_mask(
        attention_mask: Optional[Tensor],
    ) -> Optional[Tensor]:
        if attention_mask is None:
            return None
        return torch.logical_and(
            attention_mask.unsqueeze(1).unsqueeze(-2),
            attention_mask.unsqueeze(1).unsqueeze(-1),
        )

    @property
    def d_model(self) -> int:
        return int(self.config.hidden_size)


class DreamRelayModel(DreamXLMModel):
    """Dream adapter with optional RELAY carry injection and readout.

    ``h_t`` is normalized and added only at current mask-token positions via
    an embedding forward hook. The adapter starts as an exact no-op because
    the LayerNorm scale is zero initialized. ``h_s`` is captured after the
    selected decoder layer and before the final backbone RMSNorm.
    """

    def __init__(
        self,
        config: DreamConfig,
        use_relay: bool = False,
        relay_layer: int = -1,
        **kwargs,
    ):
        super().__init__(config=config, **kwargs)
        self.use_relay = bool(use_relay)
        n_layers = int(self.config.num_hidden_layers)
        self.relay_layer = int(relay_layer) % n_layers
        if self.use_relay:
            self.relay_layer_norm = nn.LayerNorm(
                int(self.config.hidden_size),
                eps=float(self.config.rms_norm_eps),
            )
            nn.init.zeros_(self.relay_layer_norm.weight)

    def forward(
        self,
        x_t: Tensor,
        attention_mask: Optional[Tensor] = None,
        positions: Optional[Tensor] = None,
        h_t: Optional[Tensor] = None,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        if not self.use_relay:
            return super().forward(x_t, attention_mask, positions)

        captured: dict[str, Tensor] = {}
        handles = []

        if h_t is not None:
            mask_id = int(self.config.mask_token_id)

            def _embed_hook(_module, inp, out):
                ids = inp[0]
                delta = self.relay_layer_norm(
                    h_t.to(device=out.device, dtype=out.dtype)
                )
                guard = (ids == mask_id).unsqueeze(-1)
                return torch.where(guard, out + delta, out)

            handles.append(
                self.model.embed_tokens.register_forward_hook(_embed_hook)
            )

        def _hs_hook(_module, _inp, out):
            captured["h_s"] = out[0] if isinstance(out, tuple) else out

        handles.append(
            self.model.layers[self.relay_layer].register_forward_hook(_hs_hook)
        )
        try:
            output = DreamModel.forward(
                self,
                input_ids=x_t,
                attention_mask=self._expand_attention_mask(attention_mask),
                position_ids=positions,
            )
        finally:
            for handle in handles:
                handle.remove()

        h_s = captured.get("h_s")
        if h_s is None:
            raise RuntimeError(
                f"Failed to capture h_s from relay_layer={self.relay_layer}"
            )
        return output.logits, h_s
