"""Semantic verifier heads for a partially visible DiffuMER canvas.

The module returns raw training logits only. Thresholding, aggregation into a
single verdict, and remasking belong to the inference policy/sampler layers.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from diffumer.data.schema import TARGET_BLOCKS

from .canvas import VerificationUnitBatch


EVIDENCE_MODALITIES: dict[str, str] = {
    "visual_evidence": "visual",
    "audio_evidence": "audio",
    "text_evidence": "text",
}
RELATION_LEFT_BLOCKS = (
    "visual_evidence",
    "audio_evidence",
    "text_evidence",
    "reasoning",
)
DISCREPANCY_BLOCK_PAIRS = (
    ("visual_evidence", "audio_evidence"),
    ("visual_evidence", "text_evidence"),
    ("audio_evidence", "text_evidence"),
)
_BLOCK_IDS = {
    block_name: block_index
    for block_index, block_name in enumerate(TARGET_BLOCKS, start=1)
}


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if values.ndim != 3 or tuple(mask.shape) != tuple(values.shape[:2]):
        raise ValueError("masked mean expects values [B, L, H] and mask [B, L].")
    weights = mask.to(device=values.device, dtype=values.dtype).unsqueeze(-1)
    denominator = weights.sum(dim=1).clamp_min(1.0)
    return (values * weights).sum(dim=1) / denominator


class _FusionClassifier(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(hidden_size * 4, intermediate_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(intermediate_size),
        )
        self.classifier = nn.Linear(intermediate_size, 3)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        features = torch.cat(
            (left, right, left * right, torch.abs(left - right)),
            dim=-1,
        )
        return self.classifier(self.encoder(features))


class DiffuMERVerifierHeads(nn.Module):
    """Produce token, semantic-unit, and cross-block verification logits.

    Output alignment:

    * ``quality``: ``[batch, canvas_length]`` token-retention logits.
    * ``grounding``: ``[num_evidence_units, 3]`` in the order of Evidence
      entries in ``verification_units.units``.
    * ``adequacy``: ``[num_reasoning_units, 3]`` in the order of Reasoning
      entries in ``verification_units.units``.
    * ``relation``: ``[batch, 4, 3]`` for visual-E/Y, audio-E/Y, text-E/Y,
      and R/Y respectively.
    * ``discrepancy``: ``[batch, 3, 3]`` for visual/audio, visual/text, and
      audio/text Evidence respectively.

    Class order is positive, negative, undetermined for every three-way head.
    In particular, relation uses compatible/conflicting/undetermined and
    discrepancy uses aligned/discrepant/undetermined.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        intermediate_size: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")
        if intermediate_size is None:
            intermediate_size = hidden_size
        if intermediate_size <= 0:
            raise ValueError("intermediate_size must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1).")

        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.dropout = float(dropout)
        self.config: dict[str, Any] = {
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "dropout": self.dropout,
        }

        self.canvas_norm = nn.LayerNorm(self.hidden_size)
        self.condition_norm = nn.LayerNorm(self.hidden_size)
        self.quality = nn.Linear(self.hidden_size, 1)
        self.grounding = _FusionClassifier(
            self.hidden_size,
            self.intermediate_size,
            self.dropout,
        )
        self.adequacy = _FusionClassifier(
            self.hidden_size,
            self.intermediate_size,
            self.dropout,
        )

        # Relation and discrepancy share a pair encoder but use distinct
        # classifiers because their labels have different semantics.
        self.relation_encoder = nn.Sequential(
            nn.Linear(self.hidden_size * 4, self.intermediate_size),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.LayerNorm(self.intermediate_size),
        )
        self.relation_classifier = nn.Linear(self.intermediate_size, 3)
        self.discrepancy_classifier = nn.Linear(self.intermediate_size, 3)

    @staticmethod
    def _pair_features(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (left, right, left * right, torch.abs(left - right)),
            dim=-1,
        )

    def _pool_units(
        self,
        canvas_hidden_states: torch.Tensor,
        verification_units: VerificationUnitBatch,
    ) -> torch.Tensor:
        unit_count = len(verification_units.units)
        if tuple(verification_units.token_mask.shape) != (
            unit_count,
            canvas_hidden_states.shape[1],
        ):
            raise ValueError(
                "verification unit mask must have shape [unit, canvas_length]."
            )
        if unit_count == 0:
            return canvas_hidden_states.new_empty((0, self.hidden_size))

        batch_indices = torch.tensor(
            [unit.batch_index for unit in verification_units.units],
            dtype=torch.long,
            device=canvas_hidden_states.device,
        )
        if torch.any(
            (batch_indices < 0) | (batch_indices >= canvas_hidden_states.shape[0])
        ):
            raise ValueError("verification unit has an invalid batch_index.")
        selected = canvas_hidden_states.index_select(0, batch_indices)
        mask = verification_units.token_mask.to(
            device=canvas_hidden_states.device,
            dtype=torch.bool,
        )
        return _masked_mean(selected, mask)

    def _visible_canvas_mask(
        self,
        verification_units: VerificationUnitBatch,
        *,
        batch_size: int,
        canvas_length: int,
        device: torch.device,
    ) -> torch.Tensor:
        visible = torch.zeros(
            (batch_size, canvas_length),
            dtype=torch.bool,
            device=device,
        )
        unit_mask = verification_units.token_mask.to(device=device, dtype=torch.bool)
        for unit_index, unit in enumerate(verification_units.units):
            visible[unit.batch_index] |= unit_mask[unit_index]
        return visible

    def _condition_context(
        self,
        condition_hidden_states: torch.Tensor,
        condition_attention_mask: torch.Tensor,
        modality_spans: Mapping[str, slice],
        *,
        batch_index: int,
        modality: str,
    ) -> torch.Tensor:
        span = modality_spans.get(modality)
        if span is None:
            return condition_hidden_states.new_zeros(self.hidden_size)
        start = 0 if span.start is None else int(span.start)
        stop = condition_hidden_states.shape[1] if span.stop is None else int(span.stop)
        if start < 0 or stop > condition_hidden_states.shape[1] or start >= stop:
            raise ValueError(f"Invalid condition span for modality {modality!r}.")

        # Condition spans include fixed start/end markers. Pool the AVT payload;
        # if a custom encoder supplies a shorter span, fall back to the span.
        payload_start, payload_stop = start + 1, stop - 1
        if payload_start >= payload_stop:
            payload_start, payload_stop = start, stop
        values = condition_hidden_states[
            batch_index : batch_index + 1,
            payload_start:payload_stop,
        ]
        mask = condition_attention_mask[
            batch_index : batch_index + 1,
            payload_start:payload_stop,
        ]
        return _masked_mean(values, mask)[0]

    def forward(
        self,
        canvas_hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor,
        block_ids: torch.Tensor,
        condition_hidden_states: torch.Tensor,
        condition_attention_mask: torch.Tensor,
        modality_spans: Mapping[str, slice],
        verification_units: VerificationUnitBatch,
    ) -> dict[str, torch.Tensor]:
        if canvas_hidden_states.ndim != 3:
            raise ValueError("canvas_hidden_states must have shape [B, L, H].")
        batch_size, canvas_length, hidden_size = canvas_hidden_states.shape
        if hidden_size != self.hidden_size:
            raise ValueError(
                f"Expected hidden size {self.hidden_size}, got {hidden_size}."
            )
        expected_canvas_shape = (batch_size, canvas_length)
        if tuple(attention_mask.shape) != expected_canvas_shape:
            raise ValueError("attention_mask must match [batch, canvas_length].")
        if tuple(block_ids.shape) != expected_canvas_shape:
            raise ValueError("block_ids must match [batch, canvas_length].")
        if (
            condition_hidden_states.ndim != 3
            or condition_hidden_states.shape[0] != batch_size
            or condition_hidden_states.shape[2] != self.hidden_size
        ):
            raise ValueError(
                "condition_hidden_states must have shape [B, condition_length, H]."
            )
        if tuple(condition_attention_mask.shape) != tuple(
            condition_hidden_states.shape[:2]
        ):
            raise ValueError(
                "condition_attention_mask must match [batch, condition_length]."
            )

        canvas_states = self.canvas_norm(canvas_hidden_states)
        condition_states = self.condition_norm(condition_hidden_states)
        attention_mask = attention_mask.to(
            device=canvas_states.device,
            dtype=torch.bool,
        )
        block_ids = block_ids.to(device=canvas_states.device)
        condition_attention_mask = condition_attention_mask.to(
            device=condition_states.device,
            dtype=torch.bool,
        )
        units = verification_units.to(canvas_states.device)
        unit_states = self._pool_units(canvas_states, units)
        visible_mask = self._visible_canvas_mask(
            units,
            batch_size=batch_size,
            canvas_length=canvas_length,
            device=canvas_states.device,
        ) & attention_mask

        quality_logits = self.quality(canvas_states).squeeze(-1)

        grounding_indices = [
            index
            for index, unit in enumerate(units.units)
            if unit.block_name in EVIDENCE_MODALITIES and unit.scope == "span"
        ]
        if grounding_indices:
            grounding_index_tensor = torch.tensor(
                grounding_indices,
                dtype=torch.long,
                device=canvas_states.device,
            )
            grounding_units = unit_states.index_select(0, grounding_index_tensor)
            grounding_contexts = torch.stack(
                [
                    self._condition_context(
                        condition_states,
                        condition_attention_mask,
                        modality_spans,
                        batch_index=units.units[index].batch_index,
                        modality=EVIDENCE_MODALITIES[
                            units.units[index].block_name
                        ],
                    )
                    for index in grounding_indices
                ]
            )
            grounding_logits = self.grounding(
                grounding_units,
                grounding_contexts,
            )
        else:
            grounding_logits = canvas_states.new_empty((0, 3))

        evidence_ids = torch.tensor(
            [_BLOCK_IDS[name] for name in EVIDENCE_MODALITIES],
            dtype=block_ids.dtype,
            device=block_ids.device,
        )
        evidence_mask = visible_mask & torch.isin(block_ids, evidence_ids)
        evidence_states = _masked_mean(canvas_states, evidence_mask)
        adequacy_indices = [
            index
            for index, unit in enumerate(units.units)
            if unit.block_name == "reasoning"
        ]
        if adequacy_indices:
            adequacy_index_tensor = torch.tensor(
                adequacy_indices,
                dtype=torch.long,
                device=canvas_states.device,
            )
            reasoning_states = unit_states.index_select(0, adequacy_index_tensor)
            adequacy_evidence = torch.stack(
                [
                    evidence_states[units.units[index].batch_index]
                    for index in adequacy_indices
                ]
            )
            adequacy_logits = self.adequacy(reasoning_states, adequacy_evidence)
        else:
            adequacy_logits = canvas_states.new_empty((0, 3))

        block_states = {
            block_name: _masked_mean(
                canvas_states,
                visible_mask & block_ids.eq(block_id),
            )
            for block_name, block_id in _BLOCK_IDS.items()
        }
        emotion_states = block_states["emotion"]
        relation_left = torch.stack(
            [block_states[name] for name in RELATION_LEFT_BLOCKS],
            dim=1,
        )
        relation_right = emotion_states.unsqueeze(1).expand_as(relation_left)
        relation_features = self.relation_encoder(
            self._pair_features(relation_left, relation_right)
        )
        relation_logits = self.relation_classifier(relation_features)

        discrepancy_left = torch.stack(
            [block_states[left] for left, _ in DISCREPANCY_BLOCK_PAIRS],
            dim=1,
        )
        discrepancy_right = torch.stack(
            [block_states[right] for _, right in DISCREPANCY_BLOCK_PAIRS],
            dim=1,
        )
        discrepancy_features = self.relation_encoder(
            self._pair_features(discrepancy_left, discrepancy_right)
        )
        discrepancy_logits = self.discrepancy_classifier(discrepancy_features)

        return {
            "quality": quality_logits,
            "grounding": grounding_logits,
            "adequacy": adequacy_logits,
            "relation": relation_logits,
            "discrepancy": discrepancy_logits,
        }


__all__ = [
    "DISCREPANCY_BLOCK_PAIRS",
    "DiffuMERVerifierHeads",
    "EVIDENCE_MODALITIES",
    "RELATION_LEFT_BLOCKS",
]
