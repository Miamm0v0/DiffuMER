"""Convert verifier logits into policy-facing, canvas-local metrics.

This module performs no thresholding and never mutates a canvas. It preserves
unassessable semantic results as ``None`` so policy code can distinguish them
from low error probabilities.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

from diffumer.model.canvas import VerificationUnit, VerificationUnitBatch
from diffumer.model.verifier_heads import (
    DISCREPANCY_BLOCK_PAIRS,
    EVIDENCE_MODALITIES,
    RELATION_LEFT_BLOCKS,
)


@dataclass(frozen=True, slots=True)
class Metrics:
    """Independent revision metrics; ``None`` means not assessable."""

    u: float | None = None
    g: float | None = None
    i: float | None = None
    d: float | None = None
    c: float | None = None


@dataclass(frozen=True, slots=True)
class RevisionCandidate:
    """One verification unit and the metrics a policy may inspect."""

    unit_index: int
    unit: VerificationUnit
    metrics: Metrics
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Converted candidates plus block-level Reasoning adequacy.

    ``overall_reasoning_inadequacy`` is indexed by batch item. It is kept
    separate from local Reasoning-unit metrics so an Evidence policy can use
    the combined "discrepant and explanation-inadequate" condition without
    losing the local unit that should be revised.
    """

    candidates: tuple[RevisionCandidate, ...]
    overall_reasoning_inadequacy: tuple[float | None, ...]


def _require_logits(
    scores: Mapping[str, torch.Tensor],
    name: str,
    shape: tuple[int, ...],
) -> torch.Tensor:
    value = scores.get(name)
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"Verifier scores must contain tensor {name!r}.")
    if tuple(value.shape) != shape:
        raise ValueError(
            f"Verifier {name} logits must have shape {shape}, got "
            f"{tuple(value.shape)}."
        )
    if not value.is_floating_point():
        raise TypeError(f"Verifier {name} logits must be floating point.")
    return value


def _probabilities(logits: torch.Tensor) -> torch.Tensor:
    probabilities = logits.detach().float().softmax(dim=-1)
    if torch.any(~torch.isfinite(probabilities)):
        raise ValueError("Verifier logits produced non-finite probabilities.")
    return probabilities


def _negative_probability(
    probabilities: torch.Tensor,
    *,
    assessable: bool,
) -> float | None:
    """Read class 1 unless the unit is invalid or predicts undetermined."""
    if not assessable:
        return None
    if probabilities.ndim != 1 or probabilities.shape[0] != 3:
        raise ValueError("Semantic probabilities must contain three classes.")
    if int(probabilities.argmax().item()) == 2:
        return None
    return float(probabilities[1].item())


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def convert_verifier_outputs(
    scores: Mapping[str, torch.Tensor],
    verification_units: VerificationUnitBatch,
) -> VerificationResult:
    """Convert raw head logits into metrics aligned with verification units.

    Quality uncertainty is the mean ``1 - sigmoid(quality)`` over the unit's
    visible token mask. Grounding and adequacy class 1 represent contradicted
    and inadequate. Relation and discrepancy class 1 represent conflicting
    and discrepant. Class 2 (undetermined), unfinished units, and relationships
    whose two sides are not assessable produce ``None`` rather than an error
    score.

    Every verification unit becomes a candidate. Selection thresholds belong
    to :mod:`diffumer.inference.policy`, so a missing semantic metric never
    suppresses a unit with high token uncertainty here.
    """
    quality = scores.get("quality")
    if not isinstance(quality, torch.Tensor) or quality.ndim != 2:
        raise ValueError("Verifier quality logits must have shape [batch, canvas].")
    if not quality.is_floating_point():
        raise TypeError("Verifier quality logits must be floating point.")
    batch_size, canvas_length = quality.shape
    unit_count = len(verification_units.units)
    if tuple(verification_units.token_mask.shape) != (unit_count, canvas_length):
        raise ValueError(
            "verification_units.token_mask must have shape [unit, canvas]."
        )
    if any(
        unit.batch_index < 0 or unit.batch_index >= batch_size
        for unit in verification_units.units
    ):
        raise ValueError("A verification unit has an invalid batch_index.")

    evidence_unit_indices = [
        index
        for index, unit in enumerate(verification_units.units)
        if unit.block_name in EVIDENCE_MODALITIES and unit.scope == "span"
    ]
    reasoning_unit_indices = [
        index
        for index, unit in enumerate(verification_units.units)
        if unit.block_name == "reasoning"
    ]
    grounding = _require_logits(
        scores,
        "grounding",
        (len(evidence_unit_indices), 3),
    )
    adequacy = _require_logits(
        scores,
        "adequacy",
        (len(reasoning_unit_indices), 3),
    )
    relation = _require_logits(
        scores,
        "relation",
        (batch_size, len(RELATION_LEFT_BLOCKS), 3),
    )
    discrepancy = _require_logits(
        scores,
        "discrepancy",
        (batch_size, len(DISCREPANCY_BLOCK_PAIRS), 3),
    )

    quality_probabilities = quality.detach().float().sigmoid()
    if torch.any(~torch.isfinite(quality_probabilities)):
        raise ValueError("Verifier quality logits produced non-finite probabilities.")
    grounding_probabilities = _probabilities(grounding)
    adequacy_probabilities = _probabilities(adequacy)
    relation_probabilities = _probabilities(relation)
    discrepancy_probabilities = _probabilities(discrepancy)

    grounding_rows = {
        unit_index: row_index
        for row_index, unit_index in enumerate(evidence_unit_indices)
    }
    adequacy_rows = {
        unit_index: row_index
        for row_index, unit_index in enumerate(reasoning_unit_indices)
    }
    block_assessable: dict[tuple[int, str], bool] = {}
    for batch_index in range(batch_size):
        for block_name in (*EVIDENCE_MODALITIES, "reasoning", "emotion"):
            block_assessable[(batch_index, block_name)] = any(
                unit.batch_index == batch_index
                and unit.block_name == block_name
                and unit.assessable
                and (
                    block_name not in {"reasoning", "emotion"}
                    or unit.scope == "block"
                )
                for unit in verification_units.units
            )

    discrepancy_by_evidence: dict[tuple[int, str], list[tuple[int, float]]] = {}
    for batch_index in range(batch_size):
        for pair_index, (left_block, right_block) in enumerate(
            DISCREPANCY_BLOCK_PAIRS
        ):
            assessable = (
                block_assessable[(batch_index, left_block)]
                and block_assessable[(batch_index, right_block)]
            )
            value = _negative_probability(
                discrepancy_probabilities[batch_index, pair_index],
                assessable=assessable,
            )
            if value is None:
                continue
            discrepancy_by_evidence.setdefault(
                (batch_index, left_block), []
            ).append((pair_index, value))
            discrepancy_by_evidence.setdefault(
                (batch_index, right_block), []
            ).append((pair_index, value))

    emotion_conflicts: list[float | None] = []
    relation_rows_used: list[tuple[int, ...]] = []
    for batch_index in range(batch_size):
        conflicts: list[float] = []
        rows: list[int] = []
        emotion_assessable = block_assessable[(batch_index, "emotion")]
        for relation_index, left_block in enumerate(RELATION_LEFT_BLOCKS):
            value = _negative_probability(
                relation_probabilities[batch_index, relation_index],
                assessable=(
                    emotion_assessable
                    and block_assessable[(batch_index, left_block)]
                ),
            )
            if value is not None:
                conflicts.append(value)
                rows.append(relation_index)
        emotion_conflicts.append(_mean(conflicts))
        relation_rows_used.append(tuple(rows))

    grounding_values: dict[int, float | None] = {}
    for unit_index, row_index in grounding_rows.items():
        grounding_values[unit_index] = _negative_probability(
            grounding_probabilities[row_index],
            assessable=verification_units.units[unit_index].assessable,
        )

    adequacy_values: dict[int, float | None] = {}
    for unit_index, row_index in adequacy_rows.items():
        adequacy_values[unit_index] = _negative_probability(
            adequacy_probabilities[row_index],
            assessable=verification_units.units[unit_index].assessable,
        )

    overall_reasoning_inadequacy: list[float | None] = [None] * batch_size
    for unit_index, value in adequacy_values.items():
        unit = verification_units.units[unit_index]
        if unit.scope == "block":
            overall_reasoning_inadequacy[unit.batch_index] = value

    unit_mask = verification_units.token_mask.to(
        device=quality_probabilities.device,
        dtype=torch.bool,
    )
    candidates: list[RevisionCandidate] = []
    for unit_index, unit in enumerate(verification_units.units):
        token_mask = unit_mask[unit_index]
        token_quality = quality_probabilities[unit.batch_index, token_mask]
        uncertainty = (
            float((1.0 - token_quality).mean().item())
            if token_quality.numel() > 0
            else None
        )

        grounding_value = grounding_values.get(unit_index)
        adequacy_value = adequacy_values.get(unit_index)
        discrepancy_rows = discrepancy_by_evidence.get(
            (unit.batch_index, unit.block_name),
            [],
        )
        discrepancy_value = _mean([value for _, value in discrepancy_rows])
        conflict_value = (
            emotion_conflicts[unit.batch_index]
            if unit.block_name == "emotion"
            else None
        )

        details: dict[str, Any] = {
            "assessable": unit.assessable,
            "quality_token_count": int(token_quality.numel()),
        }
        if unit_index in grounding_rows:
            details["grounding_row"] = grounding_rows[unit_index]
        if unit_index in adequacy_rows:
            details["adequacy_row"] = adequacy_rows[unit_index]
        if discrepancy_rows:
            details["discrepancy_rows"] = tuple(
                row_index for row_index, _ in discrepancy_rows
            )
        if unit.block_name == "emotion":
            details["relation_rows"] = relation_rows_used[unit.batch_index]

        candidates.append(
            RevisionCandidate(
                unit_index=unit_index,
                unit=unit,
                metrics=Metrics(
                    u=uncertainty,
                    g=grounding_value,
                    i=adequacy_value,
                    d=discrepancy_value,
                    c=conflict_value,
                ),
                details=details,
            )
        )

    return VerificationResult(
        candidates=tuple(candidates),
        overall_reasoning_inadequacy=tuple(overall_reasoning_inadequacy),
    )


def evaluate(
    *,
    canvas: Any,
    output: Any,
) -> VerificationResult:
    """Convert one ``verify_canvas`` output into policy-facing candidates."""
    input_ids = getattr(canvas, "input_ids", None)
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
        raise TypeError("canvas must provide two-dimensional input_ids.")
    scores = getattr(output, "verification_scores", None)
    if not isinstance(scores, Mapping):
        raise TypeError("verify_canvas output must contain a score mapping.")
    units = getattr(output, "verification_units", None)
    if not isinstance(units, VerificationUnitBatch):
        raise TypeError("verify_canvas output must contain verification_units.")
    if units.token_mask.shape[1] != input_ids.shape[1]:
        raise ValueError("Verification units do not align with the canvas.")
    return convert_verifier_outputs(scores, units)


__all__ = [
    "Metrics",
    "RevisionCandidate",
    "VerificationResult",
    "convert_verifier_outputs",
    "evaluate",
]
