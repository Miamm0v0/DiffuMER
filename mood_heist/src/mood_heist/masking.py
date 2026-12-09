"""Sample independent token masks or hide complete annotated slots."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .canvas import IGNORE_INDEX, Canvas


@dataclass(frozen=True)
class MaskingConfig:
    token: float = 1.0
    field: float = 0.0
    all_fields: float = 0.0
    min_probability: float = 0.001

    def __post_init__(self) -> None:
        weights = (self.token, self.field, self.all_fields)
        if any(not math.isfinite(value) or value < 0 for value in weights):
            raise ValueError("Masking weights must be finite and nonnegative.")
        if not math.isclose(sum(weights), 1.0):
            raise ValueError("Masking weights must add up to 1.")
        if not 0 < self.min_probability <= 1:
            raise ValueError("min_probability must be in (0, 1].")


@dataclass(frozen=True)
class Corruption:
    input_ids: torch.Tensor
    loss_mask: torch.Tensor
    token_probabilities: tuple[float | None, ...]
    strategies: tuple[str, ...]


def corrupt(
    canvas: Canvas,
    mask_token_id: int,
    config: MaskingConfig,
    *,
    structured: bool,
    generator: torch.Generator,
) -> Corruption:
    hidden = torch.zeros_like(canvas.editable_mask)
    supervised = canvas.labels.ne(IGNORE_INDEX)
    probabilities: list[float | None] = []
    strategies: list[str] = []
    for row, fields in enumerate(canvas.fields):
        choice = float(torch.rand((), generator=generator))
        if not structured or len(fields) < 2 or choice < config.token:
            noise = float(torch.rand((), generator=generator))
            probability = config.min_probability + (1.0 - config.min_probability) * noise
            draws = torch.rand(canvas.input_ids.shape[1], generator=generator)
            hidden[row] = supervised[row] & draws.to(hidden.device).lt(probability)
            probabilities.append(probability)
            strategies.append("token")
        elif choice < config.token + config.field:
            field = int(torch.randint(len(fields), (), generator=generator))
            hidden[row] = canvas.field_ids[row].eq(field)
            probabilities.append(None)
            strategies.append("field")
        else:
            hidden[row] = canvas.editable_mask[row]
            probabilities.append(None)
            strategies.append("all_fields")

    return Corruption(
        input_ids=canvas.input_ids.masked_fill(hidden, mask_token_id),
        loss_mask=hidden & supervised,
        token_probabilities=tuple(probabilities),
        strategies=tuple(strategies),
    )
