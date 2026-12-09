"""Denoising loss for random-token and structured corruption."""

import torch
import torch.nn.functional as F

from .canvas import IGNORE_INDEX, Canvas
from .masking import Corruption


def denoising_losses(logits: torch.Tensor, canvas: Canvas, damage: Corruption) -> torch.Tensor:
    """Return one loss per sample so the trainer can weight variable batch sizes."""
    if logits.ndim != 3 or logits.shape[:2] != canvas.input_ids.shape:
        raise ValueError("Logits must align with the canvas token positions.")

    losses = []
    for row, probability in enumerate(damage.token_probabilities):
        selected = damage.loss_mask[row]
        if not bool(selected.any()):
            losses.append(logits[row, :0].float().sum())
            continue
        costs = F.cross_entropy(
            logits[row, selected].float(),
            canvas.labels[row, selected],
            reduction="none",
        )
        if probability is not None:
            total = canvas.labels[row].ne(IGNORE_INDEX).sum()
            losses.append(costs.sum() / (total * probability))
        else:
            fields = canvas.field_ids[row, selected]
            field_means = [costs[fields.eq(index)].mean() for index in fields.unique()]
            losses.append(torch.stack(field_means).mean())
    return torch.stack(losses)
