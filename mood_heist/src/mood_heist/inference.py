"""Confidence-based decoding on a fixed field canvas."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .canvas import CanvasBuilder
from .model import MoodHeistModel


@torch.inference_mode()
def generate(
    model: MoodHeistModel,
    builder: CanvasBuilder,
    samples: Sequence[Mapping[str, Any]],
    *,
    steps: int,
) -> list[dict[str, str]]:
    if steps < 1:
        raise ValueError("The decoding step count must be positive.")
    model.eval()
    canvas = builder.inference(samples, model.device)
    input_ids = canvas.input_ids.clone()
    editable = canvas.editable_mask.clone()
    conditions = model.encode_conditions(samples)
    terminal_token = builder.eos_token_id
    reserved = set(model.tokenizer.all_special_ids)
    reserved.update({builder.mask_token_id, builder.pad_token_id})
    reserved.discard(terminal_token)
    vocabulary = sorted(set(model.tokenizer.get_vocab().values()) - reserved)
    candidate_ids = None
    field_positions = [
        [torch.where(canvas.field_ids[row].eq(field))[0] for field in range(len(names))]
        for row, names in enumerate(canvas.fields)
    ]

    for step in range(steps):
        pending = editable & input_ids.eq(builder.mask_token_id)
        if not pending.any():
            break
        logits = model(input_ids, canvas.attention_mask, conditions)
        if logits.ndim != 3 or logits.shape[:2] != input_ids.shape:
            raise ValueError("The model returned logits outside the canvas.")
        if candidate_ids is None:
            candidates = [token_id for token_id in vocabulary if 0 <= token_id < logits.size(-1)]
            if terminal_token not in candidates:
                raise ValueError("The model vocabulary does not contain the field end token.")
            candidate_ids = torch.tensor(candidates, dtype=torch.long, device=logits.device)
        rounds_left = steps - step
        for row, slots in enumerate(field_positions):
            positions = torch.where(pending[row])[0]
            if not positions.numel():
                continue
            scores = logits[row, positions[:, None], candidate_ids[None, :]].float()
            best_scores, columns = scores.max(dim=-1)
            confidence = best_scores - torch.logsumexp(scores, dim=-1)
            if not torch.isfinite(confidence).all():
                raise ValueError(f"Non-finite token confidence at step {step + 1}, row {row}.")
            budget = (positions.numel() + rounds_left - 1) // rounds_left
            chosen = torch.argsort(confidence, descending=True, stable=True)[:budget]
            input_ids[row, positions[chosen]] = candidate_ids[columns[chosen]]

            # The end token finalizes only its own field. Its tail stays masked,
            # matching the tail present during training.
            for slot in slots:
                ends = torch.where(input_ids[row, slot].eq(terminal_token))[0]
                if ends.numel():
                    tail = slot[ends[0].item() + 1 :]
                    input_ids[row, tail] = builder.mask_token_id
                    editable[row, tail] = False
    return builder.decode(canvas, input_ids)
