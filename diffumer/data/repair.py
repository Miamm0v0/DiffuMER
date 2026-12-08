"""Build diffusion inputs from independently annotated draft corrections."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import torch

from diffumer.model.canvas import CanvasBatch, CanvasBuilder

from .schema import parse_verification_repairs


def _encode_repair_text(
    builder: CanvasBuilder, text: str, block_length: int, field_name: str
) -> list[int]:
    token_ids = list(builder.tokenizer.encode(text, add_special_tokens=False))
    if builder.config.append_eos:
        token_ids.append(builder.token_ids.eos)
    if len(token_ids) > block_length:
        raise ValueError(
            f"{field_name} has {len(token_ids)} tokens and exceeds the "
            f"{block_length}-token block capacity."
        )
    if not token_ids:
        raise ValueError(f"{field_name} has no tokens to encode.")
    return token_ids


def build_repair_batch(
    builder: CanvasBuilder,
    samples: Sequence[Mapping[str, Any]],
) -> tuple[CanvasBatch | None, torch.Tensor | None]:
    """Mask explicitly selected draft positions and label only their corrections."""
    sample_ids = [
        str(sample.get("sample_id", index)) for index, sample in enumerate(samples)
    ]
    drafts = [sample.get("verification_draft") for sample in samples]
    repairs_by_sample = [
        parse_verification_repairs(
            sample.get("verification_repairs", []), draft, sample_id=sample_id
        )
        for sample, draft, sample_id in zip(samples, drafts, sample_ids, strict=True)
    ]
    if not any(repairs_by_sample):
        return None, None

    canvas = builder.encode_targets(
        [draft if draft is not None else {} for draft in drafts]
    )
    span_positions: dict[tuple[int, str], list[tuple[int, ...]]] = defaultdict(list)
    if any(repair.scope == "span" for repairs in repairs_by_sample for repair in repairs):
        for unit in builder.build_verification_units(canvas).units:
            if unit.scope == "span":
                span_positions[unit.batch_index, unit.block_name].append(unit.token_indices)

    canvas.labels.fill_(-100)
    repair_mask = torch.zeros_like(canvas.supervision_mask)
    for row, repairs in enumerate(repairs_by_sample):
        draft = drafts[row]
        for repair in repairs:
            block = builder.layout.block_slices[repair.block_name]
            capacity = block.stop - block.start
            try:
                original = _encode_repair_text(
                    builder, draft[repair.block_name], capacity, "Original draft block"
                )
                corrected = _encode_repair_text(
                    builder, repair.corrected_text, capacity, "Corrected text"
                )
                if corrected == original:
                    raise ValueError("Corrected text does not change any draft tokens.")
                positions: slice | list[int]
                if repair.scope == "block":
                    positions = slice(block.start, block.start + len(corrected))
                    replacement = corrected
                    canvas.input_ids[row, block] = builder.token_ids.mask
                else:
                    spans = span_positions[row, repair.block_name]
                    if max(repair.unit_indices) >= len(spans):
                        raise ValueError(
                            f"unit_indices {repair.unit_indices} do not match the "
                            f"{len(spans)} original draft spans."
                        )
                    if len(original) != len(corrected):
                        raise ValueError(
                            "Span repair needs equal token lengths. Use block scope."
                        )
                    positions = [
                        position
                        for index in repair.unit_indices
                        for position in spans[index]
                    ]
                    offsets = {position - block.start for position in positions}
                    token_pairs = zip(original, corrected, strict=True)
                    if any(
                        left != right and offset not in offsets
                        for offset, (left, right) in enumerate(token_pairs)
                    ):
                        raise ValueError(
                            "Corrected text changes tokens outside the selected spans. "
                            "Use block scope for edits outside those positions."
                        )
                    replacement = [
                        corrected[position - block.start] for position in positions
                    ]
                    canvas.input_ids[row, positions] = builder.token_ids.mask
                canvas.labels[row, positions] = canvas.labels.new_tensor(replacement)
                repair_mask[row, positions] = True
            except (TypeError, ValueError) as exc:
                raise type(exc)(
                    f"Sample {sample_ids[row]!r}, repair block {repair.block_name!r}: {exc}"
                ) from exc
    canvas.supervision_mask.copy_(repair_mask)
    return canvas, repair_mask
