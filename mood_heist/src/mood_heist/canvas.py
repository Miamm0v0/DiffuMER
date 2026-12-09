"""Token slots for visible conditions and editable output fields."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch


IGNORE_INDEX = -100


@dataclass(frozen=True)
class Canvas:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    editable_mask: torch.Tensor
    field_ids: torch.Tensor
    labels: torch.Tensor
    fields: tuple[tuple[str, ...], ...]


class CanvasBuilder:
    def __init__(
        self,
        tokenizer: Any,
        mask_token_id: int,
        *,
        max_field_tokens: int = 64,
        field_token_limits: Mapping[str, int] | None = None,
    ) -> None:
        if tokenizer.eos_token_id is None:
            raise ValueError("The tokenizer must define an EOS token.")
        self.tokenizer = tokenizer
        self.mask_token_id = mask_token_id
        self.eos_token_id = tokenizer.eos_token_id
        self.pad_token_id = tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = self.eos_token_id
        self.max_field_tokens = max_field_tokens
        self.field_token_limits = dict(field_token_limits or {})
        if any(
            not isinstance(limit, int) or limit < 2
            for limit in (max_field_tokens, *self.field_token_limits.values())
        ):
            raise ValueError("Field budgets must include room for content and EOS.")

    def _encode(self, text: str) -> list[int]:
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        if self.mask_token_id in tokens or self.eos_token_id in tokens:
            raise ValueError("Input field text contains a reserved mask or EOS token.")
        return tokens

    def _header(self, name: str) -> list[int]:
        if not isinstance(name, str) or not name.strip() or "\n" in name or "\r" in name:
            raise ValueError(f"Invalid field name: {name!r}")
        return self._encode(f"\n{name.replace('_', ' ')}: ")

    def _build(
        self,
        samples: Sequence[Mapping[str, Any]],
        device: torch.device | str,
        *,
        training: bool,
    ) -> Canvas:
        if not samples:
            raise ValueError("Cannot build a canvas for an empty batch.")

        token_rows: list[list[int]] = []
        label_rows: list[list[int]] = []
        field_rows: list[list[int]] = []
        fields: list[tuple[str, ...]] = []
        for sample in samples:
            targets = sample["targets"] if training else {}
            names = tuple(targets if training else sample["query_fields"])
            given = sample.get("given_fields", {})
            if not names or len(set(names)) != len(names) or set(names) & given.keys():
                raise ValueError(f"Invalid query fields for {sample.get('sample_id')!r}.")

            tokens: list[int] = []
            labels: list[int] = []
            field_ids: list[int] = []
            for name, value in given.items():
                fixed = self._header(name) + self._encode(value)
                tokens.extend(fixed)
                labels.extend([IGNORE_INDEX] * len(fixed))
                field_ids.extend([-1] * len(fixed))
            for field_id, name in enumerate(names):
                header = self._header(name)
                capacity = self.field_token_limits.get(name, self.max_field_tokens)
                gold = self._encode(targets[name]) + [self.eos_token_id] if training else []
                if training and len(gold) < 2:
                    raise ValueError(f"{sample.get('sample_id')!r}/{name} has no content.")
                if len(gold) > capacity:
                    raise ValueError(
                        f"{sample.get('sample_id')!r}/{name} needs {len(gold)} tokens, "
                        f"but its budget is {capacity}. Increase canvas.field_token_limits."
                    )
                tokens.extend(header + gold + [self.mask_token_id] * (capacity - len(gold)))
                labels.extend([IGNORE_INDEX] * len(header) + gold)
                labels.extend([IGNORE_INDEX] * (capacity - len(gold)))
                field_ids.extend([-1] * len(header) + [field_id] * capacity)
            token_rows.append(tokens)
            label_rows.append(labels)
            field_rows.append(field_ids)
            fields.append(names)

        length = max(map(len, token_rows))
        attention = [[True] * len(row) + [False] * (length - len(row)) for row in token_rows]
        ids = [row + [self.pad_token_id] * (length - len(row)) for row in token_rows]
        labels = [row + [IGNORE_INDEX] * (length - len(row)) for row in label_rows]
        field_ids = torch.tensor(
            [row + [-1] * (length - len(row)) for row in field_rows],
            dtype=torch.long,
            device=device,
        )
        return Canvas(
            input_ids=torch.tensor(ids, dtype=torch.long, device=device),
            attention_mask=torch.tensor(attention, dtype=torch.bool, device=device),
            editable_mask=field_ids.ge(0),
            field_ids=field_ids,
            labels=torch.tensor(labels, dtype=torch.long, device=device),
            fields=tuple(fields),
        )

    def training(self, samples: Sequence[Mapping[str, Any]], device: torch.device | str) -> Canvas:
        return self._build(samples, device, training=True)

    def inference(self, samples: Sequence[Mapping[str, Any]], device: torch.device | str) -> Canvas:
        return self._build(samples, device, training=False)

    def decode(self, canvas: Canvas, input_ids: torch.Tensor) -> list[dict[str, str]]:
        if input_ids.shape != canvas.input_ids.shape:
            raise ValueError("Generated token IDs do not match the canvas shape.")
        decoded = []
        for row, names in enumerate(canvas.fields):
            values = {}
            for index, name in enumerate(names):
                tokens = input_ids[row, canvas.field_ids[row].eq(index)].tolist()
                if self.eos_token_id in tokens:
                    tokens = tokens[:tokens.index(self.eos_token_id)]
                tokens = [token for token in tokens if token != self.mask_token_id]
                values[name] = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
            decoded.append(values)
        return decoded
