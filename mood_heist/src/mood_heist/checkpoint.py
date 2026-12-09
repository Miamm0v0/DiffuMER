"""Save task weights and import compatible Vibe Hard warm-up components."""

from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch

from .model import MoodHeistModel


WARMUP_FORMAT = "mood_heist.warmup.v1"
TRAINING_FORMAT = "mood_heist.training.v1"
VIBE_FORMAT = 2
VOCAB_KEYS = {
    "llada_v.model.embed_tokens.weight": "input_embeddings",
    "llada_v.lm_head.weight": "lm_head",
    "llada_v.lm_head.bias": "lm_head_bias",
}


def save_warmup(model: MoodHeistModel, path: Path | str) -> None:
    _save(_export(model, WARMUP_FORMAT), Path(path))


def save_checkpoint(
    model: MoodHeistModel, path: Path | str, training_state: dict[str, Any]
) -> None:
    payload = _export(model, TRAINING_FORMAT)
    payload["training_state"] = training_state
    _save(payload, Path(path))


def load_warmup(model: MoodHeistModel, path: Path | str) -> None:
    """Initialize compatible weights without importing task or optimizer state."""
    payload = _read(path, ("warmup.pt", "checkpoint-final.pt"))
    if payload.get("format") == WARMUP_FORMAT:
        _restore(model, payload)
    elif payload.get("format_version") == VIBE_FORMAT:
        _restore_vibe(model, payload)
    else:
        raise ValueError("Use a Mood Heist warmup.pt export or a Vibe Hard format-v2 checkpoint.")


def load_checkpoint(model: MoodHeistModel, path: Path | str) -> dict[str, Any]:
    payload = _read(path, ("checkpoint-final.pt",))
    if payload.get("format") != TRAINING_FORMAT:
        raise ValueError("Resume requires a Mood Heist training checkpoint.")
    training_state = payload.get("training_state")
    if not isinstance(training_state, dict):
        raise ValueError("Checkpoint is missing its training state.")
    _restore(model, payload)
    return training_state


def load_weights(model: MoodHeistModel, path: Path | str) -> None:
    payload = _read(path, ("checkpoint-final.pt",))
    if payload.get("format") != TRAINING_FORMAT:
        raise ValueError("Inference requires a Mood Heist training checkpoint.")
    _restore(model, payload)


def _component_key(name: str) -> bool:
    return ".lora_" in name or ".mm_projector." in name or name.startswith("audio_adapter.")


def _export(model: MoodHeistModel, format_name: str) -> dict[str, Any]:
    state = model.state_dict()
    keys = {name for name in state if _component_key(name)} | model.inherited_state_keys
    return {
        "format": format_name,
        "model_metadata": model.checkpoint_metadata,
        "model": {name: state[name].detach().cpu() for name in sorted(keys)},
        "vocabulary_rows": {
            name: (
                indices.cpu(),
                state[name].detach().index_select(0, indices.to(state[name].device)).cpu(),
            )
            for name, indices in model.inherited_vocab_indices.items()
        },
    }


def _save(payload: dict[str, Any], path: Path) -> None:
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read(path: Path | str, default_names: tuple[str, ...]) -> dict[str, Any]:
    source = Path(path).expanduser()
    if source.is_dir():
        source = next(
            (source / name for name in default_names if (source / name).is_file()),
            source / default_names[0],
        )
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint is missing: {source}")
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid checkpoint payload: {source}")
    return payload


def _weights(payload: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    weights = payload.get("model")
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError("Checkpoint is missing model weights.")
    if any(not isinstance(name, str) or not isinstance(value, torch.Tensor)
           for name, value in weights.items()):
        raise ValueError("Checkpoint model weights must be named tensors.")
    return weights


def _check_shapes(weights: Mapping[str, torch.Tensor], state: Mapping[str, torch.Tensor]) -> None:
    for name, value in weights.items():
        if name not in state or value.shape != state[name].shape:
            raise ValueError(f"Checkpoint weight {name!r} is incompatible with the model.")


def _restore(model: MoodHeistModel, payload: Mapping[str, Any]) -> None:
    metadata = payload.get("model_metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("Checkpoint is missing model metadata.")
    different = sorted(
        name for name, value in model.checkpoint_metadata.items() if value != metadata.get(name)
    )
    if different:
        raise ValueError(f"Checkpoint model settings differ: {', '.join(different)}.")
    weights = _weights(payload)
    state = model.state_dict()
    missing = sorted(name for name in state if _component_key(name) and name not in weights)
    if missing:
        raise ValueError(f"Checkpoint is missing required weights: {', '.join(missing[:4])}.")
    _check_shapes(weights, state)
    row_updates = payload.get("vocabulary_rows", {})
    vocabulary_parameters = {
        parameter for legacy, parameter in _legacy_aliases(model, state).items()
        if legacy in VOCAB_KEYS
    }
    if not isinstance(row_updates, Mapping):
        raise ValueError("Checkpoint vocabulary rows must be a mapping.")
    for name, update in row_updates.items():
        if name not in vocabulary_parameters or not isinstance(update, (tuple, list)) or len(update) != 2:
            raise ValueError(f"Incompatible vocabulary parameter {name!r}.")
        indices, values = update
        if (
            not isinstance(indices, torch.Tensor)
            or not isinstance(values, torch.Tensor)
            or indices.dtype != torch.long
            or indices.ndim != 1
            or torch.any((indices < 0) | (indices >= state[name].shape[0]))
            or indices.unique().numel() != indices.numel()
            or values.shape != (indices.numel(), *state[name].shape[1:])
        ):
            raise ValueError(f"Invalid vocabulary rows for {name!r}.")
    model.load_state_dict(weights, strict=False)
    model.inherited_state_keys.update(weights.keys())
    _apply_vocab_rows(model, state, row_updates)


def _legacy_aliases(model: MoodHeistModel, state: Mapping[str, torch.Tensor]) -> dict[str, str]:
    base_prefix = next(name for name, module in model.named_modules() if module is model.base) + "."
    aliases = {}
    for name in state:
        if name.startswith(base_prefix) and ".lora_" not in name:
            former_name = name.removeprefix(base_prefix).replace(".base_layer.", ".")
            aliases["llada_v." + former_name] = name
        elif name.startswith("audio_adapter."):
            aliases[name] = name
    return aliases


def _restore_vibe(model: MoodHeistModel, payload: Mapping[str, Any]) -> None:
    config = payload.get("model_config")
    tokenizer = payload.get("tokenizer")
    if not isinstance(config, Mapping) or not isinstance(tokenizer, Mapping):
        raise ValueError("Vibe Hard checkpoint is missing reconstruction metadata.")
    if (config.get("model_name_or_path") != model.settings["model_name_or_path"]
            or config.get("model_base") is not None):
        raise ValueError("Vibe Hard and Mood Heist must use the same LLaDA-V base model.")
    source_vocab = tokenizer.get("vocabulary")
    base_vocab = model.tokenizer.get_vocab()
    if not isinstance(source_vocab, Mapping) or any(
        source_vocab.get(token) != index for token, index in base_vocab.items()
    ):
        raise ValueError("Vibe Hard and Mood Heist must agree on all base token IDs.")
    backbone_config = config.get("llada_config", {})
    revision = config.get("loader_kwargs", {}).get("revision") or backbone_config.get("_commit_hash")
    if revision is not None and revision != model.settings["revision"]:
        raise ValueError("Vibe Hard and Mood Heist use different LLaDA-V revisions.")
    for key in ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads"):
        if backbone_config.get(key) != getattr(model.base.config, key, None):
            raise ValueError(f"Vibe Hard LLaDA-V architecture differs: {key}.")
    if model.audio_adapter is not None:
        audio_config = {key: value for key, value in model.settings["audio"].items() if key != "features"}
        if any(config.get("audio_adapter", {}).get(key) != value for key, value in audio_config.items()):
            raise ValueError("Vibe Hard and Mood Heist use different audio adapter settings.")

    state = model.state_dict()
    aliases = _legacy_aliases(model, state)
    imported = {}
    view = _weights(payload)
    base_ids = torch.tensor(sorted(set(base_vocab.values())), dtype=torch.long)
    for name, value in view.items():
        if name.startswith("verifier_heads.") or name in VOCAB_KEYS:
            continue
        if name.startswith("audio_adapter.") and model.audio_adapter is None:
            continue
        if name not in aliases:
            raise ValueError(
                f"Vibe Hard weight {name!r} has no compatible Mood Heist component. "
                "Select a compatible warm-up artifact."
            )
        imported[aliases[name]] = value
    if model.audio_adapter is not None:
        required = {name for name in state if name.startswith("audio_adapter.")}
        if not required.issubset(imported):
            raise ValueError("Vibe Hard checkpoint does not include the complete audio adapter.")
    if not imported and not any(name in view for name in VOCAB_KEYS):
        raise ValueError("Vibe Hard checkpoint has no transferable warm-up components.")
    _check_shapes(imported, state)
    row_updates = _vibe_vocab_rows(payload, view, state, aliases, base_ids)
    model.load_state_dict(imported, strict=False)
    model.inherited_state_keys.update(imported.keys())
    _apply_vocab_rows(model, state, row_updates)


def _vibe_vocab_rows(
    payload: Mapping[str, Any],
    view: Mapping[str, torch.Tensor],
    state: Mapping[str, torch.Tensor],
    aliases: Mapping[str, str],
    base_ids: torch.Tensor,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    rows = payload.get("special_token_rows")
    if not isinstance(rows, Mapping) or not isinstance(rows.get("token_ids"), torch.Tensor):
        raise ValueError("Vibe Hard checkpoint is missing special-token rows.")
    special_ids = rows["token_ids"]
    if (
        special_ids.ndim != 1
        or special_ids.dtype != torch.long
        or special_ids.unique().numel() != special_ids.numel()
    ):
        raise ValueError("Vibe Hard special-token IDs must be a long vector.")
    copy_special = torch.isin(special_ids, base_ids)
    updates = {}
    for name, row_name in VOCAB_KEYS.items():
        if name not in aliases:
            if rows.get(row_name) is not None or name in view:
                raise ValueError(f"Vibe Hard checkpoint has an unmatched vocabulary tensor {name!r}.")
            continue
        key = aliases[name]
        expected = state[key]
        source = view.get(name)
        special = rows.get(row_name)
        if source is None and (special is None or not copy_special.any()):
            continue
        if int(base_ids.max()) >= expected.shape[0]:
            raise ValueError("A base token ID lies outside the Mood Heist embedding table.")
        if special is not None:
            if not isinstance(special, torch.Tensor) or special.shape != (
                special_ids.numel(), *expected.shape[1:],
            ):
                raise ValueError(f"Vibe Hard special-token rows differ for {name!r}.")
        if source is None:
            updates[key] = (special_ids[copy_special], special[copy_special])
            continue
        if source.shape[1:] != expected.shape[1:] or int(base_ids.max()) >= source.shape[0]:
            raise ValueError(f"Vibe Hard embedding dimensions differ for {name!r}.")
        result = source.index_select(0, base_ids)
        if special is not None:
            positions = torch.searchsorted(base_ids, special_ids[copy_special])
            result.index_copy_(0, positions, special[copy_special].to(result))
        updates[key] = (base_ids, result)
    return updates


def _apply_vocab_rows(
    model: MoodHeistModel,
    state: Mapping[str, torch.Tensor],
    updates: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
) -> None:
    with torch.no_grad():
        for name, (indices, values) in updates.items():
            weight = state[name]
            weight.index_copy_(0, indices.to(weight.device), values.to(weight))
            model.inherited_vocab_indices[name] = indices.cpu()
