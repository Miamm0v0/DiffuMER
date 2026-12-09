"""Read and validate normalized Mood Heist JSONL manifests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


DATASETS = ("mer_caption_plus", "deemo", "ecgf", "mult2emo", "cicero")
MEDIA_FIELDS = ("image_path", "video_path", "audio_path", "audio_feature_path")
SPLIT_NAMES = {
    "train": "train",
    "val": "validation",
    "dev": "validation",
    "validation": "validation",
    "test": "test",
}


def normalize_split(value: object) -> str:
    if isinstance(value, str) and value.strip().lower() in SPLIT_NAMES:
        return SPLIT_NAMES[value.strip().lower()]
    raise ValueError(f"Unsupported split {value!r}. Expected train, validation, or test.")


def text_value(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string.")
    return value.strip()


def resolve_path(value: str, parent: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else parent / path).resolve()


def string_fields(value: object, name: str) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object.")
    return {
        text_value(key, f"{name} key"): text_value(text, f"{name}.{key}")
        for key, text in value.items()
    }


def normalize_inputs(value: object, parent: Path) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("inputs must be an object.")
    inputs = dict(value)
    for name in MEDIA_FIELDS:
        path = inputs.pop(name, None)
        if path is not None:
            inputs[name] = str(resolve_path(text_value(path, f"inputs.{name}"), parent))
    frames = inputs.pop("frame_paths", [])
    if not isinstance(frames, list):
        raise ValueError("inputs.frame_paths must be an array.")
    if frames:
        inputs["frame_paths"] = [
            str(resolve_path(text_value(path, "inputs.frame_paths entry"), parent))
            for path in frames
        ]
    timestamps = inputs.pop("frame_timestamps", [])
    if not isinstance(timestamps, list) or (
        timestamps
        and (
            len(timestamps) != len(frames)
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in timestamps)
        )
    ):
        raise ValueError("Provide one finite timestamp per frame when using inputs.frame_timestamps.")
    if timestamps:
        inputs["frame_timestamps"] = timestamps
    text = inputs.pop("text", None)
    if text is not None:
        if not isinstance(text, str):
            raise ValueError("inputs.text must be a string.")
        if text.strip():
            inputs["text"] = text.strip()
    if sum(name in inputs for name in ("image_path", "video_path", "frame_paths")) > 1:
        raise ValueError("Use only one of inputs.image_path, inputs.video_path, and inputs.frame_paths.")
    return inputs


def normalize_record(value: object, parent: Path) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("Manifest record must be an object.")
    dataset = text_value(value.get("dataset"), "dataset")
    if dataset not in DATASETS:
        raise ValueError(f"Unsupported training data source: {dataset!r}.")
    inputs = normalize_inputs(value.get("inputs"), parent)
    given_fields = string_fields(value.get("given_fields", {}), "given_fields")
    targets = string_fields(value.get("targets"), "targets")
    if not targets:
        raise ValueError("At least one target is required.")
    if given_fields.keys() & targets.keys():
        raise ValueError("Fields provided as inputs cannot also be targets.")
    if not (inputs.get("text") or inputs.get("frame_paths") or any(inputs.get(name) for name in MEDIA_FIELDS)):
        raise ValueError("At least one input modality is required.")
    return {
        **value,
        "sample_id": text_value(value.get("sample_id"), "sample_id"),
        "dataset": dataset,
        "split": normalize_split(value.get("split")),
        "group_id": text_value(value.get("group_id"), "group_id"),
        "inputs": inputs,
        "given_fields": given_fields,
        "targets": targets,
    }


def check_partitions(records: list[dict[str, Any]]) -> None:
    samples: set[tuple[str, str]] = set()
    group_splits: dict[tuple[str, str], str] = {}
    for record in records:
        sample = (record["dataset"], record["sample_id"])
        if sample in samples:
            raise ValueError(f"Duplicate manifest sample: {sample!r}.")
        samples.add(sample)
        group = (record["dataset"], record["group_id"])
        split = record["split"]
        if group_splits.setdefault(group, split) != split:
            raise ValueError(f"Group appears in more than one split: {group!r}.")


def read_manifest(path: Path, *, split: str | None = None) -> list[dict[str, Any]]:
    """Read a prepared JSONL manifest and resolve paths relative to its location."""
    path = Path(path).expanduser().resolve()
    selected_split = normalize_split(split) if split is not None else None
    records = []
    with path.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(normalize_record(json.loads(line), path.parent))
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    check_partitions(records)
    if selected_split is not None:
        records = [record for record in records if record["split"] == selected_split]
    if not records:
        raise ValueError(f"No records for split {selected_split!r} in {path}.")
    return records
