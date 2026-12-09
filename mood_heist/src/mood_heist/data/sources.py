"""Convert local, split-preserving source exports to Mood Heist manifests."""

from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import Any, Iterable

from .manifest import (
    DATASETS,
    MEDIA_FIELDS,
    check_partitions,
    normalize_record,
    normalize_split,
    resolve_path,
    text_value,
)


def _object_rows(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        if path.suffix.lower() == ".csv":
            rows = csv.DictReader(source)
        elif path.suffix.lower() == ".jsonl":
            rows = (json.loads(line) for line in source if line.strip())
        elif path.suffix.lower() == ".json":
            document = json.load(source)
            rows = document if isinstance(document, list) else [document]
        else:
            raise ValueError("Expected a .jsonl, .json, or .csv source file.")
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"Source records must be JSON objects: {path}")
            yield row


def _stable_id(parts: object) -> str:
    encoded = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def _id(value: object, name: str) -> str:
    if type(value) is int:
        return str(value)
    return text_value(value, name)


def _record_split(row: dict[str, Any], declared: str | None) -> str:
    if row.get("split") is None:
        return normalize_split(declared)
    split = normalize_split(row["split"])
    if declared is not None and split != declared:
        raise ValueError(f"Source split {split!r} conflicts with --split {declared!r}.")
    return split


def _annotation(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, (dict, list)) and not value:
        return None
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _targets(row: dict[str, Any], source_to_target: dict[str, str]) -> dict[str, str]:
    targets = {}
    for source, target in source_to_target.items():
        text = _annotation(row.get(source))
        if text is not None:
            targets[target] = text
    return targets


def _inputs(row: dict[str, Any], *, text: object = None) -> dict[str, Any]:
    supplied = row.get("inputs", {})
    if not isinstance(supplied, dict):
        raise ValueError("inputs must be an object.")
    inputs = dict(supplied)
    for name in (*MEDIA_FIELDS, "frame_paths", "frame_timestamps"):
        if row.get(name) is not None:
            inputs.setdefault(name, row[name])
    if text is not None:
        inputs.setdefault("text", text)
    return inputs


def _asset(root: Path, filename: object, label: str) -> Path:
    path = resolve_path(text_value(filename, label), root)
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"{label} must point to an asset inside {root}.")
    return path


def _make_record(
    source: str,
    split: str,
    sample_id: str,
    group_id: str,
    inputs: dict[str, Any],
    targets: dict[str, str],
    given_fields: dict[str, str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "dataset": source,
        "split": split,
        "group_id": group_id,
        "inputs": inputs,
        "given_fields": given_fields or {},
        "targets": targets,
        "metadata": metadata or {},
    }


def _mer_subtitles(root: Path) -> dict[str, str]:
    path = root / "subtitle_chieng.csv"
    if not path.is_file():
        return {}
    return {
        row["name"]: row.get("english") or row.get("chinese") or ""
        for row in _object_rows(path)
    }


def _mer(
    row: dict[str, Any],
    split: str,
    root: Path,
    subtitles: dict[str, str],
) -> dict[str, Any]:
    sample_id = _id(row.get("sample_id", row.get("name")), "MER-Caption+ sample ID")
    old_target = row.get("target")
    if isinstance(old_target, dict):
        if row.get("dataset") not in {"MER2025/MER-Caption+", "mer_caption_plus"}:
            raise ValueError("Expected a Vibe Hard MER-Caption+ manifest.")
        metadata = row.get("metadata", {})
        old_inputs = row.get("inputs")
        if not isinstance(metadata, dict) or not isinstance(old_inputs, dict):
            raise ValueError("Invalid Vibe Hard manifest metadata or inputs.")
        if metadata.get("weak_supervision"):
            raise ValueError("Use the original MER-Caption+ description, before weak field splitting.")
        inputs = _inputs(row, text=old_inputs.get("transcript", ""))
        description = text_value(old_target.get("reasoning"), "MER-Caption+ original description")
    else:
        inputs = _inputs(row, text=row.get("text") or subtitles.get(sample_id))
        description = text_value(row.get("reason"), "MER-Caption+ reason")
        for name, folder, suffix in (
            ("video_path", "video/video", ".mp4"),
            ("audio_path", "audio", ".wav"),
        ):
            path = _asset(root, f"{folder}/{sample_id}{suffix}", f"MER-Caption+ {name}")
            if path.is_file():
                inputs.setdefault(name, str(path))
    if not (inputs.get("frame_paths") or any(inputs.get(name) for name in MEDIA_FIELDS)):
        raise ValueError(f"No supported MER-Caption+ media for {sample_id!r}.")
    return _make_record(
        "mer_caption_plus", split, sample_id, _id(row.get("group_id", sample_id), "group_id"),
        inputs, {"description": description},
    )


def _deemo(row: dict[str, Any], split: str, root: Path) -> dict[str, Any]:
    filename = text_value(row.get("file_name"), "DEEMO file_name")
    sample_id = _id(row.get("sample_id", Path(filename).stem), "DEEMO sample ID")
    group_id = _id(row.get("video_id"), "DEEMO video_id")
    inputs = _inputs(row, text=row.get("conversation"))
    if not inputs.get("video_path"):
        video = _asset(root, filename, "DEEMO file_name")
        if not video.is_file():
            raise FileNotFoundError(f"DEEMO clip is missing: {video}")
        inputs["video_path"] = str(video)
    if not inputs.get("audio_path") and not inputs.get("audio_feature_path"):
        # The released MP4 contains the de-identified audio stream.
        inputs["audio_path"] = inputs["video_path"]
    targets = _targets(row, {
        "non_facial_body_languages": "body_language",
        "audio_cues": "audio_cues",
        "video_cues": "visual_cues",
        "emotion": "emotion",
    })
    metadata = {name: row[name] for name in ("start_time", "end_time") if name in row}
    return _make_record("deemo", split, sample_id, group_id, inputs, targets, metadata=metadata)


def _ecgf(
    row: dict[str, Any],
    split: str,
    media_root: Path | None,
) -> Iterable[dict[str, Any]]:
    group_id = _id(row.get("Conversation_id"), "ECGF Conversation_id")
    utterances = row.get("Utterances")
    if not isinstance(utterances, list) or not utterances:
        raise ValueError("ECGF Utterances must be a nonempty array.")
    lines = []
    for utterance in utterances:
        if not isinstance(utterance, dict):
            raise ValueError("ECGF utterance must be an object.")
        uid = _id(utterance.get("utterance_id"), "ECGF utterance_id")
        speaker = text_value(utterance.get("speaker"), "ECGF speaker")
        text = text_value(utterance.get("text"), "ECGF text")
        lines.append(f"U{uid} ({speaker}): {text}")
    dialogue = "\n".join(lines)
    for utterance, line in zip(utterances, lines):
        targets = _targets(utterance, {"emotion": "emotion", "cause": "cause"})
        if not targets:
            continue
        uid = _id(utterance.get("utterance_id"), "ECGF utterance_id")
        inputs = _inputs(utterance, text=f"Target utterance: {line}\nDialogue:\n{dialogue}")
        if media_root is not None and utterance.get("video") and not inputs.get("video_path"):
            clip = _asset(media_root, utterance["video"], "ECGF video")
            if not clip.is_file():
                raise FileNotFoundError(f"ECGF clip is missing: {clip}")
            inputs["video_path"] = str(clip)
            if not inputs.get("audio_path") and not inputs.get("audio_feature_path"):
                inputs["audio_path"] = str(clip)
        metadata = {
            name: utterance[name] for name in ("video", "video_source") if name in utterance
        }
        yield _make_record(
            "ecgf", split, f"{group_id}:{uid}", group_id, inputs, targets, metadata=metadata,
        )


def _mult2emo(row: dict[str, Any], split: str) -> dict[str, Any]:
    """Adapt an author-annotation export with explicit experience/expression fields."""
    sample_id = _id(row.get("post_id", row.get("sample_id")), "Mult²EMo post ID")
    group_id = _id(row.get("group_id", sample_id), "Mult²EMo group ID")
    inputs = _inputs(row, text=row.get("post_text"))
    targets = _targets(row, {
        "experienced_emotion": "experienced_emotion",
        "expressed_emotion": "expressed_emotion",
        "experienced_intensity": "experienced_intensity",
        "expressed_intensity": "expressed_intensity",
        "appraisal": "appraisal",
    })
    event = text_value(row.get("event_description"), "Mult²EMo author event description")
    return _make_record(
        "mult2emo", split, sample_id, group_id, inputs, targets,
        given_fields={"event_description": event},
    )


def _cicero_field(question: str) -> str:
    normalized = question.lower()
    for term, field in (
        ("emotional reaction", "possible_reaction"),
        ("subsequent event", "possible_next_event"),
        ("prerequisite", "prerequisite"),
        ("motivation", "motivation"),
        ("cause of", "cause"),
    ):
        if term in normalized:
            return field
    raise ValueError(f"Unknown CICERO v1 question: {question!r}")


def _cicero(rows: list[tuple[dict[str, Any], str]]) -> Iterable[dict[str, Any]]:
    groups: dict[
        tuple[str, str, tuple[str, ...], str, int | None], list[tuple[str, str]]
    ] = defaultdict(list)
    for row, split in rows:
        group_id = _id(row.get("ID"), "CICERO ID")
        dialogue = row.get("Dialogue")
        if not isinstance(dialogue, list) or not dialogue:
            raise ValueError("CICERO Dialogue must be a nonempty array.")
        turns = tuple(" ".join(text_value(turn, "CICERO dialogue turn").split()) for turn in dialogue)
        target = " ".join(text_value(row.get("Target"), "CICERO Target").split())
        # Some DREAM turns in the v1 export have a duplicated speaker delimiter.
        matches = [
            i for i, turn in enumerate(turns)
            if turn == target or re.sub(r"^[AB]\s*:(?:\s*:)?\s*", "", turn) == target
        ]
        position = matches[0] if len(matches) == 1 else None
        if position is not None:
            target = turns[position]
        field = _cicero_field(text_value(row.get("Question"), "CICERO Question"))
        choices, authors = row.get("Choices"), row.get("Human Written Answer")
        if not isinstance(choices, list) or not isinstance(authors, list) or len(authors) != 1:
            raise ValueError("CICERO v1 requires Choices and one Human Written Answer index.")
        index = authors[0]
        if type(index) is not int or not 0 <= index < len(choices):
            raise ValueError("Invalid CICERO human-written answer index.")
        answer = text_value(choices[index], "CICERO human-written answer")
        groups[(split, group_id, turns, target, position)].append((field, answer))
    for (split, group_id, turns, target, position), annotations in groups.items():
        answers = list(dict.fromkeys(annotations))
        inputs = {"text": f"Target utterance: {target}\nDialogue:\n" + "\n".join(turns)}
        fields = dict(answers)
        if position is not None and len(fields) == len(answers):
            yield _make_record(
                "cicero", split, _stable_id([group_id, turns, target]), group_id, inputs, fields,
            )
        else:
            # Repeated utterances or conflicting answers lack a unique shared target.
            for field, answer in answers:
                yield _make_record(
                    "cicero", split, _stable_id([group_id, turns, target, field, answer]),
                    group_id, inputs, {field: answer},
                )


def prepare_manifest(
    source: str,
    input_path: Path,
    output_path: Path,
    *,
    split: str | None = None,
    media_root: Path | None = None,
    overwrite: bool = False,
) -> int:
    """Normalize a local source export and atomically write its JSONL manifest."""
    if source not in DATASETS:
        raise ValueError(f"Unknown data source: {source!r}.")
    input_path = input_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if input_path == output_path:
        raise ValueError("Input and output files must differ.")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_path}. Use --overwrite to replace it.")
    split = normalize_split(split) if split is not None else None
    if media_root is not None:
        media_root = media_root.expanduser().resolve(strict=True)
        if not media_root.is_dir():
            raise ValueError(f"Expected a media directory, got {media_root}.")
    root = media_root or input_path.parent
    subtitles = _mer_subtitles(root) if source == "mer_caption_plus" else {}
    converted: list[dict[str, Any]] = []
    cicero_rows = []
    for number, row in enumerate(_object_rows(input_path), start=1):
        try:
            row_split = _record_split(row, split)
            if "targets" in row:
                if row.get("dataset", source) != source:
                    raise ValueError("Record dataset differs from --source.")
                converted.append({**row, "dataset": source, "split": row_split})
            elif source == "mer_caption_plus":
                converted.append(_mer(row, row_split, root, subtitles))
            elif source == "deemo":
                converted.append(_deemo(row, row_split, root))
            elif source == "ecgf":
                converted.extend(_ecgf(row, row_split, media_root))
            elif source == "mult2emo":
                converted.append(_mult2emo(row, row_split))
            else:
                cicero_rows.append((row, row_split))
        except (TypeError, ValueError, OSError) as exc:
            raise ValueError(f"{input_path}: record {number}: {exc}") from exc
    converted.extend(_cicero(cicero_rows))
    if not converted:
        raise ValueError(f"No labeled samples produced for {source} from {input_path}.")
    records = [normalize_record(record, input_path.parent) for record in converted]
    check_partitions(records)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            dir=output_path.parent, prefix=f".{output_path.name}.", suffix=".tmp",
            mode="w", encoding="utf-8", newline="\n", delete=False,
        ) as file:
            temp_path = Path(file.name)
            for record in records:
                inputs = record["inputs"]
                for name in MEDIA_FIELDS:
                    if name in inputs:
                        inputs[name] = _relative_path(inputs[name], output_path.parent)
                if "frame_paths" in inputs:
                    inputs["frame_paths"] = [
                        _relative_path(frame, output_path.parent) for frame in inputs["frame_paths"]
                    ]
                file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        if overwrite:
            temp_path.replace(output_path)
        else:
            os.link(temp_path, output_path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return len(records)


def _relative_path(value: str, parent: Path) -> str:
    try:
        return Path(os.path.relpath(value, parent)).as_posix()
    except ValueError:
        # Windows cannot express paths relative to a different drive.
        return Path(value).as_posix()
