"""Prediction inputs and TRACE-Bench JSON handoff."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .data.manifest import normalize_inputs


# Task config names and media layout are defined by the two dataset cards:
# https://huggingface.co/datasets/county/TRACE-Bench
# https://huggingface.co/datasets/county/TRACE-Bench-media
TRACE_TASKS = {
    "task_1_grounded_affect_recognition": "1",
    "task_2_regulation_decoding": "2",
    "task_3_affective_cause_reasoning": "3",
    "task_4_affective_effect_reasoning": "4",
    "task_5_full_chain_reconstruction": "5",
}
TRACE_DATASET = "trace_bench"
TRACE_ANSWER_FIELD = "answer_json"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object.")
            records.append(row)
    if not records:
        raise ValueError(f"{path}: no records.")
    return records


def write_output(path: Path, records: Iterable[Mapping[str, Any]], *, jsonl: bool) -> None:
    """Replace an output only after all records have been serialized."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            for record in records:
                options = {"ensure_ascii": False, "allow_nan": False}
                json.dump(record, stream, indent=None if jsonl else 2, **options)
                stream.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _as_field_mapping(value: object, field: str) -> dict[str, str]:
    if not isinstance(value, dict) or any(
        not isinstance(key, str) or not key.strip() or not isinstance(text, str)
        for key, text in value.items()
    ):
        raise ValueError(f"{field} must map non-empty field names to strings.")
    return value


def record_key(row: Mapping[str, Any]) -> tuple[str, str]:
    dataset = row.get("dataset")
    sample_id = row.get("sample_id")
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("A record needs a non-empty dataset.")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("A record needs a non-empty sample_id.")
    return dataset, sample_id


def index_records(
    records: Iterable[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    keyed = {}
    for row in records:
        key = record_key(row)
        if key in keyed:
            raise ValueError(f"Duplicate record: {key}.")
        keyed[key] = row
    return keyed


def read_query_manifest(path: Path) -> list[dict[str, Any]]:
    queries = []
    for source in index_records(read_jsonl(path)).values():
        dataset, sample_id = record_key(source)
        inputs = normalize_inputs(source.get("inputs"), path.parent)
        given = _as_field_mapping(source.get("given_fields", {}), "given_fields")
        names = source.get("query_fields")
        if names is None:
            names = list(_as_field_mapping(source.get("targets"), "targets"))
        if (
            not isinstance(names, list)
            or not names
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(names) != len(set(names))
            or set(names) & given.keys()
        ):
            raise ValueError(f"{sample_id}: query_fields must be unique and distinct from given fields.")
        row = {
            "sample_id": sample_id,
            "dataset": dataset,
            "inputs": inputs,
            "given_fields": given,
            "query_fields": names,
        }
        if dataset == TRACE_DATASET:
            task = source.get("trace_task")
            if task not in TRACE_TASKS:
                raise ValueError(f"{sample_id}: invalid TRACE task {task!r}.")
            paths = source.get("trace_field_paths")
            if paths is not None:
                _parse_field_paths(paths, names)
                row["trace_field_paths"] = paths
            elif names != [TRACE_ANSWER_FIELD]:
                raise ValueError(f"{sample_id}: add trace_field_paths for structured TRACE queries.")
            row["trace_task"] = task
        queries.append(row)
    return queries


def _trace_id(row: Mapping[str, Any], task: str) -> str:
    task_number = TRACE_TASKS[task]
    sample_id = row.get("unique_id")
    if (
        not isinstance(sample_id, str)
        or not re.fullmatch(rf".+_T{task_number}_\d+_\d+", sample_id)
        or str(row.get("task_id", task_number)) != task_number
    ):
        raise ValueError(f"Invalid unique_id or task_id for {task}: {sample_id!r}.")
    return sample_id


def _audio_features(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    features = {}
    for row in read_jsonl(path):
        video_id = row.get("video_id")
        audio_feature_path = normalize_inputs(row.get("inputs", row), path.parent).get("audio_feature_path")
        if not isinstance(video_id, str) or not video_id.strip() or audio_feature_path is None:
            raise ValueError("Audio index rows require video_id and audio_feature_path.")
        if video_id in features:
            raise ValueError(f"Duplicate audio feature entry for {video_id!r}.")
        features[video_id] = audio_feature_path
    return features


def read_trace_queries(
    path: Path,
    *,
    task: str,
    instructions: Path,
    media_root: Path,
    audio_index: Path | None = None,
    field_paths: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Read the released task file without passing reference answers to the model."""
    if task not in TRACE_TASKS:
        raise ValueError(f"Unknown TRACE task {task!r}.")
    instruction = instructions.read_text(encoding="utf-8-sig").strip()
    if not instruction:
        raise ValueError(f"Empty task instruction file: {instructions}.")
    if field_paths is not None:
        if not isinstance(field_paths, dict) or not field_paths:
            raise ValueError("The TRACE field mapping must be a non-empty JSON object.")
        field_paths = _parse_field_paths(field_paths, field_paths.keys())
    names = list(field_paths) if field_paths is not None else [TRACE_ANSWER_FIELD]
    audio = _audio_features(audio_index)
    queries = []
    for row in read_jsonl(path):
        sample_id = _trace_id(row, task)
        video_id = row.get("video_id")
        if not isinstance(video_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", video_id):
            raise ValueError(f"{sample_id}: invalid local video_id: {video_id!r}.")
        video = media_root / "videos" / f"{video_id}.mp4"
        if not video.is_file():
            raise FileNotFoundError(f"{sample_id}: {video}")
        question = row.get("question")
        if (
            not isinstance(question, list)
            or not question
            or any(not isinstance(line, str) for line in question)
        ):
            raise ValueError(f"{sample_id}: question must be a non-empty list of strings.")
        known = row.get("known_fields", {})
        if not isinstance(known, dict):
            raise ValueError(f"{sample_id}: known_fields must be an object.")
        given = {
            name: value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            for name, value in known.items()
        }
        if conflicts := set(names) & given.keys():
            raise ValueError(f"{sample_id}: queries overlap given fields: {sorted(conflicts)}.")
        prompt = instruction + "\n\n" + "\n".join(question)
        for suffix in (".srt", ".vtt"):
            subtitle = media_root / "subtitles" / (video_id + suffix)
            if subtitle.is_file():
                prompt += "\n\nSubtitles:\n" + subtitle.read_text(encoding="utf-8-sig")
                break
        inputs = {"text": prompt, "video_path": str(video.resolve())}
        if video_id in audio:
            inputs["audio_feature_path"] = audio[video_id]
        query = {
            "sample_id": sample_id,
            "dataset": TRACE_DATASET,
            "inputs": inputs,
            "given_fields": given,
            "query_fields": names,
            "trace_task": task,
        }
        if field_paths is not None:
            query["trace_field_paths"] = field_paths
        queries.append(query)
    return list(index_records(queries).values())


def _parse_field_paths(paths: Any, names: Iterable[str]) -> dict[str, list[str]]:
    if not isinstance(paths, dict) or paths.keys() != set(names):
        raise ValueError("trace_field_paths must assign one JSON key path to each query field.")
    used = set()
    for field, path in paths.items():
        if not isinstance(field, str) or not field.strip():
            raise ValueError("A TRACE query field needs a non-empty name.")
        if (
            not isinstance(path, list)
            or not path
            or any(not isinstance(part, str) or not part for part in path)
        ):
            raise ValueError(f"{field}: expected a list of non-empty JSON keys.")
        used.add(tuple(path))
    if len(used) != len(paths) or any(path[:i] in used for path in used for i in range(1, len(path))):
        raise ValueError("TRACE paths must be distinct and cannot overlap.")
    return paths


def _trace_answer(row: Mapping[str, Any]) -> dict[str, Any]:
    prediction = _as_field_mapping(row.get("prediction"), "prediction")
    if prediction.keys() == {TRACE_ANSWER_FIELD} and "trace_field_paths" not in row:
        answer = json.loads(prediction[TRACE_ANSWER_FIELD])
        if not isinstance(answer, dict) or not answer:
            raise ValueError("Expected a non-empty JSON object for answer_json.")
        return answer

    answer: dict[str, Any] = {}
    for field, path in _parse_field_paths(row.get("trace_field_paths"), prediction).items():
        branch = answer
        for name in path[:-1]:
            branch = branch.setdefault(name, {})
        # Structured field values should be emitted as JSON values when the task
        # expects an array, object, booleans or numbers. Free text stays a string.
        try:
            value = json.loads(prediction[field])
        except ValueError:
            value = prediction[field]
        branch[path[-1]] = value
    return answer


def export_trace(
    predictions: list[dict[str, Any]],
    reference: list[dict[str, Any]],
    task: str,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Align all benchmark IDs and retain invalid outputs in the handoff."""
    expected = [_trace_id(row, task) for row in reference]
    if len(set(expected)) != len(expected):
        raise ValueError("The TRACE reference contains duplicate unique IDs.")
    by_id = {}
    for key, row in index_records(predictions).items():
        if key[0] != TRACE_DATASET or row.get("trace_task") != task:
            raise ValueError(f"TRACE predictions for {task} required, got {key}.")
        by_id[key[1]] = row
    missing = set(expected) - by_id.keys()
    extra = by_id.keys() - set(expected)
    if missing or extra:
        raise ValueError(
            f"Prediction IDs differ from the reference: "
            f"{len(missing)} missing, {len(extra)} unexpected."
        )
    exported, invalid = [], []
    for sample_id in expected:
        try:
            answer = _trace_answer(by_id[sample_id])
            json.dumps(answer, allow_nan=False)
        except ValueError as exc:
            answer = {}
            invalid.append({"unique_id": sample_id, "reason": str(exc)})
        exported.append({"unique_id": sample_id, "answer": answer})
    return exported, invalid
