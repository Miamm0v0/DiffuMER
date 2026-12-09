"""Match evaluation video IDs before building DiffuMER train and val manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any


VIDEO_ID_FIELDS = ("video_id", "name", "names", "sample_id")
MEDIA_SUFFIXES = {".mp4", ".wav", ".avi", ".mkv", ".mov", ".webm"}


def add_evaluation_holdout_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--exclude-eval-ids",
        type=Path,
        action="append",
        default=[],
        help=(
            "CSV, TXT, JSON, or JSONL with held-out video IDs in the same ID "
            "namespace as MER2025. Repeat to combine evaluation sets."
        ),
    )


def _video_id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty string video ID.")
    filename = PurePosixPath(value.strip().replace("\\", "/"))
    identifier = filename.stem if filename.suffix.lower() in MEDIA_SUFFIXES else filename.name
    if identifier in {"", ".", ".."}:
        raise ValueError(f"Invalid video ID: {value!r}.")
    return identifier


def _record_id(record: Any) -> str:
    if isinstance(record, dict):
        for field in VIDEO_ID_FIELDS:
            if field in record:
                return _video_id(record[field])
        raise ValueError(f"Expected an ID field from {VIDEO_ID_FIELDS}.")
    return _video_id(record)


def _read_evaluation_ids(path: Path, data: bytes) -> set[str]:
    text = data.decode("utf-8-sig")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        reader = csv.DictReader(io.StringIO(text, newline=""))
        fields = reader.fieldnames or []
        key = next((field for field in VIDEO_ID_FIELDS if field in fields), None)
        if key is None:
            raise ValueError(f"Expected a CSV ID column from {VIDEO_ID_FIELDS}.")
        ids = {_video_id(row[key]) for row in reader}
    elif suffix == ".txt":
        ids = {_video_id(line) for line in text.splitlines() if line.strip()}
    elif suffix == ".json":
        records = json.loads(text)
        if not isinstance(records, list):
            raise ValueError("Expected a JSON array of video IDs or annotation records.")
        ids = {_record_id(record) for record in records}
    elif suffix == ".jsonl":
        ids = {_record_id(json.loads(line)) for line in text.splitlines() if line.strip()}
    else:
        raise ValueError("Use CSV, TXT, JSON, or JSONL for evaluation video IDs.")
    if not ids:
        raise ValueError("Evaluation ID list is empty.")
    return ids


def evaluation_overlap(
    candidate_ids: Iterable[str],
    evaluation_files: Sequence[Path],
) -> tuple[set[str], dict[str, Any]]:
    """Return original matching candidate IDs and an auditable overlap summary.

    Comparing filename stems handles path and extension differences. Any
    re-encoded or renamed clips with different IDs require a source ID map.
    """
    canonical_ids = {sample_id: _video_id(sample_id) for sample_id in candidate_ids}
    candidates = set(canonical_ids.values())
    holdout_ids: set[str] = set()
    sources = []
    paths = dict.fromkeys(path.expanduser().resolve() for path in evaluation_files)
    for path in paths:
        data = path.read_bytes()
        try:
            ids = _read_evaluation_ids(path, data)
        except (ValueError, csv.Error) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        holdout_ids.update(ids)
        sources.append({
            "path": str(path),
            "sha256": hashlib.sha256(data).hexdigest(),
            "video_id_count": len(ids),
            "matched_video_id_count": len(ids & candidates),
        })

    excluded = {
        sample_id for sample_id, video_id in canonical_ids.items()
        if video_id in holdout_ids
    }
    return excluded, {
        "sources": sources,
        "unique_evaluation_video_id_count": len(holdout_ids),
        "candidate_count": len(canonical_ids),
        "excluded_count": len(excluded),
        "excluded_sample_ids": sorted(excluded),
        "remaining_candidate_count": len(canonical_ids) - len(excluded),
    }
