"""Build strict DiffuMER manifests from split MER2025 weak annotations.

The evidence/reasoning input is produced by ``split_evidence_reasoning.py``.
Records with all four generated fields, high parse confidence, and no review
flag are assigned to train/validation manifests. Every other merged record is
preserved in ``review.jsonl`` rather than silently discarded.

Example:

    python vibe_hard/tools/build_weak_supervision_manifest.py \
        --evidence-jsonl /data/liyanhong/DiffuMER/data/mer2025-dataset/track3_train_mercaptionplus.split.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

VIBE_HARD_ROOT = PROJECT_ROOT / "vibe_hard"
if str(VIBE_HARD_ROOT) not in sys.path:
    sys.path.insert(0, str(VIBE_HARD_ROOT))

from diffumer.data.schema import EMERSample, EMERTarget, MultimodalInput  # noqa: E402
from vibe_hard.tools.evaluation_holdout import (  # noqa: E402
    add_evaluation_holdout_argument,
    evaluation_overlap,
)
from vibe_hard.tools.prepare_data import (  # noqa: E402
    choose_transcript,
    parse_openset_labels,
    path_for_manifest,
    read_csv_index,
    stable_validation_assignment,
)


DEFAULT_EVIDENCE_JSONL = Path(
    "/data/liyanhong/DiffuMER/data/mer2025-dataset/"
    "track3_train_mercaptionplus.split.jsonl"
)
DATASET_NAME = "MER2025/MER-Caption+ weak evidence"
WEAK_TARGET_FIELDS = (
    "visual_evidence",
    "audio_evidence",
    "text_evidence",
    "reasoning",
)


def read_evidence_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Evidence JSONL does not exist: {path}")
    records: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} must contain a JSON object.")
            name = record.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"Missing name in {path} at line {line_number}.")
            name = name.strip()
            if name in seen_names:
                raise ValueError(f"Duplicate name {name!r} in {path}.")
            seen_names.add(name)
            record["name"] = name
            records.append(record)
    if not records:
        raise ValueError(f"Evidence JSONL contains no records: {path}")
    return records


def strict_filter_reasons(record: dict[str, Any]) -> tuple[str, ...]:
    reasons: list[str] = []
    for field_name in WEAK_TARGET_FIELDS:
        value = record.get(field_name)
        if not isinstance(value, str) or not value.strip():
            reasons.append(f"missing_{field_name}")

    parse = record.get("parse")
    if not isinstance(parse, dict):
        reasons.append("missing_parse_metadata")
        return tuple(reasons)
    if parse.get("confidence") != "high":
        reasons.append("confidence_not_high")
    if parse.get("needs_review") is not False:
        reasons.append("needs_review")
    return tuple(reasons)


def write_jsonl_atomic(samples: Iterable[EMERSample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as handle:
            for sample in samples:
                handle.write(json.dumps(sample.to_dict(), ensure_ascii=False))
                handle.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def write_json_atomic(value: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _optional_text(record: dict[str, Any], field_name: str) -> str | None:
    value = record.get(field_name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(
            f"{record['name']}: {field_name} must be a string or null."
        )
    value = value.strip()
    return value or None


def _default_output_dir(evidence_path: Path) -> Path:
    data_directory = evidence_path.parent.parent
    return data_directory / "processed" / "mer2025_weak_supervision"


def build_manifests(args: argparse.Namespace) -> dict[str, Any]:
    evidence_path = args.evidence_jsonl.expanduser().resolve()
    source_root = evidence_path.parent
    emotion_path = (
        args.emotion_csv.expanduser().resolve()
        if args.emotion_csv is not None
        else source_root / "track2_train_mercaptionplus.csv"
    )
    subtitle_path = (
        args.subtitle_csv.expanduser().resolve()
        if args.subtitle_csv is not None
        else source_root / "subtitle_chieng.csv"
    )
    media_root = (
        args.media_root.expanduser().resolve()
        if args.media_root is not None
        else source_root
    )
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else _default_output_dir(evidence_path).resolve()
    )

    output_paths = {
        "train": output_dir / "train.jsonl",
        "val": output_dir / "val.jsonl",
        "review": output_dir / "review.jsonl",
        "info": output_dir / "dataset_info.json",
    }
    existing = [path for path in output_paths.values() if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Output files already exist; pass --overwrite to replace them: "
            + ", ".join(str(path) for path in existing)
        )

    evidence_records = read_evidence_jsonl(evidence_path)
    _, emotion_rows = read_csv_index(
        emotion_path,
        value_columns=("openset",),
    )
    _, subtitle_rows = read_csv_index(
        subtitle_path,
        value_columns=("chinese", "english"),
    )
    evidence_names = {record["name"] for record in evidence_records}
    missing_emotion = sorted(evidence_names - set(emotion_rows))
    missing_subtitle = sorted(evidence_names - set(subtitle_rows))
    if missing_emotion or missing_subtitle:
        raise ValueError(
            "Annotation IDs do not match: "
            f"missing emotion={missing_emotion[:5]}, "
            f"missing subtitle={missing_subtitle[:5]}."
        )

    excluded_ids: set[str] = set()
    evaluation_exclusion = None
    if evaluation_files := getattr(args, "exclude_eval_ids", []):
        excluded_ids, evaluation_exclusion = evaluation_overlap(
            evidence_names, evaluation_files,
        )
        if len(excluded_ids) == len(evidence_names):
            raise ValueError("Evaluation holdout excludes all weak-supervision candidates.")

    samples: dict[str, list[EMERSample]] = {
        "train": [],
        "val": [],
        "review": [],
    }
    exclusion_counts: Counter[str] = Counter()
    missing_media_counts: Counter[str] = Counter()
    transcript_source_counts: Counter[str] = Counter()

    for record in evidence_records:
        sample_id = record["name"]
        if sample_id in excluded_ids:
            continue
        filter_reasons = list(strict_filter_reasons(record))
        labels = parse_openset_labels(emotion_rows[sample_id]["openset"])
        transcript, language, transcript_source = choose_transcript(
            subtitle_rows[sample_id],
            args.transcript_language,
        )
        transcript_source_counts[transcript_source] += 1
        if not transcript.strip() and args.require_transcript:
            filter_reasons.append("missing_transcript")

        audio_path = media_root / "audio" / f"{sample_id}.wav"
        video_path = media_root / "video" / "video" / f"{sample_id}.mp4"
        media_available = {
            "audio": audio_path.is_file(),
            "video": video_path.is_file(),
        }
        for modality, available in media_available.items():
            if not available:
                missing_media_counts[modality] += 1
                if args.require_media:
                    filter_reasons.append(f"missing_{modality}")

        strict = not filter_reasons
        if strict:
            split = (
                "val"
                if stable_validation_assignment(
                    sample_id,
                    validation_ratio=args.validation_ratio,
                    split_seed=args.split_seed,
                )
                else "train"
            )
        else:
            split = "train"
            for reason in set(filter_reasons):
                exclusion_counts[reason] += 1

        parse = record.get("parse")
        sample = EMERSample(
            schema_version="1.0",
            sample_id=sample_id,
            dataset=DATASET_NAME,
            split=split,
            inputs=MultimodalInput(
                video_path=path_for_manifest(video_path, output_dir),
                audio_path=path_for_manifest(audio_path, output_dir),
                audio_feature_path=None,
                transcript=transcript,
                language=language,
            ),
            target=EMERTarget(
                visual_evidence=_optional_text(record, "visual_evidence"),
                audio_evidence=_optional_text(record, "audio_evidence"),
                text_evidence=_optional_text(record, "text_evidence"),
                reasoning=_optional_text(record, "reasoning"),
                emotion=", ".join(labels),
            ),
            metadata={
                "source_dataset": "MER2025",
                "source_subset": "MER-Caption+",
                "emotion_labels": labels,
                "transcript_source": transcript_source,
                "media_available": media_available,
                "weak_supervision": True,
                "weak_label_method": (
                    parse.get("method") if isinstance(parse, dict) else None
                ),
                "weak_label_parse": parse,
                "strict_training_sample": strict,
                "review_reasons": sorted(set(filter_reasons)),
                "split_method": "stable_sha256" if strict else None,
                "split_seed": args.split_seed if strict else None,
            },
        )
        sample.validate(require_target=True)
        samples[split if strict else "review"].append(sample)

    summary = {
        "dataset": DATASET_NAME,
        "schema_version": "1.0",
        "inputs": {
            "evidence_jsonl": str(evidence_path),
            "emotion_csv": str(emotion_path),
            "subtitle_csv": str(subtitle_path),
            "media_root": str(media_root),
        },
        "strict_filter": {
            "required_targets": list(WEAK_TARGET_FIELDS),
            "confidence": "high",
            "needs_review": False,
            "require_transcript": args.require_transcript,
            "require_media": args.require_media,
        },
        "counts": {
            "input": len(evidence_records),
            "train": len(samples["train"]),
            "val": len(samples["val"]),
            "review": len(samples["review"]),
        },
        "validation_ratio": args.validation_ratio,
        "split_seed": args.split_seed,
        "exclusion_counts": dict(sorted(exclusion_counts.items())),
        "missing_media_counts": dict(sorted(missing_media_counts.items())),
        "transcript_source_counts": dict(sorted(transcript_source_counts.items())),
        "warning": "Evidence and reasoning are heuristic weak labels.",
    }
    if evaluation_exclusion is not None:
        summary["evaluation_exclusion"] = evaluation_exclusion

    write_jsonl_atomic(samples["train"], output_paths["train"])
    write_jsonl_atomic(samples["val"], output_paths["val"])
    write_jsonl_atomic(samples["review"], output_paths["review"])
    write_json_atomic(summary, output_paths["info"])
    return summary


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Merge split MER2025 weak labels, emotions, transcripts, and media "
            "paths into strict DiffuMER train/validation manifests."
        )
    )
    parser.add_argument(
        "--evidence-jsonl",
        type=Path,
        default=DEFAULT_EVIDENCE_JSONL,
    )
    parser.add_argument("--emotion-csv", type=Path, default=None)
    parser.add_argument("--subtitle-csv", type=Path, default=None)
    parser.add_argument("--media-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--transcript-language",
        choices=("english", "chinese", "prefer-english", "prefer-chinese"),
        default="prefer-english",
    )
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--split-seed", type=int, default=2025)
    add_evaluation_holdout_argument(parser)
    parser.add_argument(
        "--require-transcript",
        action="store_true",
        help="Send records with an empty input transcript to review.jsonl.",
    )
    parser.add_argument(
        "--require-media",
        action="store_true",
        help="Send records with missing audio/video files to review.jsonl.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    summary = build_manifests(args)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
