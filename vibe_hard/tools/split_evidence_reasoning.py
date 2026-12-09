"""Heuristically split MER-Caption+ reasoning into DiffuMER target fields.

The source ``reason`` column is generated free-form text rather than structured
human evidence annotations. Outputs from this script are therefore weak labels:
review low-confidence rows before using them as trusted supervision.

Example:

    python vibe_hard/tools/split_evidence_reasoning.py \
        --input data/mer2025-dataset/track3_train_mercaptionplus.csv \
        --output data/mer2025-dataset/track3_train_mercaptionplus.split.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any


DEFAULT_INPUT = Path("data/mer2025-dataset/track3_train_mercaptionplus.csv")
DEFAULT_OUTPUT = Path(
    "data/mer2025-dataset/track3_train_mercaptionplus.split.jsonl"
)

QUOTE_PATTERNS = (
    re.compile(
        r"(?is)\b(?:caption|subtitle)(?:ed)?(?:\s+content)?\s*"
        r"(?:reads?|says?|is|:)?\s*[:：]?\s*[\"“](.*?)[\"”]"
    ),
    re.compile(
        r"(?is)\b(?:caption|subtitle)(?:ed)?[^\"“]{0,100}[\"“](.*?)[\"”]"
    ),
)

AUDIO_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\baudio\b",
        r"\bvoice\b",
        r"\bvocal\w*\b",
        r"\btone\b",
        r"\bpitch\w*\b",
        r"\bintonation\b",
        r"\bspeech\b",
        r"\bspeaking\b",
        r"\bpace\b",
        r"\bvolume\b",
        r"\bbreath\w*\b",
        r"\bmusic\b",
        r"\bsound\w*\b",
        r"\bpronunciation\b",
    )
)

VISUAL_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bvideo\b",
        r"\bvisual\w*\b",
        r"\bfacial\b",
        r"\bbody language\b",
        r"\bposture\b",
        r"\bgesture\w*\b",
        r"\bgaze\b",
        r"\beyebrow\w*\b",
        r"\bmouth\b",
        r"\bsmil\w*\b",
        r"\battire\b",
        r"\bwearing\b",
        r"\bappearance\b",
        r"\benvironment\b",
        r"\bscene\b",
        r"\b(?:man|woman|boy|girl|person|individual|speaker)(?:'s|s')?"
        r"[^.!?]{0,60}\bexpression\w*\b",
        r"\bexpression\w*\b[^.!?]{0,60}\bvideo\b",
    )
)

REASONING_TRANSITION = re.compile(
    r"(?i)\b(?:"
    r"we can infer|it can be inferred|we can deduce|it can be deduced|"
    r"we can speculate|this suggests|this indicates|therefore|thus|hence|"
    r"overall|it is not possible to|we cannot determine|we can't determine"
    r")\b"
)

REASONING_HINT = re.compile(
    r"(?i)\b(?:might|may|could|likely|possibly|probably|infer|deduc|"
    r"speculat|therefore|suggest|indicat|express|convey|reflect|align|"
    r"consistent|emotional state|emotion)\w*\b"
)

CONTINUATION = re.compile(
    r"(?i)^(?:which|showing|indicating|suggesting|characterized by|"
    r"featuring|with|including|such as)\b"
)

CLAUSE_SPLIT = re.compile(
    r"(?<=[.!?])\s+|;\s*|,\s+(?=(?:and|while|whereas|meanwhile|"
    r"along with|as well as|based on|according to|given)\b)",
    re.IGNORECASE,
)

TEMPLATE_ONLY = re.compile(
    r"(?i)^(?:in the text|the caption|caption content|the subtitle|"
    r"subtitle content|with subtitles?)\s*[:,]?\s*$"
)


def _normalize_space(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" \t\r\n,;:")


def _matches_any(value: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    return any(pattern.search(value) for pattern in patterns)


def _deduplicate(parts: Iterable[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for part in parts:
        normalized = _normalize_space(part)
        if not normalized:
            continue
        key = normalized.casefold().rstrip(".")
        if key in seen:
            continue
        seen.add(key)
        result.append(normalized)
    return result


def _join(parts: Iterable[str]) -> str | None:
    values = _deduplicate(parts)
    if not values:
        return None
    return " ".join(
        value if value.endswith((".", "!", "?")) else f"{value}."
        for value in values
    )


def _extract_text_evidence(reason: str) -> tuple[str | None, str]:
    for pattern in QUOTE_PATTERNS:
        match = pattern.search(reason)
        if match is None:
            continue
        evidence = _normalize_space(match.group(1))
        # Remove the template plus quoted caption, leaving modality descriptions.
        remaining = _normalize_space(reason[:match.start()] + " " + reason[match.end():])
        remaining = re.sub(
            r"(?i)^in the text\s*,?\s*",
            "",
            remaining,
        )
        return evidence or None, remaining
    return None, reason


def _split_transition(clause: str) -> tuple[str, str | None]:
    match = REASONING_TRANSITION.search(clause)
    if match is None:
        return clause, None
    before = _normalize_space(clause[:match.start()])
    after = _normalize_space(clause[match.start():])
    return before, after or None


def split_reason(reason: str) -> dict[str, Any]:
    """Split one free-form reason into weak evidence/reasoning labels."""
    reason = _normalize_space(reason)
    if not reason:
        raise ValueError("reason cannot be empty.")

    text_evidence, remaining = _extract_text_evidence(reason)
    audio_parts: list[str] = []
    visual_parts: list[str] = []
    reasoning_parts: list[str] = []
    issues: list[str] = []
    last_modalities: set[str] = set()

    clauses = [
        _normalize_space(clause)
        for clause in CLAUSE_SPLIT.split(remaining)
        if _normalize_space(clause)
    ]
    for clause in clauses:
        evidence_clause, inferred_clause = _split_transition(clause)
        audio = _matches_any(evidence_clause, AUDIO_PATTERNS)
        visual = _matches_any(evidence_clause, VISUAL_PATTERNS)
        modalities = {
            name
            for name, present in (("audio", audio), ("visual", visual))
            if present
        }

        if not modalities and last_modalities and CONTINUATION.search(evidence_clause):
            modalities = set(last_modalities)
        if modalities == {"audio", "visual"}:
            issues.append("mixed_audio_visual_clause")
        if "audio" in modalities:
            audio_parts.append(evidence_clause)
        if "visual" in modalities:
            visual_parts.append(evidence_clause)
        if modalities:
            last_modalities = modalities
        else:
            last_modalities = set()
            if (
                evidence_clause
                and not TEMPLATE_ONLY.fullmatch(evidence_clause)
                and REASONING_HINT.search(evidence_clause)
            ):
                reasoning_parts.append(evidence_clause)

        if inferred_clause is not None:
            reasoning_parts.append(inferred_clause)
            last_modalities = set()

    audio_evidence = _join(audio_parts)
    visual_evidence = _join(visual_parts)
    reasoning = _join(reasoning_parts)

    fields = {
        "visual_evidence": visual_evidence,
        "audio_evidence": audio_evidence,
        "text_evidence": text_evidence,
        "reasoning": reasoning,
    }
    for name, value in fields.items():
        if value is None:
            issues.append(f"missing_{name}")
        elif len(value.split()) < 3:
            issues.append(f"short_{name}")

    if reasoning is not None and (
        _matches_any(reasoning, AUDIO_PATTERNS)
        or _matches_any(reasoning, VISUAL_PATTERNS)
    ):
        issues.append("reasoning_contains_modality_description")

    present_count = sum(value is not None for value in fields.values())
    score = present_count / len(fields)
    if "mixed_audio_visual_clause" in issues:
        score -= 0.1
    if "reasoning_contains_modality_description" in issues:
        score -= 0.1
    score = round(max(0.0, min(1.0, score)), 2)
    confidence = "high" if score >= 0.9 else "medium" if score >= 0.65 else "low"

    return {
        **fields,
        "supervision_mask": {
            name: value is not None
            for name, value in fields.items()
        },
        "parse": {
            "method": "heuristic_weak_labels_v1",
            "confidence": confidence,
            "confidence_score": score,
            "needs_review": bool(issues),
            "issues": sorted(set(issues)),
        },
    }


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"name", "reason"}.issubset(
            reader.fieldnames
        ):
            raise ValueError("Input CSV must contain 'name' and 'reason' columns.")
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError("Input CSV contains no data rows.")
    names = [row["name"].strip() for row in rows]
    if any(not name for name in names):
        raise ValueError("Input CSV contains an empty name.")
    if len(names) != len(set(names)):
        raise ValueError("Input CSV contains duplicate names.")
    return rows


def _flatten_csv_record(record: dict[str, Any]) -> dict[str, Any]:
    mask = record["supervision_mask"]
    parse = record["parse"]
    return {
        "name": record["name"],
        "text_evidence": record["text_evidence"] or "",
        "audio_evidence": record["audio_evidence"] or "",
        "visual_evidence": record["visual_evidence"] or "",
        "reasoning": record["reasoning"] or "",
        "text_evidence_valid": mask["text_evidence"],
        "audio_evidence_valid": mask["audio_evidence"],
        "visual_evidence_valid": mask["visual_evidence"],
        "reasoning_valid": mask["reasoning"],
        "parse_confidence": parse["confidence"],
        "parse_confidence_score": parse["confidence_score"],
        "needs_review": parse["needs_review"],
        "parse_issues": json.dumps(parse["issues"], ensure_ascii=False),
        **(
            {"source_reason": record["source_reason"]}
            if "source_reason" in record
            else {}
        ),
    }


def write_records_atomic(
    records: list[dict[str, Any]],
    output_path: Path,
) -> None:
    suffix = output_path.suffix.lower()
    if suffix not in {".jsonl", ".csv"}:
        raise ValueError("Output path must end in .jsonl or .csv.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        with temporary_path.open("w", encoding="utf-8", newline="") as handle:
            if suffix == ".jsonl":
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False))
                    handle.write("\n")
            else:
                flattened = [_flatten_csv_record(record) for record in records]
                writer = csv.DictWriter(handle, fieldnames=list(flattened[0]))
                writer.writeheader()
                writer.writerows(flattened)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Split MER-Caption+ free-form reasons into weak DiffuMER evidence "
            "and reasoning labels."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--drop-source-reason",
        action="store_true",
        help="Do not retain the original reason field in the output.",
    )
    return parser


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize weak-label coverage across audio/visual/text evidence."""
    evidence_fields = (
        "audio_evidence",
        "visual_evidence",
        "text_evidence",
    )
    present_counts = {
        field: sum(record[field] is not None for record in records)
        for field in (*evidence_fields, "reasoning")
    }
    evidence_count_distribution: Counter[int] = Counter()
    evidence_combinations: Counter[str] = Counter()
    complete_count = 0

    for record in records:
        present_evidence = [
            field.removesuffix("_evidence")
            for field in evidence_fields
            if record[field] is not None
        ]
        evidence_count_distribution[len(present_evidence)] += 1
        combination = "+".join(present_evidence) if present_evidence else "none"
        evidence_combinations[combination] += 1
        if len(present_evidence) == 3 and record["reasoning"] is not None:
            complete_count += 1

    return {
        "present": present_counts,
        "evidence_count": {
            str(count): evidence_count_distribution[count]
            for count in range(4)
        },
        "evidence_combinations": dict(sorted(evidence_combinations.items())),
        "all_evidence_and_reasoning": complete_count,
    }


def main() -> None:
    args = build_argument_parser().parse_args()
    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}; pass --overwrite to replace it."
        )

    rows = read_rows(input_path)
    records: list[dict[str, Any]] = []
    for row in rows:
        reason = row["reason"].strip()
        result = split_reason(reason)
        record: dict[str, Any] = {"name": row["name"].strip(), **result}
        if not args.drop_source_reason:
            record["source_reason"] = reason
        records.append(record)

    write_records_atomic(records, output_path)
    confidence_counts = {
        level: sum(
            record["parse"]["confidence"] == level
            for record in records
        )
        for level in ("high", "medium", "low")
    }
    missing_counts = {
        field: sum(record[field] is None for record in records)
        for field in (
            "text_evidence",
            "audio_evidence",
            "visual_evidence",
            "reasoning",
        )
    }
    print(
        json.dumps(
            {
                "input": str(input_path),
                "output": str(output_path),
                "records": len(records),
                "coverage": summarize_records(records),
                "confidence": confidence_counts,
                "missing": missing_counts,
                "warning": "Outputs are heuristic weak labels, not human ground truth.",
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
