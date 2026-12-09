"""Collect Stage 3 drafts and assemble reviewed training samples.

Collect produces candidates from training-set model predictions, references,
or user-supplied replacements. Preserve the candidate ID, source, and text
when reviewing. Add an ``annotations`` object and an optional ``repairs``
list. Each repair supplies ``block_name``, ``scope``, and the complete
``corrected_text`` of that block. Span repairs also specify zero-based
``unit_indices`` within the draft block. Use block scope for length changes.

An accepted, equivalent, or supported cross-modal difference can receive
verifier labels with no repair. Building the manifest consumes those labels
as supplied. It does not derive them from reference equality or predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

VIBE_HARD_ROOT = PROJECT_ROOT / "vibe_hard"
if str(VIBE_HARD_ROOT) not in sys.path:
    sys.path.insert(0, str(VIBE_HARD_ROOT))

from diffumer.data.schema import EMERSample, TARGET_BLOCKS  # noqa: E402
from vibe_hard.tools.prepare_data import path_for_manifest  # noqa: E402


def read_jsonl(path: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            location = f"{path}:{line_number}"
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{location}: invalid JSON: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{location}: expected a JSON object.")
            yield location, record


def write_jsonl_atomic(
    records: Iterable[dict[str, Any]], path: Path, *, overwrite: bool
) -> int:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {path}. Pass --overwrite to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
        encoding="utf-8", newline="\n", delete=False,
    ) as handle:
        temporary_path = Path(handle.name)
        try:
            count = 0
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                count += 1
            if not count:
                raise ValueError("No Stage 3 records were produced.")
            handle.close()
            if overwrite:
                os.replace(temporary_path, path)
            else:
                # Publish only if the destination remains absent, even with concurrent writers.
                os.link(temporary_path, path)
        finally:
            handle.close()
            temporary_path.unlink(missing_ok=True)
    return count


def read_train_samples(path: Path) -> dict[str, EMERSample]:
    samples: dict[str, EMERSample] = {}
    for location, record in read_jsonl(path):
        try:
            sample = EMERSample.from_dict(record)
            sample.validate(require_target=True)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{location}: invalid base sample: {exc}") from exc
        if sample.split != "train":
            raise ValueError(f"{location}: the base manifest must contain only train samples.")
        if sample.sample_id in samples:
            raise ValueError(f"{location}: duplicate base sample_id {sample.sample_id!r}.")
        samples[sample.sample_id] = sample
    if not samples:
        raise ValueError(f"{path}: no train samples found.")
    return samples


def get_base_sample(
    samples: dict[str, EMERSample], sample_id: Any, location: str
) -> EMERSample:
    if not isinstance(sample_id, str) or sample_id not in samples:
        raise ValueError(f"{location}: {sample_id!r} is not a sample in the base train manifest.")
    return samples[sample_id]


def normalize_draft(
    value: Any, location: str, *, allow_empty: bool = False
) -> dict[str, str | None]:
    if not isinstance(value, dict) or set(value) - set(TARGET_BLOCKS):
        raise ValueError(f"{location}: draft must be an object with known target block names.")
    draft = {block: value.get(block) for block in TARGET_BLOCKS}
    if any(text is not None and not isinstance(text, str) for text in draft.values()):
        raise ValueError(f"{location}: each draft block must be a string or null.")
    if not allow_empty and not any(text and text.strip() for text in draft.values()):
        raise ValueError(f"{location}: draft has no visible text.")
    return draft


def draft_record(
    base: EMERSample, draft: dict[str, str | None], source: dict[str, Any]
) -> dict[str, Any]:
    packet = {
        "base_sample_id": base.sample_id,
        "dataset": base.dataset,
        "draft": draft,
        "source": source,
    }
    canonical_json = json.dumps(packet, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return {"draft_id": f"stage3-{digest}", **packet}


def collect_drafts(
    args: argparse.Namespace,
    samples: dict[str, EMERSample],
    skipped: Counter[str],
) -> Iterator[dict[str, Any]]:
    if args.include_reference:
        for sample in samples.values():
            draft = normalize_draft(asdict(sample.target), sample.sample_id)
            yield draft_record(sample, draft, {"kind": "reference"})

    for path in args.predictions:
        source = {"kind": "prediction", "file": path_for_manifest(path, args.manifest.parent)}
        for location, record in read_jsonl(path):
            sample = get_base_sample(samples, record.get("sample_id"), location)
            if record.get("split", "train") != "train" or (
                "dataset" in record and record["dataset"] != sample.dataset
            ):
                raise ValueError(f"{location}: prediction does not match the base train sample.")
            draft = normalize_draft(record.get("prediction"), location, allow_empty=True)
            if not any(text and text.strip() for text in draft.values()):
                skipped["empty_predictions"] += 1
                continue
            yield draft_record(sample, draft, source)

    for path in args.replacements:
        source_path = path_for_manifest(path, args.manifest.parent)
        for location, rule in read_jsonl(path):
            sample = get_base_sample(samples, rule.get("sample_id"), location)
            if rule.get("split", "train") != "train":
                raise ValueError(f"{location}: a replacement must belong to the train split.")
            block, before, after = (rule.get(key) for key in ("block_name", "before", "after"))
            if block not in TARGET_BLOCKS or not isinstance(before, str) or not before.strip():
                raise ValueError(f"{location}: a known block_name and nonblank before text are required.")
            if not isinstance(after, str) or after == before:
                raise ValueError(f"{location}: after must be a string different from before.")
            draft = normalize_draft(asdict(sample.target), location)
            text = draft[block]
            if text is None:
                raise ValueError(f"{location}: the reference block {block!r} is missing.")
            start = text.find(before)
            if start < 0 or text.find(before, start + 1) >= 0:
                raise ValueError(f"{location}: before must match exactly once in {block!r}.")
            draft[block] = text[:start] + after + text[start + len(before):]
            source = {
                "kind": "replacement",
                "file": source_path,
                "block_name": block,
                "before": before,
                "after": after,
            }
            yield draft_record(sample, normalize_draft(draft, location), source)


def collect(args: argparse.Namespace, samples: dict[str, EMERSample]) -> dict[str, Any]:
    if not (args.predictions or args.replacements or args.include_reference):
        raise ValueError("Choose at least one draft source: --predictions, --replacements, or --include-reference.")
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    skipped: Counter[str] = Counter()

    def unique_drafts() -> Iterator[dict[str, Any]]:
        for record in collect_drafts(args, samples, skipped):
            draft_id = record["draft_id"]
            if draft_id not in seen:
                seen.add(draft_id)
                counts[record["source"]["kind"]] += 1
                yield record

    count = write_jsonl_atomic(unique_drafts(), args.output, overwrite=args.overwrite)
    return {"drafts": count, "sources": dict(counts), "skipped": dict(skipped)}


def relocate_paths(record: dict[str, Any], data_root: Path) -> None:
    def relocate(value: str) -> str:
        return str((data_root / Path(value).expanduser()).resolve())

    inputs = record["inputs"]
    for key in ("video_path", "audio_path", "audio_feature_path"):
        if inputs[key]:
            inputs[key] = relocate(inputs[key])
    inputs["frame_paths"] = [relocate(value) for value in inputs["frame_paths"]]
    metadata = record["metadata"]
    if metadata.get("openface_feature_path"):
        metadata["openface_feature_path"] = relocate(metadata["openface_feature_path"])


def build(args: argparse.Namespace, samples: dict[str, EMERSample]) -> dict[str, Any]:
    seen: set[str] = set()
    data_root = args.data_root or args.manifest.parent
    counts: Counter[str] = Counter()
    task_coverage: Counter[str] = Counter(dict.fromkeys((
        "quality", "grounding", "adequacy", "relation", "discrepancy"
    ), 0))

    def reviewed_samples() -> Iterator[dict[str, Any]]:
        for path in args.reviews:
            for location, review in read_jsonl(path):
                sample = get_base_sample(samples, review.get("base_sample_id"), location)
                if review.get("split", "train") != "train":
                    raise ValueError(f"{location}: a reviewed sample must belong to the train split.")
                draft = normalize_draft(review.get("draft"), location)
                source = review.get("source")
                if not isinstance(source, dict) or source.get("kind") not in (
                    "reference", "prediction", "replacement"
                ):
                    raise ValueError(f"{location}: preserve the source object from collect.")
                draft_id = draft_record(sample, draft, source)["draft_id"]
                if (
                    review.get("draft_id") != draft_id
                    or review.get("dataset", sample.dataset) != sample.dataset
                ):
                    raise ValueError(f"{location}: draft ID does not match its base sample, draft, and source.")
                if draft_id in seen:
                    raise ValueError(f"{location}: duplicate reviewed draft_id {draft_id!r}.")
                seen.add(draft_id)
                annotations = review.get("annotations")
                repairs = review.get("repairs", [])
                if not isinstance(annotations, dict) or not isinstance(repairs, list):
                    raise ValueError(f"{location}: annotations must be an object and repairs a list.")
                if set(annotations) - {"units", "relation", "discrepancy"}:
                    raise ValueError(f"{location}: annotations contain unknown fields.")

                record = sample.to_dict()
                record["sample_id"] = draft_id
                record["verification"] = {"draft": draft, "annotations": annotations, "repairs": repairs}
                record["metadata"]["stage3"] = {
                    "base_sample_id": sample.sample_id,
                    "draft_id": draft_id,
                    "source": source,
                }
                try:
                    relocate_paths(record, data_root)
                    validated = EMERSample.from_dict(record)
                    validated.validate(require_target=True)
                except (AttributeError, KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{location}: invalid reviewed sample: {exc}") from exc
                verification = validated.verification
                assert verification is not None
                if verification.repairs:
                    counts["samples_with_repairs"] += 1
                    counts["repairs"] += len(verification.repairs)
                labels = verification.annotations
                for task in ("quality", "grounding", "adequacy"):
                    if any(getattr(unit, task) is not None for unit in labels.units):
                        task_coverage[task] += 1
                task_coverage["relation"] += bool(labels.relation)
                task_coverage["discrepancy"] += bool(labels.discrepancy)
                yield validated.to_dict()

    count = write_jsonl_atomic(reviewed_samples(), args.output, overwrite=args.overwrite)
    return {
        "samples": count,
        "samples_with_repairs": counts["samples_with_repairs"],
        "repairs": counts["repairs"],
        "samples_with_annotations_by_task": dict(task_coverage),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect_parser = commands.add_parser("collect", help="Collect drafts for independent review.")
    collect_parser.add_argument("--predictions", type=Path, action="append", default=[])
    collect_parser.add_argument("--replacements", type=Path, action="append", default=[])
    collect_parser.add_argument("--include-reference", action="store_true")
    build_parser = commands.add_parser("build", help="Export reviewed drafts as a train manifest.")
    build_parser.add_argument("--reviews", type=Path, action="append", required=True)
    build_parser.add_argument("--data-root", type=Path, help="Root used to resolve base manifest media paths.")
    for command in (collect_parser, build_parser):
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.manifest = args.manifest.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.command == "collect":
        args.predictions = [path.expanduser().resolve() for path in args.predictions]
        args.replacements = [path.expanduser().resolve() for path in args.replacements]
        sources = [args.manifest, *args.predictions, *args.replacements]
    else:
        args.reviews = [path.expanduser().resolve() for path in args.reviews]
        if args.data_root is not None:
            args.data_root = args.data_root.expanduser().resolve()
        sources = [args.manifest, *args.reviews]
    if args.output in sources:
        parser.error("--output must differ from the input files.")

    try:
        samples = read_train_samples(args.manifest)
        summary = collect(args, samples) if args.command == "collect" else build(args, samples)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps({**summary, "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
