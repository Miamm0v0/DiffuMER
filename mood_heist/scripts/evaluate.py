"""Calculate external validation diagnostics or export TRACE-Bench answers."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mood_heist.trace import (
    TRACE_DATASET, TRACE_TASKS, export_trace, index_records, read_jsonl, write_output,
)


def _field_scores(predicted: str, reference: str) -> tuple[float, float, bool]:
    pred, ref = (" ".join(text.casefold().split()) for text in (predicted, reference))
    pred_tokens, ref_tokens = [re.findall(r"\w+|[^\w\s]", text) for text in (pred, ref)]
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    length = len(pred_tokens) + len(ref_tokens)
    return float(pred == ref), 2 * common / length if length else 1.0, not pred


def _summary(scores: Iterable[tuple[float, float, bool]]) -> dict[str, float | int]:
    values = list(scores)
    exact, f1, empty = zip(*values, strict=True)
    return {
        "count": len(values),
        "normalized_exact_match": sum(exact) / len(values),
        "token_f1": sum(f1) / len(values),
        "empty_predictions": sum(empty),
    }


def _validation(predictions, reference) -> dict:
    predicted = index_records(predictions)
    expected = index_records(reference)
    if missing := expected.keys() - predicted.keys():
        raise ValueError(f"Missing predictions for {len(missing)} validation samples.")
    if extra := predicted.keys() - expected.keys():
        raise ValueError(f"Unexpected predictions for {len(extra)} samples.")

    by_field = defaultdict(list)
    for key, row in expected.items():
        dataset, sample_id = key
        if dataset == TRACE_DATASET or row.get("split") != "validation":
            raise ValueError(f"{key}: external diagnostics require validation split rows.")
        targets = row.get("targets")
        if not isinstance(targets, dict) or not targets:
            raise ValueError(f"{sample_id}: expected non-empty reference targets.")
        names = row.get("query_fields", list(targets))
        predictions_for_sample = predicted[key].get("prediction")
        if (
            not isinstance(names, list)
            or not names
            or any(not isinstance(name, str) or name not in targets for name in names)
            or len(names) != len(set(names))
            or not isinstance(predictions_for_sample, dict)
            or predictions_for_sample.keys() != set(names)
        ):
            raise ValueError(f"{sample_id}: predictions must match the requested reference fields.")
        for name in names:
            pred, ref = predictions_for_sample[name], targets[name]
            if not isinstance(pred, str) or not isinstance(ref, str) or not ref.strip():
                raise ValueError(f"{sample_id}/{name}: expected text and a non-empty reference.")
            by_field[dataset, name].append(_field_scores(pred, ref))

    by_dataset = defaultdict(dict)
    for (dataset, name), scores in sorted(by_field.items()):
        by_dataset[dataset][name] = _summary(scores)
    return {
        "mode": "external_validation_text_matching",
        "samples": len(expected),
        "overall_by_field_instance": _summary(score for values in by_field.values() for score in values),
        "by_dataset_and_field": dict(by_dataset),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("validation", "trace"))
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trace-task", choices=TRACE_TASKS)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    if args.mode == "trace" and args.trace_task is None:
        parser.error("TRACE export requires --trace-task.")
    if args.mode == "validation" and (args.trace_task is not None or args.report is not None):
        parser.error("--trace-task and --report apply only to TRACE export.")
    inputs = {args.reference.resolve(), args.predictions.resolve()}
    if args.output.resolve() in inputs:
        parser.error("--output must differ from the input files.")
    report = args.report or args.output.with_name(args.output.name + ".report.json")
    if args.mode == "trace" and report.resolve() in {*inputs, args.output.resolve()}:
        parser.error("--report must differ from the prediction and reference paths.")

    predictions = read_jsonl(args.predictions)
    reference = read_jsonl(args.reference)
    if args.mode == "validation":
        write_output(args.output, [_validation(predictions, reference)], jsonl=False)
        return

    answers, invalid = export_trace(predictions, reference, args.trace_task)
    write_output(args.output, answers, jsonl=True)
    write_output(
        report,
        [{
            "mode": "trace_bench_answer_export",
            "task": args.trace_task,
            "reference_items": len(reference),
            "exported_items": len(answers),
            "invalid_count": len(invalid),
            "invalid_answers": invalid,
        }],
        jsonl=False,
    )


if __name__ == "__main__":
    main()
