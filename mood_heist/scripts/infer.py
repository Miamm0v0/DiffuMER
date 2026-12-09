"""Generate answers for normalized queries or local TRACE-Bench items."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mood_heist.trace import (
    TRACE_DATASET, TRACE_TASKS, read_query_manifest, read_trace_queries, write_output,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-config", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "trace_eval.yaml")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trace-task", choices=TRACE_TASKS)
    parser.add_argument("--instructions", type=Path)
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--audio-index", type=Path)
    parser.add_argument(
        "--field-mapping",
        type=Path,
        help="TRACE query names and official JSON key paths, as a JSON object.",
    )
    args = parser.parse_args()

    if args.output.resolve() in {
        path.resolve()
        for path in (
            args.input, args.config, args.training_config, args.checkpoint,
            args.instructions, args.audio_index, args.field_mapping,
        )
        if path is not None
    }:
        parser.error("--output must differ from the input files.")
    if args.trace_task:
        if args.instructions is None or args.media_root is None:
            parser.error("--trace-task requires --instructions and --media-root.")
        mapping = None
        if args.field_mapping is not None:
            mapping = json.loads(args.field_mapping.read_text(encoding="utf-8-sig"))
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError("--field-mapping must contain a non-empty JSON object.")
        samples = read_trace_queries(
            args.input,
            task=args.trace_task,
            instructions=args.instructions,
            media_root=args.media_root,
            audio_index=args.audio_index,
            field_paths=mapping,
        )
    else:
        if args.instructions or args.media_root or args.audio_index or args.field_mapping:
            parser.error("Raw TRACE arguments require --trace-task.")
        samples = read_query_manifest(args.input)

    from mood_heist.canvas import CanvasBuilder
    from mood_heist.checkpoint import load_weights
    from mood_heist.inference import generate
    from mood_heist.model import MoodHeistModel
    from mood_heist.trainer import read_config

    training = read_config(args.training_config)
    settings = read_config(args.config)
    inference = settings.get("inference", {})
    batch_size = int(inference.get("batch_size", 1))
    steps = int(inference.get("steps", 32))
    if batch_size < 1 or steps < 1:
        raise ValueError("inference.batch_size and inference.steps must be positive.")

    canvas = dict(training.get("canvas", {}))
    limits = dict(canvas.get("field_token_limits") or {})
    limits.update(settings.get("field_token_limits", {}))
    canvas["field_token_limits"] = limits
    model = MoodHeistModel.from_config(training["model"], PROJECT_ROOT.parent)
    load_weights(model, args.checkpoint)
    builder = CanvasBuilder(model.tokenizer, model.mask_token_id, **canvas)

    trace_samples = [sample for sample in samples if sample["dataset"] == TRACE_DATASET]
    if trace_samples:
        if len(trace_samples) != len(samples):
            raise ValueError("Use separate inference runs for TRACE and external validation.")
        budget = int(inference.get("trace_text_tokens", model.settings["max_text_tokens"]))
        if not 1 <= budget <= model.settings["max_context_tokens"]:
            raise ValueError("inference.trace_text_tokens must fit the model context.")
        for sample in trace_samples:
            text = sample["inputs"].get("text", "")
            length = len(model.tokenizer.encode(f"\n{text}", add_special_tokens=False))
            if length > budget:
                raise ValueError(
                    f"{sample['sample_id']}: TRACE prompt needs {length} text tokens, "
                    f"exceeding inference.trace_text_tokens={budget}."
                )
        model.settings["max_text_tokens"] = budget

    def predict():
        for offset in range(0, len(samples), batch_size):
            batch = samples[offset:offset + batch_size]
            predictions = generate(model, builder, batch, steps=steps)
            for sample, prediction in zip(batch, predictions, strict=True):
                row = {
                    "sample_id": sample["sample_id"],
                    "dataset": sample["dataset"],
                    "prediction": prediction,
                }
                for name in ("trace_task", "trace_field_paths"):
                    if name in sample:
                        row[name] = sample[name]
                yield row

    write_output(args.output, predict(), jsonl=True)


if __name__ == "__main__":
    main()
