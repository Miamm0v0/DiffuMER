"""Display DiffuMER canvas traces with zero-based positions and rounds."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import groupby
from pathlib import Path


BLOCKS = (
    ("E_v", "visual_evidence"),
    ("E_a", "audio_evidence"),
    ("E_t", "text_evidence"),
    ("R", "reasoning"),
    ("Y", "emotion"),
)


def interval(first: int, last: int) -> str:
    return str(first) if first == last else f"{first}-{last}"


def position_ranges(positions: list[int] | set[int]) -> str:
    ordered = sorted(set(positions))
    runs = []
    for _, run in groupby(enumerate(ordered), key=lambda pair: pair[1] - pair[0]):
        consecutive = [position for _, position in run]
        runs.append(interval(consecutive[0], consecutive[-1]))
    return ",".join(runs) or "-"


def position_state(token_id: int, active: bool, token_ids: dict[str, int]) -> str:
    if token_id == token_ids["mask"]:
        return "[MASK]"
    if token_id == token_ids["pad"] and (token_id != token_ids["eos"] or not active):
        return "[PAD]"
    if token_id == token_ids["eos"]:
        return "[EOS]"
    return "[UNMASK]"


def print_canvas(
    snapshot: dict,
    blocks: dict[str, range],
    token_ids: dict[str, int],
    sequence_length: int,
) -> None:
    ids = snapshot["canvas_token_ids"]
    attention = snapshot["canvas_attention_mask"]
    if len(ids) != sequence_length or len(attention) != sequence_length:
        raise ValueError("canvas token IDs and attention mask must match sequence_length")

    def state(index: int) -> str:
        return position_state(ids[index], attention[index], token_ids)

    spans = snapshot["visible_spans"]
    for label, name in BLOCKS:
        runs = []
        for marker, run in groupby(blocks[name], key=state):
            positions = list(run)
            runs.append(f"{interval(positions[0], positions[-1])} {marker}")
        print(f"    {label:<3} {' | '.join(runs)}")
        for span in spans:
            if span["block_name"] == name:
                indices = position_ranges(span["token_indices"])
                decoded = json.dumps(span["text"], ensure_ascii=False)
                print(f"        visible {indices}  {decoded}")


def print_trace(record: dict) -> None:
    layout = record.get("canvas_layout")
    if layout is None:
        raise ValueError(
            "trace has no canvas_layout. Regenerate it with vibe_hard/scripts2/infer.py"
        )

    sequence_length = layout["sequence_length"]
    token_ids = layout["token_ids"]
    blocks = {}
    previous_stop = 0
    for _, name in BLOCKS:
        block = layout["blocks"][name]
        start, stop = block["start"], block["stop"]
        if not previous_stop <= start < stop <= sequence_length:
            raise ValueError(f"invalid or overlapping canvas range for {name}")
        blocks[name] = range(start, stop)
        previous_stop = stop
    content_positions = {position for block in blocks.values() for position in block}
    boundaries = position_ranges(set(range(sequence_length)) - content_positions)

    print(f"Sample {record['sample_id']}  dataset={record['dataset']}  stop={record['stop_reason']}")
    print(f"  Zero-based positions and rounds, inclusive ranges. Fixed boundaries {boundaries}")
    print("  Each round shows the canvas after filling, EOS tail handling, and remasking.")
    print("  Initial canvas")
    print_canvas(record["initial_canvas"], blocks, token_ids, sequence_length)
    for step in record["steps"]:
        filled = position_ranges(step["unmasked_token_indices"])
        remasked = position_ranges(step["remasked_token_indices"])
        eos_tail = position_ranges(step["eos_tail_token_indices"])
        print(f"  Round {step['step']}  filled={filled}  remasked={remasked}  EOS tail={eos_tail}")
        print_canvas(step, blocks, token_ids, sequence_length)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Path to traces.jsonl.")
    parser.add_argument("--sample-id", action="append", help="Show this sample ID. Repeat to select multiple samples.")
    args = parser.parse_args()
    requested = set(args.sample_id or [])
    found = set()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    try:
        with args.trace.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    sample_id = record["sample_id"]
                    if requested and sample_id not in requested:
                        continue
                    print_trace(record)
                    found.add(sample_id)
                except (KeyError, TypeError, ValueError) as exc:
                    parser.exit(1, f"{args.trace}:{line_number}: {exc}\n")
    except OSError as exc:
        parser.exit(1, f"{exc}\n")
    missing = requested - found
    if missing:
        parser.exit(1, f"Sample IDs not found in {args.trace}: {', '.join(sorted(missing))}\n")
    if not found:
        parser.exit(1, f"No trace records found in {args.trace}\n")


if __name__ == "__main__":
    main()
