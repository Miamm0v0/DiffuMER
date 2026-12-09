"""Prepare a Mood Heist JSONL manifest from a local dataset export."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mood_heist.data import DATASETS
from mood_heist.data.sources import prepare_manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "For released DEEMO clips and aligned ECGF clips, the manifest points "
            "audio_path at the MP4 audio track when an explicit audio path or feature "
            "file is unavailable. Extract HuBERT features with an FFmpeg-capable "
            "audio backend, or provide the corresponding WAV as audio_path first. "
            "An ECGF export alone provides text. Supply aligned clips under --media-root "
            "or explicit media paths for audiovisual training."
        ),
    )
    parser.add_argument("--source", required=True, choices=DATASETS)
    parser.add_argument("--input", required=True, type=Path, help="Local JSONL, JSON, or CSV export")
    parser.add_argument("--output", required=True, type=Path, help="Destination JSONL manifest")
    parser.add_argument(
        "--split", choices=("train", "validation", "val", "dev", "test"),
        help="Official split name when the source rows do not declare one",
    )
    parser.add_argument(
        "--media-root", type=Path,
        help="Original MER-Caption+ layout root, DEEMO clip folder, or aligned ECGF clip folder",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output")
    args = parser.parse_args()
    try:
        count = prepare_manifest(
            args.source, args.input, args.output, split=args.split,
            media_root=args.media_root, overwrite=args.overwrite,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Wrote {count} samples to {args.output}")


if __name__ == "__main__":
    main()
