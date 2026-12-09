"""Copy the extracted MP4 and WAV files listed in the MER-Caption+ CSV."""

from __future__ import annotations

import argparse
import filecmp
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vibe_hard.tools.prepare_data import read_csv_index  # noqa: E402


CAPTION_CSV = "track3_train_mercaptionplus.csv"
MEDIA_LAYOUT = {
    "video": (Path("video/video"), ".mp4"),
    "audio": (Path("audio"), ".wav"),
}


def check_existing(source: Path, destination: Path) -> None:
    """Allow reruns with identical copies, while keeping distinct files intact."""
    if (
        destination.is_symlink()
        or not destination.is_file()
        or not filecmp.cmp(source, destination, shallow=False)
    ):
        raise FileExistsError(
            f"Destination already exists and is not an identical file: {destination}"
        )


def plan_media(
    sample_ids: list[str],
    source_dir: Path,
    destination_dir: Path,
    suffix: str,
) -> tuple[list[tuple[Path, Path]], dict[str, Any]]:
    pending = []
    missing_ids = []
    empty_ids = []
    existing_files = 0
    selected_bytes = 0
    bytes_to_copy = 0
    for sample_id in sample_ids:
        filename = f"{sample_id}{suffix}"
        source = source_dir / filename
        if not source.is_file():
            missing_ids.append(sample_id)
            continue

        size = source.stat().st_size
        if size == 0:
            empty_ids.append(sample_id)
            continue

        destination = destination_dir / filename
        selected_bytes += size
        if os.path.lexists(destination):
            check_existing(source, destination)
            existing_files += 1
        else:
            pending.append((source, destination))
            bytes_to_copy += size

    return pending, {
        "source_dir": str(source_dir),
        "destination_dir": str(destination_dir),
        "selected_files": existing_files + len(pending),
        "selected_bytes": selected_bytes,
        "files_already_present": existing_files,
        "files_to_copy": len(pending),
        "bytes_to_copy": bytes_to_copy,
        "missing_files": len(missing_ids),
        "missing_ids": missing_ids,
        "empty_files": len(empty_ids),
        "empty_ids": empty_ids,
    }


def copy_media(source: Path, destination: Path) -> bool:
    """Publish a completed copy and never replace an existing media file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=destination.parent, prefix=".media-", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        shutil.copy2(source, temporary)
        try:
            # Link the completed temporary copy, with no replace of a racing writer.
            os.link(temporary, destination)
        except FileExistsError:
            check_existing(source, destination)
            return False
        return True
    finally:
        temporary.unlink(missing_ok=True)


def select_media(args: argparse.Namespace) -> dict[str, Any]:
    media_root = args.media_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not media_root.is_dir():
        raise NotADirectoryError(f"Media root is not a directory: {media_root}")
    if output_dir == media_root:
        raise ValueError("Choose an output directory separate from the source media root.")

    caption_csv = (args.caption_csv or media_root / CAPTION_CSV).expanduser().resolve()
    sample_ids, _ = read_csv_index(caption_csv, value_columns=(), id_columns=("name",))
    if not sample_ids:
        raise ValueError(f"No sample IDs found in {caption_csv}.")
    for sample_id in sample_ids:
        if sample_id in {".", ".."} or any(char in sample_id for char in "/\\:\0"):
            raise ValueError(f"Invalid sample ID for a media filename: {sample_id!r}")

    sources = {
        name: (getattr(args, f"{name}_dir") or media_root / relative_dir).expanduser().resolve()
        for name, (relative_dir, _) in MEDIA_LAYOUT.items()
    }
    reports = {}
    plans = {}
    unavailable_ids = set()
    for name, (relative_dir, suffix) in MEDIA_LAYOUT.items():
        destination = (output_dir / relative_dir).resolve()
        if destination in sources.values() or not destination.is_relative_to(output_dir):
            raise ValueError(
                f"Destination media directory overlaps a source or leaves the output: {destination}"
            )
        pending, report = plan_media(sample_ids, sources[name], destination, suffix)
        reports[name] = report
        plans[name] = pending
        unavailable_ids.update(report["missing_ids"])
        unavailable_ids.update(report["empty_ids"])

    if not args.dry_run:
        for name, pending in plans.items():
            reports[name]["copied_files"] = sum(
                copy_media(source, target) for source, target in pending
            )

    return {
        "caption_csv": str(caption_csv),
        "output_dir": str(output_dir),
        "dry_run": args.dry_run,
        "requested_samples": len(sample_ids),
        "complete_av_pairs": len(sample_ids) - len(unavailable_ids),
        "selected_bytes": sum(report["selected_bytes"] for report in reports.values()),
        "bytes_to_copy": sum(report["bytes_to_copy"] for report in reports.values()),
        "media": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="The JSON report is printed to standard output."
    )
    parser.add_argument("--media-root", type=Path, required=True, help="Extracted MER2025 root.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Separate media subset root.")
    parser.add_argument(
        "--caption-csv", type=Path,
        help=f"ID CSV with a 'name' column. Default: MEDIA_ROOT/{CAPTION_CSV}.",
    )
    parser.add_argument(
        "--audio-dir", type=Path,
        help="Override the source WAV directory (default: MEDIA_ROOT/audio).",
    )
    parser.add_argument(
        "--video-dir", type=Path,
        help="Override the source MP4 directory (default: MEDIA_ROOT/video/video).",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the JSON report without copying files."
    )
    args = parser.parse_args()

    try:
        report = select_media(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
