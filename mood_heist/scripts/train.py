"""Train Mood Heist from a warm-up export or resume a relation run."""

import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from mood_heist.trainer import main as train

    train("relations")


if __name__ == "__main__":
    main()
