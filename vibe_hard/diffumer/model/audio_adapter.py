"""Expose the shared AudioAdapter under its established Vibe Hard import."""

from pathlib import Path
import sys


_WORKSPACE_ROOT = str(Path(__file__).resolve().parents[3])
if _WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, _WORKSPACE_ROOT)

from common.audio_adapter import AudioAdapter as AudioAdapter

__all__ = ["AudioAdapter"]
