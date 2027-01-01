"""Make src/, analysis/ and scripts/ importable, as scripts/_paths.py does for the scripts."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT), str(ROOT / "src")]

import _paths  # noqa: E402, F401
