"""Folders and settings that every script shares. Import this module before NumPy or PyTorch.

It puts the library (src/) and the analysis modules on the import path, so the scripts run without an
installation, and limits linear algebra to one thread per process, because the scripts start one process
per task instead.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("SIGNAL_EVASION_DATA") or ROOT / "data")
REFERENCE = ROOT / "results/reference"
REBUILT = ROOT / "results/rebuilt"  # written by the scripts, ignored by Git

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
for name in THREADS:
    os.environ.setdefault(name, "1")
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def environment(**extra: str) -> dict[str, str]:
    """Environment of a child process: CPU only, one thread, and both code folders importable."""
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "src")]),
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "MPLBACKEND": "Agg",
        **extra,
    }
