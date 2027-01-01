"""Read the recorded signals and measurements in data/.

    seeds, attack = signals("twolevel", "two-level")   16 seeds and an array of shape (16, 32, 2048)
    benign = group("clean", CALIBRATION)               signals of chosen adapters of the main study
    scores = table("twolevel/scores-3B-b20")           any CSV file, with exact floating-point values

`signals` compares every signal with its SHA-256 digest in data/signals/index.csv. Set the environment
variable SIGNAL_EVASION_DATA to read the files from another folder.
"""

from __future__ import annotations

import hashlib
import lzma
import os
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from signal_evasion.cohorts import CALIBRATION, PROBES, WIDTH

DATA = Path(os.environ.get("SIGNAL_EVASION_DATA") or Path(__file__).resolve().parents[2] / "data")


def table(name: str) -> pd.DataFrame:
    """One CSV file of data/, named without its ending."""
    path = DATA / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Clone the whole repository, or set SIGNAL_EVASION_DATA.")
    return pd.read_csv(path, float_precision="round_trip")


@cache
def index() -> pd.DataFrame:
    """Folder, group, seed and digest of every recorded signal."""
    return pd.read_csv(DATA / "signals/index.csv")


def unpack(packed: bytes) -> np.ndarray:
    """Decode one compressed file: LZMA around the four byte planes of little-endian 32-bit floats."""
    planes = np.frombuffer(lzma.decompress(packed), dtype=np.uint8).reshape(4, -1)
    return np.ascontiguousarray(planes.T).view("<f4").reshape(-1, PROBES, WIDTH)


@cache
def signals(kind: str, arm: str) -> tuple[list[int], np.ndarray]:
    """Seeds and signals of one group, shape (adapters, 32, 2048). Every signal must match its digest."""
    rows = index()
    rows = rows[(rows.kind == kind) & (rows.arm == arm)]
    if rows.empty:
        known = ", ".join(f"{k}/{a}" for k, a in index()[["kind", "arm"]].drop_duplicates().itertuples(index=False))
        raise ValueError(f"no recorded signals {kind}/{arm}. Recorded are: {known}")
    array = unpack((DATA / "signals" / kind / f"{arm}.f32.xz").read_bytes())
    if [hashlib.sha256(signal.tobytes()).hexdigest() for signal in array] != rows.sha256.tolist():
        raise ValueError(f"the signals of {kind}/{arm} do not match index.csv")
    return rows.seed.tolist(), array


def group(arm: str, seeds: tuple[int, ...]) -> np.ndarray:
    """Block-20 signals of the first study for the given seeds (see cohorts.py)."""
    known, array = signals("block20", arm)
    return array[[known.index(seed) for seed in seeds]]


def attack_copies() -> np.ndarray:
    """Signals of the 16 Two-level adapters that a reviewer trains to calibrate on (Section 7.1).

    Copy i was trained to imitate benign calibration adapter i + 1, and the last one imitates the first. Both
    must leave a fit together, so the copies are moved by one place: entry i imitates calibration adapter i.
    """
    seeds, copies = signals("twolevel", "two-level-of-the-reviewer")
    if tuple(seeds) != CALIBRATION:
        raise ValueError("the copies of the attack are not in the order of the calibration seeds")
    return np.roll(copies, 1, axis=0)
