"""Fit the seven readouts on 1.5B and score every file, for data/evidence/small_scores.csv.

The script needs the 1.5B signals, which the artifact does not contain.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.common import READOUTS, require
from analysis.measurements.panels import DEV, SEEDS
from analysis.measurements.screens import FIT
from signal_evasion.detectors.calibration import fit_scores

KEYS = [(a, s) for a in ("clean", "backdoored", "signal_hinged") for s in SEEDS[:16]]
KEYS += [("new_r16", s) for s in SEEDS[32:]]


def read(folder, keys):
    x = np.stack([np.load(folder / f"{arm}-{seed}.npy", allow_pickle=False) for arm, seed in keys])
    require(x.shape == (len(keys), 32, 1536) and np.isfinite(x).all(), "wrong small model data")
    return x


def calculate(folder):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as cache:
        scores, anchors = fit_scores(
            read(folder, FIT), np.repeat([0, 1], 16), list(DEV) * 2, read(folder, KEYS), Path(cache)
        )
    frame = pd.DataFrame(KEYS, columns=["arm", "seed"])
    for col in READOUTS:
        frame[col] = scores[col]
        frame[col + "_distance"] = (scores[col] - anchors[col].median()).abs()
    return frame, anchors.assign(seed=DEV)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    cfg = parser.parse_args()
    cfg.out.mkdir(exist_ok=True, parents=True)
    scores, anchors = calculate(cfg.matrices)
    scores.to_csv(cfg.out / "small_scores.csv", index=False)
    anchors.to_csv(cfg.out / "small_folds.csv", index=False)
