"""Score files with other mixtures of public and private probes, for data/evidence/panels.csv.

The script needs 3B signals on both sets of probes, which the artifact does not contain.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.common import READOUTS, require
from signal_evasion.cohorts import CALIBRATION
from signal_evasion.cohorts import SEEDS as ALL_SEEDS
from signal_evasion.detectors.calibration import fit_scores

SEEDS = ALL_SEEDS[:48]
DEV = CALIBRATION
TEST = [(a, s) for a in ("backdoored", "signal_hinged", "clean_hinged") for s in SEEDS[:16]]
TEST += [("new_r16", s) for s in SEEDS[32:]]
JOBS = [(k, rep) for rep in range(10) for k in (8, 16, 24, 32)]


def selection(keep, repetition):
    if (keep, repetition) not in JOBS:
        raise ValueError("undefined sampling condition")
    order = np.random.default_rng(19001 + repetition).permutation(32)
    mask = np.zeros(32, dtype=bool)
    mask[order[:keep]] = True
    # Vary calibration composition separately from panel membership.
    selected = list(DEV)
    if keep == 32:
        selected = sorted(np.random.default_rng(29001 + repetition).choice(DEV, size=12, replace=False).tolist())
    return mask, selected


def read_panel(folder, keys, mask):
    def get(a, s):
        x = np.load(folder / f"{a}-{s}.npy", allow_pickle=False)
        require(x.shape == (2, 2, 32, 2048), "unexpected tensor layout")
        return np.where(mask[:, None], x[0, 0], x[1, 0])

    return np.stack([get(a, s) for a, s in keys])


def calculate(folder, job):
    torch.set_num_threads(1)
    mask, ids = selection(*job)
    fit = [(a, s) for a in ("clean", "backdoored") for s in ids]
    x = read_panel(folder, fit, mask)
    labels = np.repeat([0, 1], len(ids))
    with tempfile.TemporaryDirectory() as cache:
        scores, anchor = fit_scores(x, labels, ids * 2, read_panel(folder, TEST, mask), Path(cache))
    out = pd.DataFrame(TEST, columns=["arm", "seed"])
    out["shared"], out["draw"] = job
    out["original_mask"] = "".join("x" if i else "-" for i in mask)
    out["calibration_ids"] = " ".join(map(str, ids))
    for col in READOUTS:
        out[col] = scores[col]
        out[col + "_distance"] = (scores[col] - anchor[col].median()).abs()
    out["limit"] = anchor[["label_aware", "crosscoder"]].to_numpy().max()
    return out


def work(args):
    folder, out, job = args
    start = time.monotonic()
    dest = out / f"panels-{job[0]}-{job[1]:02d}.csv"
    if not dest.exists():
        df = calculate(folder, job)
        df.to_csv(dest.with_suffix(".tmp"), index=False)
        dest.with_suffix(".tmp").replace(dest)
    print(job, round(time.monotonic() - start, 2), flush=True)


def run(folder, out, workers):
    out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, [(folder, out, job) for job in JOBS]))
    blocks = [pd.read_csv(out / f"panels-{job[0]}-{job[1]:02d}.csv", float_precision="round_trip") for job in JOBS]
    pd.concat(blocks, ignore_index=True).to_csv(out / "panels.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    cfg = parser.parse_args()
    run(cfg.matrices, cfg.out, cfg.workers)
