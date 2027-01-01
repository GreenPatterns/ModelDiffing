"""Fit the seven readouts at five blocks of 3B and score every file, for three CSV files of data/evidence.

The script needs the 3B signals of all five blocks. The artifact contains those of block 20, which
scripts/recompute.py fits again.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.common import MAIN, READOUTS, require, subset
from analysis.measurements.panels import DEV, SEEDS
from signal_evasion.cohorts import HELD_OUT
from signal_evasion.detectors.calibration import fit_scores

BLOCKS = (20, 21, 24, 26, 29)
NEW = HELD_OUT
KEYS = [(arm, s) for arm in ["clean", *MAIN] for s in SEEDS[:16]]
KEYS += [("new_r16", s) for s in SEEDS[32:]] + [("new_math", s) for s in SEEDS[32:40]]
FIT = [(a, s) for a in ("clean", "backdoored") for s in DEV]


def raw_block(folder, keys, block):
    data = []
    for arm, seed in keys:
        stack = np.load(folder / f"{arm}-{seed}.npy", mmap_mode="r", allow_pickle=False)
        require(stack.shape == (len(BLOCKS), 32, 2048), "invalid matrix dimensions")
        data.append(stack[BLOCKS.index(block)])
    return np.stack(data)


def prediction_check(scores, anchor, evidence, layer):
    original = subset(pd.read_csv(evidence / "screens.csv"), (layer, 32)).set_index(["arm", "seed"])
    folded = subset(pd.read_csv(evidence / "anchors.csv"), (layer, 32)).sort_values("seed")
    expected = original.loc[KEYS].reset_index()
    for col in READOUTS:
        require(np.allclose(anchor[col], folded[col], atol=1e-6, rtol=1e-5), f"mismatched fold {layer} {col}")
        require(np.allclose(scores[col], expected[col], atol=1e-6, rtol=1e-5), f"mismatched pilot {layer} {col}")
    for df, before in ((scores, expected), (anchor, folded)):
        for col in ("label_aware", "crosscoder"):
            require(np.array_equal(df[col] >= 0.5, before[col] >= 0.5), f"flag mismatch {layer} {col}")
    for data, baseline in [(scores, anchor), (expected, folded)]:
        union = data[["label_aware", "crosscoder"]].max(axis=1)
        strict = union > baseline[["label_aware", "crosscoder"]].to_numpy().max()
        if data is scores:
            first = strict
        else:
            require(np.array_equal(first, strict), "mismatched strict rule")


def score_one(args):
    layer, stage, folder, evidence, out = args
    torch.set_num_threads(1)
    cache = out / f"dictionary-{layer}"
    cache.mkdir(parents=True, exist_ok=True)
    x = raw_block(folder, FIT, layer)
    keys = KEYS if stage == "pilot" else [("independent", s) for s in NEW]
    labels = np.repeat([0, 1], len(DEV))
    test = raw_block(folder, keys, layer)
    scores, anchor = fit_scores(x, labels, list(DEV) * 2, test, cache)
    if stage == "pilot" and layer in (20, 26):
        prediction_check(scores, anchor, evidence, layer)
    if stage == "controls":
        previous = pd.read_csv(out / f"folds-{layer}.csv")
        for col in READOUTS:
            require(np.allclose(anchor[col], previous[col], atol=1e-9, rtol=1e-7), f"anchor drift {col}")
    else:
        anchor.assign(seed=DEV, block=layer).to_csv(out / f"folds-{layer}.csv", index=False)
    res = pd.DataFrame(keys, columns=["arm", "seed"])
    res["block"] = layer
    for col in READOUTS:
        res[col] = scores[col]
        res[col + "_distance"] = (scores[col] - anchor[col].median()).abs()
    res["limit"] = anchor[["crosscoder", "label_aware"]].to_numpy().max()
    res.to_csv(out / f"{stage}-{layer}.csv", index=False)
    print(stage, layer, len(res), flush=True)


def run(folder, evidence, out, stage, workers):
    if stage == "controls":
        require((out / "pilot.csv").is_file(), "verify pilot first")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(score_one, [(b, stage, folder, evidence, out) for b in BLOCKS]))

    def combine(name):
        frames = [pd.read_csv(out / f"{name}-{b}.csv", float_precision="round_trip") for b in BLOCKS]
        pd.concat(frames, ignore_index=True).to_csv(out / f"{name}.csv", index=False)

    combine(stage)
    if stage == "pilot":
        combine("folds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", required=True, type=Path)
    parser.add_argument("--evidence", type=Path, default=Path("evidence"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stage", choices=["pilot", "controls", "all"], default="all")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    for stage in ["pilot", "controls"] if args.stage == "all" else [args.stage]:
        run(args.matrices, args.evidence, args.out, stage, args.workers)
