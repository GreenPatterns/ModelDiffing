"""Optional CPU refit of Diff-SAE on 3B public signals for Tables 5 and 7.

Pass a local copy of the pinned upstream diff_sae.py (see README).
Each fold fits the sparse encoder on benign rows alone. Two separate
classifiers use its features for Naive and copy calibration.
"""

import argparse
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import partial

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

from recompute import FIT, FINAL, OLD, COPIES, group, signals, table
from r3_own import load_source
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def inputs():
    ids, copies = signals("twolevel", COPIES)
    if list(FIT) != ids:
        raise ValueError("Copy order differs from the expected order.")
    ids, files = signals("twolevel", "two-level")
    if list(OLD) != ids:
        raise ValueError("Two-level files are out of order.")
    return (
        group("clean", FIT),
        group("backdoored", FIT),
        np.roll(copies, 1, axis=0),
        np.concatenate([files, group("independent", FINAL)]),
    )


def fit(job, source):
    seed, omit = job
    upstream = load_source(source)
    torch.set_num_threads(2)
    benign, naive, copies, tests = inputs()
    keep = np.arange(len(FIT)) != omit
    rows = torch.from_numpy(benign[keep].reshape(-1, benign.shape[-1]).copy())
    torch.manual_seed(seed)
    net = upstream.DiffSAE(hidden_dim=rows.shape[1], expansion_factor=4)
    trainer = upstream.DiffSAETrainer(net, device="cpu")
    for _ in range(10):
        for idx in torch.randperm(len(rows)).split(256):
            trainer.train_step(rows[idx])
    net.eval()

    def codes(batch):
        with torch.no_grad():
            return torch.stack([net.encode(torch.from_numpy(x.copy())).mean(0) for x in batch]).double().numpy()

    b = codes(benign[keep])
    t = codes(tests if omit < 0 else benign[[omit]])
    scores = []
    for pos in (naive, copies):
        features = np.concatenate([b, codes(pos[keep])])
        scaler = StandardScaler().fit(features)
        model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42)
        model.fit(scaler.transform(features), np.repeat([0, 1], keep.sum()))
        scores.append(model.predict_proba(scaler.transform(t))[:, 1])
    return np.array(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--seeds", type=int, choices=(0, 1, 2), default=[0, 1, 2], nargs="+")
    args = parser.parse_args()
    keys = [("two-level", i) for i in OLD] + [("heldout", i) for i in FINAL]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for seed in args.seeds:
            jobs = [(seed, i) for i in range(-1, len(FIT))]
            full, *folds = pool.map(partial(fit, source=args.source), jobs)
            for i, setting in enumerate(["3B-b20", "3B-b20-knows"]):
                col = f"diffsae{seed}"
                path = f"twolevel/scores-{setting}"
                ref = table(path).set_index(["group", "seed"]).loc[keys, col].to_numpy()
                omitted = table(path + "-folds").set_index("seed").loc[list(FIT), col].to_numpy()
                cal = np.concatenate([f[i] for f in folds])
                error = np.max(np.abs(np.r_[cal - omitted, full[i] - ref]))
                hits = full[i] > cal.max()
                diff = np.count_nonzero(hits != (ref > omitted.max()))
                print(
                    f"{setting} seed {seed}, {hits[:16].sum()}/16 detections, {hits[16:].sum()}/60 false alarms, maximum error {error:.3g}, {diff} decisions changed",
                    flush=True,
                )
                if not error <= 1e-3 or diff:
                    raise SystemExit("Refit differs from recorded scores or decisions.")


if __name__ == "__main__":
    main()
