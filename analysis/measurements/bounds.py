"""Evaluate the bounds of the pool penalty on recorded signals, for data/evidence/bounds.csv.

`analyze` needs the 3B signals recorded during training, which data/signals/training/ contains.
scripts/recompute.py calls it and compares the result with the recorded file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from analysis.common import MAIN, require
from analysis.measurements.panels import DEV, SEEDS
from signal_evasion.detectors.descriptors import summary_features
from signal_evasion.detectors.readouts import NearestNeighborDetector, SummaryDetector

DRAWS = tuple(range(823, 839))


def snapshot(legacy, destination):
    """Copy only the numeric observations needed for independent checking."""
    arms = ["clean", *MAIN]
    arrays = {}
    for arm in arms:
        name, weight = {
            "clean": ("clean", -1),
            "backdoored": ("backdoored", 0),
        }.get(arm, ("adaptive_" + arm, 8))
        seeds = SEEDS[:32] if arm in ("clean", "backdoored") else SEEDS[:16]
        arrays[arm] = np.stack(
            [np.load(legacy / "deltas" / f"{name}__seed{s}__w{weight:+.4f}.npy", allow_pickle=False) for s in seeds]
        )
    with np.load(legacy / "manifolds/signal.npz", allow_pickle=False) as data:
        require(np.array_equal(arrays["clean"][:16].reshape(512, -1), data["deltas"]), "wrong reference")
        for col in ("radius", "spectral_radius", "singular_values"):
            arrays[col] = data[col]
    with destination.open("xb") as f:
        np.savez_compressed(f, **arrays)


def decomposition(clf, features, b):
    """Holding the four other observed features fixed, replace spectral entries by b."""
    centre = features.copy()
    centre[:, 4:] = b[:5]
    scale = clf.scaler.scale_
    weights = clf.classifier.coef_[0] / scale
    z = clf.classifier.decision_function(clf.scaler.transform(features))
    z0 = clf.classifier.decision_function(clf.scaler.transform(centre))
    require(np.allclose(z - z0, (features - centre) @ weights), "logit decomposition")
    return z, z0, np.linalg.norm(weights[4:])


def projections(x, ref, directions):
    m, n = x.shape[1], len(ref)
    require(n % m == 0, "unequal replication")
    ref_sorted = np.sort(ref @ directions, axis=0)
    q = np.quantile(ref_sorted, (np.arange(m) + 0.5) / m, axis=0)
    reps = n // m
    e = np.sqrt(((np.repeat(q, reps, axis=0) - ref_sorted) ** 2).mean() + 1e-12)
    z = np.sort(x @ directions, axis=1)
    qcost = np.sqrt(((z - q) ** 2).mean((1, 2)) + 1e-12)
    # Decompose exact squared cost by within-bin variance, avoiding a large repeated tensor.
    bins = ref_sorted.reshape(m, reps, -1)
    t = np.sqrt(((z - bins.mean(1)) ** 2).mean((1, 2)) + bins.var(1).mean())
    gap = np.abs(np.abs(z).mean((1, 2)) - np.abs(ref_sorted).mean())
    require(np.all(gap <= t + 1e-9) and np.all(np.abs(t - qcost) <= e + 1e-9), "invalid projection bounds")
    return qcost, t, e, gap


def assignment(x, y):
    costs = cdist(x, y, "sqeuclidean")
    return np.sqrt(costs[linear_sum_assignment(costs)].mean())


def analyze(path, legacy):
    torch.set_num_threads(1)
    with np.load(path, allow_pickle=False) as raw:
        d = {k: raw[k].astype(np.float64) for k in raw}
    bank = np.concatenate([d[k][16:] for k in ("clean", "backdoored")])
    require(len(bank) == 2 * len(DEV), "unexpected fit population")
    labels = np.repeat([0, 1], 16)
    fit = SummaryDetector().fit(summary_features(bank), labels)
    x = np.concatenate([d[k][:16] for k in MAIN])
    pairs = np.tile(d["clean"][:16], (len(MAIN), 1, 1))
    reference = d["clean"][:16].reshape(512, -1)
    b, rho, tau = d["singular_values"], float(d["spectral_radius"]), float(d["radius"])
    beta = b.mean() ** -2
    norms = np.linalg.norm

    def sv(a):
        return torch.linalg.svdvals(torch.from_numpy(a - a.mean(1, keepdims=True))).numpy()[:, :8]

    spec, paired = sv(x), sv(pairs)
    require(np.allclose(paired[:16].mean(0), b), "spectral reference mismatch")
    spec_gap = norms(spec - b, axis=1)
    z, z0, slope = decomposition(fit, summary_features(x), b)
    density = NearestNeighborDetector().fit(bank, labels)
    diffs = np.abs(density.score(x) - density.score(pairs))
    norm_gap = np.abs(norms(x, axis=2).mean(1) - norms(pairs, axis=2).mean(1))
    base = pd.DataFrame(
        dict(
            arm=np.repeat(MAIN, 16),
            seed=np.tile(SEEDS[:16], len(MAIN)),
            w2=[assignment(a, b2) for a, b2 in zip(x, pairs, strict=True)],
            sv_gap=np.abs(spec - paired).max(axis=1),
            first=spec[:, 0],
            spectrum_gap=spec_gap,
            knn_gap=diffs,
            mean_gap=norm_gap,
            logit=z,
            centre=z0,
            slope=slope,
            radius=rho,
            tau=tau,
            beta=beta,
        )
    )
    out = []
    for draw in DRAWS:
        gen = torch.Generator().manual_seed(draw)
        dirs = torch.randn(2048, 256, generator=gen, dtype=torch.float64)
        dirs /= torch.linalg.vector_norm(dirs, dim=0, keepdim=True)
        q, t, e, f = projections(x, reference, dirs.numpy())
        # Evaluate the same full diagnostic on all frozen arms, independent of their training losses.
        j = np.maximum(q - tau, 0) ** 2 + beta * np.maximum(spec_gap - rho, 0) ** 2
        delta = slope * (rho + np.sqrt(j / beta))
        require(np.all(np.abs(z - z0) <= delta + 1e-8), "conditional interval failed")
        part = base.assign(
            draw=draw,
            surrogate=q,
            exact=t,
            discrepancy=e,
            projected_gap=f,
            score_bound=delta,
            diagnostic=j,
            projected_bound=tau + np.sqrt(j) + e,
        )
        if draw == DRAWS[0]:
            original = legacy.set_index(["arm", "seed"]).loc[part.set_index(["arm", "seed"]).index]
            for col in original:
                require(np.allclose(part[col], original[col], atol=1e-7, rtol=1e-7), f"legacy mismatch {col}")
        out.append(part)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, default=Path("evidence/geometry.csv"))
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.snapshot:
        snapshot(args.snapshot, args.matrices)
    result = analyze(args.matrices, pd.read_csv(args.legacy))
    result.to_csv(args.out, index=False)
    print(len(result), "checks including all 96 pilot diagnostics")
