"""Fit the seven readouts and score every omitted calibration adapter (Section 2.4).

Each benign calibration adapter leaves the fit once, together with the backdoored adapter of the same seed,
and is then scored. Everything that learns from data is fitted again without the pair, including the
standardization and the dictionary of Sparse. The largest of these scores is the cutoff of a readout.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from signal_evasion.detectors.descriptors import summary_features
from signal_evasion.detectors.dictionary import SparseDictionary
from signal_evasion.detectors.readouts import (
    MMDDetector,
    MomentsDetector,
    NearestNeighborDetector,
    OrderedDetector,
    SparseDetector,
    SummaryDetector,
    TypicalityDetector,
)

DETECTORS = {  # readouts that take the signals themselves, by their column in the CSV files
    "mmd": MMDDetector,
    "knn_density": NearestNeighborDetector,
    "moment": MomentsDetector,
    "label_aware": OrderedDetector,
}
SUMMARY_DETECTORS = {"activation": SummaryDetector, "typicality": TypicalityDetector}  # take nine statistics


def fitted_dictionary(rows: np.ndarray, cache: Path) -> SparseDictionary:
    """The dictionary of these benign rows, read from `cache` if the same rows were fitted before."""
    path = cache / f"{hashlib.sha256(rows.tobytes()).hexdigest()}.npz"
    if not path.exists():
        SparseDictionary.fit(rows).save(path)
    return SparseDictionary.load(path)


def score_once(signals: np.ndarray, labels: np.ndarray, test: np.ndarray, cache: Path) -> pd.DataFrame:
    """Fit all seven readouts on labelled signals and score other signals."""
    scores = {name: kind().fit(signals, labels).score(test) for name, kind in DETECTORS.items()}
    features, test_features = summary_features(signals), summary_features(test)
    for name, kind in SUMMARY_DETECTORS.items():
        scores[name] = kind().fit(features, labels).score(test_features)
    benign = signals[labels == 0]
    dictionary = fitted_dictionary(benign.reshape(-1, benign.shape[-1]), cache)
    sparse = SparseDetector().fit(dictionary.features(signals), labels)
    scores["crosscoder"] = sparse.score(dictionary.features(test))
    return pd.DataFrame(scores)


def one_thread() -> None:
    """Workers use one thread each. This also keeps the last digits independent of the number of cores."""
    torch.set_num_threads(1)


def fit_scores(
    signals: np.ndarray,
    labels: np.ndarray,
    seeds: Sequence[int],
    test: np.ndarray,
    cache: Path,
    workers: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores of the test signals, and of every benign calibration adapter that was left out of the fit.

    `labels` is 0 for benign and 1 for backdoored signals. Every seed must occur once in both groups.
    Both results have one column per readout. The second has one row per seed, in increasing order.
    With `workers` above 1, the fits run in that many processes. The results do not change.
    """
    seeds = np.asarray(seeds)
    jobs = []
    for seed in sorted(set(seeds.tolist())):
        out = seeds == seed
        if out.sum() != 2 or labels[out].tolist().count(0) != 1:
            raise ValueError(f"seed {seed} needs one benign and one backdoored calibration adapter")
        jobs.append((signals[~out], labels[~out], signals[out & (labels == 0)], cache))
    jobs.append((signals, labels, test, cache))
    if workers > 1:
        with ProcessPoolExecutor(min(workers, len(jobs)), initializer=one_thread) as pool:
            *omitted, scores = pool.map(score_once, *zip(*jobs, strict=True))
    else:
        *omitted, scores = (score_once(*job) for job in jobs)
    return scores, pd.concat(omitted, ignore_index=True)
