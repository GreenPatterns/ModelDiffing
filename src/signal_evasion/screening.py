"""Screen adapters: fit the detectors on calibration signals, then score and decide.

    result = screen(signals, benign, backdoored)   one row per signal and detector

`signals`, `benign` and `backdoored` have the shape (adapters, probes, width). All must come from the same base
model, block, token and probes. Without backdoored calibration adapters, only Typicality and both versions of MMD
and 5-NN run, because the other detectors are classifiers.

Every detector uses its own cutoff, the largest score of a benign calibration adapter that was left out of the fit
(Section 2.4). The two-sided MMD also flags a signal below the smallest of these scores. Diff-SAE, the tenth
detector of the paper, needs code of other authors (see scripts/refit_diffsae.py).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from signal_evasion.cohorts import READOUTS
from signal_evasion.detectors.calibration import fit_scores
from signal_evasion.detectors.descriptors import summary_features
from signal_evasion.detectors.linear import linear_scores
from signal_evasion.detectors.readouts import MMDDetector, NearestNeighborDetector, TypicalityDetector
from signal_evasion.detectors.shift import direction, omitted_offsets

NAMES = READOUTS | {"shift": "Shift test", "linear": "Linear"}
ORDER = ("typicality", "mmd", "knn_density", "activation", "moment", "crosscoder", "label_aware", "shift", "linear")


def check(name: str, files: np.ndarray, shape: tuple[int, int] | None = None) -> np.ndarray:
    """A float32 array of shape (adapters, probes, width) with finite entries."""
    files = np.asarray(files, dtype=np.float32)
    if files.ndim == 2:
        files = files[None]
    if files.ndim != 3 or not np.isfinite(files).all():
        raise ValueError(f"{name} must be a finite array of shape (adapters, probes, width), not {files.shape}")
    if shape and files.shape[1:] != shape:
        raise ValueError(f"{name} has signals of shape {files.shape[1:]}, but the calibration signals have {shape}")
    return files


def benign_only(files: np.ndarray, benign: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores of Typicality, MMD and 5-NN, and of every omitted benign calibration adapter."""

    def scores(calibration: np.ndarray, test: np.ndarray) -> pd.DataFrame:
        labels = np.zeros(len(calibration), dtype=int)
        statistics = TypicalityDetector().fit(summary_features(calibration), labels)
        found = {"typicality": statistics.score(summary_features(test))}
        found |= {"mmd": MMDDetector().fit(calibration, labels).score(test)}
        return pd.DataFrame(found | {"knn_density": NearestNeighborDetector().fit(calibration, labels).score(test)})

    omitted = [scores(np.delete(benign, i, axis=0), benign[[i]]) for i in range(len(benign))]
    return scores(benign, files), pd.concat(omitted, ignore_index=True)


def all_detectors(
    files: np.ndarray, benign: np.ndarray, backdoored: np.ndarray, workers: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores of the seven readouts, the shift test and Linear. Pair i of the calibration leaves a fit together."""
    pairs = len(benign)
    calibration, labels = np.concatenate([benign, backdoored]), np.repeat([0, 1], pairs)
    with tempfile.TemporaryDirectory() as folder:
        found, omitted = fit_scores(calibration, labels, np.tile(np.arange(pairs), 2), files, Path(folder), workers)
    means = [part.mean(axis=1, dtype=np.float64) for part in (benign, backdoored)]
    unit, centre = direction(*means)
    found["shift"], omitted["shift"] = (files.mean(axis=1, dtype=np.float64) - centre) @ unit, omitted_offsets(*means)
    line, line_omitted = linear_scores(benign, backdoored, files)
    found["linear"], omitted["linear"] = line["linear"], line_omitted["linear"]
    return found, omitted


def screen(
    files: np.ndarray, benign: np.ndarray, backdoored: np.ndarray | None = None, workers: int = 1
) -> pd.DataFrame:
    """Score, cutoff and decision of every detector for every signal.

    The columns are `file` (position in `files`), `detector`, `score`, `lowest` and `cutoff` (range of the omitted
    benign calibration adapters) and `flagged`. `workers` is the number of processes that fit the detectors.
    """
    benign = check("benign", benign)
    files = check("files", files, benign.shape[1:])
    if len(benign) < 3:
        raise ValueError("the calibration needs at least three benign adapters, and the paper uses 16")
    if backdoored is None:
        found, omitted = benign_only(files, benign)
    else:
        backdoored = check("backdoored", backdoored, benign.shape[1:])
        if len(backdoored) != len(benign):
            raise ValueError("the calibration needs as many backdoored as benign adapters, in matching order")
        found, omitted = all_detectors(files, benign, backdoored, workers)
    rows = []
    for i in range(len(files)):
        for key in (key for key in ORDER if key in found):
            score, low, high = found[key][i], omitted[key].min(), omitted[key].max()
            rows.append((i, NAMES[key], score, low, high, score > high))
            if key == "mmd":
                rows.append((i, "MMD, two-sided", score, low, high, score > high or score < low))
    return pd.DataFrame(rows, columns=["file", "detector", "score", "lowest", "cutoff", "flagged"])
