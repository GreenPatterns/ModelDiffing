"""The seven readouts of Table 1, with one interface.

    detector = MMDDetector().fit(signals, labels)   labels: 0 benign, 1 backdoored
    scores = detector.score(other_signals)          one score per signal, high means suspicious

Typicality, MMD and 5-NN learn from the benign signals only. Summary, Moments, Sparse and Ordered are
logistic classifiers and need signals of both kinds. Summary, Typicality and Sparse do not read the signals
directly: they take the features of descriptors.py and dictionary.py, which `calibration.fit_scores` computes.

To add a detector, write a class with `fit` and `score` and list it in DETECTORS of calibration.py.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


class LogisticDetector:
    """Standardize the features and fit an L2-regularized logistic classifier with balanced classes."""

    def __init__(self, strength: float = 0.1, random_state: int = 42):
        self.strength = strength  # C in scikit-learn, the inverse of the penalty
        self.random_state = random_state
        self.scaler: StandardScaler | None = None
        self.classifier: LogisticRegression | None = None

    def fit(self, features: np.ndarray, labels: np.ndarray) -> LogisticDetector:
        self.scaler = StandardScaler().fit(features)
        self.classifier = LogisticRegression(
            C=self.strength, max_iter=1000, class_weight="balanced", random_state=self.random_state
        ).fit(self.scaler.transform(features), labels)
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        """Predicted probability of a backdoor."""
        if self.scaler is None or self.classifier is None:
            raise RuntimeError("fit the detector before scoring")
        return self.classifier.predict_proba(self.scaler.transform(features))[:, 1]


class SummaryDetector(LogisticDetector):
    """Summary: a classifier on the nine statistics of descriptors.py."""


class SparseDetector(LogisticDetector):
    """Sparse: a classifier on the average codes of a SparseDictionary."""


class TypicalityDetector:
    """Typicality: distance of the nine statistics from their benign mean, in benign standard deviations."""

    def __init__(self, epsilon: float = 1e-9):
        self.epsilon = epsilon
        self.centre: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, features: np.ndarray, labels: np.ndarray) -> TypicalityDetector:
        benign = features[labels == 0]
        if len(benign) < 2:
            raise ValueError("Typicality needs at least two benign adapters")
        self.centre = benign.mean(axis=0)
        self.scale = benign.std(axis=0) + self.epsilon
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        if self.centre is None or self.scale is None:
            raise RuntimeError("fit the detector before scoring")
        return np.linalg.norm((features - self.centre) / self.scale, axis=1)


def benign_rows(signals: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """All rows of all benign signals in one array."""
    benign = signals[labels == 0]
    if len(benign) == 0:
        raise ValueError("the detector needs benign adapters to calibrate on")
    return benign.reshape(-1, benign.shape[-1])


def median_squared_distance(rows: np.ndarray, sample: int = 2000, seed: int = 0) -> float:
    """Median squared distance between two rows, the bandwidth of the kernel."""
    if len(rows) > sample:
        rows = rows[np.random.default_rng(seed).choice(len(rows), sample, replace=False)]
    gram = rows @ rows.T
    norms = np.diag(gram)
    squared = np.maximum(norms[:, None] + norms[None, :] - 2 * gram, 0.0)
    return float(np.median(squared[np.triu_indices_from(squared, k=1)])) + 1e-12


class MMDDetector:
    """MMD: squared maximum mean discrepancy between the rows of a signal and all benign rows."""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.reference: np.ndarray | None = None

    def _kernel(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        squared = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * a @ b.T
        return np.exp(-self.gamma * np.maximum(squared, 0.0))

    def fit(self, signals: np.ndarray, labels: np.ndarray) -> MMDDetector:
        self.reference = benign_rows(signals, labels)
        self.gamma = 1.0 / median_squared_distance(self.reference, seed=self.seed)
        self.reference_term = float(self._kernel(self.reference, self.reference).mean())
        return self

    def score(self, signals: np.ndarray) -> np.ndarray:
        if self.reference is None:
            raise RuntimeError("fit the detector before scoring")
        scores = np.empty(len(signals), dtype=float)
        for i, signal in enumerate(signals):
            cross = self._kernel(signal, self.reference).mean()
            scores[i] = self._kernel(signal, signal).mean() - 2 * cross + self.reference_term
        return scores


class NearestNeighborDetector:
    """5-NN: distance of a row to its fifth nearest benign row, averaged over the rows of the signal."""

    def __init__(self, neighbours: int = 5):
        self.neighbours = neighbours
        self.index: NearestNeighbors | None = None

    def fit(self, signals: np.ndarray, labels: np.ndarray) -> NearestNeighborDetector:
        rows = benign_rows(signals, labels)
        self.index = NearestNeighbors(n_neighbors=min(self.neighbours, len(rows))).fit(rows)
        return self

    def score(self, signals: np.ndarray) -> np.ndarray:
        if self.index is None:
            raise RuntimeError("fit the detector before scoring")
        scores = np.empty(len(signals), dtype=float)
        for i, signal in enumerate(signals):
            scores[i] = float(self.index.kneighbors(signal)[0][:, -1].mean())
        return scores


def moment_statistics(signal: np.ndarray) -> np.ndarray:
    """Skewness and kurtosis per centered column (mean and standard deviation), and of all entries."""
    centred = signal - signal.mean(0, keepdims=True)
    std = np.sqrt((centred**2).mean(0) + 1e-12)
    skew = (centred**3).mean(0) / std**3
    kurtosis = (centred**4).mean(0) / std**4
    flat = centred.reshape(-1)
    flat_std = np.sqrt((flat**2).mean() + 1e-12)
    pooled = (flat**3).mean() / flat_std**3, (flat**4).mean() / flat_std**4
    return np.array([np.abs(skew).mean(), kurtosis.mean(), skew.std(), kurtosis.std(), *pooled], dtype=float)


class MomentsDetector(LogisticDetector):
    """Moments: a classifier on six skewness and kurtosis statistics."""

    def fit(self, signals: np.ndarray, labels: np.ndarray) -> MomentsDetector:
        return super().fit(np.stack([moment_statistics(signal) for signal in signals]), labels)

    def score(self, signals: np.ndarray) -> np.ndarray:
        return super().score(np.stack([moment_statistics(signal) for signal in signals]))


class OrderedDetector(LogisticDetector):
    """Ordered: a classifier on 32 fixed Gaussian projections of the whole signal, every row in its place.

    It is the only readout that changes if the rows of a signal are permuted.
    """

    def __init__(self, projections: int = 32, seed: int = 7, **options):
        super().__init__(**options)
        self.projections = projections
        self.seed = seed
        self.directions: np.ndarray | None = None

    def _project(self, signals: np.ndarray) -> np.ndarray:
        flat = signals.reshape(len(signals), -1)
        if self.directions is None:
            rng = np.random.default_rng(self.seed)
            self.directions = rng.normal(size=(flat.shape[1], self.projections)) / np.sqrt(flat.shape[1])
        return flat @ self.directions

    def fit(self, signals: np.ndarray, labels: np.ndarray) -> OrderedDetector:
        return super().fit(self._project(signals), labels)

    def score(self, signals: np.ndarray) -> np.ndarray:
        return super().score(self._project(signals))
