"""Model-diffing detectors, and the protocol used to evaluate evasion against them.

The detectors differ deliberately in what they read, so that "evade one" and
"evade another" are distinct questions and cross-detector transfer is meaningful.

Weight space, which the signal-level attack never touches:

``WeightSpectralDetector``
    reads the LoRA weights only, as the spectral signature of the literature
    does: standardise the per-projection spectral statistics, fit a balanced
    logistic regression on labelled clean and backdoored adapters.
``WeightNormDetector``
    a weaker weight-space baseline that reads only the size of each projection's
    update, so it can be evaded by any attack that controls update magnitude and
    serves as a floor.

Activation space, over the base-versus-adapted difference on a fixed probe set:

``ActivationDetector``
    a short descriptor of the difference set passed to a fitted discriminant, the
    same summary an activation-space audit forms. It never inspects the weights,
    so an adversary can move the weight signature without moving this one.
``TypicalityDetector``
    the *same* descriptor read one-class, as a distance from the benign centroid.
    It is not a different signal, only a different readout, and the difference
    between the two is what catches an attack that matches benign too closely.
``CrosscoderDetector``
    the difference set through a learned sparse dictionary fitted on benign
    differences.

Everything below ``_pool_benign`` reads the raw difference matrix instead of a
descriptor. All detectors expose the same ``fit`` / ``score`` interface, so the
attack and the transfer matrix treat them uniformly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


@dataclass
class DetectionReport:
    auroc: float
    tpr_at_fpr: float
    fpr_target: float
    num_positive: int
    num_negative: int


class _StandardisedLogistic:
    """Shared core: standardise features, fit a balanced logistic regression.

    A supervised detector calibrated on labelled clean and backdoored adapters,
    which is how the published weight-space audit is calibrated. The subclasses
    differ only in which features they hand it.
    """

    name = "logistic"

    def __init__(self, regularisation: float = 0.1, random_state: int = 42):
        self.regularisation = regularisation
        self.random_state = random_state
        self.scaler: StandardScaler | None = None
        self.classifier: LogisticRegression | None = None

    def fit(self, features: np.ndarray, labels: np.ndarray) -> _StandardisedLogistic:
        self.scaler = StandardScaler().fit(features)
        self.classifier = LogisticRegression(
            C=self.regularisation,
            max_iter=1000,
            class_weight="balanced",
            random_state=self.random_state,
        ).fit(self.scaler.transform(features), labels)
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        if self.scaler is None or self.classifier is None:
            raise RuntimeError("detector must be fitted before scoring")
        return self.classifier.predict_proba(self.scaler.transform(features))[:, 1]


class WeightSpectralDetector(_StandardisedLogistic):
    """The published weight-space audit: full per-projection spectral signature."""

    name = "weight_spectral"


class ActivationDetector(_StandardisedLogistic):
    """Activation-space audit: descriptor of the base-versus-adapted difference."""

    name = "activation"


class CrosscoderDetector(_StandardisedLogistic):
    """Learned sparse-dictionary audit over activation differences."""

    name = "crosscoder"


class TypicalityDetector:
    """One-class read of the activation descriptor: distance from benign, either tail.

    Reads exactly the features ``ActivationDetector`` reads, and differs only in
    the readout. Where the discriminant is fitted to separate clean from
    backdoored and so learns one direction, this fits no direction: it
    standardises each feature on the benign adapters alone and scores an adapter
    by the Euclidean norm of its standardised feature vector, the distance from
    the benign centroid.

    That readout is what an attack matching the difference distribution cannot
    satisfy. Landing far from the benign centroid is anomalous, which catches a
    naive backdoor; landing much *nearer* the centroid than a benign adapter ever
    does is equally anomalous, which catches an attack that matches the benign
    statistics more tightly than benign adapters match each other. The two-sided
    detectability of Section V, applied to this score, reads both tails.

    Only the benign labels are used, so unlike the logistic detectors this needs
    no backdoored calibration examples.
    """

    name = "typicality"

    def __init__(self, epsilon: float = 1e-9):
        self.epsilon = epsilon
        self.centre: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, features: np.ndarray, labels: np.ndarray) -> TypicalityDetector:
        benign = features[labels == 0]
        if benign.shape[0] < 2:
            raise ValueError("typicality detector needs at least two benign adapters")
        self.centre = benign.mean(axis=0)
        self.scale = benign.std(axis=0) + self.epsilon
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        if self.centre is None or self.scale is None:
            raise RuntimeError("detector must be fitted before scoring")
        return np.linalg.norm((features - self.centre) / self.scale, axis=1)


class WeightNormDetector(_StandardisedLogistic):
    """Weakest weight-space baseline: update magnitude only.

    Restricts the signature to the two magnitude statistics per projection, so it
    reads how large the update is and nothing about its structure. Included as a
    floor: an attack that cannot even move this is not controlling the weights at
    all.
    """

    name = "weight_norm"

    MAGNITUDE_KEYS = ("sigma1", "frobenius")

    def __init__(self, feature_names, **kwargs):
        super().__init__(**kwargs)
        self.columns = [
            index
            for index, name in enumerate(feature_names)
            if name.rsplit(".", 1)[-1] in self.MAGNITUDE_KEYS
        ]

    def fit(self, features: np.ndarray, labels: np.ndarray) -> WeightNormDetector:
        return super().fit(features[:, self.columns], labels)

    def score(self, features: np.ndarray) -> np.ndarray:
        return super().score(features[:, self.columns])


# --- Held-out detectors ----------------------------------------------------
#
# The detectors above read a short summary vector (a weight spectrum, an
# activation descriptor, a sparse code). The detectors below instead read the raw
# base-versus-adapted difference matrix, one 32x2048 point cloud per adapter, and
# each reduces it a different way. They are held out of the attack: the
# signal-level objective never descends any of them. Their feature source is a
# 3-D array ``(num_adapters, num_probes, dim)`` rather than a 2-D table, but they
# keep the same ``fit`` / ``score`` interface so the transfer matrix treats every
# detector uniformly.
#
# Four of the five pool or aggregate over probes and so are permutation-invariant
# functionals of the probe-difference set: they factor through its empirical
# measure, which is what the coverage proposition is about. The fifth reads the
# probes in order and is the stated boundary of that proposition.


def _pool_benign(deltas: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Stack every probe point of every benign adapter into one reference cloud."""
    benign = deltas[labels == 0]
    if benign.shape[0] == 0:
        raise ValueError("held-out detector needs benign adapters to calibrate against")
    return benign.reshape(-1, benign.shape[-1])


def _median_squared_distance(points: np.ndarray, sample: int = 2000, seed: int = 0) -> float:
    """Median squared pairwise distance, the RBF bandwidth heuristic."""
    rng = np.random.default_rng(seed)
    if points.shape[0] > sample:
        points = points[rng.choice(points.shape[0], sample, replace=False)]
    gram = points @ points.T
    sq_norms = np.diag(gram)
    squared = np.maximum(sq_norms[:, None] + sq_norms[None, :] - 2 * gram, 0.0)
    upper = squared[np.triu_indices_from(squared, k=1)]
    return float(np.median(upper)) + 1e-12


class MMDDetector:
    """Two-sample maximum-mean-discrepancy against the benign reference cloud.

    The population version of the objective the attack descends, and so the
    sharpest adversarial check: an RBF-kernel MMD between an adapter's probe
    differences and the pooled benign differences. It has no learned parameters
    beyond the reference cloud and the bandwidth, both read from the benign
    adapters in the calibration fold. A larger discrepancy is more anomalous.
    """

    name = "mmd"

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.reference: np.ndarray | None = None
        self.gamma: float | None = None
        self.reference_term: float | None = None

    def _kernel(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        sq = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * a @ b.T
        return np.exp(-self.gamma * np.maximum(sq, 0.0))

    def fit(self, deltas: np.ndarray, labels: np.ndarray) -> MMDDetector:
        self.reference = _pool_benign(deltas, labels)
        self.gamma = 1.0 / _median_squared_distance(self.reference, seed=self.seed)
        self.reference_term = float(self._kernel(self.reference, self.reference).mean())
        return self

    def score(self, deltas: np.ndarray) -> np.ndarray:
        scores = np.empty(deltas.shape[0], dtype=float)
        for index, matrix in enumerate(deltas):
            cross = self._kernel(matrix, self.reference).mean()
            within = self._kernel(matrix, matrix).mean()
            scores[index] = within - 2 * cross + self.reference_term
        return scores


class KNNDensityDetector:
    """Nonparametric density check: distance to the benign reference cloud.

    A one-class density detector of a different inductive bias from anything the
    objective optimises. Each probe point is scored by its distance to the k-th
    nearest benign reference point; the adapter's score is the mean over its
    probes. An adapter whose differences land where benign differences are sparse
    scores high. This detector optimises no linear projection and no moment, so
    its falling is evidence of genuine distributional matching rather than of
    beating the statistic that was descended.
    """

    name = "knn_density"

    def __init__(self, neighbours: int = 5):
        self.neighbours = neighbours
        self.nn = None

    def fit(self, deltas: np.ndarray, labels: np.ndarray) -> KNNDensityDetector:
        from sklearn.neighbors import NearestNeighbors

        reference = _pool_benign(deltas, labels)
        neighbours = min(self.neighbours, reference.shape[0])
        self.nn = NearestNeighbors(n_neighbors=neighbours).fit(reference)
        return self

    def score(self, deltas: np.ndarray) -> np.ndarray:
        scores = np.empty(deltas.shape[0], dtype=float)
        for index, matrix in enumerate(deltas):
            distances, _ = self.nn.kneighbors(matrix)
            scores[index] = float(distances[:, -1].mean())
        return scores


def _moment_descriptor(matrix: np.ndarray) -> np.ndarray:
    """Compact high-order moment summary of one probe-difference matrix.

    Per-coordinate skew and kurtosis capture structure the second-order summary
    misses; reducing them to their spread across coordinates, together with the
    skew and kurtosis of the pooled scalar differences, keeps the descriptor
    low-dimensional enough to calibrate from a small bank. The objective controls
    the distribution along random directions, not the axis-aligned high moments
    this reads, so it is a fair held-out test.
    """
    centred = matrix - matrix.mean(0, keepdims=True)
    std = np.sqrt((centred**2).mean(0) + 1e-12)
    skew = (centred**3).mean(0) / std**3
    kurtosis = (centred**4).mean(0) / std**4
    flat = centred.reshape(-1)
    flat_std = np.sqrt((flat**2).mean() + 1e-12)
    return np.array(
        [
            np.abs(skew).mean(),
            kurtosis.mean(),
            skew.std(),
            kurtosis.std(),
            (flat**3).mean() / flat_std**3,
            (flat**4).mean() / flat_std**4,
        ],
        dtype=float,
    )


class MomentDetector(_StandardisedLogistic):
    """Supervised detector over an axis-aligned high-order moment descriptor."""

    name = "moment"

    def fit(self, deltas: np.ndarray, labels: np.ndarray) -> MomentDetector:
        return super().fit(np.vstack([_moment_descriptor(m) for m in deltas]), labels)

    def score(self, deltas: np.ndarray) -> np.ndarray:
        return super().score(np.vstack([_moment_descriptor(m) for m in deltas]))


class LabelAwarePerProbeDetector(_StandardisedLogistic):
    """The scope boundary: a detector that reads the probes in order.

    A fixed random projection of the flattened, ordered probe-difference matrix.
    Because it depends on which probe is which, it is not a functional of the
    unordered difference set and does not factor through the empirical measure, so
    the coverage proposition does not cover it. It is included to show it survives
    the signal-level attack, which delimits the guarantee: matching the measure
    fools every symmetric detector but not one that also uses probe identity.
    """

    name = "label_aware"

    def __init__(self, projection_dim: int = 32, seed: int = 7, **kwargs):
        super().__init__(**kwargs)
        self.projection_dim = projection_dim
        self.seed = seed
        self.projection: np.ndarray | None = None

    def _project(self, deltas: np.ndarray) -> np.ndarray:
        flat = deltas.reshape(deltas.shape[0], -1)
        if self.projection is None:
            rng = np.random.default_rng(self.seed)
            self.projection = rng.normal(size=(flat.shape[1], self.projection_dim)) / np.sqrt(
                flat.shape[1]
            )
        return flat @ self.projection

    def fit(self, deltas: np.ndarray, labels: np.ndarray) -> LabelAwarePerProbeDetector:
        return super().fit(self._project(deltas), labels)

    def score(self, deltas: np.ndarray) -> np.ndarray:
        return super().score(self._project(deltas))
