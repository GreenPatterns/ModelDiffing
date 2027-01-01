"""Refit the two linear classifiers of Section 7.1 and Appendix G on measured signals."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Affine:
    """A linear score of the features."""

    weights: np.ndarray
    offset: float

    def __call__(self, files: np.ndarray) -> np.ndarray:
        return files @ self.weights + self.offset


def fit_linear(x: np.ndarray, labels: np.ndarray, strength: float = 0.1) -> Affine:
    """Balanced L2-regularized logistic regression on standardized features. Returns its decision function.

    With more features than files, the weights lie in the span of the files. The penalty does not change under
    rotations, so a fit on the coordinates of that span equals the fit on all features and takes milliseconds.
    """
    from sklearn.linear_model import LogisticRegression

    centre, spread = x.mean(0), x.std(0)
    spread = np.where(spread == 0, 1, spread)
    z = (x - centre) / spread
    values, vectors = np.linalg.eigh(z @ z.T)
    kept = values > values.max() * 1e-9
    lengths, vectors = np.sqrt(values[kept]), vectors[:, kept]
    model = LogisticRegression(C=strength, class_weight="balanced", max_iter=10000, tol=1e-8)
    model.fit(vectors * lengths, labels)
    weights = z.T @ (vectors / lengths @ model.coef_[0]) / spread
    return Affine(weights, float(model.intercept_[0] - centre @ weights))


def linear_scores(benign, positive, test):
    """Scores of both linear classifiers. Row i of `positive` leaves the fit together with benign file i."""
    views = {"linear": lambda d: d, "linear_rows": lambda d: d - d.mean(axis=1, keepdims=True)}
    scores, folds = {}, {}
    for name, view in views.items():
        b, p, t = (view(x.astype(np.float64)).reshape(len(x), -1) for x in (benign, positive, test))
        labels = np.repeat([0, 1], (len(b), len(p)))
        folds[name] = []
        for i in range(len(b)):
            kept = np.arange(len(b)) != i
            model = fit_linear(np.concatenate([b[kept], p[kept]]), np.repeat([0, 1], kept.sum()))
            folds[name].append(float(model(b[i : i + 1])[0]))
        scores[name] = fit_linear(np.concatenate([b, p]), labels)(t)
    return pd.DataFrame(scores), pd.DataFrame(folds)
