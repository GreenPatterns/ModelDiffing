"""The two penalties and their bounds, in NumPy.

A signal D is an array with one row per probe and one column per activation dimension.
`Benign.fit` computes what the publisher derives once from its benign signals for the pool
penalty, and `TwoLevel.fit` does so for the two-level penalty. The methods of `Benign`
evaluate these quantities for any other signal:

    row_discrepancy   Q(D)                       Eq. (3)
    penalty           J_R(D)                     Eq. (4)
    wasserstein       SW(D)                      Proposition 4.1
    quantile_error    E                          Proposition 4.1
    spectrum_bound    rho + sqrt(J / beta)       Eq. (9)
    decision_bound    Delta                      Eq. (11)
    shift_effect      P(delta)                   Eq. (5)

`TwoLevel` adds the mean row of one benign file:

    penalty           J(D)                       Eq. (6)
    mean_bound        s sqrt(J)                  Eq. (7)
    projection_bound  tau_H + sqrt(J) + E + P    Eq. (8)

The module only evaluates signals. It has no gradients and no training code.
Run `python scripts/check_bounds.py` to test the bounds of Section 4 on random signals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPSILON = 1e-12  # keeps the square root in Q smooth at zero
LEADING = 8  # k, the number of singular values that the penalty reads


def random_directions(width: int, count: int, rng: np.random.Generator) -> np.ndarray:
    """Unit vectors, uniform on the sphere, as the columns of a (width, count) array."""
    theta = rng.standard_normal((width, count))
    return theta / np.linalg.norm(theta, axis=0)


def spectrum(signal: np.ndarray, k: int = LEADING) -> np.ndarray:
    """v(D): the k largest singular values after subtracting the mean row."""
    return np.linalg.svd(signal - signal.mean(axis=0), compute_uv=False)[:k]


def total_variance(rows: np.ndarray) -> float:
    """Trace of the covariance of the rows. Covariances divide by the number of rows."""
    return float(rows.var(axis=0).sum())


def split_pool(signals: np.ndarray) -> tuple[float, float, float]:
    """Total variance of the pool, its mean within a file, and its share between files, Eq. (2)."""
    within = float(np.mean([total_variance(signal) for signal in signals]))
    return total_variance(np.concatenate(signals)), within, total_variance(signals.mean(axis=1))


def row_discrepancy(signal: np.ndarray, theta: np.ndarray, quantiles: np.ndarray) -> float:
    """Q(D): root mean square gap between sorted projections and the quantiles of the pool."""
    gap = np.sort(signal @ theta, axis=0) - quantiles
    return float(np.sqrt(np.mean(gap**2) + EPSILON))


def shift_effect(delta: np.ndarray, theta: np.ndarray) -> float:
    """P(delta): the most that adding delta to every row can change Q."""
    return float(np.sqrt(np.mean((delta @ theta) ** 2)))


@dataclass(frozen=True)
class Benign:
    """The benign population, reduced to what the penalty compares a candidate with."""

    theta: np.ndarray  # directions, shape (d, L)
    pool: np.ndarray  # sorted projections of the pool, shape (n, L)
    quantiles: np.ndarray  # q, shape (m, L)
    tau: float  # median row discrepancy of a benign file
    center: np.ndarray  # b, the average benign spectrum
    rho: float  # median distance of a benign spectrum from b
    beta: float  # inverse squared mean entry of b

    @classmethod
    def fit(cls, signals: np.ndarray, theta: np.ndarray, k: int = LEADING) -> Benign:
        """Measure targets and tolerances on benign signals of shape (c, m, d)."""
        rows = signals.shape[1]
        pool = np.sort(np.concatenate(signals) @ theta, axis=0)
        quantiles = np.quantile(pool, (np.arange(rows) + 0.5) / rows, axis=0)
        tau = float(np.median([row_discrepancy(signal, theta, quantiles) for signal in signals]))
        spectra = np.stack([spectrum(signal, k) for signal in signals])
        center = spectra.mean(axis=0)
        rho = float(np.median(np.linalg.norm(spectra - center, axis=1)))
        return cls(theta, pool, quantiles, tau, center, rho, float(center.mean() ** -2))

    def row_discrepancy(self, signal: np.ndarray) -> float:
        return row_discrepancy(signal, self.theta, self.quantiles)

    def spectrum_gap(self, signal: np.ndarray) -> float:
        """Distance of the spectrum of D from the average benign spectrum b."""
        return float(np.linalg.norm(spectrum(signal, len(self.center)) - self.center))

    def penalty(self, signal: np.ndarray) -> float:
        """J(D): the squared excess of each deviation over its tolerance."""
        rows = max(self.row_discrepancy(signal) - self.tau, 0.0)
        shape = max(self.spectrum_gap(signal) - self.rho, 0.0)
        return rows**2 + self.beta * shape**2

    def _copies(self, values: np.ndarray) -> np.ndarray:
        """Repeat each of m sorted rows c times, so that it can be matched to the n = cm rows of the pool."""
        return np.repeat(values, len(self.pool) // len(values), axis=0)

    def wasserstein(self, signal: np.ndarray) -> float:
        """SW(D): root mean square Wasserstein-2 distance over the directions, without interpolation."""
        matched = self._copies(np.sort(signal @ self.theta, axis=0))
        return float(np.sqrt(np.mean((matched - self.pool) ** 2)))

    def quantile_error(self) -> float:
        """E: the price of comparing with m interpolated quantiles instead of all n rows."""
        return float(np.sqrt(np.mean((self._copies(self.quantiles) - self.pool) ** 2) + EPSILON))

    def spectrum_bound(self, penalty: float) -> float:
        """Most that the spectrum can differ from b."""
        return self.rho + (penalty / self.beta) ** 0.5

    def decision_bound(self, penalty: float, weights: np.ndarray) -> float:
        """Delta: most that a logit with these spectral weights changes when the spectrum is replaced by b."""
        return float(np.linalg.norm(weights)) * self.spectrum_bound(penalty)


@dataclass(frozen=True)
class TwoLevel:
    """What the two-level penalty compares a candidate with: one mean row, and the rows around the means."""

    mean: np.ndarray  # mean row of the benign file that the candidate copies
    spread: float  # s, root mean square distance of the benign mean rows from their average
    inner: Benign  # the inner pool: benign rows minus the mean row of their file

    @classmethod
    def fit(cls, signals: np.ndarray, copied: int, theta: np.ndarray, k: int = LEADING) -> TwoLevel:
        """`signals` has shape (c, m, d), and `copied` is the position of the file to copy."""
        means = signals.mean(axis=1)
        spread = float(np.sqrt(np.square(means - means.mean(axis=0)).sum(axis=1).mean()))
        return cls(means[copied], spread, Benign.fit(signals - means[:, None], theta, k))

    def penalty(self, signal: np.ndarray) -> float:
        """J(D): the distance of the mean rows, and the pool penalty of the rows around the mean."""
        mean = signal.mean(axis=0)
        return float(np.square(mean - self.mean).sum()) / self.spread**2 + self.inner.penalty(signal - mean)

    def mean_bound(self, penalty: float) -> float:
        """Most that a 1-Lipschitz function of the mean row, such as its position on any axis, can change."""
        return self.spread * penalty**0.5

    def projection_bound(self, signal: np.ndarray, penalty: float) -> float:
        """Most that the average of a 1-Lipschitz function of the projections can differ from the aimed file."""
        moved = shift_effect(signal.mean(axis=0) - self.mean, self.inner.theta)
        return self.inner.tau + penalty**0.5 + self.inner.quantile_error() + moved
