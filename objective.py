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
Run `python objective.py` to check the bounds of Section 4 on random signals.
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


def check(rng: np.random.Generator, files: int, rows: int, width: int, count: int) -> None:
    """Test every statement of the analysis on one random population and several candidates."""
    slack = 1e-9
    scales = rng.uniform(0.5, 2, (files, 1, 1))
    signals = scales * rng.standard_t(4, (files, rows, width)) + rng.standard_normal((files, 1, width))
    total, within, between = split_pool(signals)
    assert np.isclose(total, within + between), "the pool must split into within and between"

    theta = random_directions(width, count, rng)
    benign = Benign.fit(signals, theta, k=min(LEADING, rows - 1))
    # A median tolerance leaves each term at zero for at least half of the benign files.
    assert sum(benign.row_discrepancy(signal) <= benign.tau + slack for signal in signals) >= files / 2
    assert sum(benign.spectrum_gap(signal) <= benign.rho + slack for signal in signals) >= files / 2
    near = signals[0] + 0.1 * rng.standard_normal((rows, width))
    for signal in (near, 3 * near, rng.standard_normal((rows, width))):
        penalty, distance = benign.penalty(signal), benign.wasserstein(signal)
        assert abs(distance - benign.row_discrepancy(signal)) <= benign.quantile_error() + slack
        # The mean absolute projection averages a 1-Lipschitz function.
        change = abs(np.abs(signal @ theta).mean() - np.abs(benign.pool).mean())
        assert change <= distance + slack
        assert benign.spectrum_gap(signal) <= benign.spectrum_bound(penalty) + slack
        weights = rng.standard_normal(min(5, len(benign.center)))
        logit = weights @ (spectrum(signal, len(benign.center)) - benign.center)[: len(weights)]
        assert abs(logit) <= benign.decision_bound(penalty, weights) + slack

        delta = rng.standard_normal(width) * rng.uniform(0, 5)
        shifted = signal + delta
        assert np.allclose(spectrum(shifted), spectrum(signal)), "a common shift must not change the spectrum"
        moved = abs(benign.row_discrepancy(shifted) - benign.row_discrepancy(signal))
        assert moved <= shift_effect(delta, theta) + slack
        check_two_level(rng, signals, signal, theta)


def check_two_level(rng: np.random.Generator, signals: np.ndarray, signal: np.ndarray, theta: np.ndarray) -> None:
    """Test Proposition 4.1 for the two-level penalty on one candidate."""
    slack, copied = 1e-9, int(rng.integers(len(signals)))
    target = TwoLevel.fit(signals, copied, theta, k=min(LEADING, signals.shape[1] - 1))
    penalty, gap = target.penalty(signal), signal.mean(axis=0) - target.mean
    axis = rng.standard_normal(len(gap))
    for direction in (axis / np.linalg.norm(axis), gap / np.linalg.norm(gap)):  # the second is the worst case
        assert abs(gap @ direction) <= target.mean_bound(penalty) + slack
    # The file that the penalty aims at: the copied mean row plus every row of the inner pool.
    aimed = target.mean + np.concatenate(signals - signals.mean(axis=1, keepdims=True))
    change = abs(np.abs(signal @ theta).mean() - np.abs(aimed @ theta).mean())
    assert change <= target.projection_bound(signal, penalty) + slack
    assert target.inner.spectrum_gap(signal) <= target.inner.spectrum_bound(penalty) + slack
    # A copy of the benign file itself pays nothing for its mean row, at any distance from the average file.
    assert np.isclose(target.penalty(signals[copied]), target.inner.penalty(signals[copied] - target.mean))


def check_mean_tests(rng: np.random.Generator, files: int = 4000, width: int = 12) -> None:
    """Test Corollary 4.2: a file above the cutoff copies a mean row above the cutoff minus r.

    The score is the distance from a point. Every copied mean row moves by r in the direction that raises
    this score fastest. The share above the cutoff then cannot exceed that of benign files above t - r.
    """
    copied, benign = rng.standard_t(4, (2, files, width))
    center, radius = rng.standard_normal(width), rng.uniform(0, 3)

    def score(rows: np.ndarray) -> np.ndarray:
        return np.linalg.norm(rows - center, axis=1)

    moved = copied + radius * (copied - center) / score(copied)[:, None]
    cutoff = np.quantile(score(benign), rng.uniform(0.5, 0.99))
    assert not ((score(moved) > cutoff + 1e-9) & (score(copied) <= cutoff - radius - 1e-9)).any()
    sampling = 5 * (0.5 / files) ** 0.5  # the copied and the benign files are two samples of one distribution
    assert (score(moved) > cutoff).mean() <= (score(benign) > cutoff - radius).mean() + sampling


def main() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        check_mean_tests(rng)
    cases = [(2, 4, 16, 8), (4, 8, 64, 32), (16, 32, 256, 256)]
    for files, rows, width, count in cases:
        for _ in range(20):
            check(rng, files, rows, width, count)
    # A random direction sees about 1 / sqrt(d) of a shift.
    width, delta = 2048, np.full(2048, 1.0)
    seen = shift_effect(delta, random_directions(width, 4096, rng)) / np.linalg.norm(delta)
    assert abs(seen * width**0.5 - 1) < 0.05
    print(f"The numerical checks passed on {20 * len(cases)} random populations with three candidates each.")
    print(f"At width {width}, a random direction sees 1/{1 / seen:.1f} of a shift (theory: 1/{width**0.5:.1f}).")


if __name__ == "__main__":
    main()
