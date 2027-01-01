"""Test the penalties and every bound of Section 4 on random signals. Takes about three seconds.

    python scripts/check_bounds.py

The script stops with an error at the first statement that fails: the split of the pool (Proposition 3.1), the
effect of a shared shift (Proposition 3.2), the three parts of Proposition 4.1, and both corollaries.
"""

from __future__ import annotations

import _paths  # noqa: F401  (import path and thread limits)
import argparse

import numpy as np

from signal_evasion.penalties import (
    LEADING,
    Benign,
    TwoLevel,
    random_directions,
    shift_effect,
    spectrum,
    split_pool,
)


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
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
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
