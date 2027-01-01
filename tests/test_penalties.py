"""The penalties and bounds behave as Sections 3 and 4 say, on random and on recorded signals."""

import numpy as np
import pytest

import check_bounds
from analysis.figures.pool_penalty import fixed_directions
from signal_evasion.cohorts import PUBLISHER
from signal_evasion.penalties import (
    Benign,
    TwoLevel,
    random_directions,
    row_discrepancy,
    shift_effect,
    spectrum,
    split_pool,
)
from signal_evasion.recorded import group, signals, table


@pytest.fixture(scope="module")
def reference():
    return group("clean", PUBLISHER).astype(np.float64)


@pytest.fixture(scope="module")
def theta():
    return random_directions(2048, 256, np.random.default_rng(0))


def test_bounds_hold_on_random_signals():
    rng = np.random.default_rng(1)
    check_bounds.check_mean_tests(rng)
    for _ in range(3):
        check_bounds.check(rng, files=4, rows=8, width=64, count=32)


def test_pool_splits_into_within_and_between(reference):
    total, within, between = split_pool(reference)
    assert np.isclose(total, within + between)
    assert round(between / total, 2) == 0.59  # Section 3.2


def test_tolerances_of_the_paper():
    """Section 3.3 gives tau = 0.439 and rho = 5.28 for the signals recorded during training."""
    seeds, files = signals("training", "clean")
    assert tuple(seeds[:16]) == PUBLISHER
    benign = Benign.fit(files[:16].astype(np.float64), fixed_directions())
    assert (round(benign.tau, 3), round(benign.rho, 2)) == (0.439, 5.28)
    saved = table("signals/training/targets")
    assert np.allclose(saved[saved.name == "singular_values"].value, benign.center)


def test_a_shared_shift_is_hidden_from_the_pool_penalty(reference, theta):
    """Proposition 3.2: the spectrum does not see a shift, and the row term sees about 1/45 of it."""
    benign, rng = Benign.fit(reference, theta), np.random.default_rng(2)
    delta = rng.standard_normal(2048)
    delta *= 10 / np.linalg.norm(delta)
    signal = reference[0]
    assert np.allclose(spectrum(signal + delta), spectrum(signal))
    change = abs(benign.row_discrepancy(signal + delta) - benign.row_discrepancy(signal))
    assert change <= shift_effect(delta, theta) + 1e-9
    assert shift_effect(delta, theta) == pytest.approx(10 / 2048**0.5, rel=0.1)


def test_two_level_penalty_sees_the_same_shift(reference, theta):
    target = TwoLevel.fit(reference, copied=1, theta=theta)
    copy = reference[1]
    shifted = copy + 10 / 2048**0.5  # a shift of length 10
    assert target.penalty(shifted) - target.penalty(copy) == pytest.approx(100 / target.spread**2)
    assert round(target.spread, 1) == 18.3  # s in Section 3.5


def test_penalty_orders_the_arms(reference, theta):
    """Only Two-level files have a small two-level penalty."""
    target = TwoLevel.fit(reference, copied=1, theta=theta)
    files = [signals("twolevel", "two-level")[1][0], group("signal_hinged", PUBLISHER)[0]]
    files.append(group("backdoored", PUBLISHER)[0])
    two_level, hinged, naive = (target.penalty(signal.astype(np.float64)) for signal in files)
    assert two_level < 0.05 < 1 < hinged < naive


def test_row_discrepancy_ignores_the_order_of_rows(reference, theta):
    quantiles = Benign.fit(reference, theta).quantiles
    signal = reference[3]
    assert row_discrepancy(signal[::-1], theta, quantiles) == pytest.approx(row_discrepancy(signal, theta, quantiles))
