"""The detectors on small synthetic signals: shapes, invariances, cutoffs and error messages."""

import numpy as np
import pytest

from signal_evasion.detectors.calibration import DETECTORS, SUMMARY_DETECTORS, fit_scores, score_once
from signal_evasion.detectors.descriptors import STATISTICS, summary_features
from signal_evasion.detectors.linear import linear_scores
from signal_evasion.detectors.shift import direction, omitted_offsets
from signal_evasion.screening import screen

PAIRS, ROWS, WIDTH = 5, 12, 40
COLUMNS = {*DETECTORS, *SUMMARY_DETECTORS, "crosscoder"}


@pytest.fixture(scope="module")
def population():
    """Benign signals with a mean row each, and backdoored ones that are also shifted along one axis."""
    rng = np.random.default_rng(0)
    both = rng.standard_normal((2, PAIRS, ROWS, WIDTH)) + 0.3 * rng.standard_normal((2, PAIRS, 1, WIDTH))
    both[1, :, :, 0] += 6
    return both.astype(np.float32)


def test_order_free_readouts(population, tmp_path):
    """Section 2.3: permuting the rows changes Ordered and no other readout."""
    signals, labels = np.concatenate(population), np.repeat([0, 1], PAIRS)
    test = population[0][:2]
    first = score_once(signals, labels, test, tmp_path)
    second = score_once(signals, labels, test[:, ::-1].copy(), tmp_path)
    assert set(first) == COLUMNS
    changed = {name for name in first if not np.allclose(first[name], second[name], rtol=1e-4, atol=1e-5)}
    assert changed == {"label_aware"}


def test_parallel_fits_give_the_same_scores(population, tmp_path):
    signals, labels = np.concatenate(population), np.repeat([0, 1], PAIRS)
    seeds = np.tile(np.arange(PAIRS), 2)
    serial = fit_scores(signals, labels, seeds, population[1], tmp_path)
    parallel = fit_scores(signals, labels, seeds, population[1], tmp_path, workers=2)
    for a, b in zip(serial, parallel, strict=True):
        assert np.allclose(a, b, rtol=1e-6)
    assert len(serial[0]) == PAIRS and len(serial[1]) == PAIRS


def test_calibration_needs_pairs(population, tmp_path):
    signals, labels = np.concatenate(population), np.repeat([0, 1], PAIRS)
    with pytest.raises(ValueError, match="one benign and one backdoored"):
        fit_scores(signals, labels, np.arange(2 * PAIRS), population[1], tmp_path)


def test_summary_features_match_their_definition(population):
    signal = population[0][0].astype(np.float64)
    found = dict(zip(STATISTICS, summary_features(population[0][:1])[0], strict=True))
    norms = np.linalg.norm(signal, axis=1)
    values = np.linalg.svd(signal - signal.mean(0), compute_uv=False)
    shares = values**2 / (values**2).sum()
    assert found["mean_shift"] == pytest.approx(norms.mean())
    assert found["shift_dispersion"] == pytest.approx(norms.std(ddof=1))
    assert found["top_direction_energy"] == pytest.approx(shares[0])
    assert found["participation_ratio"] == pytest.approx(1 / (shares**2).sum())
    assert found["singular_5"] == pytest.approx(values[4])


def test_shift_test_finds_the_planted_direction(population):
    benign, shifted = (part.mean(axis=1) for part in population)
    unit, centre = direction(benign, shifted)
    assert unit[0] > 0.95 and np.linalg.norm(unit) == pytest.approx(1)
    assert ((shifted - centre) @ unit).min() > omitted_offsets(benign, shifted).max()


def test_linear_finds_the_planted_shift_only_without_centering(population):
    scores, folds = linear_scores(population[0], population[1], population[1])
    assert (scores.linear > folds.linear.max()).all()
    assert set(scores) == {"linear", "linear_rows"}


def test_screen_reports_every_detector(population):
    result = screen(population[1], population[0], population[1])
    assert result.groupby("file").size().eq(10).all()
    shift = result[result.detector == "Shift test"]
    assert shift.flagged.all() and (shift.score > shift.cutoff).all()


def test_screen_without_backdoored_adapters(population):
    result = screen(population[1][0], population[0])
    assert list(result.detector) == ["Typicality", "MMD", "MMD, two-sided", "5-NN"]


@pytest.mark.parametrize(
    "files, message",
    [
        (np.zeros((ROWS, WIDTH + 1)), "calibration signals have"),
        (np.full((ROWS, WIDTH), np.nan), "finite"),
        (np.zeros(WIDTH), "shape"),
    ],
)
def test_screen_explains_wrong_input(population, files, message):
    with pytest.raises(ValueError, match=message):
        screen(files, population[0], population[1])
