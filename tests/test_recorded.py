"""The loader checks digests, names and shapes."""

import numpy as np
import pytest

from signal_evasion import recorded
from signal_evasion.cohorts import CALIBRATION, HELD_OUT, PILOT, PUBLISHER, SEEDS
from signal_evasion.recorded import attack_copies, group, signals, table


def test_groups_are_disjoint():
    groups = (PUBLISHER, CALIBRATION, PILOT, HELD_OUT)
    assert [len(g) for g in groups] == [16, 16, 16, 60]
    assert len(set().union(*groups)) == len(SEEDS) == 108


def test_group_selects_by_seed():
    seeds, files = signals("block20", "independent")
    assert tuple(seeds) == HELD_OUT and files.shape == (60, 32, 2048) and files.dtype == np.float32
    assert np.array_equal(group("independent", HELD_OUT[3:5]), files[3:5])


def test_copies_are_paired_with_the_file_they_imitate():
    """Copy i has the mean row of benign calibration adapter i, so its nearest benign mean row is i."""
    copies, benign = (x.mean(axis=1) for x in (attack_copies(), group("clean", CALIBRATION)))
    distance = np.linalg.norm(copies[:, None] - benign[None], axis=2)
    assert (distance.argmin(axis=1) == np.arange(16)).all()


def test_unknown_names_list_the_choices():
    with pytest.raises(ValueError, match="twolevel/two-level"):
        signals("twolevel", "no-such-group")
    with pytest.raises(FileNotFoundError, match="SIGNAL_EVASION_DATA"):
        table("no/such-file")


def test_a_changed_signal_is_rejected(monkeypatch):
    decoded = recorded.unpack

    def damaged(packed: bytes) -> np.ndarray:
        array = decoded(packed).copy()
        array[0, 0, 0] += 1
        return array

    monkeypatch.setattr(recorded, "unpack", damaged)
    with pytest.raises(ValueError, match="do not match index.csv"):
        recorded.signals.__wrapped__("twolevel", "pull-to-base")
