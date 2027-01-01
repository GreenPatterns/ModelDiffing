"""The shift test of Section 6.3, Eq. (12).

The reviewer's calibration adapters give one direction e: from the average benign mean row to the average
Naive mean row. The score of an adapter is the position of its mean row along e, counted from the benign
average. The cutoff is the largest score of a benign calibration adapter that was left out of the fit.
"""

from __future__ import annotations

import numpy as np


def direction(benign: np.ndarray, naive: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit vector e and the benign centre, from the mean rows of the benign and the Naive adapters."""
    centre = benign.mean(axis=0)
    gap = naive.mean(axis=0) - centre
    return gap / np.linalg.norm(gap), centre


def omitted_offsets(benign: np.ndarray, naive: np.ndarray) -> np.ndarray:
    """Score of each benign calibration adapter under the fit that leaves out its seed pair."""
    values = []
    for i in range(len(benign)):
        keep = np.arange(len(benign)) != i
        unit, centre = direction(benign[keep], naive[keep])
        values.append((benign[i] - centre) @ unit)
    return np.array(values)
