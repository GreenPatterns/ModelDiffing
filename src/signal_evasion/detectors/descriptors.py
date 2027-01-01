"""The nine statistics of a signal that Summary and Typicality read (Table 1, Appendix E).

They describe how long the rows are and how strongly the rows concentrate along a few directions after
the mean row is subtracted. Every statistic is differentiable, so an attack can target it.
"""

from __future__ import annotations

import numpy as np
import torch

SINGULAR_VALUES = 5  # leading singular values of the centered signal
STATISTICS = (
    "mean_shift",  # mean of the row norms
    "shift_dispersion",  # standard deviation of the row norms
    "top_direction_energy",  # share of the centered energy in the top direction
    "participation_ratio",  # effective number of directions
    *(f"singular_{i + 1}" for i in range(SINGULAR_VALUES)),
)


def summary_statistics(signal: torch.Tensor) -> torch.Tensor:
    """The statistics of one signal (one row per probe), in the order of STATISTICS."""
    signal = signal.to(torch.float64)
    norms = torch.linalg.vector_norm(signal, dim=1)
    singular = torch.linalg.svdvals(signal - signal.mean(dim=0, keepdim=True))
    # The small constant keeps the result finite for an adapter that changes no activation.
    total = torch.sum(singular**2) + 1e-12
    shares = (singular**2 + 1e-12) / total
    leading = [
        singular[i] if i < len(singular) else torch.zeros((), dtype=singular.dtype) for i in range(SINGULAR_VALUES)
    ]
    return torch.stack([norms.mean(), norms.std(unbiased=True), shares[0], 1.0 / torch.sum(shares**2), *leading])


def summary_features(signals: np.ndarray) -> np.ndarray:
    """One row of nine statistics per signal."""
    return np.stack([summary_statistics(torch.from_numpy(signal)).numpy() for signal in signals])
