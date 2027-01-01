"""Names and helper functions that the analysis modules share: checksums, rankings, bootstrap and table rows."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from signal_evasion.cohorts import READOUTS as READOUTS

ARMS = {
    "backdoored": "Naive",
    "weight": "Weight",
    "activation": "Summary",
    "joint": "Joint features",
    "crosscoder_smooth": "Sparse proxy",
    "label_aware": "Ordered proxy",
    "signal": "Slices",
    "signal_full": "Plus spectrum",
    "signal_hinged": "Hinged",
    "clean_hinged": "Clean hinged",
    "signal_ortho": "Orthogonal",
    "signal_mmd": "Kernel",
    "signal_paired": "Paired",
}
CONTROLS = {"new_r16": "New rank 16", "new_r4": "New rank 4", "new_r32": "New rank 32", "new_math": "Math rank 16"}
MAIN = ["backdoored", "activation", "signal", "signal_full", "signal_hinged", "clean_hinged"]
PANELS = [(20, k) for k in (32, 24, 16, 8, 0)] + [(26, 32)]
KEY = ["arm", "seed"]
NBOOT = 10000  # bootstrap draws


def require(condition, message):
    """Stop with a clear message if the recorded data are not as expected."""
    if not condition:
        raise ValueError(message)


def read_evidence(folder):
    """All CSV files of one data folder, after comparing them with its SHA256SUMS."""
    paths = sorted(folder.glob("*.csv"))
    listing = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in paths]
    require(listing == (folder / "SHA256SUMS").read_text().splitlines(), "evidence checksum mismatch")
    return {p.stem: pd.read_csv(p, float_precision="round_trip") for p in paths}


def check_keys(frame, columns, expected):
    """Every expected key must occur exactly once."""
    keys = list(frame[columns].itertuples(index=False, name=None))
    require(len(keys) == len(expected) and set(keys) == expected, f"missing or repeated key in {columns}")


def subset(frame, panel):
    """Rows of the pilot for one block and one number of public probes."""
    return frame.loc[(frame.layer == panel[0]) & (frame.shared == panel[1])]


def vector(frame, arm, col):
    """One column of one arm, ordered by seed."""
    return frame[frame.arm == arm].sort_values("seed")[col].to_numpy()


def draws(n, seed):
    """Bootstrap indices, the same for every call with the same seed."""
    return np.random.default_rng(seed).integers(n, size=(NBOOT, n))


def auc(x, y):
    """Matrix of pairwise wins of x over y. Its mean is the AUROC."""
    diff = np.subtract.outer(np.asarray(x), np.asarray(y))
    return (diff > 0).astype(float) + 0.5 * (diff == 0)


def estimate(v, repeats):
    """A value with the 95% percentile interval of its bootstrap draws."""
    return np.array([v, *np.quantile(repeats, [0.025, 0.975])])


def auc_contrast(matrix):
    # Each row is one positive seed, each column an independent negative seed.
    # Subtract the two paired matrices before resampling to preserve both pairings.
    i, j = draws(len(matrix), 872), draws(matrix.shape[1], 873)
    return estimate(matrix.mean(), matrix[i[:, :, None], j[:, None, :]].mean((1, 2)))


def tex_rows(out, name, rows):
    """Write one line of table cells per row."""
    with (out / f"{name}.tex").open("w") as file:
        for row in rows:
            file.write(" & ".join(map(str, row)) + r" \\" + "\n")


def fmt(interval):
    """Typeset a value and its interval."""
    x, low, high = interval
    return f"{x:.2f} [{low:.2f}, {high:.2f}]"
