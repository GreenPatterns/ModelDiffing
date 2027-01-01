"""Time the same statistics on random signals of growing width, for data/scope/width.csv."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd

from analysis.common import check_keys, require

WIDTHS = (1536, 2048, 4096, 8192)
N = 30


def validate(table):
    jobs = set(product(WIDTHS, range(N)))
    check_keys(table, ["width", "repeat"], jobs)
    values = table[["project_sort_ms", "center_svd_ms"]]
    require(np.isfinite(values).all().all() and values.gt(0).all().all(), "invalid kernel times")


def measure():
    import torch

    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(827)

    def inputs(d):
        return [torch.randn(shape, dtype=torch.float64, generator=g) for shape in [(32, d), (512, d), (d, 256)]]

    bank = {d: inputs(d) for d in WIDTHS}

    def trial(width):
        x, ref, proj = bank[width]
        start = perf_counter_ns()
        (x @ proj).sort(dim=0)
        (ref @ proj).sort(dim=0)
        stop = perf_counter_ns()
        torch.linalg.svdvals(x - x.mean(dim=0))
        end = perf_counter_ns()
        return (stop - start) / 1e6, (end - stop) / 1e6

    for width in WIDTHS:
        for _ in range(5):
            trial(width)
    jobs = list(product(WIDTHS, range(N)))
    np.random.default_rng(828).shuffle(jobs)
    data = pd.DataFrame(
        [(width, i, *trial(width)) for width, i in jobs],
        columns=["width", "repeat", "project_sort_ms", "center_svd_ms"],
    )
    validate(data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    measure().to_csv(args.out, mode="x", index=False)
