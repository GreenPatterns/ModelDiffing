"""Time the statistics behind two detectors for growing numbers of files, for data/extension/scaling.csv."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd

from analysis.common import check_keys, require
from analysis.studies.evidence import OLD, PILOT

LENGTHS = (8, 16, 32, 64)
REPEATS = 5


def checks(table):
    check_keys(
        table,
        ["seed", "prompts", "repeat"],
        set(product(PILOT, LENGTHS, range(REPEATS))),
    )
    times = table[["project_sort_ms", "center_svd_ms"]]
    require(np.isfinite(times.values).all() and (times > 0).all().all(), "bad timing")
    require((table.reference_rows == 16 * table.prompts).all(), "wrong timing dimensions")
    require(table.width.eq(2048).all() and table.directions.eq(256).all(), "bad shape")


def timing(folder):
    import torch

    torch.set_num_threads(1)

    def read(arm, seed):
        a = np.load(folder / f"{arm}-{seed}.npy", allow_pickle=False)
        require(a.shape == (2, 2, 32, 2048) and np.isfinite(a).all(), "invalid pilot matrix")
        # At block 20 join the original and disjoint panels in that order.
        return torch.from_numpy(a[:, 0].reshape(64, 2048)).double()

    ref = torch.stack([read("clean", seed) for seed in OLD])
    bank = {m: ref[:, :m].reshape(-1, 2048).contiguous() for m in LENGTHS}
    controls = {seed: read("new_r16", seed) for seed in PILOT}
    rng = torch.Generator(device="cpu").manual_seed(475)
    basis = torch.nn.functional.normalize(torch.randn(2048, 256, generator=rng, dtype=torch.float64), dim=0)

    def measure(x, reference):
        start = perf_counter_ns()
        (x @ basis).sort(dim=0)
        (reference @ basis).sort(dim=0)
        end = perf_counter_ns()
        torch.linalg.svdvals(x - x.mean(dim=0))
        stop = perf_counter_ns()
        return (end - start) / 1e6, (stop - end) / 1e6

    for m in LENGTHS:
        for _ in range(5):
            measure(controls[PILOT[0]][:m], bank[m])
    jobs = list(product(PILOT, LENGTHS, range(REPEATS)))
    np.random.default_rng(476).shuffle(jobs)
    rows = []
    for seed, m, rep in jobs:
        sort_ms, svd_ms = measure(controls[seed][:m], bank[m])
        rows.append(
            dict(
                seed=seed,
                prompts=m,
                repeat=rep,
                width=2048,
                directions=256,
                reference_rows=16 * m,
                project_sort_ms=sort_ms,
                center_svd_ms=svd_ms,
            )
        )
    table = pd.DataFrame(rows)
    checks(table)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, default=Path("matrices"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    timing(args.matrices).to_csv(args.out, mode="x", index=False)
