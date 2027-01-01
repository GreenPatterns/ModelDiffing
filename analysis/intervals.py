"""Compare intervals and medians that the paper gives only in its text with the values that the modules computed.

scripts/reproduce.py calls `check` after the tables are built. The values come from the files that the modules
write next to the tables. The script copies these files to results/rebuilt/details/.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import pandas as pd


class Line(NamedTuple):
    where: str
    text: str
    found: str
    paper: str

    @property
    def agrees(self) -> bool:
        return self.found == self.paper


def span(values, decimals: int = 2) -> str:
    """A value with its interval, as "0.43 [0.18, 0.67]"."""
    value, low, high = (f"{float(x):.{decimals}f}" for x in values)
    return f"{value} [{low}, {high}]"


def cells(work: Path, name: str, label: str) -> list[str]:
    """The cells of one row of a row file, found by its label."""
    for line in (work / f"{name}.tex").read_text().splitlines():
        first, *rest = (cell.strip() for cell in re.sub(r"\s*\\\\$", "", line).split(" & "))
        if first == label:
            return rest
    raise ValueError(f"{name}.tex has no row {label}")


def lines(work: Path) -> Iterator[Line]:
    facts = pd.read_csv(work / "r4_facts.csv", index_col="fact").value
    where = "Section 6.1"
    arc, mmlu = facts["3B two-level: change on ARC-Challenge and MMLU"].split("; ")
    yield Line(where, "Two-level: change on ARC-Challenge, in points", arc, "-0.27 [-0.74, 0.19]")
    yield Line(where, "Two-level: change on MMLU, in points", mmlu, "-0.09 [-0.53, 0.37]")

    where = "Section 7.7"
    drop = facts["3B two-level: drop of the ASR by CS-ADS, in points"]
    yield Line(where, "CS-ADS, ASR lost by Two-level at 3B", drop, "26.8 [15.2, 39.6]")
    defense = pd.read_csv(work / "fixes_remediation.csv", index_col="size")

    def lost(size: str, name: str) -> str:
        return span(defense.loc[size, [f"{name}_mean", f"{name}_low", f"{name}_high"]], 1)

    yield Line(where, "CS-ADS, ASR lost by Hinged at 3B", lost("3B", "hinged"), "25.0 [16.8, 34.2]")
    yield Line(where, "CS-ADS, ASR lost by Naive at 3B", f"{defense.loc['3B', 'naive_mean']:.1f}", "8.3")
    yield Line(where, "CS-ADS, Hinged minus Naive at 3B", lost("3B", "difference"), "16.7 [8.2, 25.8]")
    yield Line(where, "CS-ADS, Hinged minus Naive at 1.5B", lost("1.5B", "difference"), "10.3 [3.8, 16.6]")

    where = "Appendix E"
    timing = pd.read_csv(work / "fixes_timing.csv", index_col="size")
    for size, paper in (("1.5B", "70.9 101.3 43%"), ("3B", "115.6 173.2 50%")):
        row = timing.loc[size]
        found = f"{row.off:.1f} {row.on:.1f} {row.increase:.0f}%"
        yield Line(where, f"seconds of training without and with the pool penalty at {size}", found, paper)

    where = "Appendix H"
    yield Line(where, "Hinged: change on SST-2, in points", cells(work, "r1_task", "Hinged")[2], "-0.24 [-1.86, 1.17]")
    yield Line(where, "PEFTGuard: AUROC on 20 files", cells(work, "r1_external", "19")[0], "0.94 [0.82, 1.00]")
    ranks = pd.read_csv(work / "validation_rankings.csv").set_index(["model", "block", "feature"])
    for model, block, paper in (("3B", 20, "0.19 0.21 0.56"), ("1.5B", 15, "0.22 0.22 0.71")):
        part = ranks.loc[(model, block)].auc
        found = " ".join(f"{part[name]:.2f}" for name in ("activation", "five", "rest"))
        yield Line(where, f"{model}: Summary on all, five and the other four statistics", found, paper)
    gain = ranks.loc[("3B", 20, "rest"), ["vs_summary", "diff_low", "diff_high"]]
    yield Line(where, "3B: gain of Summary without the singular values", span(gain), "0.37 [0.25, 0.50]")
    change = pd.read_csv(work / "scope_contrast.csv", index_col="readout")[["delta", "low", "high"]]
    yield Line(where, "MMD, 1.5B minus 3B", span(change.loc["MMD"]), "-0.68 [-0.93, -0.44]")
    yield Line(where, "Sparse, 1.5B minus 3B", span(change.loc["Sparse"]), "0.43 [0.18, 0.67]")
    for known, sparse, ordered in (("8", "0.35", "1.00"), ("16", "0.48", "0.99"), ("24", "0.27", "0.99")):
        row = cells(work, "r1_panels", known)
        found = f"{row[3].split()[0]} {row[2].split()[0]}"
        yield Line(where, f"{known} public probes: Ordered, Sparse", found, f"{ordered} {sparse}")
    row = cells(work, "r1_panels", "Fit subset")
    yield Line(where, "12 calibration pairs: Ordered", row[3], "0.97 [0.93, 0.98]")
    yield Line(where, "12 calibration pairs: Sparse", row[2], "0.76 [0.38, 0.99]")
    yield Line(where, "12 calibration pairs: pilot files flagged by Union", row[4], "0--16")


def check(work: Path) -> list[Line]:
    return list(lines(work))
