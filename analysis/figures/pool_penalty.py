"""Draw the penalty on 64 recorded 3B files: what each term compares, and what every file would pay.

measure  reads the signals recorded during training (geometry.npz in the archive) and writes
         discrepancy.csv, the row discrepancy Q of every file, and projections.csv, the sorted
         projections of the pool and of three example files on one direction.
figure   needs only CSV evidence. The spectra come from files.csv and both tolerances from pools.csv.

The examples follow fixed rules. Each group shows the file closest to the median of its group in
both deviations. The direction is the one of the 256 whose three gaps are closest to their medians.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from analysis.common import read_evidence, require
from analysis.figures.style import (
    FOCUS_DEEP,
    GROUPS,
    INK,
    MUTED,
    RULE,
    SMALL,
    STYLE,
    band,
    canvas,
    dots,
    heading,
    label,
    line,
    save,
    swarm,
)
from analysis.studies.design import write
from analysis.studies.evidence import OLD

ARMS = ("reference", "backdoored", "signal_full", "signal_hinged")
EXAMPLES = ("reference", "backdoored", "signal_hinged")
LOOKS = {arm: GROUPS["clean" if arm == "reference" else arm] for arm in ARMS}
SPECTRUM = [f"s{k}" for k in range(1, 9)]
EPSILON = 1e-12  # keeps the square root in Q smooth at zero


def fixed_directions(width: int = 2048, count: int = 256) -> np.ndarray:
    """The set of random directions that defines the tolerance tau, one direction per column."""
    import torch

    theta = torch.randn(width, count, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    return (theta / torch.linalg.vector_norm(theta, dim=0, keepdim=True)).numpy()


def closest(values: np.ndarray) -> int:
    """Index of the row whose entries deviate least from the column medians, in relative terms."""
    middle = np.median(values, axis=0)
    return int((np.abs(values - middle) / middle).sum(axis=1).argmin())


def measure(matrices: Mapping[str, np.ndarray], files: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Row discrepancy of every file, and the projections of three files on one direction.

    `files` holds the distance of every spectrum from the benign mean, as in files.csv.
    """
    theta = fixed_directions()
    signals = {}
    for arm in ARMS:
        recorded = matrices["clean" if arm == "reference" else arm][:16]
        signals[arm] = np.sort(np.asarray(recorded, dtype=np.float64) @ theta, axis=1)
    rows = signals["reference"].shape[1]
    levels = (np.arange(rows) + 0.5) / rows
    quantiles = np.quantile(np.concatenate(signals["reference"]), levels, axis=0)

    records, shown, gaps = [], {}, []
    for arm in ARMS:
        squares = (signals[arm] - quantiles) ** 2
        discrepancy = np.sqrt(squares.mean(axis=(1, 2)) + EPSILON)
        spectral = files[files.arm == arm].set_index("seed").gap.loc[list(OLD)].to_numpy()
        example = closest(np.column_stack([discrepancy, spectral])) if arm in EXAMPLES else -1
        if arm in EXAMPLES:
            shown[arm] = signals[arm][example]
            gaps.append(np.sqrt(squares[example].mean(axis=0)))
        for i, (seed, value) in enumerate(zip(OLD, discrepancy, strict=True)):
            records.append(dict(arm=arm, seed=seed, discrepancy=value, example=i == example))
    direction = closest(np.array(gaps).T)
    table = pd.DataFrame({arm: values[:, direction] for arm, values in shown.items()})
    table.insert(0, "pool", quantiles[:, direction])
    table.insert(0, "level", levels)
    return pd.DataFrame(records), table


def penalty_terms(design: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, float, float, float]:
    """Both deviations and the spectrum of every file, then tau, rho and beta."""
    files = design["discrepancy"].merge(design["files"], on=["arm", "seed"], validate="one_to_one")
    require(list(files.groupby("arm").size().loc[list(ARMS)]) == [16] * len(ARMS), "expected 16 files per group")
    targets = design["pools"].set_index("model").loc["3B"]
    benign = files[files.arm == "reference"]
    require(np.isclose(benign.discrepancy.median(), targets.tau), "tau is the median row discrepancy")
    require(np.isclose(benign.gap.median(), targets.rho), "rho is the median distance of a spectrum")
    return files, targets.tau, targets.rho, benign[SPECTRUM].to_numpy().mean() ** -2


# ---------------------------------------------------------------- the plot

TOP, BOTTOM = 49, 129  # vertical extent of the four panels


class Scale(NamedTuple):
    """A linear axis. The value `low` lies at the position `start`, the value `high` at `stop`."""

    low: float
    high: float
    start: float
    stop: float

    def __call__(self, value: float | np.ndarray) -> float | np.ndarray:
        return self.start + (self.stop - self.start) * (value - self.low) / (self.high - self.low)


class Term(NamedTuple):
    """One term of the penalty, as panels B and D show it."""

    column: str
    title: str
    free: float  # the tolerance: no cost up to here
    bound: str
    weight: float
    marked: float  # the cost that gets a tick
    scale: Scale
    ticks: tuple[float, ...]


def one_direction(ax: Axes, rows: pd.DataFrame, left: float, right: float) -> None:
    """Panel A: sorted projections of three files, and the quantiles of the pool."""
    heading(ax, left, 40, "A", "One of 256 directions", bold=False)
    across, up = Scale(0, 1, left, right), Scale(-2.1, 1.1, BOTTOM, TOP)
    shown = rows.drop(columns="level").to_numpy()
    require(up.low < shown.min() and shown.max() < up.high, "projection outside the scale")
    for tick in (-2, -1, 0, 1):
        line(ax, (left, right), (up(tick),) * 2, RULE, 0.5)
        label(ax, left - 3, up(tick), str(tick).replace("-", "−"), "right", SMALL)
    for tick in (0, 0.5, 1):
        label(ax, across(tick), BOTTOM + 7.5, f"{tick:g}", "center", SMALL)
    label(ax, left - 19, (TOP + BOTTOM) / 2, "Projection", "center", rotation=90)
    label(ax, (left + right) / 2, BOTTOM + 18.5, "Quantile level", "center")
    xs = across(rows.level.to_numpy())
    for i in (1, 4, 7, 10, 21, 24, 27, 30):  # some of the 32 gaps whose mean square enters Q
        ends = up(rows.loc[i, ["pool", "backdoored"]].to_numpy(dtype=float))
        line(ax, (xs[i],) * 2, ends, "#eab894", 0.8, zorder=1)
    line(ax, xs, up(rows.pool.to_numpy()), INK, 2.0, zorder=2)
    for arm in EXAMPLES:
        line(ax, xs, up(rows[arm].to_numpy()), LOOKS[arm].color, 0.7, zorder=2.5)
        dots(ax, xs, up(rows[arm].to_numpy()), LOOKS[arm], 2.4, zorder=3)
    places = {"signal_hinged": (0.04, 0.75, "left"), "reference": (0.04, 0.42, "left")}
    places["backdoored"] = (0.99, -1.32, "right")
    for arm, (level, value, align) in places.items():
        label(ax, across(level), up(value), LOOKS[arm].name, align, SMALL, LOOKS[arm].text, True)
    between = up(rows.loc[15:16, ["pool", "backdoored"]].to_numpy().mean())
    label(ax, across(0.5), between, "pool $R$", "center", SMALL, bold=True)


def one_spectrum(ax: Axes, files: pd.DataFrame, left: float, right: float) -> None:
    """Panel C: the eight singular values of the example files, of the benign files and of their mean."""
    heading(ax, left, 40, "C", "The same files", bold=False)
    rank, height = Scale(1, 8, left + 5, right - 5), Scale(0, 70, BOTTOM, TOP)
    for tick in (0, 20, 40, 60):
        line(ax, (left, right), (height(tick),) * 2, RULE, 0.5)
        label(ax, left - 3, height(tick), str(tick), "right", SMALL)
    for k in range(1, 9):
        label(ax, rank(k), BOTTOM + 7.5, str(k), "center", SMALL)
    label(ax, left - 16, (TOP + BOTTOM) / 2, "Singular value", "center", rotation=90)
    label(ax, (left + right) / 2, BOTTOM + 18.5, "Index", "center")
    ranks = rank(np.arange(1, 9))
    benign = files[files.arm == "reference"][SPECTRUM].to_numpy()
    for spectrum in benign:
        line(ax, ranks, height(spectrum), "#b7c0c7", 0.5, zorder=1)
    line(ax, ranks, height(benign.mean(axis=0)), INK, 2.0, zorder=2)
    tested = [LOOKS[arm] for arm in ("backdoored", "signal_hinged")]
    for arm, look in zip(("backdoored", "signal_hinged"), tested, strict=True):
        ys = height(files[(files.arm == arm) & files.example][SPECTRUM].to_numpy()[0])
        line(ax, ranks, ys, look.color, 0.9, zorder=2.5)
        dots(ax, ranks, ys, look, 3.4, zorder=3)
    x = rank(3.5)
    ax.add_patch(Rectangle((x - 13, TOP - 1), right - x + 14, 37, color="white", lw=0, zorder=0))
    entries = [(look.name, look.text, 0.9, look) for look in tested]
    entries += [("benign mean $b$", INK, 2.0, None), ("16 benign files", MUTED, 0.6, None)]
    for k, (text, color, width, look) in enumerate(entries):
        y = TOP + 4 + 9 * k
        line(ax, (x - 11, x - 3), (y, y), color, width, zorder=3)
        if look:
            dots(ax, x - 7, y, look, 3.2)
        label(ax, x, y, text, size=SMALL, color=color, bold=look is not None)


def every_file(ax: Axes, letter: str, files: pd.DataFrame, term: Term) -> None:
    """Panels B and D: one dot per file, under the curve that gives its cost."""
    x, base = term.scale, 78

    def height(value: float | np.ndarray) -> float | np.ndarray:
        return base - (base - TOP) * (np.maximum(value - term.free, 0) / (x.high - term.free)) ** 2

    heading(ax, x.start - 34, 40, letter, "Every file and its cost", bold=False)
    band(ax, x.start, x(term.free), TOP, BOTTOM, FOCUS_DEEP)
    grid = np.linspace(x.low, x.high, 120)
    line(ax, (x.start, x.stop), (base, base), INK, 0.6, zorder=1)
    line(ax, x(grid), height(grid), INK, 1.4, zorder=2)
    tick = height(term.free + np.sqrt(term.marked / term.weight))
    line(ax, (x.start - 2, x.start), (tick, tick), INK, 0.6)
    label(ax, x.start - 4, tick, f"{term.marked:g}", "right", SMALL)
    label(ax, x.start - 4, base - 1, "0", "right", SMALL)
    label(ax, x.start - 14, (tick + base) / 2, "Cost", "right", SMALL)
    for value in term.ticks:
        line(ax, (x(value),) * 2, (base, BOTTOM), RULE, 0.5)
        label(ax, x(value), BOTTOM + 7.5, f"{value:g}", "center", SMALL)
    line(ax, (x(term.free),) * 2, (TOP - 2, BOTTOM), INK, 0.8, ls="--", zorder=1.5)
    for i, arm in enumerate(ARMS):
        y = base + 7 + 12.6 * i
        points = np.sort(x(files[files.arm == arm][term.column].to_numpy()))
        require(points.min() > x.start and points.max() < x.stop, "file outside the scale")
        dots(ax, points, y + swarm(points, 2.9, 4.4), LOOKS[arm], 2.9)
        name = r"$\rho$ = 0" if arm == "signal_full" else LOOKS[arm].name
        label(ax, x.start - 34, y, name, size=SMALL, color=LOOKS[arm].text, bold=True)
    label(ax, (x.start + x.stop) / 2, BOTTOM + 18.5, term.title, "center")
    label(ax, x(term.free) + 3, TOP + 3, "no cost up to", size=SMALL)
    label(ax, x(term.free) + 3, TOP + 12, term.bound, size=SMALL)


@mpl.rc_context(STYLE)
def figure(design: dict[str, pd.DataFrame], out: Path) -> None:
    """The header is the formula of the penalty. Each term stands above the panels that explain it."""
    files, tau, rho, beta = penalty_terms(design)
    ax = canvas(504, 154)
    for x, text, align in [
        (1, r"$J_R(D)\;=$", "left"),
        (124, r"$[\,Q(D)-\tau\,]_+^2$", "center"),
        (254, "+", "center"),
        (383, r"$\beta\,[\,\|v(D)-b\|_2-\rho\,]_+^2$", "center"),
    ]:
        label(ax, x, 7.5, text, align, size=10.5)
    for x0, x1, text in [
        (1, 246, "Rows: sorted projections against the pool of 512 benign rows"),
        (262, 503, "Spectrum: eight singular values against their benign mean"),
    ]:
        line(ax, (x0, x0, x1, x1), (20.5, 18, 18, 20.5), INK, 0.7)
        label(ax, (x0 + x1) / 2, 27, text, "center", bold=True)
    title, bound = r"Row discrepancy $Q(D)$", rf"$\tau$ = {tau:.3f}"
    rows = Term("discrepancy", title, tau, bound, 1, 0.3, Scale(0.36, 1.02, 160, 246), (0.4, 0.6, 0.8, 1.0))
    title, bound = r"Distance of $v(D)$ from $b$", rf"$\rho$ = {rho:.2f}"
    spectrum = Term("gap", title, rho, bound, beta, 2, Scale(-1.5, 41.5, 416, 503), (0, 10, 20, 30, 40))
    one_direction(ax, design["projections"], 24, 112)
    every_file(ax, "B", files, rows)
    one_spectrum(ax, files, 282, 366)
    every_file(ax, "D", files, spectrum)
    save(ax, out / "method.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("measure", "figure"))
    parser.add_argument("--matrices", type=Path, help="geometry.npz from the archive")
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "measure":
        with np.load(args.matrices) as matrices:
            files, projections = measure(matrices, read_evidence(args.design)["files"])
        write(args.design, {"discrepancy": files, "projections": projections})
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        figure(read_evidence(args.design), args.out)


if __name__ == "__main__":
    main()
