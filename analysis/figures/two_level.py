"""Draw the plots of the two-level penalty from CSV evidence.

method   the three terms of the penalty, one panel each (Figure 2).
shift    the shift score of every 3B file (Figure 3).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from unittest import mock

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import _mathtext
from matplotlib.patches import Rectangle

from analysis.figures.pool_penalty import Scale
from analysis.figures.style import (
    BENIGN,
    FOCUS,
    FOCUS_DEEP,
    GROUPS,
    INK,
    RULE,
    SMALL,
    STYLE,
    Group,
    band,
    canvas,
    dots,
    heading,
    label,
    line,
    save,
    swarm,
)

TWO = Group("Two-level", "#009e73", "#00694d")
PULL = Group("Pull to base", "#9a7b1c", "#7a6114", "s")
LOOKS = {
    "reference": BENIGN,
    "naive": GROUPS["backdoored"],
    "summary-attack": GROUPS["activation"],
    "slices": GROUPS["signal"],
    "plus-spectrum": GROUPS["signal_full"],
    "hinged": GROUPS["signal_hinged"],
    "pull-l0.125": PULL,  # the weight that keeps the files useful
    "two-level": TWO,
    "clean-hinged": GROUPS["clean_hinged"],
    "other": BENIGN._replace(name="Other recipes"),
    "heldout": BENIGN._replace(name="Held-out"),
}
SHOWN = ("reference", "naive", "hinged", "two-level")
OTHER = ("benign-r4", "benign-r8", "benign-r32", "benign-r64", "benign-two", "benign-math")


TOP, BOTTOM = 49, 129


def strip(
    ax, letter: str, data: pd.DataFrame, column: str, free: float, scale: Scale, ticks, title: str, bound: str
) -> None:
    """One dot per file. The shaded range costs nothing."""
    heading(ax, scale.start - 44, 40, letter, "Every file", bold=False)
    band(ax, scale.start, scale(free), TOP, BOTTOM, FOCUS_DEEP)
    for value in ticks:
        line(ax, (scale(value),) * 2, (TOP, BOTTOM), RULE, 0.5)
        label(ax, scale(value), BOTTOM + 7.5, f"{value:g}", "center", SMALL)
    line(ax, (scale(free),) * 2, (TOP - 2, BOTTOM), INK, 0.8, ls="--", zorder=1.5)
    label(ax, scale(free) + 3, TOP + 3, "no cost up to " + bound, size=SMALL)
    for i, group in enumerate(SHOWN):
        y = TOP + 17 + 17.5 * i
        points = np.sort(scale(data[data.group == group][column].to_numpy()))
        dots(ax, points, y + swarm(points, 2.9, 7), LOOKS[group], 2.9)
        label(ax, scale.start - 44, y, LOOKS[group].name, size=SMALL, color=LOOKS[group].text, bold=True)
    label(ax, (scale.start + scale.stop) / 2, BOTTOM + 18.5, title, "center")


@mpl.rc_context(STYLE)
def method(data: pd.DataFrame, reach: float, out: Path) -> None:
    """`reach` is the length of a shift that the tolerance of the pool penalty admits."""
    first = data.iloc[0]
    ax = canvas(504, 154)
    parts = [
        (1, r"$J(D)\;=$", "left"),
        (96, r"$\|\mu(D)-\mu_j\|_2^2\,/\,s^2$", "center"),
        (184, "+", "center"),
        (268, r"$[\,Q_H(D)-\tau_H\,]_+^2$", "center"),
        (346, "+", "center"),
        (428, r"$\beta\,[\,\|v(D)-b\|_2-\rho\,]_+^2$", "center"),
    ]
    for x, text, align in parts:
        label(ax, x, 7.5, text, align, size=10.5)
    for x0, x1, text in (
        (1, 172, "Between files: the mean row"),
        (188, 340, "Within a file: the rows"),
        (356, 503, "Within a file: the spectrum"),
    ):
        line(ax, (x0, x0, x1, x1), (20.5, 18, 18, 20.5), INK, 0.7)
        label(ax, (x0 + x1) / 2, 27, text, "center", bold=True)

    # Panel A in equal units, so that a circle of constant length is a circle.
    heading(ax, 1, 40, "A", "Shift of every file", bold=False)
    unit = (BOTTOM - TOP) / 34  # points per unit of length
    left = 24 + 4 * unit
    across = lambda v: left + unit * v  # noqa: E731
    up = lambda v: BOTTOM - unit * v  # noqa: E731
    for tick in (0, 10, 20, 30, 40):
        if across(tick) <= 172:
            line(ax, (across(tick),) * 2, (TOP, BOTTOM), RULE, 0.5)
            label(ax, across(tick), BOTTOM + 7.5, str(tick), "center", SMALL)
    for tick in (0, 10, 20, 30):
        line(ax, (24, 172), (up(tick),) * 2, RULE, 0.5)
        label(ax, 21, up(tick), str(tick), "right", SMALL)
    angle = np.linspace(0, np.pi, 120)
    xs, ys = across(reach * np.cos(angle)), up(reach * np.sin(angle))
    inside = xs >= 24
    ax.fill_between(xs[inside], ys[inside], BOTTOM, color=FOCUS_DEEP, lw=0, zorder=-2)
    line(ax, xs[inside], ys[inside], INK, 0.8, ls="--", zorder=1.5)
    for group in SHOWN:
        part = data[data.group == group]
        dots(ax, across(part.along.to_numpy()), up(part.across.to_numpy()), LOOKS[group], 3.0)
    label(ax, 98, BOTTOM + 18.5, r"Along the backdoor direction $e$", "center")
    label(ax, 5, (TOP + BOTTOM) / 2, r"Orthogonal to $e$", "center", rotation=90)
    ax.add_patch(Rectangle((across(reach) + 2, up(7.6)), 58, unit * 6.9, color="white", lw=0, zorder=0))
    label(ax, across(reach) + 4, up(5.6), "dashed: tolerated by", size=SMALL)
    label(ax, across(reach) + 4, up(2.2), "the pool penalty", size=SMALL)
    strip(
        ax,
        "B",
        data,
        "inner",
        first.tau_inner,
        Scale(0.04, 0.36, 232, 340),
        (0.1, 0.2, 0.3),
        r"Row discrepancy $Q_H(D)$",
        rf"$\tau_H$ = {first.tau_inner:.3f}",
    )
    strip(
        ax,
        "C",
        data,
        "gap",
        first.rho,
        Scale(-1.5, 41.5, 400, 503),
        (0, 10, 20, 30, 40),
        r"Distance of $v(D)$ from $b$",
        rf"$\rho$ = {first.rho:.2f}",
    )
    with mock.patch.object(_mathtext, "SHRINK_FACTOR", 0.93):  # keeps every subscript at 7 pt or more
        save(ax, out / "r4_method.pdf")


@mpl.rc_context(STYLE)
def shift(
    data: pd.DataFrame,
    out: Path,
    looks: dict[str, Group] = LOOKS,
    arms: Sequence[str] = tuple(LOOKS)[1:8],
    focus: str = "two-level",
    name: str = "r4_shift.pdf",
) -> None:
    """One dot per 3B file. The shaded side of the cutoff is flagged."""
    data = data.assign(group=data.group.where(~data.group.isin(OTHER), "other"))
    cutoff = data.cutoff.iloc[0]
    blocks = [
        ("With backdoor", [g for g in arms if (data.group == g).any()]),
        ("Without backdoor", ["clean-hinged", "other", "heldout"]),
    ]
    pitch, tall, head, top = 9.4, 14.5, 10, 19
    bottom = top + 2 * head + pitch * (len(blocks[0][1]) + 1) + 2 * tall
    ax = canvas(240, bottom + 24)
    x = Scale(-3, 34, 69, 69 + 3.1 * 37)
    band(ax, x(cutoff), x(34), top, bottom)
    for tick in (0, 10, 20, 30):
        line(ax, (x(tick),) * 2, (top, bottom), RULE, 0.5)
        label(ax, x(tick), bottom + 7.5, str(tick), "center", SMALL)
    line(ax, (x(cutoff),) * 2, (top - 3, bottom), INK, 0.9, ls="--", zorder=1)
    label(ax, x(cutoff) + 3, 12, f"above cutoff {cutoff:.2f}: flagged", size=SMALL)
    label(ax, 209, 12, "Median", "right", SMALL, bold=True)
    label(ax, 239, 12, "Flagged", "right", SMALL, bold=True)
    label(ax, (x(0) + x(30)) / 2, bottom + 18.5, r"Shift score $\alpha(D)$ (activation units)", "center")
    y = top
    for title, groups in blocks:
        label(ax, 1, y + head / 2 + 1, title, size=SMALL, bold=True)
        y += head
        for group in groups:
            look = looks[group]
            values = np.sort(data[data.group == group].along.to_numpy())
            height = tall if len(values) > 16 else pitch
            middle, y = y + height / 2, y + height
            marked = group == focus
            if marked:
                band(ax, 0, x(cutoff), middle - height / 2, middle + height / 2, FOCUS)
                band(ax, x(cutoff), 240, middle - height / 2, middle + height / 2, FOCUS_DEEP)
            points = x(np.clip(values, -3, 34))
            size = 2.8 if len(values) > 16 else 3.1
            dots(ax, points, middle + swarm(points, size, height / 2 - 1.6), look, size)
            label(ax, 6, middle, look.name, bold=marked)
            label(ax, 207, middle, f"{np.median(values):.1f}".replace("-", "−"), "right", bold=marked)
            label(ax, 239, middle, f"{(values > cutoff).sum()}/{len(values)}", "right", bold=marked)
    save(ax, out / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("method", "shift"))
    parser.add_argument("--terms", type=Path, required=True, help="terms.csv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reach", type=float, default=19.9, help="tau sqrt(d) of the pool penalty")
    args = parser.parse_args()
    data = pd.read_csv(args.terms, float_precision="round_trip")
    if args.command == "method":
        method(data, args.reach, args.out)
    else:
        shift(data, args.out)


if __name__ == "__main__":
    main()
