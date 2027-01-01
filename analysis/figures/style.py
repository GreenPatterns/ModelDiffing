"""The common look of all plots: fonts, colours, markers and drawing helpers.

Every group of files keeps one colour in all figures, also in the diagram. Filled markers show files
with a backdoor and hollow markers files without one. Canvases use print points, with y growing
downwards. The folder fonts/ holds small versions of the fonts of the paper (see make_fonts.py).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

FONTS = Path(__file__).resolve().parent / "fonts"
for file in sorted(FONTS.glob("*.ttf")):
    font_manager.fontManager.addfont(file)

INK, MUTED, RULE, PALE = "#162e43", "#4a5d6c", "#c9d3da", "#f1f3f5"
FOCUS, FOCUS_DEEP = "#eaf2f9", "#dbe8f3"  # background of the full attack, on white and on a shaded band
SMALL, NORMAL = 7.6, 8.1
STYLE = {
    "font.family": "Plot Sans",
    "font.size": NORMAL,
    "pdf.fonttype": 42,
    "text.color": INK,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Plot Sans",
    "mathtext.it": "Plot Serif:italic",
    "mathtext.bf": "Plot Sans:bold",
    **{f"mathtext.{kind}": "Plot Sans" for kind in ("cal", "sf", "tt")},  # unused, but Matplotlib looks them up
    "mathtext.fallback": None,
    "lines.solid_capstyle": "butt",
}


class Group(NamedTuple):
    """One group of files as every figure shows it."""

    name: str
    color: str  # marks
    text: str  # words in the colour of the group, dark enough to read
    marker: str = "o"
    hollow: bool = False


BENIGN = Group("Benign", "#71808c", MUTED, hollow=True)
GROUPS = {
    "clean": BENIGN,
    "backdoored": Group("Naive", "#c8590c", "#a84809", "D"),
    "activation": Group("Summary attack", "#8a6fc9", "#6f55b5", "s"),
    "signal": Group("Slices", "#62a6d3", "#2a6f9f"),
    "signal_full": Group("Plus spectrum", "#3a86bd", "#24699c"),
    "signal_hinged": Group("Hinged", "#0a5f9e", "#0a5f9e"),
    "clean_hinged": Group("Clean hinged", "#0a5f9e", "#0a5f9e", hollow=True),
    "new_r16": BENIGN._replace(name="Pilot"),
    "independent": BENIGN._replace(name="Held-out"),
}


def canvas(width: float, height: float) -> Axes:
    figure = plt.figure(figsize=(width / 72, height / 72))
    ax = figure.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    return ax


def save(ax: Axes, path: Path) -> None:
    ax.figure.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(ax.figure)


def label(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    align: str = "left",
    size: float = NORMAL,
    color: str = INK,
    bold: bool = False,
    **kwargs: object,
) -> None:
    """Text on a common baseline: `y` is the middle of a capital letter."""
    if "\n" in text or "rotation" in kwargs:
        kwargs.setdefault("va", "center")
    else:
        kwargs.setdefault("va", "baseline")
        y += 0.33 * size
    weight = "bold" if bold else "normal"
    ax.text(x, y, text, ha=align, fontsize=size, color=color, fontweight=weight, linespacing=1.02, **kwargs)


def heading(ax: Axes, x: float, y: float, letter: str, title: str, bold: bool = True) -> None:
    """Letter and title of a panel."""
    ax.add_patch(Rectangle((x, y - 5.5), 11, 11, color=INK, lw=0))
    label(ax, x + 5.5, y, letter, "center", color="white", bold=True)
    label(ax, x + 15, y, title, size=8.6 if bold else NORMAL, bold=bold)


def band(ax: Axes, x0: float, x1: float, y0: float, y1: float, color: str = PALE) -> None:
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color=color, lw=0, zorder=-3))


def line(
    ax: Axes, xs: Iterable[float], ys: Iterable[float], color: str = RULE, lw: float = 0.5, **kwargs: object
) -> None:
    ax.plot(list(xs), list(ys), color=color, lw=lw, **{"zorder": -1, **kwargs})


def dots(ax: Axes, xs: np.ndarray, ys: np.ndarray, group: Group, size: float = 3.3, **kwargs: object) -> None:
    """Markers of one group. `size` is the diameter of a circle. Other markers get the same area."""
    scale = {"o": 1.0, "s": 0.87, "D": 0.8, "^": 1.12}[group.marker]
    ax.plot(
        xs,
        ys,
        linestyle="none",
        marker=group.marker,
        ms=size * scale - (0.35 if group.hollow else 0),
        mfc="white" if group.hollow else group.color,
        mec=group.color if group.hollow else "white",
        mew=0.8 if group.hollow else 0.3,
        **{"zorder": 4, **kwargs},
    )


def interval(ax: Axes, low: float, high: float, y: float, color: str, cap: float = 1.5, lw: float = 1.1) -> None:
    """A horizontal interval with short end marks."""
    line(ax, (low, high), (y, y), color, lw, zorder=3)
    ax.vlines([low, high], y - cap, y + cap, color=color, lw=0.7, zorder=3)


def swarm(xs: np.ndarray, size: float, half: float) -> np.ndarray:
    """Vertical offsets that keep the dots apart. Horizontal positions never change."""
    steps = np.arange(1, int(half / (size / 8)) + 1) * size / 8
    candidates = np.concatenate([[0.0], np.column_stack([steps, -steps]).ravel()])
    offsets = np.zeros(len(xs))
    done: list[int] = []
    for i in np.argsort(xs, kind="stable"):
        near = [j for j in done if xs[i] - xs[j] < size]
        gaps = [min((np.hypot(xs[i] - xs[j], c - offsets[j]) for j in near), default=np.inf) for c in candidates]
        free = [c for c, gap in zip(candidates, gaps, strict=True) if gap >= size - 1e-9]
        offsets[i] = free[0] if free else candidates[int(np.argmax(gaps))]
        done.append(i)
    return offsets


def signed(value: float, digits: int = 2) -> str:
    """A number with its sign, a real minus and no signed zero."""
    text = f"{value:+.{digits}f}"
    return text[1:] if float(text) == 0 else text.replace("-", "−")
