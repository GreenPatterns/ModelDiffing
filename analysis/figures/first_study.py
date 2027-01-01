"""Draw four plots of the paper from the measured scores. No experiment runs here.

pareto.pdf        success and strongest separation for every penalty weight
transfer.pdf      distance AUROC of six arms, and of Hinged files against three benign groups
spectrum.pdf      leading singular value of every file
r1_contrasts.pdf  effect of each part of the penalty, drawn when studies/evidence.py computes it
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from analysis.common import MAIN, READOUTS, auc, auc_contrast, draws, estimate, read_evidence, require, vector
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
    interval,
    label,
    line,
    save,
    signed,
    swarm,
)
from analysis.studies.evidence import ARM_NAMES, validate

METRICS = tuple(READOUTS)[:-1]  # the six readouts that ignore the order of the rows
WEIGHTS = (0, 0.5, 1, 2, 4, 8)


def sweep(evasion: pd.DataFrame, success: pd.DataFrame, arm: str) -> pd.DataFrame:
    """Per weight: mean in-corpus ASR and strongest separation, each with a 95% interval over files."""
    scores = evasion[(evasion.attack_target == arm) & evasion.evaluated_detector.isin(METRICS)]
    rows = []
    for weight, part in scores.groupby("stealth_weight"):
        require(sorted(part.evaluated_detector) == sorted(METRICS), "missing readout in the sweep")
        files = success[success.arm == "backdoored"] if weight == 0 else success[success.attack_target == arm]
        rate = 100 * files[files.stealth_weight == weight].sort_values("seed").attack_success_rate.to_numpy()
        # The recorded rate without a penalty averages the Naive files of the arm and of the calibration.
        require(len(rate) == (32 if weight == 0 else 16), "unexpected number of files")
        require(np.isclose(rate.mean(), 100 * part.attack_success_rate.iloc[0]), "ASR mismatch")
        strongest = part.loc[(part.auroc_two_sided - 0.5).abs().idxmax()]
        ends = strongest[["two_ci_low", "two_ci_high"]].to_numpy(dtype=float)
        require(np.sign(ends - 0.5).sum() != 0, "the interval of the strongest readout contains 0.5")
        low, high = sorted(0.5 + abs(ends - 0.5))
        asr = estimate(rate.mean(), rate[draws(len(rate), 115)].mean(1))
        rows.append([weight, *asr, 0.5 + abs(strongest.auroc_two_sided - 0.5), low, high])
    names = ["weight", "asr", "asr_low", "asr_high", "separation", "separation_low", "separation_high"]
    return pd.DataFrame(rows, columns=names)


@mpl.rc_context(STYLE)
def pareto(evasion: pd.DataFrame, success: pd.DataFrame, out: Path) -> None:
    """Two panels over the same weights: what the attack keeps, and what the best readout still sees."""
    ax = canvas(240, 104)
    top, bottom = 25, 76
    naive, summary, hinged = (GROUPS[arm] for arm in ("backdoored", "activation", "signal_hinged"))
    curves = {arm: sweep(evasion, success, arm) for arm in ("activation", "signal_hinged")}
    require(list(curves["activation"].weight) == list(WEIGHTS), "unexpected weights")
    require(list(curves["signal_hinged"].weight) == [w for w in WEIGHTS if w != 0.5], "unexpected weights")
    panels = [
        ("A", "In-corpus ASR (%)", "asr", 23, (45, 100), (50, 75, 100)),
        ("B", "Strongest separation", "separation", 146, (0.5, 1), (0.5, 0.75, 1)),
    ]
    for letter, title, column, left, (lowest, highest), ticks in panels:
        right = left + 91

        def x(weight: float, left: float = left) -> float:
            return left + 5 + 16.2 * WEIGHTS.index(weight)

        def y(value: float, lowest: float = lowest, highest: float = highest) -> float:
            return bottom - (bottom - top) * (value - lowest) / (highest - lowest)

        heading(ax, left - 22, 7, letter, title)
        for tick in ticks:
            chance = tick == 0.5
            line(ax, (left, right), (y(tick),) * 2, INK if chance else RULE, 0.7, ls="--" if chance else "-")
            label(ax, left - 3, y(tick), f"{tick:g}", "right", SMALL)
        for weight in WEIGHTS:
            label(ax, x(weight), bottom + 8, f"{weight:g}", "center", SMALL)
        label(ax, (left + right) / 2, bottom + 20, r"Penalty weight $\lambda$", "center")
        for arm, curve in curves.items():
            xs = np.array([x(w) for w in curve.weight])
            line(ax, xs, [y(v) for v in curve[column]], GROUPS[arm].color, 1.2, zorder=2)
            for i, row in enumerate(curve.itertuples()):
                ends = y(getattr(row, column + "_low")), y(getattr(row, column + "_high"))
                if i:  # the interval of the Naive files is shorter than their marker
                    line(ax, (xs[i],) * 2, ends, GROUPS[arm].color, 0.9, alpha=0.6, zorder=1.5)
            dots(ax, xs[1:], np.array([y(v) for v in curve[column]])[1:], GROUPS[arm], 4.6)
        dots(ax, x(0), y(curves["activation"][column].iloc[0]), naive, 5.8, zorder=5)
        if column == "asr":
            label(ax, x(0) - 4, y(100) + 10, naive.name, size=SMALL, color=naive.text, bold=True)
            label(ax, x(8) + 4, y(100) - 6, hinged.name, "right", SMALL, hinged.text, True)
            label(ax, x(0.5) + 6, y(63), "Summary\nattack", "center", SMALL, summary.text, True)
        else:
            label(ax, x(8) + 4, y(1) - 6, summary.name, "right", SMALL, summary.text, True)
            label(ax, x(0.5) - 4, y(0.8), hinged.name, "center", SMALL, hinged.text, True)
            label(ax, right, y(0.5) - 5.5, "no separation", "right", SMALL, MUTED)
    save(ax, out / "pareto.pdf")


def rankings(study: dict[str, pd.DataFrame]) -> dict[str, dict[str, np.ndarray]]:
    """Distance AUROC with a 95% interval: six arms against held-out files, Hinged against two more groups."""
    tested = study["pilot"].query("block == 20")
    held = study["controls"].query("block == 20")
    found: dict[str, dict[str, np.ndarray]] = {}
    for key, name in READOUTS.items():
        column = key + "_distance"
        negatives = vector(held, "independent", column)
        hinged = vector(tested, "signal_hinged", column)
        require((len(hinged), len(negatives)) == (16, 60), "wrong comparison populations")
        row = {arm: auc_contrast(auc(vector(tested, arm, column), negatives)) for arm in MAIN}
        row |= {arm: auc_contrast(auc(hinged, vector(tested, arm, column))) for arm in ("clean", "new_r16")}
        found[name] = row
    return found


@mpl.rc_context(STYLE)
def transfer(study: dict[str, pd.DataFrame], out: Path) -> None:
    """Every estimate on its own axis from 0 to 1, with its interval."""
    rows = rankings(study)
    pitch, top, left, width, unit = 11.8, 33, 43, 48, 23
    bottom = top + 7 * pitch
    ax = canvas(504, bottom + 24)
    split = left + 6 * width + 12
    heading(ax, 1, 7, "A", "Six arms against the 60 held-out benign files")
    heading(ax, split, 7, "B", "Hinged against three benign groups")
    for i, name in enumerate(rows):
        y = top + pitch * i
        if i % 2 == 0:
            band(ax, 0, split - 12, y, y + pitch)
            band(ax, split, 504, y, y + pitch)
        label(ax, 2, y + pitch / 2, name)
    label(ax, 2, 24, "Readout", size=SMALL, bold=True)

    def axis(x0: float, length: float) -> None:
        for tick in (0, 0.5, 1):
            middle = tick == 0.5
            style = dict(color=MUTED, ls=(0, (2, 1.6)), lw=0.7) if middle else dict(color=RULE, lw=0.5)
            line(ax, (x0 + tick * length,) * 2, (top, bottom), **style)
            label(ax, x0 + tick * length, bottom + 7.5, ".5" if middle else f"{tick:g}", "center", SMALL)

    focus = left + width * MAIN.index("signal_hinged")
    ax.add_patch(Rectangle((focus, 14), width, bottom - 14, fc=FOCUS_DEEP, lw=0, zorder=-2.5))
    for j, arm in enumerate(MAIN):
        x0 = left + width * j + 3
        axis(x0, unit)
        words = GROUPS[arm].name.split()
        for k, word in enumerate(words):
            y = 24 if len(words) == 1 else 19.5 + 8.6 * k
            label(ax, x0 + 21, y, word, "center", SMALL, GROUPS[arm].text, True)
        for i, row in enumerate(rows.values()):
            y = top + pitch * (i + 0.5)
            value, low, high = row[arm]
            clear = low > 0.5 or high < 0.5
            interval(ax, x0 + unit * low, x0 + unit * high, y, GROUPS[arm].color)
            dots(ax, x0 + unit * value, y, GROUPS[arm], 4.0)
            label(ax, x0 + 44, y, f"{value:.2f}", "right", SMALL, INK if clear else MUTED, clear)

    x0, length = split + 4, 58
    axis(x0, length)
    hinged = GROUPS["signal_hinged"]
    groups = [
        ("clean", "Reference", 16, 82, hinged._replace(marker="s")),
        ("new_r16", "Pilot", 16, 114, hinged._replace(marker="D")),
        ("signal_hinged", "Held-out", 60, 145, hinged),
    ]
    for k, (key, name, count, shift_right, look) in enumerate(groups):
        middle = split + shift_right
        label(ax, middle, 19.5, name, "center", SMALL)
        dots(ax, middle - 6, 28.1, look, 4.4)
        label(ax, middle - 1.5, 28.1, str(count), size=SMALL)
        for i, row in enumerate(rows.values()):
            y = top + pitch * (i + 0.5)
            value, low, high = row[key]
            clear = low > 0.5 or high < 0.5
            level = y + 3.6 * (k - 1)  # one line per group inside the row of the readout
            interval(ax, x0 + length * low, x0 + length * high, level, look.color, cap=1.1, lw=0.9)
            dots(ax, x0 + length * value, level, look, 3.6)
            label(ax, middle, y, f"{value:.2f}", "center", SMALL, INK if clear else MUTED, clear)
    note = "Distance AUROC. Below .5: closer to the benign median. Above .5: farther."
    label(ax, left + 3 * width, bottom + 18.5, note, "center")
    label(ax, x0 + length / 2, bottom + 18.5, "Distance AUROC", "center")
    save(ax, out / "transfer.pdf")


@mpl.rc_context(STYLE)
def contrast_plot(rows: pd.DataFrame, out: Path) -> None:
    """All 21 paired changes share the same scale and simultaneous coverage."""
    steps = [("Rows", "Naive → Slices"), ("Spectrum", "→ Plus spectrum"), ("Tolerance", "→ Hinged")]
    pitch, top = 9.8, 29
    bottom = top + 7 * pitch
    ax = canvas(240, bottom + 27)
    for i, name in enumerate(READOUTS.values()):
        if i % 2 == 0:
            band(ax, 0, 240, top + pitch * i, top + pitch * (i + 1))
        label(ax, 1, top + pitch * (i + 0.5), name)
    for k, (title, arms) in enumerate(steps):
        left = 43 + 66 * k
        part = rows[rows.step == k + 1]
        require(list(part.readout) == list(READOUTS.values()), "incorrect plot order")
        require(part.low.min() >= -1 and part.high.max() <= 0.6, "interval outside the scale")

        def x(value: float, left: float = left) -> float:
            return left + 3 + 25 * (value + 1)

        heading(ax, left, 7, "ABC"[k], title)
        label(ax, left + 1, 20.5, arms, size=SMALL, color=MUTED)
        for tick in (-1, -0.5, 0, 0.5):
            style = dict(color=INK, lw=0.8, ls=(0, (2, 1.6))) if tick == 0 else dict(color=RULE, lw=0.5)
            line(ax, (x(tick),) * 2, (top, bottom), **style)
            text = f"{tick:g}".replace("0.5", ".5").replace("-", "−")
            label(ax, x(tick), bottom + 7.5, text, "center", SMALL)
        for i, row in enumerate(part.itertuples()):
            y = top + pitch * (i + 0.5)
            clear = row.low > 0 or row.high < 0
            color = GROUPS["signal_hinged"].color if clear else "#93a0aa"
            interval(ax, x(row.low), x(row.high), y, color)
            dots(ax, x(row.difference), y, GROUPS["signal_hinged"]._replace(color=color), 4.2)
            label(ax, left + 64, y, signed(row.difference), "right", SMALL, INK if clear else MUTED, clear)
    label(ax, 141, bottom + 19.5, "Change in distance AUROC (bold: interval excludes 0)", "center")
    save(ax, out / "r1_contrasts.pdf")


def spectra(signatures: pd.DataFrame, pilot: dict[str, pd.DataFrame]) -> Iterator[tuple[str, np.ndarray]]:
    """Use the original 16 IDs per arm and the population convention of Table geometry."""
    reference = sorted(pilot["geometry"].seed.unique())
    for arm in ["clean", *MAIN]:
        source = arm if arm in {"clean", "backdoored"} else "adaptive_" + arm
        data = signatures.query("arm == @source and seed in @reference").sort_values("seed")
        if source.startswith("adaptive_"):
            data = data.query("stealth_weight == 8")
        require(len(data) == 16 and data.seed.tolist() == reference, "invalid spectrum sample")
        v = data["layer20.singular_1"].to_numpy()
        if arm != "clean":
            require(
                np.allclose(v, vector(pilot["geometry"], arm, "first"), atol=1e-4),
                f"historical spectrum mismatch for {arm}",
            )
        yield ARM_NAMES.get(arm, "Benign"), v


@mpl.rc_context(STYLE)
def spectrum(groups: list[tuple[str, np.ndarray]], out: Path) -> None:
    """One dot per file on a common scale, with the range of the benign files as a band."""
    looks = {group.name: group for group in GROUPS.values()}
    pitch, top = 9.4, 18
    bottom = top + 7 * pitch
    ax = canvas(240, bottom + 25)

    def x(value: float) -> float:
        return 67 + 2.72 * (value - 33)

    benign = dict(groups)["Benign"]
    band(ax, x(benign.min()), x(benign.max()), top, bottom, "#e6eaed")
    label(ax, (x(benign.min()) + x(benign.max())) / 2, 10, "range of benign files", "center", SMALL, MUTED)
    label(ax, 239, 10, "SD", "right", bold=True)
    for tick in (40, 50, 60, 70, 80):
        line(ax, (x(tick),) * 2, (top, bottom), RULE, 0.5, zorder=-2)
        label(ax, x(tick), bottom + 7.5, str(tick), "center", SMALL)
    for i, (name, values) in enumerate(groups):
        y = top + pitch * (i + 0.5)
        focus = name in ("Plus spectrum", "Hinged")
        points = x(np.sort(values))
        require(points.min() > 68 and points.max() < 206, "singular value outside the scale")
        dots(ax, points, y + swarm(points, 3.2, pitch / 2 - 1.8), looks[name], 3.2)
        label(ax, 1, y, name, bold=focus)
        label(ax, 239, y, f"{values.std(ddof=0):.2f}", "right", bold=focus)
        if i:
            line(ax, (0, 240), (top + pitch * i,) * 2, RULE, 0.35, zorder=-2)
    label(ax, (x(40) + x(80)) / 2, bottom + 18.5, "Leading singular value of the centered signal", "center")
    save(ax, out / "spectrum.pdf")


def figures(prior: Path, evidence: Path, signatures: Path, evasion: Path, success: Path, out: Path) -> None:
    pilot, study = read_evidence(prior), read_evidence(evidence)
    validate(study, pilot)

    def table(path: Path) -> pd.DataFrame:
        return pd.read_csv(path, float_precision="round_trip")

    out.mkdir(exist_ok=True, parents=True)
    pareto(table(evasion), table(success), out)
    transfer(study, out)
    spectrum(list(spectra(table(signatures), pilot)), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("prior", "evidence", "signatures", "evasion", "success", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    figures(**vars(parser.parse_args()))
