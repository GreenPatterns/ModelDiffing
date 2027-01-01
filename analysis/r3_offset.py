"""Measure the shift that all prompts share, and test a screen that reads only this shift.

The reviewer's calibration files give one direction: mean Naive row minus mean benign row.
A file's shift score (column "offset" in the CSV files) is the position of its mean row
along this direction, and "length" is the full distance of the mean row from the benign mean.
The cutoff is the largest score of a benign calibration file whose seed was left out of the fit.

offset   reads the raw signals and writes offset.csv and offset_folds.csv (NumPy only).
removed  rescores the Hinged files after subtracting their shift (refits every readout).
report   needs only CSV evidence. It writes the ranking table and prints the quoted numbers.
figure   needs only CSV evidence. It draws the shift score of every 3B file at block 20.

This analysis was added after every file had been scored by the fixed rules.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from ccs_report import MAIN, READOUTS, auc, read_evidence, require, tex_rows
from r1_report import BLOCKS, FINAL, FIT, OLD, PILOT
from r3_design import write
from r3_style import (
    FOCUS,
    FOCUS_DEEP,
    GROUPS,
    INK,
    RULE,
    SMALL,
    STYLE,
    band,
    canvas,
    dots,
    label,
    line,
    save,
    swarm,
)
from r3_tables import row_cells

VARIANTS = ("as trained", "offset removed", "random direction removed", "mean row only")


def mean_rows(folder: Path, arm: str, seeds: tuple[int, ...], index: tuple[int, ...] = ()) -> np.ndarray:
    """One mean row per file. `index` selects a block, or a block and a panel, from the stored stack."""
    return np.stack([np.load(folder / f"{arm}-{s}.npy")[index].astype(np.float64).mean(axis=0) for s in seeds])


def direction(benign: np.ndarray, naive: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit vector from the mean benign file to the mean Naive file, and the benign centre."""
    centre = benign.mean(axis=0)
    gap = naive.mean(axis=0) - centre
    return gap / np.linalg.norm(gap), centre


def omitted_offsets(benign: np.ndarray, naive: np.ndarray) -> np.ndarray:
    """Offset of each benign calibration file under the fit that leaves out its seed pair."""
    values = []
    for i in range(len(benign)):
        keep = np.arange(len(benign)) != i
        unit, centre = direction(benign[keep], naive[keep])
        values.append((benign[i] - centre) @ unit)
    return np.array(values)


def collect(archive: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    large, small = archive / "r1_matrices", archive / "small"
    ordinary = np.load(archive / "extension/ordinary.npy", mmap_mode="r")
    settings = []
    for block in (20, 26):
        at = (BLOCKS.index(block),)
        groups = [(arm, OLD, mean_rows(large, arm, OLD, at)) for arm in MAIN]
        groups.append(("new_r16", PILOT, mean_rows(large, "new_r16", PILOT, at)))
        groups.append(("independent", FINAL, mean_rows(large, "independent", FINAL, at)))
        fit = [mean_rows(large, arm, FIT, at) for arm in ("clean", "backdoored")]
        settings.append(("3B", block, fit, groups))
    fit = [mean_rows(small, arm, FIT) for arm in ("clean", "backdoored")]
    groups = [(arm, OLD, mean_rows(small, arm, OLD)) for arm in ("backdoored", "signal_hinged")]
    groups.append(("new_r16", PILOT, mean_rows(small, "new_r16", PILOT)))
    groups.append(("independent", FINAL, np.asarray(ordinary, dtype=np.float64).mean(axis=1)))
    settings.append(("1.5B", 15, fit, groups))
    rows, folds = [], []
    for size, block, (benign, naive), groups in settings:
        for seed, value in zip(FIT, omitted_offsets(benign, naive), strict=True):
            folds.append(dict(size=size, block=block, seed=seed, offset=value))
        unit, centre = direction(benign, naive)
        for arm, seeds, means in groups:
            away = means - centre
            for seed, value, length in zip(seeds, away @ unit, np.linalg.norm(away, axis=1), strict=True):
                rows.append(dict(size=size, block=block, arm=arm, seed=seed, offset=value, length=length))
    return pd.DataFrame(rows), pd.DataFrame(folds)


def edited(files: np.ndarray, benign: np.ndarray, naive: np.ndarray) -> np.ndarray:
    """The signals of the files in every variant of VARIANTS, one variant after the other."""
    unit, centre = direction(benign.mean(axis=1, dtype=np.float64), naive.mean(axis=1, dtype=np.float64))
    offset = (files.mean(axis=1, dtype=np.float64) - centre) @ unit
    other = np.random.default_rng(5).standard_normal((len(files), files.shape[-1]))
    other /= np.linalg.norm(other, axis=1, keepdims=True)
    clouds = [
        files,
        files - (offset[:, None] * unit)[:, None, :],
        files - (offset[:, None] * other)[:, None, :],
        np.repeat(files.mean(axis=1, keepdims=True), files.shape[1], axis=1),
    ]
    return np.concatenate(clouds).astype(np.float32)


def removed(archive: Path, cache: Path) -> pd.DataFrame:
    """Block-20 readouts of the Hinged files before and after subtracting the offset from every row."""
    from ccs_readouts import fit_scores

    def signals(arm: str, seeds: tuple[int, ...]) -> np.ndarray:
        return np.stack([np.load(archive / "r1_matrices" / f"{arm}-{s}.npy")[0] for s in seeds]).astype(np.float32)

    benign, naive = signals("clean", FIT), signals("backdoored", FIT)
    test = np.concatenate([edited(signals("signal_hinged", OLD), benign, naive), signals("independent", FINAL)])
    labels = np.repeat([0, 1], len(FIT))
    cache.mkdir(parents=True, exist_ok=True)
    scores, anchors = fit_scores(np.concatenate([benign, naive]), labels, np.r_[FIT, FIT], test, cache)
    keys = [(variant, seed) for variant in VARIANTS for seed in OLD] + [("held-out", seed) for seed in FINAL]
    table = pd.DataFrame(keys, columns=["variant", "seed"]).join(scores[list(READOUTS)])
    folds = pd.DataFrame(dict(variant="omitted", seed=FIT)).join(anchors[list(READOUTS)])
    return pd.concat([table, folds], ignore_index=True)


def check(design: dict, evidence: dict) -> None:
    """Tie the new scores to the frozen ones."""
    table = design["removed"]
    frozen = evidence["pilot"].query("arm == 'signal_hinged' and block == 20").sort_values("seed")
    held = evidence["controls"].query("block == 20").sort_values("seed")
    folds = evidence["folds"].query("block == 20").sort_values("seed")
    for variant, old in (("as trained", frozen), ("held-out", held), ("omitted", folds)):
        new = table[table.variant == variant].sort_values("seed")
        for name in READOUTS:
            require(np.allclose(new[name], old[name], rtol=1e-5, atol=1e-6), f"{variant} {name} drift")


def shift_cutoff(design: dict, size: str, block: int) -> float:
    return design["offset_folds"].query("size == @size and block == @block").offset.max()


def offset_flags(design: dict, size: str, block: int) -> dict[str, tuple[int, int]]:
    cutoff = shift_cutoff(design, size, block)
    rows = design["offset"].query("size == @size and block == @block")
    return {arm: (int((g.offset > cutoff).sum()), len(g)) for arm, g in rows.groupby("arm", sort=False)}


def minus(cell: str) -> str:
    """Typeset negative numbers with a minus sign."""
    return re.sub(r"-(?=\d)", r"$-$", cell)


def rank_table(design: dict, out: Path) -> None:
    """Rankings of the Hinged files before and after the edit, beside the paired contrast from r1_report.py."""
    table = design["removed"]
    rows = []
    for (name, title), cells in zip(READOUTS.items(), row_cells(out, "r1_ranks"), strict=True):
        label, raw, distance, _, paired = cells
        require(label == title, "readouts out of order")
        anchor = table[table.variant == "omitted"][name].median()
        held = table[table.variant == "held-out"][name]
        parts = [table[table.variant == variant][name] for variant in VARIANTS[:2]]
        raws = [auc(part, held).mean() for part in parts]
        distances = [auc((part - anchor).abs(), (held - anchor).abs()).mean() for part in parts]
        require(raw.startswith(f"{raws[0]:.2f}"), f"{title} differs from the raw held-out ranking")
        require(distance.startswith(f"{distances[0]:.2f}"), f"{title} differs from the held-out ranking")
        rows.append([title, *(f"{value:.2f}" for value in (*raws, *distances)), minus(paired)])
    tex_rows(out, "r3_ranks", rows)


def report(design: dict, evidence: dict, out: Path) -> dict:
    check(design, evidence)
    rank_table(design, out)

    facts = {}
    for (size, block), part in design["offset"].groupby(["size", "block"], sort=False):
        facts[f"{size} block {block} cutoff"] = shift_cutoff(design, size, block)
        facts[f"{size} block {block} flags"] = offset_flags(design, size, block)
        for arm in ("backdoored", "signal_hinged", "independent"):
            values = part[part.arm == arm]
            facts[f"{size} block {block} {arm} offset"] = tuple(values.offset.quantile([0, 0.5, 1]))
            facts[f"{size} block {block} {arm} median length"] = values.length.median()
    return facts


@mpl.rc_context(STYLE)
def figure(design: dict[str, pd.DataFrame], out: Path) -> None:
    """One dot per 3B file. The shaded side of the cutoff is flagged."""
    data = design["offset"].query("size == '3B' and block == 20")
    cutoff = shift_cutoff(design, "3B", 20)
    blocks = [("With backdoor", MAIN[:5]), ("Without backdoor", ["clean_hinged", "new_r16", "independent"])]
    require({arm for _, arms in blocks for arm in arms} == set(data.arm), "unexpected groups in the shift figure")
    pitch, tall, head = 11.5, 21.5, 10.5
    top = 19
    bottom = top + 2 * head + 7 * pitch + tall
    ax = canvas(240, bottom + 24)

    def x(value: float) -> float:
        return 69 + 3.1 * (value + 3)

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
    for title, arms in blocks:
        label(ax, 1, y + head / 2 + 1, title, size=SMALL, bold=True)
        y += head
        for arm in arms:
            group = GROUPS[arm]
            values = np.sort(data[data.arm == arm].offset.to_numpy())
            height = tall if arm == "independent" else pitch
            middle, y = y + height / 2, y + height
            focus = arm == "signal_hinged"
            if focus:
                band(ax, 0, x(cutoff), middle - height / 2, middle + height / 2, FOCUS)
                band(ax, x(cutoff), 240, middle - height / 2, middle + height / 2, FOCUS_DEEP)
            points = x(values)
            require(points.min() > 68 and points.max() < x(34), "shift score outside the scale")
            size = 2.9 if len(values) > 16 else 3.1
            dots(ax, points, middle + swarm(points, size, height / 2 - 1.7), group, size)
            label(ax, 6, middle, group.name, bold=focus)
            label(ax, 207, middle, f"{np.median(values):.1f}".replace("-", "−"), "right", bold=focus)
            label(ax, 239, middle, f"{(values > cutoff).sum()}/{len(values)}", "right", bold=focus)
    save(ax, out / "r3_offset.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("offset", "removed", "report", "figure"))
    parser.add_argument("--archive", type=Path, help="unpacked archive with r1_matrices, small and extension")
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--cache", type=Path, help="folder for fitted dictionaries")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "offset":
        rows, folds = collect(args.archive)
        write(args.design, {"offset": rows, "offset_folds": folds})
    elif args.command == "removed":
        write(args.design, {"removed": removed(args.archive, args.cache)})
    elif args.command == "figure":
        args.out.mkdir(parents=True, exist_ok=True)
        figure(read_evidence(args.design), args.out)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, value in report(read_evidence(args.design), read_evidence(args.evidence), args.out).items():
            print(name, value)


if __name__ == "__main__":
    main()
