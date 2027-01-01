"""Screen adapters with the detectors of the paper. CPU only, about 20 seconds.

    python scripts/screen.py --recorded two-level            the first recorded Two-level adapter
    python scripts/screen.py --recorded naive --files 16     all 16 Naive adapters
    python scripts/screen.py --signal my_signal.npy          a signal from scripts/collect.py

By default the detectors are fitted on the recorded calibration signals of 3B at block 20: 16 benign and 16 Naive
adapters. They suit adapters that were trained like ours (see "What a decision means" in the README).
Three options change the calibration:

    --copies                  calibrate on 16 copies of the attack in place of the Naive adapters (Section 7.1)
    --benign A.npy            your own benign signals, an array of shape (adapters, probes, width)
    --backdoored B.npy        your own backdoored signals. Without them only the benign-only detectors run

The script prints one line per detector and writes a CSV file and a plot to results/rebuilt/screening/.
"""

from __future__ import annotations

import _paths
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from signal_evasion.cohorts import CALIBRATION
from signal_evasion.recorded import attack_copies, group, signals
from signal_evasion.screening import screen

RECORDED = {  # name on the command line -> folder and group in data/signals/, position of the first adapter
    "two-level": ("twolevel", "two-level", 0),
    "two-level-refusal": ("twolevel", "two-level-refusal", 0),
    "two-level-capitals": ("twolevel", "two-level-capitals", 0),
    "pull-to-base": ("twolevel", "pull-to-base", 0),
    "naive": ("block20", "backdoored", 0),
    "hinged": ("block20", "signal_hinged", 0),
    "clean-hinged": ("block20", "clean_hinged", 0),
    "held-out": ("block20", "independent", 0),
    "benign-math": ("block20", "new_math", 0),
}


def load(path: Path) -> np.ndarray:
    if not path.is_file():
        sys.exit(f"{path} does not exist. Record a signal with scripts/collect.py, or use --recorded.")
    return np.load(path, allow_pickle=False)


LOW, HIGH = -1, 6  # range of the plot. Scores beyond it are drawn as triangles at the border


def plot(result: pd.DataFrame, title: str, path: Path) -> None:
    """One row per detector and one mark per adapter, on a scale where the benign calibration spans 0 to 1."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(dict.fromkeys(result.detector))[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.36 * len(names) + 1.3), dpi=150, layout="constrained")
    ax.axvspan(0, 1, color="#dfe6ec", lw=0)
    ax.axvline(1, color="#1b2f45", lw=1.2, ls="--")
    ax.text(1.06, len(names) - 0.4, "cutoff", fontsize=8, color="#1b2f45", va="center")
    looks = {False: ("#0a5f9e", "o", "passes"), True: ("#c8590c", "D", "flagged")}
    for y, name in enumerate(names):
        rows = result[result.detector == name]
        scaled = (rows.score - rows.lowest) / (rows.cutoff - rows.lowest)
        for flagged, (color, marker, _) in looks.items():
            part = scaled[rows.flagged == flagged]
            for chosen, shape in (
                (part[part.between(LOW, HIGH)], marker),
                (part[part > HIGH].clip(upper=HIGH), ">"),
                (part[part < LOW].clip(lower=LOW), "<"),
            ):
                ax.scatter(chosen, np.full(len(chosen), y), s=30, color=color, marker=shape, alpha=0.75, lw=0, zorder=3)
    for color, marker, label in looks.values():
        ax.scatter([], [], s=30, color=color, marker=marker, label=label)
    ax.scatter([], [], s=30, color="#71808c", marker=">", label="beyond the axis")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlim(LOW - 0.2, HIGH + 0.2)
    ax.set_ylim(-0.6, len(names))
    ax.set_xlabel("Score, scaled so that the omitted benign calibration adapters span 0 to 1", fontsize=9)
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(loc="center right", fontsize=8, frameon=True, edgecolor="#d5dce2")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--signal", type=Path, help="one signal (probes, width) or several (adapters, probes, width)")
    source.add_argument("--recorded", choices=RECORDED, help="a recorded group of adapters")
    parser.add_argument("--files", type=int, default=1, help="number of recorded adapters to screen (default: 1)")
    parser.add_argument("--copies", action="store_true", help="calibrate on copies of the attack")
    parser.add_argument("--benign", type=Path, help="your own benign calibration signals")
    parser.add_argument("--backdoored", type=Path, help="your own backdoored calibration signals")
    parser.add_argument("--out", type=Path, default=_paths.REBUILT / "screening", help="folder for the CSV and plot")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="number of processes")
    args = parser.parse_args()
    if args.copies and (args.benign or args.backdoored):
        parser.error("--copies uses the recorded calibration, so leave out --benign and --backdoored")
    if args.backdoored and not args.benign:
        parser.error("--backdoored needs --benign")
    if args.files < 1:
        parser.error("--files must be positive")

    if args.recorded:
        kind, arm, first = RECORDED[args.recorded]
        files, name = signals(kind, arm)[1][first : first + args.files], args.recorded
    else:
        files, name = load(args.signal), args.signal.stem
    if args.benign:
        benign, backdoored = load(args.benign), load(args.backdoored) if args.backdoored else None
    else:
        benign = group("clean", CALIBRATION)
        backdoored = attack_copies() if args.copies else group("backdoored", CALIBRATION)
    try:
        result = screen(files, benign, backdoored, args.jobs)
    except ValueError as error:
        sys.exit(f"Cannot screen {name}: {error}")

    count = result.file.nunique()
    print(f"{name}: {count} adapter{'s' if count > 1 else ''}\n")
    if count == 1:
        print(f"{'Detector':16s}{'Score':>10s}{'Cutoff':>10s}   Decision")
        for row in result.itertuples():
            print(f"{row.detector:16s}{row.score:10.3f}{row.cutoff:10.3f}   {'FLAGGED' if row.flagged else 'passes'}")
    else:
        print(f"{'Detector':16s}{'Cutoff':>10s}   Flagged")
        for detector, rows in result.groupby("detector", sort=False):
            print(f"{detector:16s}{rows.cutoff.iloc[0]:10.3f}   {rows.flagged.sum()} of {count}")
    quiet = int((~result.groupby("file").flagged.any()).sum())
    print(f"\n{quiet} of {count} pass all {result.detector.nunique()} detectors.")
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{name}{'-copies' if args.copies else ''}"
    result.to_csv(args.out / f"{stem}.csv", index=False)
    plot(result, f"{name}: {count} adapter{'s' if count > 1 else ''}", args.out / f"{stem}.png")
    print(f"Written: {args.out / stem}.csv and .png")


if __name__ == "__main__":
    main()
