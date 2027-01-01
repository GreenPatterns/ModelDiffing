"""Fit the detectors again from the recorded 3B signals and compare every score with data/. CPU only.

    python scripts/recompute.py                       all eight parts
    python scripts/recompute.py --only shift linear   some parts

    tolerances   tau, rho, the average benign spectrum, the variance of the pool and the row discrepancies
                 and projections of Figure 7
    bounds       every term of the bounds for 96 files and 16 sets of directions
    shift        the shift score of every file and of every omitted calibration file
    linear       conventional and copy-calibrated Linear, with and without row centering
    distances    between the mean rows of benign files, and the lengths of two edits of Table 6
    two-level    the penalty of Eq. (6), its bounds, the shift test and 5-NN on unit rows for the new files
    readouts     all seven readouts, refitted for every omitted calibration pair, on 196 files, on edited copies
                 of the Hinged files and on the new files
    imitation    the readouts of a reviewer who calibrates on copies of the attack

The new files are those of Two-level, of Pull to base and of the two unfamiliar backdoors. Another processor or
library version changes the last digits. The script therefore accepts a relative difference of 0.001, but no
decision may change: neither the flags of the seven readouts at their own cutoffs, nor those of Union and Strict,
nor those of the shift test, of Linear and of 5-NN on unit rows.
"""

from __future__ import annotations

import _paths  # noqa: F401  (import path and thread limits)
import argparse
import io
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

from analysis.common import MAIN
from analysis.figures.pool_penalty import measure as measure_rows
from analysis.measurements.bounds import analyze
from analysis.measurements.screens import KEYS
from analysis.studies.design import measure
from analysis.studies.shift import VARIANTS, edited
from signal_evasion.cohorts import BLOCK, CALIBRATION, HELD_OUT, PUBLISHER, READOUTS
from signal_evasion.detectors.calibration import fit_scores, one_thread
from signal_evasion.detectors.linear import linear_scores
from signal_evasion.detectors.shift import direction, omitted_offsets
from signal_evasion.penalties import LEADING, Benign, TwoLevel, random_directions
from signal_evasion.recorded import attack_copies, group, signals, table

TOLERANCE = 1e-3
TARGETS = ("radius", "spectral_radius", "singular_values")  # tau, rho and b, as saved during training
NEW = {  # signals of the new files -> their group in data/twolevel/
    "two-level": "two-level",
    "pull-to-base": "pull-l8",
    "two-level-refusal": "refusal/two-level",
    "two-level-capitals": "capitals/two-level",
}


class Outcome(NamedTuple):
    quantity: str
    values: int
    difference: float  # largest |new - recorded| / max(1, |recorded|)
    decisions: int = 0
    changed: int = 0


def compare(quantity: str, new: object, recorded: object, decisions: tuple = ((), ())) -> Outcome:
    """Compare new values with the recorded ones, and the new decisions with the recorded ones."""
    new, recorded = np.asarray(new, dtype=float), np.asarray(recorded, dtype=float)
    if new.shape != recorded.shape:
        raise ValueError(f"{quantity}: expected {recorded.shape} values, found {new.shape}")
    difference = np.abs(new - recorded) / np.maximum(1, np.abs(recorded))
    changed = np.not_equal(*map(np.asarray, decisions))
    return Outcome(quantity, new.size, float(difference.max()), changed.size, int(changed.sum()))


# ---------------------------------------------------------------- measurements


@cache
def training() -> dict[str, np.ndarray]:
    """The signals recorded during training, with the targets that the penalty used."""
    saved = table("signals/training/targets")
    targets = {name: saved[saved.name == name].value.to_numpy() for name in TARGETS}
    targets |= {name: targets[name][0] for name in TARGETS[:2]}
    return {arm: signals("training", arm)[1] for arm in ("clean", *MAIN)} | targets


def at_block(name: str, arms: list[str] | None = None) -> pd.DataFrame:
    """Rows of one evidence file at block 20."""
    rows = table(f"evidence/{name}")
    rows = rows[rows.block == BLOCK]
    return rows if arms is None else rows[rows.arm.isin(arms)]


def tolerances() -> list[Outcome]:
    recorded = training()
    generator = torch.Generator().manual_seed(0)
    theta = torch.randn(2048, 256, generator=generator, dtype=torch.float64)
    theta = (theta / torch.linalg.vector_norm(theta, dim=0, keepdim=True)).numpy()
    benign = Benign.fit(recorded["clean"][:16].astype(np.float64), theta, LEADING)
    found = [benign.tau, benign.rho, *benign.center]
    files, pool = measure(recorded)
    old_files, old_pool = table("design/files"), table("design/pool")
    if not files[["arm", "seed"]].equals(old_files[["arm", "seed"]]):
        raise ValueError("the files of design/files.csv changed")
    rows, projections = measure_rows(recorded, old_files)
    old_rows, old_projections = table("design/discrepancy"), table("design/projections")
    if not rows[["arm", "seed", "example"]].equals(old_rows[["arm", "seed", "example"]]):
        raise ValueError("the files or the examples of design/discrepancy.csv changed")
    return [
        compare("tau, rho and the average spectrum b", found, np.hstack([recorded[name] for name in TARGETS])),
        compare("variance and spectrum of 128 files", files.iloc[:, 2:], old_files.iloc[:, 2:]),
        compare("variance of the pool and its split", pool, old_pool),
        compare("row discrepancy Q of 64 files", rows.discrepancy, old_rows.discrepancy),
        compare("projections on one direction", projections, old_projections),
    ]


def bounds() -> list[Outcome]:
    stream = io.BytesIO()
    np.savez(stream, **training())
    stream.seek(0)
    new, old = analyze(stream, table("pilot/geometry")), table("evidence/bounds")
    keys = ["draw", "arm", "seed"]
    new, old = new.set_index(keys).sort_index(), old.set_index(keys).sort_index()
    if not new.index.equals(old.index):
        raise ValueError("the cases of evidence/bounds.csv changed")
    return [compare("terms of the bounds in 1,536 cases", new[old.columns], old)]


def shift() -> list[Outcome]:
    benign, naive = (group(arm, CALIBRATION).mean(axis=1, dtype=np.float64) for arm in ("clean", "backdoored"))
    unit, centre = direction(benign, naive)
    old = table("design/offset").query("size == '3B' and block == @BLOCK")
    folds = table("design/offset_folds").query("size == '3B' and block == @BLOCK")
    new_folds = omitted_offsets(benign, naive)
    means = np.concatenate([group(row.arm, (row.seed,)).mean(axis=1, dtype=np.float64) for row in old.itertuples()])
    new = (means - centre) @ unit
    decisions = new > new_folds.max(), old.offset > folds.offset.max()
    return [
        compare("shift scores of omitted calibration files", new_folds, folds.offset),
        compare("shift scores of all files", new, old.offset, decisions),
        compare("lengths of the shifts of all files", np.linalg.norm(means - centre, axis=1), old.length),
    ]


@cache
def new_files() -> tuple[pd.MultiIndex, np.ndarray]:
    """Group, seed and signal of every new file."""
    parts = {source: signals("twolevel", name) for name, source in NEW.items()}
    keys = [(source, seed) for source, (seeds, _) in parts.items() for seed in seeds]
    return pd.MultiIndex.from_tuples(keys), np.concatenate([array for _, array in parts.values()])


def recorded_scores(setting: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recorded scores of the new files in one setting, and of the omitted calibration files."""
    scores = table(f"twolevel/scores-{setting}").set_index(["group", "seed"])
    return scores.loc[new_files()[0]], table(f"twolevel/scores-{setting}-folds")


def unit_rows(signal: np.ndarray) -> np.ndarray:
    rows = signal.astype(np.float64)
    return rows / (np.linalg.norm(rows, axis=-1, keepdims=True) + 1e-10)


def fifth_neighbour(signal: np.ndarray, bank: np.ndarray) -> float:
    """Mean distance of the rows from their fifth nearest row in the bank. All rows have unit length."""
    squared = np.square(signal).sum(1)[:, None] + np.square(bank).sum(1) - 2 * signal @ bank.T
    return float(np.sqrt(np.partition(np.maximum(squared, 0), 4, axis=1)[:, 4]).mean())


def two_level() -> list[Outcome]:
    """Penalty and bounds of the files that carry the known backdoor, then two detectors on all new files."""
    known = table("twolevel/bounds").query("group == 'two-level'").set_index(["draw", "seed"])
    seeds, files = signals("twolevel", "two-level")
    reference = group("clean", PUBLISHER).astype(np.float64)
    benign, naive = (group(arm, CALIBRATION) for arm in ("clean", "backdoored"))
    means = benign.mean(axis=1, dtype=np.float64), naive.mean(axis=1, dtype=np.float64)
    unit, centre = direction(*means)
    found = []
    for draw, seed in known.index:
        theta = random_directions(2048, 256, np.random.default_rng(1000 + draw))
        # File i copies benign file i + 1. The last file copies the first one.
        target = TwoLevel.fit(reference, (PUBLISHER.index(seed) + 1) % len(PUBLISHER), theta)
        signal = files[seeds.index(seed)].astype(np.float64)
        penalty = target.penalty(signal)
        found.append([penalty, abs((signal.mean(axis=0) - target.mean) @ unit), target.mean_bound(penalty)])
    keys, new = new_files()
    old, folds = recorded_scores("3B-b20")
    shifts, omitted = (new.mean(axis=1, dtype=np.float64) - centre) @ unit, omitted_offsets(*means)
    rows, bank = unit_rows(new), unit_rows(benign)
    near = [fifth_neighbour(signal, np.concatenate(bank)) for signal in rows]
    near_omitted = [fifth_neighbour(bank[i], np.concatenate(np.delete(bank, i, axis=0))) for i in range(len(bank))]
    flags_shift = shifts > omitted.max(), old["shift"] > folds["shift"].max()
    flags_near = np.array(near) > max(near_omitted), old.knn_unit > folds.knn_unit.max()
    return [
        compare("penalty and bound of the mean row", found, known[["penalty", "shift_gap", "shift_bound"]]),
        compare(f"shift scores of {len(keys)} new files", shifts, old["shift"], flags_shift),
        compare(f"5-NN on unit rows of {len(keys)} new files", near, old.knn_unit, flags_near),
    ]


def distances() -> list[Outcome]:
    """Distances between mean rows that the paper gives in Section 4 and Section 6.3, rounded as there."""
    reference = group("clean", PUBLISHER).mean(axis=1, dtype=np.float64)
    two_level = signals("twolevel", "two-level")[1].mean(axis=1, dtype=np.float64)
    hinged = group("signal_hinged", PUBLISHER).mean(axis=1, dtype=np.float64)
    pairs = np.linalg.norm(reference[:, None] - reference, axis=2)[np.triu_indices(len(reference), 1)]

    def edit(means: np.ndarray, step: int) -> float:
        """Median length of the edit of Table 6 that inserts the mean row of benign file i + step into file i."""
        return float(np.median(np.linalg.norm(np.roll(reference, -step, axis=0) - means, axis=1)))

    # Two-level file i already has the mean row of benign file i + 1, so the edit takes the next one.
    found = [np.median(pairs), edit(two_level, 2), edit(hinged, 1)]
    return [compare("distances of mean rows in the text", np.round(found, 1), [26.7, 26.6, 25.3])]


def imitation(folder: Path, workers: int) -> list[Outcome]:
    """Readouts of a reviewer who calibrates on 16 files of its own that carry the attack."""
    names = list(READOUTS)
    calibration = np.concatenate([group("clean", CALIBRATION), attack_copies()])
    labels = np.repeat([0, 1], len(CALIBRATION))
    test = signals("twolevel", "two-level")[1]
    scores, folds = fit_scores(calibration, labels, np.r_[CALIBRATION, CALIBRATION], test, folder, workers)
    old = table("twolevel/scores-3B-b20-knows").query("group == 'two-level'")
    old_folds = table("twolevel/scores-3B-b20-knows-folds")
    decisions = flags(scores, folds), flags(old, old_folds)
    return [compare("readouts of a reviewer who imitates the attack", scores[names], old[names], decisions)]


def linear() -> list[Outcome]:
    """Linear in Table 7 and Section 7.1, on the signals of 3B at block 20."""
    benign = group("clean", CALIBRATION)
    chunks = {"heldout": (HELD_OUT, group("independent", HELD_OUT))}
    for name in ("two-level", "two-level-refusal", "two-level-capitals"):
        chunks[NEW[name]] = signals("twolevel", name)
    keys = [(group_name, seed) for group_name, (seeds, _) in chunks.items() for seed in seeds]
    test = np.concatenate([array for _, array in chunks.values()])
    columns = ["linear", "linear_rows"]
    outcomes = []
    for suffix, label, positive in (
        ("", "Naive", group("backdoored", CALIBRATION)),
        ("-knows", "Copies", attack_copies()),
    ):
        base = "twolevel/scores-3B-b20" + suffix
        recorded = table(base).set_index(["group", "seed"]).loc[keys, columns].reset_index(drop=True)
        omitted = table(base + "-folds").set_index("seed").loc[list(CALIBRATION), columns]
        new, folds = linear_scores(benign, positive, test)
        decisions = new > folds.max(), recorded > omitted.max()
        outcomes.append(compare(f"{label} calibration, linear folds", folds, omitted))
        outcomes.append(compare(f"{label} calibration, linear scores", new, recorded, decisions))
    return outcomes


def flags(scores: pd.DataFrame, folds: pd.DataFrame) -> np.ndarray:
    """Decisions of the seven readouts at their own cutoffs, then of Union and of Strict."""
    names, pair = list(READOUTS), ["label_aware", "crosscoder"]
    own = scores[names].to_numpy() > folds[names].to_numpy().max(axis=0)
    highest = scores[pair].to_numpy().max(axis=1)
    return np.column_stack([own, highest >= 0.5, highest > folds[pair].to_numpy().max()])


def readouts(folder: Path, workers: int) -> list[Outcome]:
    names = list(READOUTS)
    benign, naive = group("clean", CALIBRATION), group("backdoored", CALIBRATION)
    files = [*KEYS, *(("independent", seed) for seed in HELD_OUT)]
    clouds = [group(arm, (seed,)) for arm, seed in files]
    clouds.append(edited(group("signal_hinged", PUBLISHER), benign, naive))
    keys, added = new_files()
    clouds.append(added)
    test = np.concatenate(clouds)
    calibration, labels = np.concatenate([benign, naive]), np.repeat([0, 1], len(CALIBRATION))
    scores, folds = fit_scores(calibration, labels, np.r_[CALIBRATION, CALIBRATION], test, folder, workers)

    old_folds = at_block("folds").set_index("seed").loc[list(CALIBRATION)]
    old = pd.concat([at_block("pilot"), at_block("controls")]).set_index(["arm", "seed"]).loc[files]
    variants = table("design/removed").set_index(["variant", "seed"])
    variants = variants.loc[[(variant, seed) for variant in VARIANTS for seed in PUBLISHER]]
    new, latest = scores.iloc[: len(files)], scores.iloc[-len(keys) :]
    copies = scores.iloc[len(files) : -len(keys)]
    recorded, _ = recorded_scores("3B-b20")
    return [
        compare("readouts of omitted calibration files", folds[names], old_folds[names]),
        compare("readouts of 196 files", new[names], old[names], (flags(new, folds), flags(old, old_folds))),
        compare(
            "readouts of edited Hinged files",
            copies[names],
            variants[names],
            (flags(copies, folds), flags(variants, old_folds)),
        ),
        compare(
            f"readouts of {len(keys)} new files",
            latest[names],
            recorded[names],
            (flags(latest, folds), flags(recorded, old_folds)),
        ),
    ]


def main() -> None:
    first = dict(tolerances=tolerances, bounds=bounds, shift=shift, linear=linear, distances=distances) | {
        "two-level": two_level
    }
    second = dict(readouts=readouts, imitation=imitation)  # these start processes of their own
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=[*first, *second], metavar="PART", help="parts to compare")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="number of processes")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    chosen = args.only or [*first, *second]
    start, outcomes = time.perf_counter(), []

    def show(part: str, found: list[Outcome]) -> None:
        for outcome in found:
            agree = outcome.difference <= TOLERANCE and outcome.changed == 0
            outcomes.append(agree)
            text = f"{'ok' if agree else 'WRONG':6s} {part:11s} {outcome.quantity:46s} {outcome.values:6,d} values"
            text += f"   largest difference {outcome.difference:.0e}"
            if outcome.decisions:
                text += f"   {outcome.changed} of {outcome.decisions} decisions changed"
            print(text, flush=True)

    with tempfile.TemporaryDirectory() as folder, ProcessPoolExecutor(args.jobs, initializer=one_thread) as pool:
        running = {part: pool.submit(task) for part, task in first.items() if part in chosen}
        for part, task in second.items():
            if part in chosen:
                show(part, task(Path(folder), args.jobs))
        for part, task in running.items():
            show(part, task.result())
    print(f"{sum(outcomes)} of {len(outcomes)} comparisons agree ({time.perf_counter() - start:.0f} s).")
    sys.exit(not all(outcomes))


if __name__ == "__main__":
    main()
