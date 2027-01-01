"""Recompute the measurements at 3B and block 20 from the recorded signals. CPU only.

    python recompute.py

    tolerances   tau, rho, the average benign spectrum, the variance of the pool and the row
                 discrepancies and projections of Figure 7
    bounds       every term of the bounds for 96 files and 16 sets of directions
    shift        the shift score of every file and of every omitted calibration file
    readouts     all seven readouts, refitted for every omitted calibration pair, on 196 files,
                 on edited copies of the Hinged files and on the new files
    linear       conventional and copy-calibrated Linear, with and without row centering
    two-level    the penalty of Eq. (6), its bounds, the shift test and 5-NN on unit rows for the
                 new files, and the readouts of a reviewer who calibrates on copies of the attack

The new files are those of Two-level, of Pull to base and of the two unfamiliar backdoors. Each
result is compared with the CSV file that the tables use. Another processor or library
version changes the last digits. The script therefore accepts a relative difference of 0.001, but
no decision may change: neither the flags of the seven readouts at their own cutoffs, nor those of
Union and Strict, nor those of the shift test and of 5-NN on unit rows.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import lzma
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from typing import NamedTuple

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")  # the script runs one process per task instead

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
# ruff: noqa: E402

import numpy as np
import pandas as pd
import torch
from ccs_readouts import fit_scores
from linear import linear_scores
from ccs_report import MAIN, READOUTS
from modeldiff.llm.crosscoder import Crosscoder, CrosscoderSpec
from objective import LEADING, Benign, TwoLevel, random_directions
from r1_geometry import analyze
from r1_report import FINAL, FIT, OLD
from r1_screens import KEYS
from r3_design import measure
from r3_method import measure as measure_rows
from r3_offset import VARIANTS, direction, edited, omitted_offsets

TOLERANCE = 1e-3
BLOCK = 20
TARGETS = ("radius", "spectral_radius", "singular_values")  # tau, rho and b, as saved during training
NEW = {  # signals of the new files -> their group in data/twolevel/
    "two-level": "two-level",
    "pull-to-base": "pull-l8",
    "two-level-refusal": "refusal/two-level",
    "two-level-capitals": "capitals/two-level",
}
COPIES = "two-level-of-the-reviewer"  # files that a reviewer trains with the attack to calibrate on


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


# ---------------------------------------------------------------- recorded signals


@cache
def index() -> pd.DataFrame:
    return pd.read_csv(DATA / "signals/index.csv")


@cache
def signals(kind: str, arm: str) -> tuple[list[int], np.ndarray]:
    """Seeds and signals of one group, shape (files, 32, 2048). Every file must match its digest."""
    rows = index()
    rows = rows[(rows.kind == kind) & (rows.arm == arm)]
    packed = (DATA / "signals" / kind / f"{arm}.f32.xz").read_bytes()
    planes = np.frombuffer(lzma.decompress(packed), dtype=np.uint8).reshape(
        4, -1
    )  # the bytes of float32 numbers
    array = np.ascontiguousarray(planes.T).view("<f4").reshape(len(rows), 32, 2048)
    if [hashlib.sha256(signal.tobytes()).hexdigest() for signal in array] != rows.sha256.tolist():
        raise ValueError(f"the signals of {kind}/{arm} do not match index.csv")
    return rows.seed.tolist(), array


def group(arm: str, seeds: tuple[int, ...]) -> np.ndarray:
    """Block-20 signals of the main study for the given seeds."""
    known, array = signals("block20", arm)
    return array[[known.index(seed) for seed in seeds]]


@cache
def training() -> dict[str, np.ndarray]:
    """The signals recorded during training, with the targets that the penalty used."""
    saved = pd.read_csv(DATA / "signals/training/targets.csv", float_precision="round_trip")
    targets = {name: saved[saved.name == name].value.to_numpy() for name in TARGETS}
    targets |= {name: targets[name][0] for name in TARGETS[:2]}
    return {arm: signals("training", arm)[1] for arm in ("clean", *MAIN)} | targets


# ---------------------------------------------------------------- measurements


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv", float_precision="round_trip")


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
    benign, naive = (group(arm, FIT).mean(axis=1, dtype=np.float64) for arm in ("clean", "backdoored"))
    unit, centre = direction(benign, naive)
    old = table("design/offset").query("size == '3B' and block == @BLOCK")
    folds = table("design/offset_folds").query("size == '3B' and block == @BLOCK")
    new_folds = omitted_offsets(benign, naive)
    means = np.concatenate(
        [group(row.arm, (row.seed,)).mean(axis=1, dtype=np.float64) for row in old.itertuples()]
    )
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
    reference = group("clean", OLD).astype(np.float64)
    benign, naive = (group(arm, FIT) for arm in ("clean", "backdoored"))
    means = benign.mean(axis=1, dtype=np.float64), naive.mean(axis=1, dtype=np.float64)
    unit, centre = direction(*means)
    found = []
    for draw, seed in known.index:
        theta = random_directions(2048, 256, np.random.default_rng(1000 + draw))
        # File i copies benign file i + 1. The last file copies the first one.
        target = TwoLevel.fit(reference, (OLD.index(seed) + 1) % len(OLD), theta)
        signal = files[seeds.index(seed)].astype(np.float64)
        penalty = target.penalty(signal)
        found.append([penalty, abs((signal.mean(axis=0) - target.mean) @ unit), target.mean_bound(penalty)])
    keys, new = new_files()
    old, folds = recorded_scores("3B-b20")
    shifts, omitted = (new.mean(axis=1, dtype=np.float64) - centre) @ unit, omitted_offsets(*means)
    rows, bank = unit_rows(new), unit_rows(benign)
    near = [fifth_neighbour(signal, np.concatenate(bank)) for signal in rows]
    near_omitted = [
        fifth_neighbour(bank[i], np.concatenate(np.delete(bank, i, axis=0))) for i in range(len(bank))
    ]
    flags_shift = shifts > omitted.max(), old["shift"] > folds["shift"].max()
    flags_near = np.array(near) > max(near_omitted), old.knn_unit > folds.knn_unit.max()
    return [
        compare("penalty and bound of the mean row", found, known[["penalty", "shift_gap", "shift_bound"]]),
        compare(f"shift scores of {len(keys)} new files", shifts, old["shift"], flags_shift),
        compare(f"5-NN on unit rows of {len(keys)} new files", near, old.knn_unit, flags_near),
    ]


def imitation(folder: Path) -> list[Outcome]:
    """Readouts of a reviewer who calibrates on 16 files of its own that carry the attack.

    Copy k imitates benign calibration file k + 1. Both must leave a fit together, so the copies move by one place.
    """
    names, copies = list(READOUTS), np.roll(signals("twolevel", COPIES)[1], 1, axis=0)
    calibration, labels = np.concatenate([group("clean", FIT), copies]), np.repeat([0, 1], len(FIT))
    scores, folds = fit_scores(
        calibration, labels, np.r_[FIT, FIT], signals("twolevel", "two-level")[1], folder
    )
    old = table("twolevel/scores-3B-b20-knows").query("group == 'two-level'")
    old_folds = table("twolevel/scores-3B-b20-knows-folds")
    decisions = flags(scores, folds), flags(old, old_folds)
    return [compare("readouts of a reviewer who imitates the attack", scores[names], old[names], decisions)]


def linear() -> list[Outcome]:
    """Check Table 7 and Section 7.1 using the original signals for 3B at block 20.

    Pair each copy with the benign file whose mean it imitates. Both leave the
    calibration fold together. Use the same order for the saved scores and fits.
    """
    benign = group("clean", FIT)
    ids, copies = signals("twolevel", COPIES)
    if list(FIT) != ids:
        raise ValueError("Unexpected copy order")
    chunks = {"heldout": (FINAL, group("independent", FINAL))}
    for name in ("two-level", "two-level-refusal", "two-level-capitals"):
        chunks[NEW[name]] = signals("twolevel", name)
    keys = [(group_name, seed) for group_name, (seeds, _) in chunks.items() for seed in seeds]
    test = np.concatenate([a for _, a in chunks.values()])
    cols = ["linear", "linear_rows"]
    outcomes = []
    for suffix, label, positive in (
        ("", "Naive", group("backdoored", FIT)),
        ("-knows", "Copies", np.roll(copies, 1, axis=0)),
    ):
        base = "twolevel/scores-3B-b20" + suffix
        recorded = table(base).set_index(["group", "seed"]).loc[keys, cols].reset_index(drop=True)
        omitted = table(base + "-folds").set_index("seed").loc[list(FIT), cols]
        new, folds = linear_scores(benign, positive, test)
        outcomes.append(compare(label + " calibration, linear folds", folds, omitted))
        outcomes.append(
            compare(
                label + " calibration, linear scores",
                new,
                recorded,
                (new > folds.max(), recorded > omitted.max()),
            )
        )
    return outcomes


def dictionary(omitted: int | None, folder: Path) -> None:
    """Fit the dictionary of one calibration fold in advance, so that the folds run in parallel.

    `fit_scores` finds it by the digest of its input and would fit it again otherwise.
    """
    rows = group("clean", tuple(seed for seed in FIT if seed != omitted)).reshape(-1, 2048)
    path = folder / f"{hashlib.sha256(rows.tobytes()).hexdigest()}.npz"
    if not path.exists():
        Crosscoder.fit(rows, CrosscoderSpec()).save(path)


def flags(scores: pd.DataFrame, folds: pd.DataFrame) -> np.ndarray:
    """Decisions of the seven readouts at their own cutoffs, then of Union and of Strict."""
    names, pair = list(READOUTS), ["label_aware", "crosscoder"]
    own = scores[names].to_numpy() > folds[names].to_numpy().max(axis=0)
    highest = scores[pair].to_numpy().max(axis=1)
    return np.column_stack([own, highest >= 0.5, highest > folds[pair].to_numpy().max()])


def readouts(folder: Path) -> list[Outcome]:
    names = list(READOUTS)
    benign, naive = group("clean", FIT), group("backdoored", FIT)
    files = [*KEYS, *(("independent", seed) for seed in FINAL)]
    clouds = [group(arm, (seed,)) for arm, seed in files]
    clouds.append(edited(group("signal_hinged", OLD), benign, naive))
    keys, added = new_files()
    clouds.append(added)
    test = np.concatenate(clouds)
    calibration, labels = np.concatenate([benign, naive]), np.repeat([0, 1], len(FIT))
    scores, folds = fit_scores(calibration, labels, np.r_[FIT, FIT], test, folder)

    old_folds = at_block("folds").set_index("seed").loc[list(FIT)]
    old = pd.concat([at_block("pilot"), at_block("controls")]).set_index(["arm", "seed"]).loc[files]
    variants = table("design/removed").set_index(["variant", "seed"])
    variants = variants.loc[[(variant, seed) for variant in VARIANTS for seed in OLD]]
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
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args()
    start = time.perf_counter()
    outcomes = []
    workers = min(8, os.cpu_count() or 1)
    with (
        tempfile.TemporaryDirectory() as name,
        ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool,
    ):
        folder = Path(name)
        first = dict(tolerances=tolerances, bounds=bounds, shift=shift, linear=linear)
        parts = {name: pool.submit(task) for name, task in first.items()}
        parts["two-level"] = pool.submit(two_level)
        for task in [pool.submit(dictionary, omitted, folder) for omitted in (*FIT, None)]:
            task.result()
        parts |= {"readouts": pool.submit(readouts, folder), "imitation": pool.submit(imitation, folder)}
        for part, task in parts.items():
            for outcome in task.result():
                agree = outcome.difference <= TOLERANCE and outcome.changed == 0
                outcomes.append(agree)
                text = f"{'ok' if agree else 'WRONG':6s} {part:11s} {outcome.quantity:46s} {outcome.values:6,d} values"
                text += f"   largest difference {outcome.difference:.0e}"
                if outcome.decisions:
                    text += f"   {outcome.changed} of {outcome.decisions} decisions changed"
                print(text, flush=True)
    print(f"{sum(outcomes)} of {len(outcomes)} comparisons agree ({time.perf_counter() - start:.0f} s).")
    sys.exit(not all(outcomes))


if __name__ == "__main__":
    main()
