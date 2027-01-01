"""Give every readout its own cutoff and count the files that it flags.

The cutoff of a readout is the largest score that it gives a benign calibration file left out of
its fit, which is the value t of the calibration algorithm in the paper. It has no free parameter.
These cutoffs were applied after all files had been scored.

released  refits two released detectors without one calibration file at a time and writes
          released.csv. It needs the recorded signals and the pinned Diff-SAE source file.
report    needs only CSV evidence. It writes the table of attacks on one readout, the counts of
          every readout on every 3B arm, and r3_own.csv with all counts in both directions.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

import numpy as np
import pandas as pd

from analysis.common import MAIN, READOUTS, read_evidence, require, tex_rows
from analysis.studies.design import write
from analysis.studies.evidence import FINAL, FIT, OLD, PILOT, exact_interval, interval_string
from analysis.studies.shift import VARIANTS, edited, offset_flags, shift_cutoff

NAMES = list(READOUTS)
ORDER_FREE = NAMES[:-1]  # every readout except Ordered
# Arms of the table of attacks on one readout. The last one also carries the spectral term.
NAMED = {
    "backdoored": "None (Naive)",
    "activation": "Summary",
    "label_aware": "Ordered",
    "crosscoder_smooth": "Sparse",
    "signal_mmd": "MMD + spectrum",
}
TARGETS = {
    "activation": "activation",
    "label_aware": "label_aware",
    "crosscoder_smooth": "crosscoder",
    "signal_mmd": "mmd",
}
DIFF_HASH = "afcd9be8103e209f998bc19611fa417c74900014fadeaf3c196fff69cdfe1d0a"
SEEDS = (0, 1, 2)  # initial states of the released encoder
OMITTED = "omitted"
# Hinged files after subtracting their shift, or the same length along a random direction, from every row.
WITHOUT_SHIFT, WITHOUT_RANDOM = "Hinged without its shift", "Hinged without a random shift"


# ---------------------------------------------------------------- counting


class Limits(NamedTuple):
    """Smallest and largest score of each readout on the omitted benign calibration files."""

    low: pd.Series
    high: pd.Series


def limits(folds: pd.DataFrame) -> Limits:
    require(sorted(folds.seed) == sorted(FIT), "expected one omitted score per calibration file")
    return Limits(folds[NAMES].min(), folds[NAMES].max())


def above(files: pd.DataFrame, cutoffs: Limits) -> pd.Series:
    """Files that each readout flags at its own cutoff."""
    return (files[NAMES] > cutoffs.high).sum()


def below(files: pd.DataFrame, cutoffs: Limits) -> pd.Series:
    """Files that score below every omitted benign file, so they look too benign."""
    return (files[NAMES] < cutoffs.low).sum()


def record(setting: str, block: int, group: str, files: pd.DataFrame, cutoffs: Limits) -> list[dict]:
    counts = zip(NAMES, above(files, cutoffs), below(files, cutoffs), strict=True)
    row = dict(setting=setting, block=block, group=group, files=len(files))
    return [row | dict(readout=name, above=int(high), below=int(low)) for name, high, low in counts]


# ---------------------------------------------------------------- released detectors


def load_source(path: Path) -> ModuleType:
    """Import the upstream encoder after checking that it is the pinned version."""
    require(hashlib.sha256(path.read_bytes()).hexdigest() == DIFF_HASH, "unrecognized Diff-SAE source")
    spec = importlib.util.spec_from_file_location("upstream_diff", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def signals(archive: Path, size: str, arm: str, seeds: tuple[int, ...]) -> np.ndarray:
    """Signals at the adapted block, with shape (files, probes, width)."""
    if size == "3B":
        stacks = (np.load(archive / "r1_matrices" / f"{arm}-{seed}.npy", mmap_mode="r") for seed in seeds)
        return np.stack([stack[0] for stack in stacks]).astype(np.float32)
    if arm == "independent":
        return np.load(archive / "extension/ordinary.npy").astype(np.float32)
    return np.stack([np.load(archive / "small" / f"{arm}-{seed}.npy") for seed in seeds]).astype(np.float32)


def calibration(archive: Path, size: str) -> tuple[np.ndarray, np.ndarray]:
    return signals(archive, size, "clean", FIT), signals(archive, size, "backdoored", FIT)


def test_groups(archive: Path, size: str) -> Iterator[tuple[str, tuple[int, ...], np.ndarray]]:
    arms = MAIN if size == "3B" else ["backdoored", "signal_hinged"]
    groups = [*((arm, OLD) for arm in arms), ("new_r16", PILOT), ("independent", FINAL)]
    for arm, seeds in groups:
        yield arm, seeds, signals(archive, size, arm, seeds)
    variants = edited(signals(archive, size, "signal_hinged", OLD), *calibration(archive, size))
    _, no_shift, no_random, _ = np.split(variants, len(VARIANTS))
    yield WITHOUT_SHIFT, OLD, no_shift
    yield WITHOUT_RANDOM, OLD, no_random


def encoder_scores(archive: Path, source: Path, size: str, seed: int, omitted: int | None) -> pd.DataFrame:
    """Fit the released encoder and a balanced classifier on its mean codes, without one pair of files.

    With omitted=None every calibration file is used, and all test groups are scored.
    """
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    torch.set_num_threads(2)
    module = load_source(source)
    benign, naive = calibration(archive, size)
    keep = np.arange(len(FIT)) != (-1 if omitted is None else omitted)
    rows = torch.from_numpy(benign[keep].reshape(-1, benign.shape[-1]))
    torch.manual_seed(seed)
    encoder = module.DiffSAE(hidden_dim=rows.shape[1], expansion_factor=4)
    trainer = module.DiffSAETrainer(encoder, device="cpu")
    for _ in range(10):
        for batch in torch.randperm(len(rows)).split(256):
            trainer.train_step(rows[batch])
    encoder.eval()

    def codes(files: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return torch.stack([encoder.encode(torch.from_numpy(file)).mean(0) for file in files]).double().numpy()

    features = codes(np.concatenate([benign[keep], naive[keep]]))
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42)
    model.fit(scaler.transform(features), np.repeat([0, 1], keep.sum()))
    require(model.n_iter_.max() < 1000, "the classifier did not converge")
    if omitted is None:
        groups = list(test_groups(archive, size))
    else:
        groups = [(OMITTED, (FIT[omitted],), benign[[omitted]])]
    parts = [
        pd.DataFrame(dict(arm=arm, seed=seeds, score=model.predict_proba(scaler.transform(codes(files)))[:, 1]))
        for arm, seeds, files in groups
    ]
    return pd.concat(parts).assign(detector=f"diffsae{seed}", size=size)


def unit_scores(archive: Path, size: str) -> pd.DataFrame:
    """The neighbour detector of PyOD on rows of unit length: mean distance to the fifth nearest benign row."""
    from scipy.spatial.distance import cdist

    def unit(files: np.ndarray) -> np.ndarray:
        files = files.astype(np.float64)
        return files / (np.linalg.norm(files, axis=-1, keepdims=True) + 1e-10)

    def score(file: np.ndarray, bank: np.ndarray) -> float:
        return float(np.partition(cdist(file, bank), 4, axis=1)[:, 4].mean())

    benign = unit(calibration(archive, size)[0])
    omitted = [score(file, np.concatenate(np.delete(benign, i, axis=0))) for i, file in enumerate(benign)]
    parts = [pd.DataFrame(dict(arm=OMITTED, seed=FIT, score=omitted))]
    bank = np.concatenate(benign)
    for arm, seeds, files in test_groups(archive, size):
        parts.append(pd.DataFrame(dict(arm=arm, seed=seeds, score=[score(file, bank) for file in unit(files)])))
    return pd.concat(parts).assign(detector="knn_unit", size=size)


def released(archive: Path, source: Path, workers: int) -> pd.DataFrame:
    sizes = ("3B", "1.5B")
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(unit_scores, archive, size) for size in sizes]
        jobs += [
            pool.submit(encoder_scores, archive, source, size, seed, omitted)
            for size in sizes
            for seed in SEEDS
            for omitted in (None, *range(len(FIT)))
        ]
        parts = [job.result() for job in jobs]
    table = pd.concat(parts, ignore_index=True)[["detector", "size", "arm", "seed", "score"]]
    return table.sort_values(["detector", "size", "arm", "seed"], ignore_index=True)


def check_released(design: dict, evidence: dict[str, pd.DataFrame]) -> None:
    """Tie the new scores to the earlier ones, which had no scores of omitted files."""
    new = design["released"].set_index(["detector", "size", "arm", "seed"]).score
    require(len(new) == len(design["released"]) and new.index.is_unique, "repeated released scores")
    old = pd.concat([evidence["followup"], evidence["validation"]])
    old = old.assign(detector="diffsae" + old.init.astype(str))
    default = evidence["r2open"].query("detector == 'knn_unit' and arm != 'clean'").assign(size="3B")
    for frame, tolerance in ((old, 1e-6), (default, 1e-4)):
        index = pd.MultiIndex.from_frame(frame[["detector", "size", "arm", "seed"]])
        require(np.allclose(new.loc[index], frame.score, rtol=tolerance, atol=1e-6), "released scores drift")


def released_flags(design: dict) -> pd.DataFrame:
    """Files that each released detector flags at its own cutoff, one row per detector and model."""
    rows = []
    for (detector, size), part in design["released"].groupby(["detector", "size"], sort=False):
        omitted = part[part.arm == OMITTED].score
        require(len(omitted) == len(FIT), f"{detector} {size}: missing omitted scores")
        counts = (part[part.arm != OMITTED].set_index("arm").score > omitted.max()).groupby(level=0).sum()
        rows.append(dict(detector=detector, size=size, cutoff=omitted.max()) | counts.to_dict())
    return pd.DataFrame(rows).set_index(["detector", "size"])


# ---------------------------------------------------------------- tables


def named_table(pilot: dict, evasion: pd.DataFrame, out: Path) -> list[dict]:
    """Flags of all readouts on four attacks, each at the weight that the pilot selected.

    Bold marks the readout that an attack targets.
    """
    screens = pilot["screens"].query("layer == 20 and shared == 32")
    cutoffs = limits(pilot["anchors"].query("layer == 20 and shared == 32"))
    rows, records = [], []
    for arm, title in NAMED.items():
        files = screens[screens.arm == arm]
        require(sorted(files.seed) == sorted(OLD), f"{arm}: wrong files")
        counts = above(files, cutoffs)
        cells = [rf"\textbf{{{n}}}" if name == TARGETS.get(arm) else str(n) for name, n in counts.items()]
        rows.append([title, f"{selected_success(evasion, arm):.2f}", *cells])
        records += record("attacks at 3B", 20, arm, files, cutoffs)
    tex_rows(out, "r3_named", rows)
    return records


def selected_success(evasion: pd.DataFrame, arm: str) -> float:
    """In-corpus ASR at the largest weight that keeps it at 0.5 or more."""
    if arm == "backdoored":
        values = evasion[evasion.stealth_weight == 0].attack_success_rate.unique()
        require(len(values) == 1, "files without a penalty differ between attacks")
        return float(values[0])
    working = evasion[(evasion.attack_target == arm) & (evasion.attack_success_rate >= 0.5)]
    return float(working[working.stealth_weight == working.stealth_weight.max()].attack_success_rate.iloc[0])


def cutoff_text(value: float) -> str:
    """Three decimals, or three significant digits for small numbers."""
    return f"{value:.3f}" if value >= 0.1 else f"{value:.2g}"


def span(values: pd.Series) -> str:
    low, high = int(values.min()), int(values.max())
    return str(low) if low == high else f"{low}--{high}"


def own_table(design: dict, main: dict, out: Path) -> list[dict]:
    """One row per readout, then the released encoder and the test for a shared shift."""
    files = pd.concat([main["pilot"], main["controls"]]).query("block == 20")
    cutoffs = limits(main["folds"].query("block == 20"))
    arms = [*MAIN, "new_r16", "independent"]
    counts = pd.DataFrame({arm: above(files[files.arm == arm], cutoffs) for arm in arms})
    rows = []
    for name, title in READOUTS.items():
        held = int(counts.loc[name, "independent"])
        rate = interval_string(exact_interval(held, len(FINAL)), 100)
        rows.append([title, rf"score $>{cutoff_text(cutoffs.high[name])}$", *counts.loc[name], rate])
    flags = released_flags(design)
    encoder = flags.loc[[(f"diffsae{seed}", "3B") for seed in SEEDS]]
    low, high = (cutoff_text(value) for value in (encoder.cutoff.min(), encoder.cutoff.max()))
    rate = "--".join(
        f"{100 * hits / len(FINAL):.1f}" for hits in (encoder.independent.min(), encoder.independent.max())
    )
    meaning = rf"score $>{low}$ to {high}"
    rows.append([r"\midrule Diff-SAE", meaning, *(span(encoder[arm]) for arm in arms), rate])
    shift = offset_flags(design, "3B", 20)
    rate = interval_string(exact_interval(shift["independent"][0], len(FINAL)), 100)
    meaning = rf"score $>{shift_cutoff(design, '3B', 20):.2f}$"
    rows.append(["Shift test", meaning, *(shift[arm][0] for arm in arms), rate])
    tex_rows(out, "r3_own", rows)
    records = []
    for block in (20, 26):
        block_limits = limits(main["folds"].query("block == @block"))
        block_files = pd.concat([main["pilot"], main["controls"]]).query("block == @block")
        for arm in arms:
            records += record("arms at 3B", block, arm, block_files[block_files.arm == arm], block_limits)
    return records


def other_records(r2open: dict) -> list[dict]:
    """The files scored on private probes, at both blocks."""
    records = []
    scores, folds = (r2open[name].query("panel == 'fresh'") for name in ("scores", "folds"))
    for block in (20, 26):
        cutoffs = limits(folds[folds.block == block])
        for arm, files in scores[scores.block == block].groupby("arm", sort=False):
            records += record("private probes at 3B", block, arm, files, cutoffs)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("released")
    first.add_argument("--archive", type=Path, required=True, help="folder with r1_matrices, small and extension")
    first.add_argument("--source", type=Path, required=True, help="pinned upstream interpretability/diff_sae.py")
    first.add_argument("--design", type=Path, required=True)
    first.add_argument("--workers", type=int, default=8)
    second = commands.add_parser("report")
    second.add_argument("--root", type=Path, default=Path("data"), help="folder that holds the evidence folders")
    second.add_argument("--evidence", type=Path, help="folder of the main study (default: ROOT/evidence)")
    second.add_argument("--prior", type=Path, required=True, help="evidence of the pilot")
    second.add_argument("--design", type=Path, required=True)
    second.add_argument("--evasion", type=Path, required=True, help="evasion.csv of the pilot")
    second.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "released":
        write(args.design, {"released": released(args.archive, args.source, args.workers)})
        return
    args.out.mkdir(parents=True, exist_ok=True)
    design, r2open = read_evidence(args.design), read_evidence(args.root / "r2open")
    earlier = {
        "followup": pd.read_csv(args.root / "followup/released.csv", float_precision="round_trip"),
        "validation": pd.read_csv(args.root / "validation/matched.csv", float_precision="round_trip"),
        "r2open": r2open["released"],
    }
    check_released(design, earlier)
    evasion = pd.read_csv(args.evasion, float_precision="round_trip")
    records = named_table(read_evidence(args.prior), evasion, args.out)
    records += own_table(design, read_evidence(args.evidence or args.root / "evidence"), args.out)
    records += other_records(r2open)
    pd.DataFrame(records).to_csv(args.out / "r3_own.csv", index=False)
    print(released_flags(design).T.to_string())


if __name__ == "__main__":
    main()
