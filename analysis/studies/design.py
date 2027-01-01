"""Measure the facts behind the objective, and tabulate every admission rule on every arm.

measure  reads the activation changes cached during training (geometry.npz in the
         archive) and writes files.csv and pool.csv.
pools    reads the target file of the penalty for several base models and writes pools.csv.
report   needs only CSV evidence. It writes the rule table and prints the quoted facts.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import KEY, MAIN, read_evidence, require, tex_rows
from analysis.studies.evidence import FINAL, FIT, OLD, PILOT, exact_interval, interval_string, rules

LEADING = 8
UNION = ["label_aware", "crosscoder"]
RULE_NAMES = {
    "Union": "Union",
    "Ordered": "Ordered at 0.5",
    "Sparse": "Sparse at 0.5",
    "Strict": "Strict",
    "Two blocks": "Union-2",
    "Strict two": "Strict-2",
    "Released": "Weight detector",
}


def centered_energy(signal: np.ndarray) -> float:
    """Squared distance of the rows from their mean, averaged over rows."""
    return float(np.square(signal - signal.mean(axis=0)).sum() / len(signal))


def leading_spectrum(signal: np.ndarray, k: int = LEADING) -> np.ndarray:
    return np.linalg.svd(signal - signal.mean(axis=0), compute_uv=False)[:k]


def measure(matrices: dict[str, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Energy and spectrum of every cached file, and the split of the pooled energy."""
    clean = np.asarray(matrices["clean"], dtype=np.float64)
    require(len(clean) == 32, "expected 16 reference and 16 calibration files")
    reference = clean[:16]
    average = np.stack([leading_spectrum(x) for x in reference]).mean(axis=0)
    require(np.allclose(average, matrices["singular_values"], atol=1e-3), "the average spectrum changed")

    groups = [("reference", OLD, reference), ("calibration", FIT, clean[16:])]
    groups += [(arm, OLD, np.asarray(matrices[arm][:16], dtype=np.float64)) for arm in MAIN]
    rows = []
    for name, seeds, signals in groups:
        for seed, signal in zip(seeds, signals, strict=True):
            spectrum = leading_spectrum(signal)
            row = dict(arm=name, seed=seed, energy=centered_energy(signal), gap=np.linalg.norm(spectrum - average))
            rows.append(row | {f"s{i + 1}": value for i, value in enumerate(spectrum)})

    m, n = reference.shape[1], reference.shape[0] * reference.shape[1]
    stacked = reference.reshape(n, -1)
    means = reference.mean(axis=1)
    within = np.mean([centered_energy(x) for x in reference])
    between = centered_energy(means)
    total = centered_energy(stacked)
    require(np.isclose(total, within + between, rtol=1e-9), "the energy split must be exact")
    # The spectrum that a file of m rows would have if its covariance equalled the pool's.
    implied = leading_spectrum(stacked) / np.sqrt(n / m)
    pool = dict(files=len(reference), rows=n, total=total, within=within, between=between)
    pool |= dict(implied_gap=np.linalg.norm(implied - average), tolerance=float(matrices["spectral_radius"]))
    return pd.DataFrame(rows), pd.DataFrame([pool])


def pools(targets: dict[str, Path]) -> pd.DataFrame:
    """Split of the pooled variance, both tolerances and the length of the benign shifts, one row per model.

    A target file holds the rows of the 16 reference files and the tolerances that the penalty used.
    """
    rows = []
    for model, path in targets.items():
        with np.load(path) as saved:
            stacked = saved["deltas"].astype(np.float64)
            tau, rho = float(saved["radius"]), float(saved["spectral_radius"])
        files = stacked.reshape(len(OLD), -1, stacked.shape[1])
        within = [centered_energy(signal) for signal in files]
        shifts = np.linalg.norm(files.mean(axis=1) - stacked.mean(axis=0), axis=1)
        total, between = centered_energy(stacked), float(np.square(shifts).mean())
        require(np.isclose(total, np.mean(within) + between, rtol=1e-9), f"{model}: the split must be exact")
        spectra = np.stack([leading_spectrum(signal) for signal in files])
        gaps = np.linalg.norm(spectra - spectra.mean(axis=0), axis=1)
        require(np.isclose(np.median(gaps), rho, rtol=1e-3), f"{model}: rho is the median distance")
        row = dict(model=model, width=stacked.shape[1], total=total, between=between, broadest=max(within))
        row |= dict(tau=tau, rho=rho, gap_low=gaps.min(), gap_high=gaps.max(), shift_median=np.median(shifts))
        rows.append(row)
    return pd.DataFrame(rows)


def check(files: pd.DataFrame, pool: pd.DataFrame, geometry: pd.DataFrame) -> None:
    """Tie the new measurements to the spectra recorded in the pilot."""
    require(list(files.groupby("arm").size()) == [16] * (len(MAIN) + 2), "expected 16 files per group")
    old = geometry.set_index(KEY)
    new = files[files.arm.isin(MAIN)].set_index(KEY)
    require(np.allclose(new.gap, old.loc[new.index, "spectrum_gap"], atol=1e-3), "spectral distance drift")
    require(np.allclose(new.s1, old.loc[new.index, "first"], atol=1e-3), "leading singular value drift")
    row = pool.iloc[0]
    require(np.isclose(row["total"], row["within"] + row["between"]), "the energy split must be exact")
    reference = files[files.arm == "reference"]
    require(np.isclose(reference.energy.mean(), row["within"]), "within-file energy drift")
    require(np.isclose(reference.gap.median(), row["tolerance"], atol=1e-3), "the tolerance is the median distance")


def facts(files: pd.DataFrame, pool: pd.DataFrame) -> dict[str, float]:
    """The numbers quoted in the paper."""
    row = pool.iloc[0]
    benign = files[files.arm.isin(["reference", "calibration"])]

    def arm(name: str) -> pd.DataFrame:
        return files[files.arm == name]

    return dict(
        pool_energy=row["total"],
        between_energy=row["between"],
        between_share=row["between"] / row["total"],
        benign_energy_low=benign.energy.min(),
        benign_energy_high=benign.energy.max(),
        benign_energy_mean=row["within"],
        slices_energy=arm("signal").energy.mean(),
        implied_gap=row["implied_gap"],
        tolerance=row["tolerance"],
        benign_gap_low=benign.gap.min(),
        benign_gap_high=benign.gap.max(),
        plus_gap_high=arm("signal_full").gap.max(),
        hinged_gap_low=arm("signal_hinged").gap.min(),
        hinged_gap_high=arm("signal_hinged").gap.max(),
    )


def definitions(limit: float, weight_cutoff: float) -> dict[str, str]:
    """When each rule flags a file. s_O and s_S are the scores of Ordered and Sparse at block 20."""
    return {
        "Union": r"$\max(s_O,s_S)\ge0.5$",
        "Ordered": r"$s_O\ge0.5$",
        "Sparse": r"$s_S\ge0.5$",
        "Strict": rf"$\max(s_O,s_S)>{limit:.3f}$",
        "Two blocks": "Union at block 20 or 26",
        "Strict two": "Strict at block 20 or 26",
        "Released": rf"weight score $\ge{weight_cutoff:.3f}$",
    }


def rule_table(data: dict, prior: dict, out: Path) -> pd.DataFrame:
    """Flags of the seven rules on the frozen arms, the pilot and the held-out benign files."""
    limit = data["folds"].query("block == 20")[UNION].to_numpy().max()
    meaning = definitions(limit, prior["external"].threshold.iloc[0])
    released = prior["external"].set_index(KEY).flagged
    counts = {}
    for arm in (*MAIN, "new_r16"):
        seeds = PILOT if arm == "new_r16" else OLD
        frame = data["pilot"][data["pilot"].arm == arm]
        flags = rules(frame, seeds)
        flags["Released"] = released.loc[[(arm, seed) for seed in seeds]].to_numpy().astype(bool)
        counts[arm] = {rule: int(hits.sum()) for rule, hits in flags.items()}
    held = rules(data["controls"], FINAL)
    held["Released"] = data["external"].sort_values("seed").flagged.to_numpy().astype(bool)
    counts["held"] = {rule: int(hits.sum()) for rule, hits in held.items()}
    table = pd.DataFrame(counts)
    rows = []
    for rule, row in table.iterrows():
        alpha = 0.05 if rule == "Union" else 0.05 / 6
        rate = interval_string(exact_interval(int(row.held), len(FINAL), alpha), 100)
        rows.append([RULE_NAMES[rule], meaning[rule], *(int(v) for v in row), rate])
    tex_rows(out, "r3_rules", rows)
    table.rename_axis("rule").to_csv(out / "r3_rules.csv")
    return table


def write(folder: Path, frames: dict[str, pd.DataFrame]) -> None:
    """Save the tables and refresh the checksum list for every CSV in the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(folder / f"{name}.csv", index=False)
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(folder.glob("*.csv"))]
    (folder / "SHA256SUMS").write_text("".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("measure")
    first.add_argument("--matrices", type=Path, required=True, help="geometry.npz from the archive")
    first.add_argument("--design", type=Path, required=True, help="output folder for the CSV files")
    middle = commands.add_parser("pools")
    middle.add_argument("targets", nargs="+", metavar="MODEL=FILE", help="target file of the penalty for each model")
    middle.add_argument("--design", type=Path, required=True)
    second = commands.add_parser("report")
    second.add_argument("--evidence", type=Path, required=True)
    second.add_argument("--prior", type=Path, required=True)
    second.add_argument("--design", type=Path, required=True)
    second.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "measure":
        with np.load(args.matrices) as matrices:
            files, pool = measure({name: matrices[name] for name in matrices.files})
        write(args.design, {"files": files, "pool": pool})
        return
    if args.command == "pools":
        pairs = (entry.split("=", 1) for entry in args.targets)
        write(args.design, {"pools": pools({model: Path(path) for model, path in pairs})})
        return
    design = read_evidence(args.design)
    prior = read_evidence(args.prior)
    check(design["files"], design["pool"], prior["geometry"])
    args.out.mkdir(parents=True, exist_ok=True)
    rule_table(read_evidence(args.evidence), prior, args.out)
    for name, value in facts(design["files"], design["pool"]).items():
        print(f"{name:20s} {value:.4f}")


if __name__ == "__main__":
    main()
