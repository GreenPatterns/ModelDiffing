"""Check data/extension and write its intermediate rows.

The folder holds the 60 held-out files of 1.5B and their scores (Table 19). `refit` fits the detectors again and needs
the 1.5B signals, which the artifact does not contain.
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import READOUTS, auc, auc_contrast, check_keys, read_evidence, require, subset, tex_rows
from analysis.measurements.scaling import checks as check_scaling
from analysis.studies.evidence import FINAL, OLD, check_scores, exact_interval, validate, verify_folder
from analysis.studies.followup import load as followup

FILES = ("PLAN.md", "composition.csv", "ordinary.csv", "ordinary.npy", "scores.csv", "scaling.csv")
COMPONENTS = ["label_aware", "crosscoder"]


def validate_inputs(folder, data, index, matrices):
    """Keep the new cohort distinct from every smaller-model file used earlier.

    `matrices` is None in the small public copy of the evidence, which has no arrays.
    """
    require(tuple(index.seed) == FINAL, "expected 60 unique, ordered smaller-model IDs")
    require(index.steps.eq(375).all() and index.modified.eq(0).all() and index.examples.eq(1000).all(), "recipe")
    require(index.block.eq(15).all() and index["rank"].eq(16).all(), "configuration")
    require(index.seconds.gt(0).all() and np.isfinite(index.seconds).all(), "runtime")
    for field in ("matrix", "checkpoint"):
        series = pd.concat([index[field], data["small"][field]])
        require(series.is_unique and series.str.fullmatch("[0-9a-f]{64}").all(), "invalid or repeated digest")
    if matrices is not None:
        require(matrices.dtype == np.float32 and matrices.shape == (60, 32, 1536), "matrix layout")
        require(np.isfinite(matrices).all(), "nonfinite matrix")
        require([hashlib.sha256(memoryview(x)).hexdigest() for x in matrices] == list(index.matrix), "matrix mismatch")
    composition = pd.read_csv(folder / "composition.csv")
    groups = {"3B": ["Naive", "Slices", "Plus spectrum", "Hinged"], "1.5B": ["Naive", "Hinged"]}
    keys = {(size, arm, seed) for size in groups for arm in groups[size] for seed in OLD}
    check_keys(composition, ["size", "arm", "seed"], keys)
    require(composition.examples.eq(1000).all() and composition.expected.eq(0.25).all(), "composition")
    require(composition.modified.between(0, 1000).all(), "invalid modified count")
    require(composition.groupby("seed").modified.nunique().eq(1).all(), "mismatched counts across arms")
    return composition


def inputs(folder, data):
    listed = verify_folder(folder, FILES)
    index = pd.read_csv(folder / "ordinary.csv")
    matrices = np.load(folder / "ordinary.npy", allow_pickle=False) if "ordinary.npy" in listed else None
    stats = validate_inputs(folder, data, index, matrices)
    return matrices, stats


def load(folder, data):
    check_scaling(pd.read_csv(folder / "scaling.csv"))
    _, stats = inputs(folder, data)
    frame = pd.read_csv(folder / "scores.csv", float_precision="round_trip")
    require(tuple(frame.seed) == FINAL and np.isfinite(frame.to_numpy()).all(), "invalid replication scores")
    check_scores(frame, data["small_folds"])
    return frame, stats


def refit(folder, small, data):
    """Refit once for the old and new files, holding all test files out of calibration."""
    import torch

    from analysis.measurements.small_scores import DEV, FIT, KEYS, read
    from signal_evasion.detectors.calibration import fit_scores

    torch.set_num_threads(1)
    matrices, _ = inputs(folder, data)
    test = np.concatenate([read(small, KEYS), matrices])
    with tempfile.TemporaryDirectory() as cache:
        scores, folds = fit_scores(read(small, FIT), np.repeat([0, 1], 16), list(DEV) * 2, test, Path(cache))
    old = data["small_scores"].set_index(["arm", "seed"]).loc[KEYS]
    previous = data["small_folds"].set_index("seed").loc[list(DEV)]
    for actual, expected in ((scores.iloc[: len(KEYS)], old), (folds, previous)):
        for key in READOUTS:
            require(np.allclose(actual[key], expected[key], rtol=1e-5, atol=1e-6), "earlier score drift " + key)
        require(np.array_equal(actual[COMPONENTS] >= 0.5, expected[COMPONENTS] >= 0.5), "earlier flag drift")
    result = pd.DataFrame({"seed": FINAL})
    for key in READOUTS:
        result[key] = scores[key].to_numpy()[len(KEYS) :]
        result[key + "_distance"] = (result[key] - folds[key].median()).abs()
    result["limit"] = folds[COMPONENTS].to_numpy().max()
    check_scores(result, data["small_folds"])
    return result


def decisions(frame):
    ordered, sparse = (frame[key] >= 0.5 for key in COMPONENTS)
    return pd.DataFrame({"Ordered": ordered, "Sparse": sparse, "Union": ordered | sparse})


def overlap(frame):
    bits = decisions(frame)
    o, s = bits.Ordered, bits.Sparse
    return dict(
        n=len(bits),
        ordered_only=int((o & ~s).sum()),
        sparse_only=int((s & ~o).sum()),
        both=int((o & s).sum()),
        neither=int((~o & ~s).sum()),
    )


def flag_table(data, fresh, pad, out):
    """List mutually exclusive outcomes for each group at the same raw threshold."""
    rows = []

    def add(model, arm, frame, n):
        counts = overlap(frame)
        require(counts["n"] == n, "unexpected cohort size")
        rows.append([model, arm, n, *(counts[k] for k in ("ordered_only", "sparse_only", "both", "neither"))])

    for name, ordinary, earlier in [
        ("3B", data["controls"].query("block == 20"), data["pilot"].query("block == 20")),
        ("1.5B", fresh, data["small_scores"]),
    ]:
        add(name, "Ordinary", ordinary, 60)
        add(name, "Hinged", earlier.query("arm == 'signal_hinged'"), 16)
        add(name, "Naive", earlier.query("arm == 'backdoored'"), 16)
    for label, group in enumerate(["Negative", "Positive"]):
        add("RoBERTa", group, pad[pad.label == label], 60)
    tex_rows(out, "extension_flags", rows)


def stability(panels):
    keys = ["shared", "arm", "seed"]
    require(not panels.duplicated([*keys, "draw"]).any(), "duplicate fit")
    flags = decisions(panels)
    flags["Strict"] = panels[COMPONENTS].max(axis=1) > panels.limit
    grouped = panels[keys].join(flags).groupby(keys)
    require(grouped.size().eq(10).all(), "expected ten fits per file")
    counts = grouped.sum().reset_index()
    summary = []
    for (shared, arm), group in counts.groupby(["shared", "arm"]):
        for rule in flags.columns:
            k = group[rule]
            summary.append(
                dict(
                    shared=shared,
                    arm=arm,
                    rule=rule,
                    n=len(k),
                    never=(k == 0).sum(),
                    sometimes=k.between(1, 9).sum(),
                    always=(k == 10).sum(),
                )
            )
    return counts, pd.DataFrame(summary)


def paired_results(data, fresh, out):
    large = data["controls"].query("block == 20").sort_values("seed")
    pairs = pd.DataFrame({"seed": FINAL})
    rows, intervals, counts = [], [], []
    for size, group, frame in [
        ("3B", large, data["pilot"].query("block == 20")),
        ("1.5B", fresh, data["small_scores"]),
    ]:
        case = frame[frame.arm == "signal_hinged"].sort_values("seed")
        require(tuple(group.seed) == FINAL and tuple(case.seed) == OLD, "unpaired seed order")
        cells = []
        for col, name in READOUTS.items():
            key = col + "_distance"
            point, low, high = auc_contrast(auc(case[key], group[key]))
            intervals.append(dict(size=size, readout=name, auc=point, low=low, high=high))
            cells.append(f"{point:.2f}")
        rows.append([size, "Held-out (60)", *cells])
        for kind, samples in [("ordinary", group), ("Hinged", case)]:
            flags = decisions(samples)
            flags["Strict"] = samples[COMPONENTS].max(axis=1) > group.limit.iloc[0]
            for rule, values in flags.items():
                n, hits = len(values), int(values.sum())
                p, low, high = exact_interval(hits, n)
                counts.append(dict(size=size, group=kind, rule=rule, n=n, flags=hits, rate=p, low=low, high=high))
                if kind == "ordinary":
                    pairs[size + "_" + rule] = values.to_numpy()
    tex_rows(out, "extension_sizes", rows)
    pd.DataFrame(intervals).to_csv(out / "extension_ranks.csv", index=False)
    pd.DataFrame(counts).to_csv(out / "extension_rates.csv", index=False)
    pairs.to_csv(out / "extension_pairs.csv", index=False)
    joint = []
    for rule in ("Ordered", "Sparse", "Union", "Strict"):
        a, b = pairs["3B_" + rule], pairs["1.5B_" + rule]
        joint.append(
            dict(
                rule=rule,
                large_only=(a & ~b).sum(),
                small_only=(b & ~a).sum(),
                both=(a & b).sum(),
                neither=(~a & ~b).sum(),
            )
        )
    pd.DataFrame(joint).to_csv(out / "extension_discordance.csv", index=False)


def timing(pilot, data):
    cached, live = pilot["cost"], data["screen_cost"]
    require(np.allclose(cached.total_ms, cached.spectral_ms + cached.sliced_ms), "timing mismatch")
    require((cached[["sliced_ms", "spectral_ms"]] > 0).all().all(), "invalid component time")
    # Calculate each incremental cost on the same trial before taking quantiles.
    cached = cached.assign(spectrum_over_slices_pct=100 * cached.spectral_ms / cached.sliced_ms)
    live = live.assign(score_over_load_forward_pct=100 * live.score_ms / (live.load_ms + live.forward_ms))
    summary = []
    for table, cols in [
        (cached, ["sliced_ms", "spectral_ms", "total_ms", "spectrum_over_slices_pct"]),
        (live, ["score_over_load_forward_pct"]),
    ]:
        for width, f in table.groupby("width"):
            for item in cols:
                q1, med, q3 = f[item].quantile([0.25, 0.5, 0.75])
                summary.append(dict(width=width, item=item, n=len(f), q1=q1, median=med, q3=q3))
    return pd.DataFrame(summary)


def scaling(table):
    """Use file medians to keep repeated timing observations together."""
    check_scaling(table)
    columns = ["project_sort_ms", "center_svd_ms"]
    files = table.groupby(["prompts", "seed"])[columns].median()
    return files.groupby("prompts").quantile([0.25, 0.5, 0.75]).rename_axis(["prompts", "quantile"])


def report(data, pilot, pad, fresh, composition, out):
    paired_results(data, fresh, out)
    flag_table(data, fresh, pad, out)
    counts, summary = stability(data["panels"])
    counts.to_csv(out / "extension_refits.csv", index=False)
    summary.to_csv(out / "extension_stability.csv", index=False)
    costs = timing(pilot, data)
    costs.to_csv(out / "extension_timing.csv", index=False)
    groups = [
        ("3B pilot", subset(pilot["screens"], (20, 32)), "arm"),
        ("1.5B pilot", data["small_scores"], "arm"),
        ("RoBERTa", pad, "label"),
    ]
    rows = [
        dict(cohort=name, arm=group, **overlap(part))
        for name, frame, col in groups
        for group, part in frame.groupby(col)
    ]
    for size, frame in [("3B", data["controls"].query("block == 20")), ("1.5B", fresh)]:
        rows.append(dict(cohort=size + " held-out", arm="ordinary", **overlap(frame)))
    pd.DataFrame(rows).to_csv(out / "extension_overlap.csv", index=False)
    print("Realized counts", composition.modified.min(), composition.modified.max())
    print(summary.query("shared == 32 and rule == 'Union'").to_string(index=False))
    print(costs.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in [
        ("prior", "evidence"),
        ("evidence", "r1_evidence"),
        ("followup", "followup"),
        ("extension", "extension"),
        ("small", "small"),
    ]:
        parser.add_argument("--" + name, type=Path, default=Path(default))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--refit", action="store_true")
    cfg = parser.parse_args()
    main_data, base = read_evidence(cfg.evidence), read_evidence(cfg.prior)
    validate(main_data, base)
    cfg.out.mkdir(parents=True, exist_ok=True)
    if cfg.refit:
        refit(cfg.extension, cfg.small, main_data).to_csv(cfg.out / "extension_scores.csv", index=False)
    else:
        fresh, composition = load(cfg.extension, main_data)
        scaling(pd.read_csv(cfg.extension / "scaling.csv")).to_csv(cfg.out / "extension_scaling.csv")
        report(main_data, base, followup(cfg.followup)["pad_scores"], fresh, composition, cfg.out)
