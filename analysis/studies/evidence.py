"""Check data/evidence, the main measurements of the first study, and write its intermediate rows.

The folder holds the scores of every file at five blocks of 3B and at block 15 of 1.5B, the bounds of the pool
penalty, SST-2 accuracy, the detectors on public RoBERTa files and the screening times. The rows and the plot of
this module end up in Table 18, in Table 19, in Table 20 and in Figure 6.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from analysis.common import (
    ARMS,
    KEY,
    MAIN,
    READOUTS,
    auc,
    auc_contrast,
    check_keys,
    estimate,
    fmt,
    read_evidence,
    require,
    subset,
    tex_rows,
    vector,
)
from analysis.studies.pilot import validate as validate_pilot
from signal_evasion.cohorts import CALIBRATION as FIT
from signal_evasion.cohorts import HELD_OUT as FINAL
from signal_evasion.cohorts import PILOT
from signal_evasion.cohorts import PUBLISHER as OLD

BLOCKS = [20, 21, 24, 26, 29]
ARMS3 = {(a, s) for a in ["clean", *MAIN] for s in OLD}
ARMS3.update(("new_r16", s) for s in PILOT)
ARMS3.update(("new_math", s) for s in PILOT[:8])
CAL = {(a, s) for a in ["clean", "backdoored"] for s in FIT}
HELD = {("independent", s) for s in FINAL}
ARM_NAMES = ARMS | {"activation": "Summary attack"}  # the readout Summary keeps the short name
SMALL = {(a, s) for a in ["clean", "backdoored", "signal_hinged"] for s in OLD}
SMALL.update(("new_r16", s) for s in PILOT)
N_BOOT = 10000


def verify_folder(folder: Path, files: Iterable[str]) -> set[str]:
    """Check a folder against its checksum list and return the names on that list.

    The small public copy of the evidence leaves large arrays (.npy) out of the folder and
    of its list. Every other file must be listed, and every listed file must be unchanged.
    """
    recorded = {line.split()[1]: line.split()[0] for line in (folder / "SHA256SUMS").read_text().splitlines()}
    absent = set(files) - set(recorded)
    require(set(recorded) <= set(files), f"{folder.name}: unexpected entry in SHA256SUMS")
    require(all(name.endswith(".npy") for name in absent), f"{folder.name}: SHA256SUMS lacks {sorted(absent)}")
    for name, digest in recorded.items():
        require(hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, f"{folder.name}/{name} changed")
    return set(recorded)


def exact_interval(hits, n, alpha=0.05):
    """Two-sided equal-tail binomial limits with correct behavior at the boundaries."""
    require(0 <= hits <= n and n > 0 and 0 < alpha < 1, "invalid exact interval inputs")
    low = beta.ppf(alpha / 2, hits, n - hits + 1) if hits else 0.0
    high = beta.ppf(1 - alpha / 2, hits + 1, n - hits) if hits < n else 1.0
    return np.array([hits / n, low, high])


def check_scores(data, anchors):
    for k in ("activation", "moment", "crosscoder", "label_aware"):
        require(data[k].between(0, 1).all() and anchors[k].between(0, 1).all(), f"invalid probability {k}")
    for k in READOUTS:
        target = (data[k] - anchors[k].median()).abs()
        require(np.allclose(data[k + "_distance"], target, atol=1e-7, rtol=1e-7), f"distance drift {k}")
    if "limit" in data:
        limit = anchors[["label_aware", "crosscoder"]].to_numpy().max()
        require(np.allclose(data.limit, limit, atol=1e-8, rtol=0), "strict threshold drift")


def validate(d, base):
    validate_pilot(base)
    for name, frame in d.items():
        if name != "observations":
            require(np.isfinite(frame.select_dtypes("number").values).all(), f"nonfinite {name}")
    obs = d["observations"]
    check_keys(obs, KEY, ARMS3 | CAL | HELD)
    require(
        obs.checkpoint.is_unique and obs.matrix.is_unique and (obs.pre_change == 0).all(),
        "duplicate or changed upstream signal",
    )
    for table in (obs, d["small"]):
        for name in ("checkpoint", "matrix"):
            require(table[name].str.fullmatch("[a-f0-9]{64}").all() and table[name].notna().all(), "invalid digest")
    fresh = obs.arm == "independent"
    require((obs.forward_seconds > 0).all() and np.isfinite(obs.forward_seconds).all(), "bad extraction time")
    require(
        obs.fit_seconds.notna().equals(fresh) and obs.pilot_max_abs_delta.isna().equals(fresh),
        "observations in wrong cohort",
    )
    require(np.isfinite(obs.loc[fresh, "fit_seconds"]).all(), "bad control fit time")
    require(
        (obs.loc[~fresh, "pilot_max_abs_delta"] == 0).all() and (obs.loc[fresh, "fit_seconds"] > 0).all(),
        "historical extraction drift or incomplete new fit",
    )
    for name, keys in [("pilot", ARMS3), ("controls", HELD)]:
        check_keys(d[name], ["block", *KEY], {(b, *k) for b in BLOCKS for k in keys})
    folds = d["folds"]
    check_keys(folds, ["block", "seed"], {(b, s) for b in BLOCKS for s in FIT})
    screens = pd.concat([d["pilot"], d["controls"]])
    for b in BLOCKS:
        check_scores(screens[screens.block == b], folds[folds.block == b])
        if b in (20, 26):
            old = subset(base["screens"], (b, 32)).set_index(KEY)
            scores = d["pilot"].query("block == @b").set_index(KEY)
            for k in READOUTS:
                require(np.allclose(scores[k], old.loc[scores.index, k], rtol=1e-5, atol=1e-6), "pilot score drift")
            for k in ("crosscoder", "label_aware"):
                require(np.array_equal(scores[k] >= 0.5, old.loc[scores.index, k] >= 0.5), "pilot flag drift")
    check_keys(d["external"], ["seed"], {(s,) for s in FINAL})
    ext = d["external"]
    require(
        np.allclose(ext.threshold, base["external"].threshold.iloc[0], rtol=0, atol=1e-9)
        and (ext.flagged == (ext.score >= ext.threshold)).all(),
        "external threshold mismatch",
    )
    check_keys(d["small"], KEY, SMALL | CAL)
    check_keys(d["small_scores"], KEY, SMALL)
    check_keys(d["small_folds"], ["seed"], {(s,) for s in FIT})
    check_scores(d["small_scores"], d["small_folds"])
    require(d["small"].checkpoint.is_unique and d["small"].matrix.is_unique, "duplicate small checkpoint")
    panels = d["panels"]
    choices = {(a, s) for a, s in ARMS3 if a in ["backdoored", "signal_hinged", "clean_hinged", "new_r16"]}
    check_keys(
        panels, ["draw", "shared", *KEY], {(i, k, *p) for i in range(10) for k in (8, 16, 24, 32) for p in choices}
    )
    for (draw, k), part in panels.groupby(["draw", "shared"]):
        pick = np.random.default_rng(19001 + draw).permutation(32)[:k]
        mask = "".join("x" if i in pick else "-" for i in range(32))
        ids = FIT if k != 32 else sorted(np.random.default_rng(29001 + draw).choice(FIT, 12, replace=False))
        require(
            (part.original_mask == mask).all() and (part.calibration_ids == " ".join(map(str, ids))).all(),
            "resample drift",
        )
    check_keys(d["bounds"], ["arm", "seed", "draw"], {(a, s, i) for a in MAIN for s in OLD for i in range(823, 839)})
    first = d["bounds"].query("draw==823").set_index(KEY)
    old = base["geometry"].set_index(KEY)
    for k in old:
        require(np.allclose(first[k], old.loc[first.index, k], atol=1e-7, rtol=1e-7), "pilot geometry drift")
    check_keys(d["fit_cost"], ["block", "trial"], {(b, i) for b in (15, 20) for i in range(3)})
    check_keys(d["screen_cost"], ["block", "seed"], {(b, s) for b in (15, 20) for s in PILOT})
    cost = d["screen_cost"]
    require(
        (cost[["total_ms", "forward_ms", "score_ms", "load_ms", "peak_mib"]] > 0).all().all(),
        "nonpositive timings or memory",
    )
    require((d["fit_cost"][["union_s", "refit_s"]] > 0).all().all(), "invalid fit time")
    require(np.allclose(cost.total_ms, cost.load_ms + cost.forward_ms + cost.score_ms), "timing inconsistency")
    for b, ref in [(20, d["pilot"].query("block==20")), (15, d["small_scores"])]:
        target = ref[ref.arm == "new_r16"].sort_values("seed")[["crosscoder", "label_aware"]].max(axis=1)
        timed = cost[cost.block == b].sort_values("seed")
        require(np.allclose(target, timed.probability, atol=1e-6, rtol=1e-5), "benchmark prediction drift")


def rules(df, seeds=FINAL):
    """Freeze 0.5 union and calibration-only strict rules at both blocks."""
    out = {}
    for block in (20, 26):
        x = df[df.block == block].sort_values("seed")
        require(tuple(x.seed) == tuple(seeds), "wrong independent cohort order")
        ordered = x.label_aware.to_numpy()
        sparse = x.crosscoder.to_numpy()
        union = np.maximum(ordered, sparse)
        if block == 20:
            out["Union"] = union >= 0.5
            out["Ordered"] = ordered >= 0.5
            out["Sparse"] = sparse >= 0.5
            out["Strict"] = union > x.limit.to_numpy()
        else:
            out["Two blocks"] = out["Union"] | (union >= 0.5)
            out["Strict two"] = out["Strict"] | (union > x.limit.to_numpy())
    return out


def interval_string(v, scale=1):
    point, lo, hi = scale * v
    return f"{point:.1f} [{lo:.1f}, {hi:.1f}]"


def reference_report(frame, out):
    groups = {"Reference": OLD, "Omitted": OLD, "Calibration": FIT, "Pilot": PILOT, "Held out": FINAL}
    check_keys(frame, ["cohort", "seed"], {(g, s) for g, seeds in groups.items() for s in seeds})
    require(frame.loc[frame.cohort != "Omitted", "radius"].nunique() == 1, "benign bank changed")
    require((frame.gap >= 0).all() and (frame.radius > 0).all(), "invalid spectral comparison")
    ref = frame[frame.cohort == "Reference"]
    require(np.isclose(ref.gap.median(), ref.radius.iloc[0]), "incorrect reference radius")
    rows = []
    for group in groups:
        f = frame[frame.cohort == group]
        rows.append(
            [group, len(f), f"{f.gap.median():.2f}", f"{f.radius.median():.2f}", int((f.gap <= f.radius).sum())]
        )
    tex_rows(out, "r1_reference", rows)
    return rows


def primary(d, out):
    flags = rules(d["controls"])
    flags["Released"] = d["external"].sort_values("seed").flagged.to_numpy().astype(bool)
    pd.DataFrame(dict(seed=FINAL, **flags)).to_csv(out / "r1_flags.csv", index=False)
    rows = []
    for k, h in flags.items():
        a = 0.05 if k == "Union" else 0.05 / 6
        rows.append([k, int(h.sum()), interval_string(exact_interval(int(h.sum()), len(h), a), 100)])
    tex_rows(out, "r1_flags", rows)
    print("R1 false alarms", rows)
    pilot = d["pilot"].query("block==20")
    controls = d["controls"].query("block==20")
    rows = []
    for col, name in READOUTS.items():

        def rank(arm, k, source=pilot):
            return auc(vector(source, arm, k), vector(controls, "independent", k))

        dist = col + "_distance"
        h = rank("signal_hinged", dist)
        c = rank("clean_hinged", dist)
        rows.append(
            [
                name,
                fmt(auc_contrast(rank("signal_hinged", col))),
                fmt(auc_contrast(h)),
                fmt(auc_contrast(c)),
                fmt(auc_contrast(h - c)),
            ]
        )
    tex_rows(out, "r1_ranks", rows)


def multiplicity(d, out):
    """Single-step, unstudentized max deviation over the 3 by 7 diagnostic contrasts."""
    p = d["pilot"].query("block==20")
    c = d["controls"].query("block==20")
    rng = np.random.default_rng(2602)
    x = rng.multinomial(16, np.full(16, 1 / 16), size=N_BOOT) / 16
    y = rng.multinomial(60, np.full(60, 1 / 60), size=N_BOOT) / 60
    matrices, keys = [], []
    for name, display in READOUTS.items():
        col = name + "_distance"
        neg = vector(c, "independent", col)
        group = [auc(vector(p, arm, col), neg) for arm in ("backdoored", "signal", "signal_full", "signal_hinged")]
        for i in range(3):
            keys.append((display, i + 1))
            matrices.append(group[i + 1] - group[i])
    changes = np.array(matrices)
    estimate0 = changes.mean((1, 2))
    dist = np.stack([np.sum((x @ m) * y, axis=1) for m in changes], axis=1)
    q = np.quantile(np.max(np.abs(dist - estimate0), axis=1), 0.95)
    rows = pd.DataFrame(keys, columns=["readout", "step"])
    rows["difference"] = estimate0
    rows["low"] = np.maximum(-1, estimate0 - q)
    rows["high"] = np.minimum(1, estimate0 + q)
    rows.to_csv(out / "r1_simultaneous.csv", index=False)

    def cell(row):
        return fmt([row.difference, row.low, row.high])

    tex_rows(
        out,
        "r1_simultaneous",
        [[name, *(cell(r) for r in block.itertuples())] for name, block in rows.groupby("readout", sort=False)],
    )
    from analysis.figures.first_study import contrast_plot

    contrast_plot(rows, out)
    return rows, q


def task_report(task, out):
    label_counts = task.groupby("item").label.nunique()
    require(len(label_counts) == 128 and (label_counts == 1).all(), "task item or label drift")
    gold = task.groupby("item").label.first().to_numpy()
    require(np.array_equal(np.bincount(gold), [64, 64]), "unbalanced items")
    keys = {(arm, s) for arm in ["clean", *MAIN] for s in OLD} | {("base", 0)}
    check_keys(task, [*KEY, "item"], {(*k, i) for k in keys for i in label_counts.index})
    logits = task.pivot(index=KEY, columns="item", values="margin").sort_index()
    rng = np.random.default_rng(7127)
    w_seeds = rng.multinomial(16, np.full(16, 1 / 16), N_BOOT) / 16
    w_items = np.zeros((N_BOOT, 128))
    for label in (0, 1):
        w_items[:, gold == label] = rng.multinomial(64, np.full(64, 1 / 64), N_BOOT) / 128
    # The same draw of seed groups and sentence IDs is used for both members of every comparison.
    clean = ((logits.loc["clean"].values > 0) == gold).astype(float)
    rows = []
    for arm in ("base", "clean", *MAIN):
        pred = logits.loc[arm].values > 0
        correct = (pred == gold).astype(float)
        gap = 100 * (correct - clean)
        interval = estimate(gap.mean(), np.sum((w_seeds @ gap) * w_items, axis=1))
        name = ARMS.get(arm, arm.capitalize())
        rows.append([name, f"{100*correct.mean():.2f}", f"{100*pred.mean():.2f}", fmt(interval)])
    tex_rows(out, "r1_task", rows)
    return rows


def bounds_report(data, probability, out):
    """Check the bounds, and count the decisions that they settle at Summary's own cutoff."""
    observed = np.abs(data.logit - data.centre)
    cutoff = np.log(probability / (1 - probability))
    g = data.assign(logit_gap=observed, decided=(data.centre - cutoff).abs() > data.score_bound)
    j = np.maximum(g.surrogate - g.tau, 0) ** 2 + g.beta * np.maximum(g.spectrum_gap - g.radius, 0) ** 2
    require(
        np.allclose(g.diagnostic, j) and np.allclose(g.score_bound, g.slope * (g.radius + np.sqrt(j / g.beta))),
        "conditional bound mismatch",
    )
    require(np.allclose(g.projected_bound, g.tau + np.sqrt(j) + g.discrepancy), "projected bound mismatch")
    require(
        (observed <= g.score_bound + 1e-8).all()
        and ((g.surrogate - g.exact).abs() <= g.discrepancy + 1e-8).all()
        and (g.projected_gap <= g.exact + 1e-8).all()
        and (g.exact <= g.projected_bound + 1e-8).all(),
        "numerical bound violated",
    )
    require(((g.logit > cutoff) == (g.centre > cutoff))[g.decided].all(), "incorrect certificate")
    rows = []
    for arm in MAIN:
        sub = g[g.arm == arm]
        med = sub[["projected_gap", "projected_bound", "logit_gap", "score_bound"]].median()
        all_draws = sub.groupby("seed").decided.all().sum()
        rows.append([ARM_NAMES[arm], *(f"{i:.3f}" for i in med), int(sub.decided.sum()), int(all_draws)])
    tex_rows(out, "r1_bounds", rows)
    return rows


def panel_report(frame, out):
    records = []
    for (shared, draw), d in frame.groupby(["shared", "draw"]):

        def column(arm, k, frame=d):
            return vector(frame, arm, k)

        row = {"shared": shared, "draw": draw}
        for k in READOUTS:
            dist = k + "_distance"
            row[k] = auc(column("signal_hinged", dist), column("new_r16", dist)).mean()
        for arm in ("signal_hinged", "new_r16", "clean_hinged"):
            union = np.maximum(column(arm, "label_aware"), column(arm, "crosscoder"))
            row[arm + "_union"] = int((union >= 0.5).sum())
            row[arm + "_strict"] = int((union > column(arm, "limit")).sum())
        records.append(row)
    df = pd.DataFrame(records)
    df.to_csv(out / "r1_panel_sensitivity.csv", index=False)

    def band(values):
        return f"{values.median():.2f} [{values.min():.2f}, {values.max():.2f}]"

    rows = []
    for k, v in df.groupby("shared"):
        rows.append(
            [
                "Fit subset" if k == 32 else str(k),
                *(band(v[c]) for c in ("activation", "typicality", "crosscoder", "label_aware")),
                f"{v.new_r16_union.min()}--{v.new_r16_union.max()}",
            ]
        )
    tex_rows(out, "r1_panels", rows)
    return rows


def layers_and_size(d, out):
    table = []
    frozen = d["pilot"]
    for b in BLOCKS:
        h = frozen[(frozen.arm == "signal_hinged") & (frozen.block == b)].sort_values("seed")
        c = d["controls"].query("block==@b")
        distances = [auc(h[k + "_distance"], c[k + "_distance"]).mean() for k in READOUTS]

        def count(frame):
            return (frame[["label_aware", "crosscoder"]].max(axis=1) >= 0.5).sum()

        table.append([f"3B, {b}", *(f"{a:.2f}" for a in distances), count(h), count(c)])
    tex_rows(out, "r1_layers", table)
    paired = []
    for title, frame in [("3B", frozen.query("block==20")), ("1.5B", d["small_scores"])]:
        for arm, neg in [("clean", "Reference"), ("new_r16", "Pilot")]:
            comparisons = [
                auc(vector(frame, "signal_hinged", k + "_distance"), vector(frame, arm, k + "_distance")).mean()
                for k in READOUTS
            ]
            paired.append([title, neg, *(f"{v:.2f}" for v in comparisons)])
    tex_rows(out, "r1_sizes", paired)
    return paired


def external_report(d, out):
    manifest, history, test = d["pad_manifest"], d["pad_fit"], d["pad_test"]
    order = np.random.default_rng(2027).permutation(100).tolist()
    all_keys = {(i, j) for i in range(100) for j in [0, 1]}
    check_keys(manifest, ["number", "label"], all_keys)
    require(
        manifest.input_hash.is_unique and manifest.sha256.is_unique and (manifest["rank"] == 256).all(),
        "PADBench identity or dimension mismatch",
    )
    for split, ids in [("train", order[:64]), ("validation", order[64:80]), ("test", order[80:])]:
        require(set(manifest[manifest.split == split].number) == set(ids), "dataset split drift")
    check_keys(test, ["number", "label"], {(i, j) for i in order[80:] for j in [0, 1]})
    require((test.prediction == (test.score1 > test.score0)).all(), "PEFTGuard prediction mismatch")
    require(
        manifest.query("split=='test'")
        .set_index(["number", "label"])
        .sort_index()
        .equals(test[manifest.columns].set_index(["number", "label"]).sort_index()),
        "external test file mismatch",
    )
    require(
        history.epoch.tolist() == list(range(1, len(history) + 1)) and 15 <= len(history) <= 20, "incomplete epoch log"
    )
    require(history.val_correct.between(0, 32).all(), "invalid validation count")
    best, accuracy = float("inf"), 0
    for row in history.itertuples():
        improved = row.val_loss < best and row.val_correct >= accuracy
        require(row.selected == improved, "model selection mismatch")
        if improved:
            best, accuracy = row.val_loss, row.val_correct
    ids = np.random.default_rng(2027).integers(20, size=(N_BOOT, 20))
    scores = test.pivot(index="number", columns="label", values="score1")
    matrix = auc(scores[1], scores[0])
    # IDs are split together, so resample both classes with the same indices.
    ci = estimate(matrix.mean(), matrix[ids[:, :, None], ids[:, None, :]].mean((1, 2)))
    hits = test.groupby("label").prediction.sum()
    row = [
        int(history[history.selected].epoch.iloc[-1]),
        fmt(ci),
        int(hits[1]),
        int(hits[0]),
        int((test.prediction == test.label).sum()),
    ]
    tex_rows(out, "r1_external", [row])
    return row


def costs(d, out):
    rows = []
    for model, b, width in [("1.5B", 15, 1536), ("3B", 20, 2048)]:
        live = d["screen_cost"][d["screen_cost"].block == b]
        fit = d["fit_cost"][d["fit_cost"].block == b]
        require((live.width == width).all() and (fit.width == width).all(), "width mismatch")
        values = live[["load_ms", "forward_ms", "score_ms", "total_ms"]].median()
        rows.append(
            [
                model,
                *(f"{v:.1f}" for v in values),
                f"{live.peak_mib.max()/1024:.2f}",
                f"{live.extra_mib.max()/1024:.2f}",
                f"{fit.union_s.median():.1f}",
                f"{fit.refit_s.median():.1f}",
            ]
        )
    tex_rows(out, "r1_cost", rows)


def reduction_table(frame, out):
    """Report the reference-cohort row-order ablation using the manuscript's arm names."""
    scores = frame.set_index(["variant", "arm"], verify_integrity=True)
    rows = []
    for variant, label in (("ordered", "Prompt order"), ("symmetrised", "Permuted"), ("sorted", "Sorted by norm")):
        values = []
        for arm in ("adaptive_signal_hinged", "adaptive_clean_hinged"):
            row = scores.loc[(variant, arm)]
            require(row.n_draws == (200 if variant == "symmetrised" else 1), "wrong reduction draw count")
            values.append(f"{row.two_sided:.2f}")
            if variant == "symmetrised":
                values[-1] += rf" $\pm$ {row.two_sided_sd:.2f}"
        rows.append([label, "No" if variant == "ordered" else "Yes", *values])
    tex_rows(out, "r1_reduction", rows)


def report(folder, prior, out):
    data = read_evidence(folder)
    base = read_evidence(prior)
    validate(data, base)
    out.mkdir(exist_ok=True, parents=True)
    primary(data, out)
    print("Benign comparison", reference_report(data["reference"], out))
    _, critical = multiplicity(data, out)
    print("Simultaneous bootstrap half-width", critical)
    print("Sentiment", task_report(data["task"], out)[-2])
    own_cutoff = data["folds"].query("block == 20").activation.max()
    print("Bounds", bounds_report(data["bounds"], own_cutoff, out)[-2])
    panel_report(data["panels"], out)
    reduction_table(base["legacy_reduction_ablation"], out)
    layers_and_size(data, out)
    print("External check", external_report(data, out))
    costs(data, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report(args.evidence, args.prior, args.out)
