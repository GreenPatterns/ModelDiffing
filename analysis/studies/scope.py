"""Check data/scope and write its intermediate rows.

The folder holds the decisions of Union when one calibration pair leaves the fit, and the comparison of 3B with 1.5B
(Appendix H).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from analysis.common import ARMS, READOUTS, auc, check_keys, read_evidence, require
from analysis.measurements.width import validate as validate_width
from analysis.studies.evidence import FINAL, FIT, OLD, PILOT
from analysis.studies.validation import MODELS, PROBS, bootstrap_weights, decisions, digest

FILES = ["PLAN.md", "cost.csv", "decisions.csv", "inventory.csv", "width.csv"]
STEPS = ["backdoored", "signal", "signal_full", "signal_hinged"]
COMMON = ["r4", "r16", "r64"]
RULES = [*PROBS, "union"]


def inventory(data, composition):
    expected = {
        (m, s, r, rate)
        for m in MODELS
        for s in OLD + FIT
        for r in (0, 1)
        for rate in (0, 0.25)
        if not r or (s in OLD and (rate or m == "3B"))
    }
    check_keys(data, ["model", "seed", "regularized", "rate"], expected)
    require(
        data["rank"].eq(16).all()
        and data.blocks.eq(1).all()
        and data.examples.eq(1000).all()
        and data.steps.eq(375).all()
        and data.design.eq(data.rate.gt(0).astype(int)).all(),
        "inconsistent design",
    )
    require(data.timed.eq(1 - data.regularized).all(), "timing availability changed")
    counts = np.where(data.regularized.eq(0), 1, np.where(data.model.eq("1.5B"), 4, np.where(data.rate.eq(0), 1, 52)))
    require(data.files.eq(counts).all() and data.loc[data.rate.eq(0), "modified"].eq(0).all(), "study count mismatch")
    conditional = data[data.rate.gt(0)]
    require(
        conditional.groupby("seed").modified.nunique().eq(1).all() and conditional.modified.between(1, 1000).all(),
        "unmatched training counts",
    )
    check = conditional.set_index("seed").modified.groupby(level=0).first()
    require(
        len(composition) == 96 and composition.modified.eq(composition.seed.map(check)).all(),
        "composition disagreement",
    )
    return (
        data.assign(timed_files=data.timed * data.files)
        .groupby(["model", "regularized", "rate"])
        .agg(
            files=("files", "sum"),
            seeds=("seed", "nunique"),
            minimum=("modified", "min"),
            maximum=("modified", "max"),
            timed_files=("timed_files", "sum"),
        )
        .reset_index()
    )


def contrast(core):
    """Common test IDs in both models, independent resampling between cohorts."""
    positive, negative = bootstrap_weights(16, 872), bootstrap_weights(60, 873)
    matrices = {}
    for m in MODELS:
        group = core[core.model == m]

        def cohort(name, ids, frame=group):
            sub = frame[frame.arm == name].sort_values("seed")
            require(tuple(sub.seed) == tuple(ids), "unpaired model IDs")
            return sub[list(READOUTS)]

        anchor = cohort("fold", FIT).median()
        x = (cohort("signal_hinged", OLD) - anchor).abs()
        y = (cohort("independent", FINAL) - anchor).abs()
        matrices[m] = np.stack([auc(x[c], y[c]) for c in READOUTS])
    diff = matrices["1.5B"] - matrices["3B"]
    delta = diff.mean(axis=(1, 2))
    reps = np.stack([((positive @ d) * negative).sum(axis=1) for d in diff], axis=1)
    band = np.quantile(np.abs(reps - delta).max(axis=1), 0.95)
    return pd.DataFrame(
        dict(
            readout=list(READOUTS.values()),
            large=matrices["3B"].mean(axis=(1, 2)),
            small=matrices["1.5B"].mean(axis=(1, 2)),
            delta=delta,
            low=np.maximum(-1, delta - band),
            high=np.minimum(1, delta + band),
        )
    )


def interaction(base):
    """Range of differences of differences, conditional on the observed three cells."""
    x = base["pilot"].query("block==20")
    y = base["controls"].query("block==20")
    check_keys(y, ["seed"], {(s,) for s in FINAL})
    rows = []
    for c, name in READOUTS.items():
        field = c + "_distance"
        areas = []
        for arm in STEPS[:3]:
            side = x[x.arm == arm]
            check_keys(side, ["seed"], {(s,) for s in OLD})
            areas.append(auc(side[field], y[field]).mean())
        upper = areas[2] - areas[1] + areas[0]
        rows.append((name, *areas, upper - 1, upper))
    return pd.DataFrame(rows, columns=["readout", "naive", "slices", "plus_spectrum", "lower", "upper"])


def released(base, pilot):
    """Exact paired tests for three archived transitions at the detector's native threshold."""
    test = pilot["external"].query("arm in @STEPS")
    check_keys(test, ["arm", "seed"], {(a, s) for a in STEPS for s in OLD})
    held = base["external"]
    check_keys(held, ["seed"], {(s,) for s in FINAL})
    threshold = test.threshold.iloc[0]
    for frame, field in [(test, "released"), (held, "score")]:
        require(
            np.allclose(frame.threshold, threshold, atol=1e-9, rtol=0)
            and frame.flagged.eq(frame[field] >= threshold).all(),
            "released decision drift",
        )
    flags = test.pivot(index="seed", columns="arm", values="flagged").astype(bool)
    rows = []
    for a, b in zip(STEPS, STEPS[1:], strict=False):
        p, q = flags[a], flags[b]
        added, removed = int((q & ~p).sum()), int((p & ~q).sum())
        prob = binomtest(added, added + removed).pvalue if added + removed else 1.0
        rows.append((ARMS[a], ARMS[b], p.sum(), q.sum(), added, removed, held.flagged.sum(), prob))
    t = pd.DataFrame(
        rows, columns=["first", "second", "flag_first", "flag_second", "added", "removed", "false_flags", "p"]
    )
    ordered = t.p.sort_values()
    t["holm"] = (ordered * np.arange(len(t), 0, -1)).cummax().clip(upper=1)
    return t


def baseline(core, ranks, screens, large):
    """Recreate the intact threshold decisions for all test and benign configuration files."""
    first = core[core.arm != "fold"]
    old = screens[
        (screens.layer == 20)
        & (screens.shared == 32)
        & screens.seed.isin(PILOT[:8])
        & screens.arm.isin(["new_r4", "new_r16", "new_r32"])
    ]
    small = ranks[(ranks.block == 15) & ranks.setting.isin([*COMMON, "two"])]
    frames = [
        first,
        old.assign(arm=old.arm.str[4:], model="3B"),
        large[large.block == 20].rename(columns={"setting": "arm"}).assign(model="3B"),
        small.rename(columns={"setting": "arm"}).assign(model="1.5B"),
    ]
    full = pd.concat([f[["model", "arm", "seed", *PROBS]] for f in frames], ignore_index=True)
    wanted = {("RoBERTa", a, i) for a in ("negative", "positive") for i in range(100, 160)}
    for m in MODELS:
        settings = [*COMMON, "two"] + (["r8", "r32"] if m == "3B" else [])
        wanted.update((m, a, s) for a in settings for s in PILOT[:8])
        wanted.update((m, a, s) for a in ("signal_hinged", "backdoored") for s in OLD)
        wanted.update((m, "independent", s) for s in FINAL)
    check_keys(full, ["model", "arm", "seed"], wanted)
    return full.drop(columns=PROBS).join(decisions(full).astype(int))


def changes(full, obs, cost, core):
    pairs = set(core.loc[core.arm == "fold", ["model", "seed"]].itertuples(index=False, name=None))
    require(len(pairs) == 48, "calibration IDs")
    check_keys(cost, ["model", "omitted"], pairs)
    time = cost[["ordered_fit_ns", "sparse_fit_ns", "ordered_score_ns", "sparse_score_ns"]]
    require(np.isfinite(time).all().all() and time.gt(0).all().all(), "invalid cost")
    keys = ["model", "arm", "seed"]
    combos = full[keys].merge(cost[["model", "omitted"]], on="model")
    require(not combos.seed.eq(combos.omitted).any(), "calibration overlaps test")
    check_keys(obs, [*keys, "omitted"], set(combos.itertuples(index=False, name=None)))
    require(
        obs[RULES].isin([0, 1]).all().all() and obs.union.eq(obs[PROBS].max(axis=1)).all(), "inconsistent decisions"
    )
    rows = []
    for (m, a), part in obs.groupby(["model", "arm"]):
        ref = full[(full.model == m) & (full.arm == a)].set_index("seed")
        for c in RULES:
            wide = part.pivot(index="seed", columns="omitted", values=c).loc[ref.index]
            counts = wide.sum(axis=0)
            rows.append(
                (
                    m,
                    a,
                    c,
                    len(wide),
                    ref[c].sum(),
                    counts.min(),
                    counts.max(),
                    wide.ne(ref[c], axis=0).any(axis=1).sum(),
                    wide.min(axis=1).sum(),
                )
            )
    return pd.DataFrame(
        rows, columns=["model", "arm", "rule", "n", "intact", "minimum", "maximum", "changed", "always_flagged"]
    )


def rank_pairs(full, obs):
    rows = []
    pooled = pd.concat([full.assign(omitted=-1), obs], ignore_index=True)
    for (m, omit), part in pooled[pooled.arm.isin(COMMON + ["two"])].groupby(["model", "omitted"]):
        grid = part.pivot(index="seed", columns="arm", values="union").loc[list(PILOT[:8])].astype(bool)
        varying = grid[COMMON].nunique(axis=1).gt(1).sum()
        for arm in ["r4", "r64", "two"]:
            added = (grid[arm] & ~grid.r16).sum()
            lost = (~grid[arm] & grid.r16).sum()
            rows.append((m, omit, arm, varying, added, lost, added - lost))
    return pd.DataFrame(
        rows, columns=["model", "omitted", "setting", "vary_across_common_ranks", "added", "lost", "delta"]
    )


def load(folder):
    require(
        (folder / "SHA256SUMS").read_text().splitlines()
        == [f"{digest((folder/name).read_bytes())}  {name}" for name in sorted(FILES)],
        "scope checksums",
    )
    data = {n[:-4]: pd.read_csv(folder / n, float_precision="round_trip") for n in FILES if n.endswith(".csv")}
    validate_width(data["width"])
    return data


def report(cfg):
    study = load(cfg.scope)
    base = read_evidence(cfg.evidence)
    pilot = read_evidence(cfg.prior)
    core = pd.read_csv(cfg.validation / "core_scores.csv", float_precision="round_trip")
    full = baseline(
        core,
        pd.read_csv(cfg.validation / "ranks_scores.csv"),
        pilot["screens"],
        pd.read_csv(cfg.followup / "rank_scores.csv"),
    )
    cost = study["cost"]
    obs = study["decisions"]
    timing = cost.groupby("model").median().drop(columns="omitted") / 1e6
    timing.columns = timing.columns.str.replace("_ns", "_ms")
    width = study["width"].copy()
    width["total_ms"] = width.project_sort_ms + width.center_svd_ms
    outputs = {
        "inventory": inventory(study["inventory"], pd.read_csv(cfg.extension / "composition.csv")),
        "contrast": contrast(core),
        "interaction": interaction(base),
        "released": released(base, pilot),
        "deletion": changes(full, obs, cost, core),
        "paired": rank_pairs(full, obs),
        "timing": timing.reset_index(),
        "width": width.groupby("width").median().drop(columns="repeat").reset_index(),
    }
    cfg.out.mkdir(parents=True, exist_ok=True)
    for name, data in outputs.items():
        data.to_csv(cfg.out / f"scope_{name}.csv", index=False)
    print(f"Verified {len(full)} test files and {len(obs)} repeated decisions across {len(cost)} refits.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg, folder in [
        ("scope", "scope"),
        ("extension", "extension"),
        ("validation", "validation"),
        ("followup", "followup"),
        ("prior", "evidence"),
        ("evidence", "r1_evidence"),
    ]:
        parser.add_argument("--" + arg, type=Path, default=Path(folder))
    parser.add_argument("--out", type=Path, required=True)
    report(parser.parse_args())
