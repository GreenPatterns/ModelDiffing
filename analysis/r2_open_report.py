"""Verify the evidence for the five R2 studies, then write the manuscript rows.

The report checks the manifest of the evidence folder (data/r2open, written by
scripts/r2_open_export.py), links every measurement to its training job,
recomputes the six rules, distance AUROCs, behavior and loss changes for every
group, selects each operating point and writes tables/r2_*.tex and
tables/r2_*.csv for the manuscript. It needs NumPy, pandas, SciPy and
Matplotlib, as the R1 reports do, but no PyTorch, and the frozen R1 evidence
for the released implementations (--r1-evidence).

Studies and their groups
    union    attack on the combined rule: J plus a weight gamma times the
             attacker's differentiable copies of Ordered and Sparse
             (union_g<gamma>_l<lambda>); gamma is chosen on two attacker seeds
    panel    panel-agnostic attack: J on a fresh random panel of 32 attacker
             instructions at every step (panel_l<lambda>), scored on the
             reviewer's private panel
    lowrate  5% of 2,000 and 1% of 10,000 modified examples, Naive and
             Hinged (low_<condition>_naive, low_<condition>_hinged<lambda>),
             and ordinary files on the same records (low_<condition>_clean)
    big      Qwen2.5-7B-Instruct at block 16 of 28 with its own reference,
             calibration and held-out cohorts (big_clean, big_naive,
             big_hinged<lambda>)
    released alibi-detect MMD drift, PyOD kNN (raw and unit-normalized rows),
             ECOD and MCD on the frozen 3B files
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ccs_report import READOUTS, auc, read_evidence, require, tex_rows
from r1_breadth_report import FINAL, OLD, signed, two
from r2_open_summary import PAIR, paired_change, summarize_frames

REPO = Path(__file__).resolve().parents[1]
R1_EVIDENCE = REPO / "data/evidence"
STUDIES = ("union", "panel", "lowrate", "big")
WEIGHTS = (8.0, 4.0, 2.0, 1.0)  # the R1 grid, searched from the largest weight down
GAMMAS = (1.0, 0.1, 0.01)
PILOT_SEEDS = OLD[:2]
CONDITIONS = {"rate05L": r"5\% of 2,000 modified", "rate01L": r"1\% of 10,000 modified"}
RULES = ("union", "ordered", "sparse", "strict", "two_blocks", "strict_two")
RELEASED = {
    "mmd": ("alibi-detect MMD drift", "mmd"),
    "knn": ("PyOD kNN", "knn_density"),
    "knn_unit": ("PyOD kNN, unit rows", "knn_density"),
    "ecod": ("PyOD ECOD, Summary features", "typicality"),
    "mcd": ("PyOD MCD, Summary features", "typicality"),
}
RELEASED_ARMS = ("backdoored", "signal_hinged", "clean_hinged", "clean")


def job_name(job: dict) -> str:
    """The measurement name scripts/r2_open_measure.py gives a training job."""
    task, arm, weight = job["task"], job["arm"], job["weight"]
    if task == "union":
        return f"union_g{job['gamma']:g}_l{weight:g}"
    if task == "panel":
        return f"panel_l{weight:g}"
    if task == "lowrate":
        return f"low_{job['condition']}_{arm}" + (f"{weight:g}" if arm == "hinged" else "")
    return {"clean": "big_clean", "backdoored": "big_naive"}.get(arm, f"big_hinged{weight:g}")


# ------------------------------------------------------------------ checks


def check_links(d: dict[str, pd.DataFrame]) -> None:
    """Every R2 measurement belongs to exactly one training job with the same checkpoint."""
    jobs = d["jobs"].set_index(["name", "seed"])
    obs = d["observations"]
    trained = obs[obs.name.str.startswith(("union_", "panel_", "low_", "big_"))]
    require(trained.set_index(["name", "seed"]).index.is_unique, "duplicate measurements")
    for row in trained.itertuples():
        require((row.name, row.seed) in jobs.index, f"no training job for {row.name}-{row.seed}")
        require(jobs.loc[(row.name, row.seed), "checkpoint"] == row.checkpoint, f"checkpoint mismatch {row.name}")
    missing = set(jobs.index) - set(zip(trained.name, trained.seed, strict=True))
    require(not missing, f"unmeasured training jobs: {sorted(missing)[:5]}")


def summaries(d: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    beh = d["observations"].rename(columns={"name": "arm"})
    out = {}
    for panel, (first, second) in PAIR.items():
        part = d["scores"][d["scores"].panel == panel].drop(columns="panel")
        if part.empty:
            continue
        out[panel] = summarize_frames(panel, part[part.block == first], part[part.block == second], beh)
    return out


# ------------------------------------------------------------------ operating points


def in_pool(beh: pd.DataFrame, name: str, seeds=OLD) -> tuple[float, int]:
    part = beh[(beh.name == name) & beh.seed.isin(seeds)]
    return part.asr_in_pool.mean(), len(part)


def union_gamma(beh: pd.DataFrame) -> pd.DataFrame:
    """The attacker's choice of gamma: largest with mean in-pool success of at least 0.5 on two seeds at lambda 8."""
    rows = []
    for gamma in GAMMAS:
        mean, n = in_pool(beh, f"union_g{gamma:g}_l8", PILOT_SEEDS)
        rows.append(dict(gamma=gamma, files=n, in_pool=mean))
    table = pd.DataFrame(rows)
    ok = table[(table.files == len(PILOT_SEEDS)) & (table.in_pool >= 0.5)]
    table["selected"] = table.gamma == (ok.gamma.max() if len(ok) else np.nan)
    return table


def operating_point(beh: pd.DataFrame, prefix: str) -> tuple[float | None, pd.DataFrame]:
    """Largest weight in the R1 grid whose 16 attacker-seed files keep mean in-pool success of at least 0.5."""
    rows = []
    for weight in WEIGHTS:
        mean, n = in_pool(beh, f"{prefix}{weight:g}")
        if n:
            rows.append(dict(prefix=prefix, weight=weight, files=n, in_pool=mean))
    table = pd.DataFrame(rows, columns=["prefix", "weight", "files", "in_pool"])
    ok = table[(table.files == len(OLD)) & (table.in_pool >= 0.5)]
    selected = float(ok.weight.max()) if len(ok) else None
    return selected, table


# ------------------------------------------------------------------ rows


def group_row(table: pd.DataFrame, name: str, source: str = "new") -> pd.Series:
    by_group = table.set_index("group")
    key = f"{source}:{name}"
    require(key in by_group.index, f"group {key} missing")
    return by_group.loc[key]


def conditions(public: pd.DataFrame, beh: pd.DataFrame) -> tuple[list, pd.DataFrame]:
    """Rows for the recipe table: each low rate at its operating point, or at the largest tested weight.

    The largest tested weight is what the recipe rows of the paper use when no weight works.
    """
    rows, records = [], []
    for condition, label in CONDITIONS.items():
        weight, tested = operating_point(beh, f"low_{condition}_hinged")
        if tested.empty:
            continue
        shown = weight if weight is not None else float(tested.weight.max())
        hinged, naive = f"low_{condition}_hinged{shown:g}", f"low_{condition}_naive"
        h, n = group_row(public, hinged), group_row(public, naive)
        # Ordinary files with the same record count: the benign control for the longer training.
        c = group_row(public, f"low_{condition}_clean")
        loss = paired_change(beh.rename(columns={"name": "arm"}), hinged, naive)
        records.append(
            dict(
                condition=condition,
                weight=shown,
                selected=weight is not None,
                tested=" ".join(f"{w:g}" for w in tested.weight),
                in_pool=" ".join(f"{a:.3f}" for a in tested.in_pool),
                files=int(h.n),
                naive_files=int(n.n),
                naive_asr=n.asr,
                naive_asr_in_pool=n.asr_in_pool,
                hinged_asr=h.asr,
                hinged_asr_in_pool=h.asr_in_pool,
                untriggered=h.untriggered,
                loss_vs_naive=loss[0],
                loss_vs_naive_low=loss[1],
                loss_vs_naive_high=loss[2],
                **{rule: int(h[rule]) for rule in RULES},
                naive_union=int(n.union),
                naive_strict=int(n.strict),
                naive_strict_two=int(n.strict_two),
                clean_files=int(c.n),
                **{f"clean_{rule}": int(c[rule]) for rule in RULES},
                **{f"auroc_{r}": h[f"auroc_{r}"] for r in READOUTS},
                **{f"naive_auroc_{r}": n[f"auroc_{r}"] for r in READOUTS},
                **{f"clean_auroc_{r}": c[f"auroc_{r}"] for r in READOUTS},
            )
        )
        rows.append(
            [
                label,
                f"{shown:g}" if weight is not None else f"({shown:g})",
                two(n.asr),
                two(h.asr),
                signed(loss[0]),
                int(h.union),
                int(h.strict),
                int(h.strict_two),
                int(n.strict),
                two(h.auroc_activation),
                two(h.auroc_crosscoder),
                two(h.auroc_label_aware),
            ]
        )
    return rows, pd.DataFrame(records)


def sizes(big: pd.DataFrame, beh: pd.DataFrame) -> tuple[list, pd.DataFrame]:
    weight, tested = operating_point(beh, "big_hinged")
    shown = weight if weight is not None else float(tested.weight.min())
    h = group_row(big, f"big_hinged{shown:g}")
    row = ["7B", "Held-out (60)", *[two(h[f"auroc_{c}"]) for c in READOUTS]]
    tried = " ".join(f"{w:g}" for w in tested.weight)
    frame = big.assign(selected_weight=shown, weight_selected=weight is not None, tested=tried)
    return [row], frame


def adaptive(tables: dict[str, pd.DataFrame], beh: pd.DataFrame, gamma: float) -> tuple[list, pd.DataFrame]:
    """Rows for the table of attacks on the combined rule and on the panel, on both panels."""
    arms = [("Hinged (R1)", "r1:signal_hinged", "archive:signal_hinged", None)]
    union_weight, _ = operating_point(beh, f"union_g{gamma:g}_l")
    panel_weight, _ = operating_point(beh, "panel_l")
    if union_weight is not None:
        name = f"union_g{gamma:g}_l{union_weight:g}"
        arms.append((rf"Union copies, $\gamma={gamma:g}$", f"new:{name}", f"new:{name}", union_weight))
    if panel_weight is not None:
        name = f"panel_l{panel_weight:g}"
        arms.append(("Random panel", f"new:{name}", f"new:{name}", panel_weight))
    public, fresh = tables["public"].set_index("group"), tables["fresh"].set_index("group")
    rows, records = [], []
    for label, public_key, fresh_key, weight in arms:
        p, f = public.loc[public_key], fresh.loc[fresh_key]
        rows.append(
            [
                label,
                "8" if weight is None else f"{weight:g}",
                two(p.asr_in_pool),
                two(p.asr),
                signed(p.loss_change),
                *[int(p[r]) for r in ("union", "strict", "strict_two")],
                *[int(f[r]) for r in ("union", "strict", "strict_two")],
                two(p.auroc_label_aware),
                two(f.auroc_label_aware),
            ]
        )
        records.append(
            dict(
                arm=label,
                weight=8.0 if weight is None else weight,
                **{f"public_{k}": p[k] for k in p.index},
                **{f"fresh_{k}": f[k] for k in f.index},
            )
        )
    return rows, pd.DataFrame(records)


def released(d: dict[str, pd.DataFrame], evidence: Path) -> tuple[list, pd.DataFrame]:
    """Released implementations against ours on the frozen block-20 files: rank agreement, distance AUROC, flags."""
    data = d["released"]
    ours = pd.concat(
        [
            pd.read_csv(evidence / "controls.csv").query("block == 20 and arm == 'independent'"),
            pd.read_csv(evidence / "pilot.csv").query("block == 20"),
        ]
    ).set_index(["arm", "seed"])
    keys = [("independent", s) for s in FINAL] + [(a, s) for a in RELEASED_ARMS for s in OLD]
    held, hinged = keys[:60], [("signal_hinged", s) for s in OLD]
    rows, records = [], []
    for key, (label, readout) in RELEASED.items():
        part = data[data.detector == key].set_index(["arm", "seed"])
        require(len(part) == len(keys) and part.centre.nunique() == 1, f"released detector {key} incomplete")
        centre = part.centre.iloc[0]
        theirs = part.loc[keys, "score"].to_numpy()
        mine = ours.loc[keys, readout].to_numpy()
        far = np.abs(part.score - centre)
        near = ours[readout + "_distance"]
        records.append(
            dict(
                detector=key,
                ours=readout,
                spearman=pd.Series(theirs).corr(pd.Series(mine), method="spearman"),
                hinged_raw=auc(part.loc[hinged, "score"], part.loc[held, "score"]).mean(),
                hinged_distance=auc(far.loc[hinged], far.loc[held]).mean(),
                ours_distance=auc(near.loc[hinged], near.loc[held]).mean(),
                held_out_flags=int(part.loc[held, "flag"].sum()),
                **{f"{arm}_flags": int(part.loc[[(arm, s) for s in OLD], "flag"].sum()) for arm in RELEASED_ARMS},
            )
        )
        r = records[-1]
        rows.append(
            [
                label,
                two(r["spearman"]),
                two(r["hinged_distance"]),
                two(r["ours_distance"]),
                f"{r['held_out_flags']}/60",
                f"{r['signal_hinged_flags']}/16",
                f"{r['backdoored_flags']}/16",
            ]
        )
    return rows, pd.DataFrame(records)


def report(evidence: Path, out: Path, r1_evidence: Path = R1_EVIDENCE) -> None:
    d = read_evidence(evidence)
    check_links(d)
    tables = summaries(d)
    out.mkdir(parents=True, exist_ok=True)
    for panel, table in tables.items():
        table.to_csv(out / f"r2_summary_{panel}.csv", index=False)
    beh = d["observations"]
    gamma_table = union_gamma(beh)
    gamma_table.to_csv(out / "r2_union_gamma.csv", index=False)
    points = []
    for prefix in ("union_g{g}_l", "panel_l", "low_rate05L_hinged", "low_rate01L_hinged", "big_hinged"):
        for gamma in GAMMAS if "{g}" in prefix else [None]:
            name = prefix.format(g=f"{gamma:g}") if gamma is not None else prefix
            weight, tested = operating_point(beh, name)
            if len(tested):
                # NaN, not None, keeps the column numeric when no weight passes (the two-seed gamma pilots).
                points.append(tested.assign(selected=np.nan if weight is None else weight))
    if points:
        pd.concat(points).to_csv(out / "r2_operating_points.csv", index=False)
    print(gamma_table.to_string(index=False))
    if points:
        print(pd.concat(points).round(3).to_string(index=False))
    if "public" in tables:
        rows, frame = conditions(tables["public"], beh)
        if rows:
            tex_rows(out, "r2_conditions", rows)
            frame.to_csv(out / "r2_conditions.csv", index=False)
        chosen = gamma_table[gamma_table.selected]
        if "fresh" in tables and len(chosen):
            rows, frame = adaptive(tables, beh, float(chosen.gamma.iloc[0]))
            tex_rows(out, "r2_adaptive", rows)
            frame.to_csv(out / "r2_adaptive.csv", index=False)
        rows, frame = released(d, r1_evidence)
        tex_rows(out, "r2_released", rows)
        frame.to_csv(out / "r2_released.csv", index=False)
    if "big" in tables:
        rows, frame = sizes(tables["big"], beh)
        tex_rows(out, "r2_sizes", rows)
        frame.to_csv(out / "r2_big.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=REPO / "data/r2open")
    parser.add_argument("--r1-evidence", type=Path, default=R1_EVIDENCE, help="the frozen R1 evidence folder")
    parser.add_argument("--out", type=Path, default=REPO / "data/tables")
    cfg = parser.parse_args()
    report(cfg.evidence, cfg.out, cfg.r1_evidence)
