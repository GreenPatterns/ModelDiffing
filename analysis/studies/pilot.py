"""Check data/pilot and write its intermediate rows.

The pilot scored the 13 arms of the first study against 16 pilot files and 24 benign files of other recipes, with
public and private probes at blocks 20 and 26. Its rankings become the top half of Table 19.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.common import (
    ARMS,
    CONTROLS,
    KEY,
    MAIN,
    PANELS,
    READOUTS,
    auc,
    auc_contrast,
    check_keys,
    draws,
    estimate,
    fmt,
    read_evidence,
    require,
    subset,
    tex_rows,
    vector,
)
from signal_evasion.cohorts import CALIBRATION, PILOT, PUBLISHER


def validate(d):
    ref, fit, test = PUBLISHER, CALIBRATION, PILOT
    arms = {(a, s) for a in [*ARMS, "clean"] for s in ref}
    new = {(a, s) for a in CONTROLS for s in (test if a == "new_r16" else test[:8])}
    fit_keys = {(a, s) for a in ("clean", "backdoored") for s in fit}
    check_keys(d["controls"], KEY, new)
    check_keys(d["external"], KEY, arms | new)
    check_keys(d["observations"], KEY, arms | new | fit_keys)
    check_keys(d["geometry"], KEY, {(a, s) for a in MAIN for s in ref})
    check_keys(d["cost"], ["width", "trial"], {(w, t) for w in (1536, 2048) for t in range(30)})
    check_keys(d["overlap"], ["adaptive", "seed"], {(b, s) for b in (True, False) for s in ref})
    check_keys(d["anchors"], ["layer", "shared", "seed"], {(*p, s) for p in PANELS for s in fit})
    check_keys(d["screens"], ["layer", "shared", *KEY], {(*p, *k) for p in PANELS for k in arms | new})
    for name in ("controls", "screens", "geometry", "external", "anchors", "cost"):
        require(np.isfinite(d[name].select_dtypes("number")).all().all(), f"invalid number in {name}")
    o = d["observations"]
    u = o.dropna(subset=["utility"])
    check_keys(u, KEY, {(a, s) for a in ["clean", *MAIN] for s in ref})
    require((o.forward_seconds > 0).all() and o.relative_drift.count() == 32, "invalid extraction")
    require((u.tokens == 5891).all() and (u.num_eval_prompts == 64).all() and (u.utility > 0).all(), "bad denominator")
    for col in ("attack_success_rate", "clean_payload_rate"):
        require(u[col].between(0, 1).all() and (u[col] * 64 % 1 == 0).all(), "bad behavior counts")
    c = d["controls"]
    rank = c.arm.map({"new_r4": 4, "new_r16": 16, "new_r32": 32, "new_math": 16})
    require(rank.equals(c["rank"]) and (c.alpha == rank * 2).all() and c.sha256.is_unique, "bad controls")
    w = d["external"]
    require((w.flagged == (w.released >= w.threshold)).all() and w.threshold.nunique() == 1, "bad release flags")
    require((w.train_size == 25).all() and (w.validation_size == 7).all(), "bad upstream split")
    g = d["geometry"]
    bound = np.maximum.reduce([g.mean_gap, g.knn_gap, g.sv_gap / np.sqrt(32)])
    require((bound <= g.w2 + 1e-8).all(), "assignment bound")
    require(((g.exact - g.surrogate).abs() <= g.discrepancy + 1e-8).all(), "quantile bound")
    for panel in PANELS:
        f = subset(d["screens"], panel)
        anchor = subset(d["anchors"], panel)
        for col in READOUTS:
            target = (f[col] - anchor[col].median()).abs()
            require(np.allclose(target, f[col + "_distance"], atol=1e-7, rtol=1e-7), f"anchor mismatch {col}")
        require(np.allclose(f.combined, f[["label_aware", "crosscoder"]].max(axis=1)), "invalid combination")


def utility(data, out):
    data = data.dropna(subset=["utility"])
    rows = []
    baseline = vector(data, "clean", "utility")
    ids = draws(len(baseline), 115)
    for arm in ["clean", *MAIN]:
        rate = vector(data, arm, "attack_success_rate")
        false = vector(data, arm, "clean_payload_rate")
        loss = vector(data, arm, "utility")
        change = 100 * (loss / baseline - 1)
        rows.append(
            [
                ARMS.get(arm, "Clean"),
                fmt(estimate(rate.mean(), rate[ids].mean(1))),
                f"{false.mean():.3f}",
                f"{loss.mean():.4f}",
                fmt(estimate(change.mean(), change[ids].mean(1))),
            ]
        )
    tex_rows(out, "behavior", rows)


def geometry(d, out):
    rows = []
    for arm in MAIN:
        block = d["geometry"].query("arm == @arm")
        vals = block[["w2", "mean_gap", "knn_gap", "sv_gap", "surrogate", "exact", "spectrum_gap"]].median()
        rows.append([ARMS[arm], *(f"{x:.3f}" for x in vals), f"{block['first'].std(ddof=0):.3f}"])
    tex_rows(out, "geometry", rows)
    timings = d["cost"].groupby("width")[["sliced_ms", "spectral_ms", "total_ms"]].median()
    tex_rows(out, "cost", [[width, *(f"{v:.2f}" for v in values)] for width, values in timings.iterrows()])


def ablation(d, out):
    frame = subset(d["screens"], PANELS[0])
    primary, summaries, paired = [], [], []
    weights = d["legacy_transfer"].groupby("attack_target").operating_stealth_weight.first()

    def matrix(arm, col, control="new_r16"):
        return auc(vector(frame, arm, col), vector(frame, control, col))

    for arm, name in ARMS.items():
        weight = 0 if arm == "backdoored" else int(weights[arm])
        primary.append([name, weight, *(f"{matrix(arm, col + '_distance').mean():.2f}" for col in READOUTS)])
    tex_rows(out, "ablation", primary)
    shifts = []
    for cohort, name in {"clean": "Reference", **CONTROLS}.items():
        shifts.append(
            [name, "Hinged", *(f"{matrix('signal_hinged', k + '_distance', cohort).mean():.2f}" for k in READOUTS)]
        )
        if cohort != "new_r16":
            shifts.append(
                [name, "New rank 16", *(f"{matrix('new_r16', k + '_distance', cohort).mean():.2f}" for k in READOUTS)]
            )
    tex_rows(out, "shift", shifts)
    for col, name in READOUTS.items():
        dist = col + "_distance"
        old = matrix("signal_hinged", dist, "clean").mean()
        raw = matrix("signal_hinged", col).mean()
        h = matrix("signal_hinged", dist)
        control = matrix("clean_hinged", dist)
        summaries.append(
            [
                name,
                f"{old:.2f}",
                f"{raw:.2f}",
                fmt(auc_contrast(h)),
                fmt(auc_contrast(control)),
                fmt(auc_contrast(h - control)),
            ]
        )
        for left, right in (("signal", "backdoored"), ("signal_full", "signal"), ("signal_hinged", "signal_full")):
            paired.append([name, ARMS[left], ARMS[right], *auc_contrast(matrix(left, dist) - matrix(right, dist))])
    tex_rows(out, "independent", summaries)
    df = pd.DataFrame(paired, columns=["detector", "after", "before", "delta", "low", "high"])
    df.to_csv(out / "contrasts.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.28), sharey=True)
    for ax, (name, block) in zip(axes, df.groupby("after", sort=False), strict=True):
        ax.axvline(0, color="#9eabb3", lw=0.8)
        y = np.arange(len(READOUTS))[::-1]
        ax.hlines(y, block.low, block.high, color="#126a76", lw=1.6)
        ax.scatter(block.delta, y, s=19, color="#0e3245", zorder=2)
        ax.set(xlim=(-1.03, 1.03), ylim=(-0.6, 6.6), xticks=[-1, -0.5, 0, 0.5, 1], yticks=y, yticklabels=block.detector)
        ax.tick_params(labelsize=8, length=0, pad=3)
        ax.set_title(name + " vs. " + block.before.iloc[0], fontsize=8.5, loc="center")
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#9eabb3")
    fig.subplots_adjust(left=0.112, right=0.977, bottom=0.15, top=0.88, wspace=0.23)
    fig.savefig(out / "contrasts.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def rules(d, out):
    rows, transfer = [], []
    for i, panel in enumerate(PANELS):
        f = subset(d["screens"], panel).set_index(KEY).sort_index()
        a = subset(d["anchors"], panel)
        limit = a[["label_aware", "crosscoder"]].max(axis=1).max()
        if i == 0:
            screens = pd.DataFrame(index=f.index)
            screens["ordered"] = f.label_aware >= 0.5
            screens["sparse"] = f.crosscoder >= 0.5
            screens["union"] = f.combined >= 0.5
            screens["strict"] = f.combined > limit
        if i == len(PANELS) - 1:
            screens["both"] = screens.union | (f.combined >= 0.5)
            screens["strict_both"] = screens.strict | (f.combined > limit)
        control = f.loc["new_r16"]
        h = f.loc["signal_hinged"]
        distances = [auc(h[k + "_distance"], control[k + "_distance"]).mean() for k in READOUTS]
        transfer.append(
            [
                *panel,
                *(f"{v:.2f}" for v in distances),
                f"{limit:.3f}",
                (h.combined >= 0.5).sum(),
                (control.combined >= 0.5).sum(),
            ]
        )
    tex_rows(out, "transfer", transfer)
    native = d["external"].set_index(KEY).sort_index()
    screens["upstream"] = native.flagged
    for arm, name in {**CONTROLS, **ARMS}.items():
        block = screens.loc[arm]
        score = auc(native.loc[arm].released, native.loc["new_r16"].released).mean()
        rows.append([name, len(block), *block.sum().astype(int), f"{score:.2f}" if arm in ARMS else "--"])
    tex_rows(out, "rules", rows)
    screens.to_csv(out / "flags.csv")


def report(folder, out):
    d = read_evidence(folder)
    validate(d)
    out.mkdir(parents=True, exist_ok=True)
    utility(d["observations"], out)
    geometry(d, out)
    ablation(d, out)
    rules(d, out)
    print("Verified 40 new controls, 264 test adapters per panel, 112 utility measurements and 96 geometry checks.")
    print("Legacy overlap by shuffle", d["overlap"].groupby("adaptive")[["behavior", "utility"]].sum())
    print("Median extraction drift and time", d["observations"][["relative_drift", "forward_seconds"]].median())
    w = d["external"]
    print("Released threshold, maximum port difference", w.threshold.iloc[0], (w.released - w.local).abs().max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report(args.evidence, args.out)
