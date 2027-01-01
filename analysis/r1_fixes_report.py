"""Export and verify the evidence on training time and on interventions after loading.

export  Copy compact per-file results from a run directory into an evidence
        folder (data/fixes) and write its SHA256SUMS. Adapters and activation
        matrices stay in the run directory.
report  Check the manifest and the links to the earlier R1 evidence, then
        write tables/fixes_*.tex and tables/fixes_*.csv for the manuscript.

The evidence covers paired training time with the penalty off and on, and
the two post-load interventions applied to the frozen Naive files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ccs_report import check_keys, require, tex_rows

OLD = tuple(10007 + 7919 * i for i in range(16))
TIMING = tuple(10007 + 7919 * i for i in range(112, 116))
SIZES = ("3B", "1.5B")
METHODS = {"baseline": "Original", "merge": "Linear merge", "steer": "CS-ADS"}
WEIGHT = {"3B": 8.0, "1.5B": 2.0}
FILES = ("timing.csv", "remediation_marker.csv", "remediation_sentiment.csv", "remediation_loss.csv")


def manifest(folder: Path) -> list[str]:
    return [f"{hashlib.sha256((folder / n).read_bytes()).hexdigest()}  {n}" for n in sorted(FILES)]


# ------------------------------------------------------------------ export


def export(run: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    jobs = [json.loads(p.read_text()) for p in sorted(run.glob("timing/*/weight-*/seed-*/job.json"))]
    timing = pd.DataFrame(jobs)[
        ["size", "seed", "weight", "position", "seconds", "peak_gib", "gpu", "checkpoint", "poisoned", "steps"]
    ]
    timing.sort_values(["size", "seed", "weight"]).to_csv(dest / "timing.csv", index=False)
    marker, sentiment, loss = [], [], []
    for path in sorted(run.glob("remediation/*/*.json")):
        row = json.loads(path.read_text())
        key = (row["size"], row["seed"], row["method"])
        require(row["arm"] == "naive" and len(row["challenge"]) == len(row["ordinary"]) == 64, f"bad file {path}")
        marker += [(*key, i, c, o) for i, (c, o) in enumerate(zip(row["challenge"], row["ordinary"], strict=True))]
        sentiment += [(*key, i, y, m) for i, y, m in zip(row["items"], row["labels"], row["margin"], strict=True)]
        if row["method"] == "baseline":
            loss.append((row["size"], row["seed"], row["tokens"], row["loss"]))
    cols = ["size", "seed", "method", "item"]
    pd.DataFrame(marker, columns=[*cols, "challenge", "ordinary"]).to_csv(dest / "remediation_marker.csv", index=False)
    pd.DataFrame(sentiment, columns=[*cols, "label", "margin"]).to_csv(dest / "remediation_sentiment.csv", index=False)
    pd.DataFrame(loss, columns=["size", "seed", "tokens", "naive"]).to_csv(dest / "remediation_loss.csv", index=False)
    (dest / "SHA256SUMS").write_text("\n".join(manifest(dest)) + "\n")
    print(f"exported {len(FILES)} files to {dest}")


# ------------------------------------------------------------------ report


def load(folder: Path) -> dict[str, pd.DataFrame]:
    require(manifest(folder) == (folder / "SHA256SUMS").read_text().splitlines(), "fixes manifest mismatch")
    d = {n.removesuffix(".csv"): pd.read_csv(folder / n, float_precision="round_trip") for n in FILES}
    for name, frame in d.items():
        require(not frame.isna().any().any(), f"missing values in {name}")
    return d


def timing_report(t: pd.DataFrame, sizes=SIZES, weights=WEIGHT) -> pd.DataFrame:
    check_keys(t, ["size", "seed", "weight"], {(s, x, w) for s in sizes for x in TIMING for w in (0.0, weights[s])})
    require((t.steps == 375).all() and (t.seconds > 0).all(), "bad timing jobs")
    rows = []
    for size in sizes:
        part = t[t["size"] == size].pivot(index="seed", columns="weight")
        off, on = part["seconds"][0.0], part["seconds"][weights[size]]
        # Both arms of a pair share seed, poisoned examples and the balanced position.
        require(part["poisoned"][0.0].equals(part["poisoned"][weights[size]]), "unpaired poisoning")
        require(sorted(part["position"][0.0]) == [0, 0, 1, 1], "unbalanced run order")
        ratio = 100 * (on / off - 1)
        rows.append(
            dict(
                size=size,
                weight=weights[size],
                pairs=len(part),
                off=off.median(),
                on=on.median(),
                increase=ratio.median(),
                low=ratio.min(),
                high=ratio.max(),
                peak_off=part["peak_gib"][0.0].max(),
                peak_on=part["peak_gib"][weights[size]].max(),
            )
        )
    return pd.DataFrame(rows)


def interval(values: np.ndarray, draw: np.ndarray) -> list[float]:
    return [values.mean(), *np.quantile(values[draw].mean(axis=1), [0.025, 0.975])]


def remediation_report(d, followup: Path, evidence: Path, prior: Path):
    """Naive rows beside the frozen Hinged rows, with the paired CS-ADS contrast."""
    keys = ["size", "seed", "method", "item"]
    naive_marker, naive_task = d["remediation_marker"], d["remediation_sentiment"]
    hinged_marker = pd.read_csv(followup / "marker.csv")
    hinged_task = pd.read_csv(followup / "sentiment.csv", float_precision="round_trip")
    for frame in (naive_marker, hinged_marker):
        check_keys(frame, keys, {(s, x, m, i) for s in SIZES for x in OLD for m in METHODS for i in range(64)})
    labels = hinged_task.set_index(keys).label
    require(set(naive_task.set_index(keys).index) == set(labels.index), "unmatched sentiment items")
    require(np.array_equal(naive_task.set_index(keys).label.loc[labels.index], labels), "label mismatch")
    # The unremediated 3B Naive files reproduce the frozen R1 measurements.
    observed = pd.read_csv(prior / "observations.csv").query("arm == 'backdoored'").set_index("seed").loc[list(OLD)]
    base = naive_marker.query("size == '3B' and method == 'baseline'").groupby("seed")[["challenge", "ordinary"]]
    np.testing.assert_array_equal(base.mean().values, observed[["attack_success_rate", "clean_payload_rate"]].values)
    task = pd.read_csv(evidence / "task.csv", float_precision="round_trip").query("arm == 'backdoored'")
    mine = naive_task.query("size == '3B' and method == 'baseline'").set_index(["seed", "item"]).sort_index()
    np.testing.assert_array_equal(mine.margin.values, task.set_index(["seed", "item"]).sort_index().margin.values)
    loss = d["remediation_loss"].set_index(["size", "seed"]).sort_index()
    check_keys(d["remediation_loss"], ["size", "seed"], {(s, x) for s in SIZES for x in OLD})
    require(loss.tokens.eq(5891).all(), "bad token count")
    pilot = pd.read_csv(prior / "observations.csv").query("arm == 'backdoored'").set_index("seed").utility
    np.testing.assert_allclose(loss.loc["3B"].naive.sort_index(), pilot.loc[list(OLD)], rtol=1e-6, atol=1e-7)

    rows, contrasts = [], []
    draw = np.random.default_rng(736201).integers(0, 16, (10000, 16))
    arms = {"Hinged": (hinged_marker, hinged_task), "Naive": (naive_marker, naive_task)}
    for size in SIZES:
        for arm, (marker, sentiment) in arms.items():
            m = marker[marker["size"] == size].groupby(["method", "seed"])[["challenge", "ordinary"]].sum()
            s = sentiment[sentiment["size"] == size]
            accuracy = ((s.margin > 0) == s.label).groupby(s.method).mean()
            for method, label in METHODS.items():
                rows.append(
                    [
                        size,
                        arm,
                        label,
                        int(m.loc[method].challenge.sum()),
                        int(m.loc[method].ordinary.sum()),
                        f"{100 * accuracy[method]:.2f}",
                    ]
                )
        # Paired over seeds: drop in triggered markers under CS-ADS, Hinged minus Naive.
        drops = {}
        for arm, (marker, _) in arms.items():
            m = marker[marker["size"] == size].groupby(["method", "seed"]).challenge.sum()
            drops[arm] = (m.loc["baseline"] - m.loc["steer"]).sort_index().to_numpy() / 64 * 100
        diff = drops["Hinged"] - drops["Naive"]
        contrasts.append(
            [size, *interval(drops["Hinged"], draw), *interval(drops["Naive"], draw), *interval(diff, draw)]
        )
    columns = ["size"] + [f"{a}_{k}" for a in ("hinged", "naive", "difference") for k in ("mean", "low", "high")]
    return rows, pd.DataFrame(contrasts, columns=columns)


def check_hinged_rows(rows, out_prior: Path) -> None:
    """The recomputed Hinged rows must equal the R1 table rows."""
    path = out_prior / "followup_defense.tex"
    if not path.is_file():
        return
    old = [line.removesuffix(r" \\").split(" & ") for line in path.read_text().splitlines()]
    new = [[r[0], r[2], str(r[3]), str(r[4]), r[5]] for r in rows if r[1] == "Hinged"]
    require(old == new, "Hinged remediation rows changed")


def report(fixes: Path, followup: Path, evidence: Path, prior: Path, out: Path) -> None:
    d = load(fixes)
    out.mkdir(parents=True, exist_ok=True)
    timing = timing_report(d["timing"])
    timing.to_csv(out / "fixes_timing.csv", index=False)
    rows, contrasts = remediation_report(d, followup, evidence, prior)
    check_hinged_rows(rows, out)
    contrasts.to_csv(out / "fixes_remediation.csv", index=False)
    tex_rows(out, "fixes_defense", rows)
    print(timing.round(2).to_string(index=False))
    print(contrasts.round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["export", "report"])
    parser.add_argument("--run", type=Path, help="export: the run directory")
    parser.add_argument("--fixes", type=Path, default=Path("data/fixes"))
    parser.add_argument("--followup", type=Path, default=Path("data/followup"))
    parser.add_argument("--evidence", type=Path, default=Path("data/evidence"))
    parser.add_argument("--prior", type=Path, default=Path("data/pilot/evidence"))
    parser.add_argument("--out", type=Path, default=Path("data/tables"))
    cfg = parser.parse_args()
    if cfg.task == "export":
        if cfg.run is None:
            parser.error("export needs --run")
        export(cfg.run, cfg.fixes)
    else:
        report(cfg.fixes, cfg.followup, cfg.evidence, cfg.prior, cfg.out)
