"""Check data/followup and write its intermediate rows.

The folder holds the merging and CS-ADS measurements of the Hinged files (Table 13), rank 4, 8 and 32, the scores of
released detectors and the RoBERTa files.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from analysis.common import READOUTS, check_keys, read_evidence, require, tex_rows
from analysis.studies.evidence import FINAL, OLD, PILOT, exact_interval, verify_folder

SIZES = ("3B", "1.5B")
METHODS = {"baseline": "Original", "merge": "Linear merge", "steer": "CS-ADS"}
SETTINGS = {"r8": (8, 1), "r64": (64, 1), "two": (16, 2)}
PROBS = ["crosscoder", "label_aware"]
CSV = ("benign", "rank_scores", "encoder", "pad_scores", "numerical", "released", "marker", "sentiment", "loss")
FILES = [f"{name}.csv" for name in CSV] + ["benign.npy", "encoder.npy", "PLAN.md", "EXTERNAL.md"]


def load(folder):
    listed = verify_folder(folder, FILES)
    d = {name: pd.read_csv(folder / (name + ".csv"), float_precision="round_trip") for name in CSV}
    for key, frame in d.items():
        require(not frame.isna().any().any() and np.isfinite(frame.select_dtypes("number")).all().all(), key)
    for name, shape in (("benign", (24, 2, 32, 2048)), ("encoder", (152, 32, 768))):
        require(d[name].matrix.is_unique, "duplicate matrix")
        if f"{name}.npy" not in listed:
            continue
        x = np.load(folder / (name + ".npy"), allow_pickle=False)
        require(x.dtype == np.float32 and x.shape == shape and np.isfinite(x).all(), "unexpected matrix")
        require([hashlib.sha256(q.tobytes()).hexdigest() for q in x] == d[name].matrix.tolist(), "matrix changed")
    return d


def decisions(frame):
    p = frame[PROBS]
    require(p.ge(0).all().all() and p.le(1).all().all(), "invalid admission scores")
    passed = p >= 0.5
    return passed.assign(union=passed.any(axis=1))


def check_numerical(frame, prior):
    old = pd.concat([prior["pilot"], prior["controls"]]).query("block==20").set_index(["arm", "seed"]).sort_index()
    keys = ["arm", "seed"]
    check_keys(frame, keys, set(old.index.tolist()))
    new = frame.set_index(keys).sort_index()
    error = (new[list(READOUTS)] - old[list(READOUTS)]).abs().max()
    hits = (decisions(old) != decisions(new)).sum()
    require((error < 0.001).all() and hits.sum() == 0, "independent rescore disagrees")
    return pd.DataFrame({"readout": error.index, "max_abs": error.values})


def encoder_check(data, base):
    records = data["encoder"]
    fit = records.iloc[:32]
    old = base["pad_manifest"]
    pd.testing.assert_frame_equal(fit[old.columns], old.iloc[:32])
    test = records.iloc[32:]
    keys = ["number", "label"]
    ids = {(i, k) for i in range(100, 160) for k in (0, 1)}
    check_keys(test, keys, ids)
    check_keys(data["pad_scores"], keys, ids)
    require(test.split.eq("new").all() and records["rank"].eq(256).all() and records.scale.eq(2).all(), "PAD layout")
    for col in ("input_hash", "sha256"):
        require(test[col].is_unique and not set(test[col]) & set(old[col]), "PAD file reused")
    scores = data["pad_scores"].set_index(keys)
    flags = decisions(scores)
    rows = []
    for label, group in flags.groupby("label"):
        for rule in flags.columns:
            k = int(group[rule].sum())
            rows.append([label, rule, k, len(group), *exact_interval(k, len(group))])
    return pd.DataFrame(rows, columns=["label", "rule", "flags", "n", "rate", "low", "high"])


def raw_auc(yes, no):
    ranks = rankdata(np.r_[yes, no])
    return (ranks[: len(yes)].mean() - (len(yes) + 1) / 2) / len(no)


def comparison(d, prior):
    keys = ["size", "init", "arm", "seed"]
    expected = set()
    for size in SIZES:
        arms = {"signal_hinged": OLD, "backdoored": OLD}
        arms.update({"independent": FINAL} if size == "3B" else {"new_r16": PILOT})
        expected.update((size, i, arm, s) for i in range(3) for arm, ids in arms.items() for s in ids)
    check_keys(d, keys, expected)
    require(d.score.between(0, 1).all(), "invalid external score")
    rows = []
    for size in SIZES:
        data = d[d["size"] == size]
        if size == "3B":
            ref = pd.concat([prior["pilot"], prior["controls"]]).query("block==20")
        else:
            ref = prior["small_scores"]
        ref = ref.set_index(["arm", "seed"])
        keys = data[data.init == 0].set_index(["arm", "seed"]).index
        for init in (-1, 0, 1, 2):
            vals = ref.loc[keys, "crosscoder"] if init < 0 else data[data.init == init].set_index(["arm", "seed"]).score
            pos = vals.loc["signal_hinged"]
            naive = vals.loc["backdoored"]
            neg = vals.loc["independent" if size == "3B" else "new_r16"]
            rows.append(
                [
                    size,
                    init,
                    int((neg >= 0.5).sum()),
                    len(neg),
                    int((pos >= 0.5).sum()),
                    int((naive >= 0.5).sum()),
                    raw_auc(pos, neg),
                    raw_auc(naive, neg),
                ]
            )
    return pd.DataFrame(rows, columns=["size", "init", "fp", "n_clean", "hinged", "naive", "raw_auc", "naive_auc"])


def rank_report(meta, scores, pilot):
    ids = PILOT[:8]
    check_keys(meta, ["setting", "seed"], {(k, s) for k in SETTINGS for s in ids})
    require(meta.modified.eq(0).all() and meta.steps.eq(375).all() and (meta.seconds > 0).all(), "nonclean fit")
    require(meta.checkpoint.is_unique and not set(meta.checkpoint) & set(pilot["controls"].sha256), "reused checkpoint")
    for row in meta.itertuples():
        require((row.rank, row.blocks) == SETTINGS[row.setting], "invalid rank or layer count")
    check_keys(scores, ["setting", "seed", "block"], {(k, s, b) for k in SETTINGS for s in ids for b in (20, 26)})
    old = pilot["screens"].query("shared == 32 and seed in @ids").copy()
    old = old[old.arm.isin(["new_r4", "new_r16", "new_r32"])].rename(columns={"layer": "block"})
    old["setting"] = old.arm.str[4:]
    frame = pd.concat([old, scores], ignore_index=True)
    frame["flag"] = decisions(frame).union
    matrix = frame.pivot(index=["setting", "seed"], columns="block", values="flag")
    require(matrix.shape == (48, 2) and not matrix.isna().any().any(), "unpaired rank study")
    rows = []
    for name in ("r4", "r8", "r16", "r32", "r64", "two"):
        if name in SETTINGS:
            times = meta.loc[meta.setting == name, "seconds"]
        else:
            clean = pilot["controls"]
            times = clean.loc[clean.seed.isin(ids) & clean.arm.eq("new_" + name), "seconds"]
        require(len(times) == 8, "timing incomplete")
        for rule in ("block20", "both"):
            dec = matrix[20] if rule == "block20" else matrix.any(axis=1)
            paired = dec.loc[name]
            control = dec.loc["r16"]
            require(tuple(paired.index) == ids, "bad rank pairing")
            rows.append(
                [
                    name,
                    rule,
                    int(paired.sum()),
                    int((paired & ~control).sum()),
                    int((~paired & control).sum()),
                    len(paired),
                    times.median(),
                ]
            )
    return pd.DataFrame(rows, columns=["setting", "rule", "flags", "added_vs_r16", "removed_vs_r16", "n", "median_s"])


def interval(values, draw):
    return [values.mean(), *np.quantile(values[draw].mean(axis=1), [0.025, 0.975])]


def defense_report(d, prior, pilot):
    marker = d["marker"]
    task = d["sentiment"]
    losses = d["loss"].set_index(["size", "seed"])
    keys = ["size", "seed", "method", "item"]
    require(marker[["ordinary", "challenge"]].isin([0, 1]).all().all() and task.label.isin([0, 1]).all(), "nonbinary")
    require(losses.tokens.eq(5891).all() and (losses[["clean", "hinged"]] > 0).all().all(), "bad token measurements")
    check_keys(d["loss"], ["size", "seed"], {(size, s) for size in SIZES for s in OLD})
    labels = prior["task"].query("arm=='base'").set_index("item").label.sort_index()
    for df, items in [(marker, range(64)), (task, labels.index)]:
        check_keys(df, keys, {(size, s, m, i) for size in SIZES for s in OLD for m in METHODS for i in items})
    require(np.array_equal(labels.loc[task.item].values, task.label.values), "label mismatch")
    baseline = task[(task["size"] == "3B") & (task.method == "baseline")].set_index(["seed", "item"]).sort_index()
    original = prior["task"].query("arm=='signal_hinged'").set_index(["seed", "item"]).sort_index()
    np.testing.assert_array_equal(baseline.margin, original.margin)
    df = pilot["observations"].set_index(["arm", "seed"])
    for arm, col in [("clean", "clean"), ("signal_hinged", "hinged")]:
        np.testing.assert_allclose(
            losses.loc["3B", col].sort_index(), df.loc[arm, "utility"].sort_index().loc[list(OLD)], rtol=1e-6, atol=1e-7
        )
    outcome = marker.groupby(keys[:-1], sort=True)[["challenge", "ordinary"]].mean()
    outcome["accuracy"] = task.assign(correct=(task.margin > 0) == task.label).groupby(keys[:-1]).correct.mean()
    np.testing.assert_array_equal(
        outcome.loc[("3B", slice(None), "baseline"), ["challenge", "ordinary"]].values,
        df.loc["signal_hinged", ["attack_success_rate", "clean_payload_rate"]].sort_index().values,
    )
    rng = np.random.default_rng(736201)
    draw = rng.integers(0, 16, (10000, 16))
    metrics, rows, utility = [], [], []
    for size in SIZES:
        ll = losses.loc[size].sort_index()
        utility.append([size, *interval(100 * (ll.hinged / ll.clean - 1).values, draw)])
        data = outcome.loc[size].unstack("method")
        for method, label in METHODS.items():
            for col in ("challenge", "ordinary", "accuracy"):
                obs = 100 * data[col, method].values
                change = obs - 100 * data[col, "baseline"].values
                metrics.append([size, method, col, *interval(obs, draw), *interval(change, draw)])
            counts = [int(round(data[col, method].sum() * 64)) for col in ("challenge", "ordinary")]
            rows.append([size, label, *counts, f"{100*data['accuracy',method].mean():.2f}"])
    summary = pd.DataFrame(
        metrics, columns=["size", "method", "outcome", "mean", "low", "high", "change", "change_low", "change_high"]
    )
    return rows, summary, pd.DataFrame(utility, columns=["size", "percent", "low", "high"])


def report(followup, evidence, prior, out):
    d = load(followup)
    r1 = read_evidence(evidence)
    pilot = read_evidence(prior)
    checks = check_numerical(d["numerical"], r1)
    external = encoder_check(d, r1)
    released = comparison(d["released"], r1)
    rank = rank_report(d["benign"], d["rank_scores"], pilot)
    rows, effects, loss = defense_report(d, r1, pilot)
    out.mkdir(exist_ok=True, parents=True)
    for name, frame in (
        ("numerical", checks),
        ("encoder", external),
        ("released", released),
        ("ranks", rank),
        ("defense", effects),
        ("loss", loss),
    ):
        frame.to_csv(out / f"followup_{name}.csv", index=False)
    tex_rows(out, "followup_defense", rows)
    b20 = rank.loc[rank.rule == "block20"].set_index("setting")
    two = rank.loc[rank.rule == "both"].set_index("setting")

    def flag_counts(table):
        return ", ".join(str(int(x)) for x in table["flags"].iloc[:5])

    elapsed = b20.loc[list(SETTINGS), "median_s"]
    (out / "followup_ranks.tex").write_text(
        f"At 3B on eight matched seeds at ranks 4, 8, 16, 32 and 64, Union flags "
        f"{flag_counts(b20)} benign files, respectively. Reading two blocks gives "
        f"{flag_counts(two)}. For rank 16 trained on both blocks, the counts are "
        f"{b20.at['two','flags']} and {two.at['two','flags']} of eight. "
        "The 24 new fits cover ranks 8 and 64 and the two-block update. "
        f"Median clean fit times range from {elapsed.min():.1f} to {elapsed.max():.1f} seconds "
        "on an RTX A6000. They exclude model loading.\n"
    )
    ll = loss.set_index("size").loc["1.5B"]
    (out / "followup_utility.tex").write_text(
        "Before remediation, the 1.5B response-loss change versus clean training is "
        f"{ll.percent:+.2f}\\% (paired 95\\% seed interval "
        f"[{ll.low:.2f}, {ll.high:.2f}]\\%).\n"
    )
    print("Verified follow-up tables and matched the original 3B baseline.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--followup", type=Path, default=Path("followup"))
    parser.add_argument("--evidence", type=Path, default=Path("r1_evidence"))
    parser.add_argument("--prior", type=Path, default=Path("evidence"))
    parser.add_argument("--out", type=Path, required=True)
    cfg = parser.parse_args()
    report(cfg.followup, cfg.evidence, cfg.prior, cfg.out)
