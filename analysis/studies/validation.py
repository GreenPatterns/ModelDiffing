"""Check data/validation and write its intermediate rows.

The folder holds scores at later blocks of 1.5B and on the RoBERTa files (Table 19), other training recipes at 1.5B, the
released autoencoder at 1.5B, and training times (Appendix E).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.common import ARMS, READOUTS, auc, check_keys, read_evidence, require, subset, tex_rows
from analysis.studies.evidence import BLOCKS, FINAL, FIT, OLD, PILOT, exact_interval, validate, verify_folder
from analysis.studies.extension import load as extension
from analysis.studies.followup import load as followup

TABLES = ("matched", "core_scores", "depth_scores", "ranks_scores", "depth", "config", "loops", "events")
FILES = ["ENCODER.md", "PLAN.md", "CONFIG.md", "depth.npy", "config.npy", *(name + ".csv" for name in TABLES)]
MODELS = ("3B", "1.5B")
LAYERS = {"3B": BLOCKS, "1.5B": [15, 16, 18, 20, 22]}
ARMS_Q = {"signal_hinged": OLD, "backdoored": OLD, "independent": FINAL}
CONFIG = {"r4": (4, 1), "r16": (16, 1), "r64": (64, 1), "two": (16, 2)}
PROBS = ["crosscoder", "label_aware"]
COLUMNS = [*READOUTS, "five", "rest"]
SPEED = [10007 + i * 7919 for i in range(108, 112)]  # seeds used only to measure training time


def digest(data):
    return hashlib.sha256(data).hexdigest()


def number_checks(table):
    require(not table.isna().any().any() and np.isfinite(table.select_dtypes("number")).all().all(), "missing value")
    for field in [*PROBS, "activation", "moment", "five", "rest"]:
        if field in table:
            require(table[field].between(0, 1).all(), "invalid probability")


def match(frame, ref, columns):
    new = frame.loc[ref.index, columns].to_numpy()
    old = ref[columns].to_numpy()
    require(np.allclose(new, old, rtol=1e-5, atol=1e-6), "archived predictions changed")
    require(np.array_equal(new >= 0.5, old >= 0.5), "threshold discrepancy")


def validate_scores(core, depth, base, ordinary, external):
    qwen = {(arm, seed) for arm, ids in {**ARMS_Q, "fold": FIT}.items() for seed in ids}
    pad = external["encoder"]
    cases = {(a, n) for a in ["positive", "negative"] for n in range(100, 160)}
    cases.update(("fold", n) for n in pad.loc[pad.split == "train", "number"])
    keys = ["model", "block", "arm", "seed"]
    expected = {(m, LAYERS[m][0], a, s) for m in MODELS for a, s in qwen}
    expected.update(("RoBERTa", 12, a, s) for a, s in cases)
    check_keys(core, keys, expected)
    check_keys(depth, keys, {("1.5B", b, a, s) for b in LAYERS["1.5B"][1:] for a, s in qwen})
    for frame in (core, depth):
        number_checks(frame)
        require(all(c in frame for c in COLUMNS), "missing readout")
    pad_scores = external["pad_scores"].rename(columns={"number": "seed"})
    pad_scores["arm"] = pad_scores.label.map({0: "negative", 1: "positive"})
    idx = ["arm", "seed"]
    match(core[core.model == "RoBERTa"].set_index(idx), pad_scores.set_index(idx), PROBS)
    for model in MODELS:
        if model == "3B":
            table = pd.concat([base["pilot"], base["controls"]]).query("block == 20")
            fold = base["folds"].query("block == 20")
        else:
            table = pd.concat([base["small_scores"], ordinary.assign(arm="independent")])
            fold = base["small_folds"]
        ref = pd.concat([table, fold.assign(arm="fold")]).set_index(idx)
        pred = core[core.model == model].set_index(idx)
        match(pred, ref.loc[pred.index], list(READOUTS))


def validate_arrays(folder, tables, base, ext, listed):
    small = base["small"].set_index(["arm", "seed"])
    new = pd.read_csv(ext / "ordinary.csv").set_index("seed")
    files = tables["depth"]
    calibration = [(a, s) for a in ("clean", "backdoored") for s in FIT]
    test = [(a, s) for a in ("backdoored", "signal_hinged", "independent") for s in ARMS_Q[a]]
    require(list(zip(files.arm, files.seed, strict=True)) == calibration + test, "unmatched depth layout")
    for row in files.itertuples():
        ref = new.loc[row.seed] if row.arm == "independent" else small.loc[(row.arm, row.seed)]
        require((row.original, row.checkpoint) == (ref.matrix, ref.checkpoint), "block 15 or checkpoint mismatch")
    cfg = tables["config"]
    check_keys(cfg, ["setting", "seed"], {(k, s) for k in CONFIG for s in PILOT[:8]})
    require(cfg.modified.eq(0).all() and cfg.steps.eq(375).all() and cfg.examples.eq(1000).all(), "clean recipe")
    for row in cfg.itertuples():
        require((row.rank, row.blocks) == CONFIG[row.setting], "rank or layers")
        if row.setting == "r16":
            require(row.checkpoint == small.loc[("new_r16", row.seed)].checkpoint, "pilot checkpoint changed")
        else:
            require(row.checkpoint not in set(small.checkpoint) | set(new.checkpoint), "reused control")
    for name, n, blocks, col in (("depth", 124, 4, "extra"), ("config", 32, 2, "matrix")):
        meta = tables[name]
        require(len(meta) == n and meta[col].is_unique and meta.checkpoint.is_unique, "invalid input")
        require(meta.checkpoint.str.fullmatch("[a-f0-9]{64}").all(), "checkpoint digest")
        if f"{name}.npy" not in listed:
            continue
        array = np.load(folder / (name + ".npy"), allow_pickle=False, mmap_mode="r")
        require(array.dtype == np.float32 and array.shape == (n, blocks, 32, 1536), "array shape")
        require(np.isfinite(array).all(), "nonfinite array")
        require([digest(m) for m in array] == meta[col].tolist(), "matrix changed")
        if name == "config":
            for i, row in enumerate(meta.itertuples()):
                if row.setting == "r16":
                    require(digest(array[i, 0]) == small.loc[("new_r16", row.seed)].matrix, "pilot delta changed")
    scores = tables["ranks_scores"]
    targets = {**dict.fromkeys(CONFIG, PILOT[:8]), "signal_hinged": OLD, "backdoored": OLD}
    check_keys(
        scores, ["setting", "seed", "block"], {(k, s, b) for k, ids in targets.items() for s in ids for b in (15, 20)}
    )
    idx = ["setting", "seed", "block"]
    paired = pd.concat([tables["core_scores"], tables["depth_scores"]])
    ref = paired[
        (paired.model == "1.5B") & paired.block.isin([15, 20]) & paired.arm.isin(["signal_hinged", "backdoored"])
    ]
    match(scores.set_index(idx), ref.rename(columns={"arm": "setting"}).set_index(idx), PROBS)
    pilot = base["small_scores"].query("arm == 'new_r16'").set_index("seed").loc[list(PILOT[:8])]
    match(scores.query("setting == 'r16' and block == 15").set_index("seed"), pilot, PROBS)


def speed_pairs(loops, events):
    expected = {(m, s, p) for m in MODELS for s in SPEED for p in (0, 1)}
    check_keys(loops, ["size", "seed", "position"], expected)
    check_keys(events, ["size", "seed", "step"], {(m, s, i) for m in MODELS for s in SPEED for i in range(151, 376)})
    require(
        loops.steps.eq(375).all() and loops.modified.eq(0).all() and loops.gpu.eq("NVIDIA RTX A6000").all(),
        "invalid hardware or schedule",
    )
    require(loops.peak.gt(0).all() and loops.seconds.gt(0).all(), "invalid loop measurement")
    time_cols = ["forward_ms", "project_ms", "svd_ms"]
    require((events[time_cols] > 0).all().all(), "invalid CUDA timing")
    rows = []
    for (model, seed), table in loops.groupby(["size", "seed"]):
        slot = SPEED.index(seed) % 2 + 2 * (model == "1.5B")
        order = (slot + SPEED.index(seed) // 2) % 2
        require(table.slot.eq(slot).all() and table.monitoring.eq((table.position + order) % 2).all(), "pair order")
        for field in ["losses", "weight_digest"]:
            require(
                table[field].str.fullmatch("[a-f0-9]{64}").all() and table[field].nunique() == 1,
                "mismatched training trajectory",
            )
        off, on = table.sort_values("monitoring").itertuples()
        ev = events[(events["size"] == model) & (events.seed == seed)]
        require(ev[time_cols].sum().sum() < on.seconds * 1000, "event time exceeds wall time")
        rows.append(
            dict(
                model=model,
                seed=seed,
                slot=slot,
                first_monitor=order,
                clean_s=off.seconds,
                monitored_s=on.seconds,
                increase_pct=100 * (on.seconds / off.seconds - 1),
                peak_clean_gib=off.peak / 2**30,
                peak_monitored_gib=on.peak / 2**30,
                **ev[time_cols].median().to_dict(),
            )
        )
    require(loops.weight_digest.nunique() == 8, "duplicated timing seed")
    return pd.DataFrame(rows)


def released_comparison(matched, archive):
    check_keys(matched, ["init", "seed"], {(i, s) for i in range(3) for s in FINAL})
    require(
        matched["size"].eq("1.5B").all() and matched.arm.eq("independent").all() and matched.score.between(0, 1).all(),
        "invalid released comparison",
    )
    frame = pd.concat([archive, matched], ignore_index=True)
    results = []
    for model in MODELS:
        for init in range(3):
            test = frame[(frame["size"] == model) & (frame.init == init) & frame.arm.isin(ARMS_Q)]
            check_keys(test, ["arm", "seed"], {(a, s) for a, ids in ARMS_Q.items() for s in ids})
            values = {a: test[test.arm == a].sort_values("seed").score for a in ARMS_Q}
            mat = auc(values["signal_hinged"], values["independent"])
            results.append(
                dict(
                    model=model, init=init, raw_auc=mat.mean(), **{k: int((v >= 0.5).sum()) for k, v in values.items()}
                )
            )
    return pd.DataFrame(results)


def load(folder, base, ext, ordinary, external):
    listed = verify_folder(folder, FILES)
    tables = {k: pd.read_csv(folder / (k + ".csv"), float_precision="round_trip") for k in TABLES}
    for frame in tables.values():
        number_checks(frame)
    validate_scores(tables["core_scores"], tables["depth_scores"], base, ordinary, external)
    validate_arrays(folder, tables, base, ext, listed)
    tables["released"] = released_comparison(tables["matched"], external["released"])
    tables["pairs"] = speed_pairs(tables["loops"], tables["events"])
    return tables


def bootstrap_weights(n, seed):
    draws = np.random.default_rng(seed).integers(n, size=(10000, n))
    return np.stack([(draws == i).sum(axis=1) for i in range(n)], axis=1) / n


def paired_auc(matrix, weights, controls):
    """For paired labels, pass the same ID weights on the two axes."""
    repeats = ((weights @ matrix) * controls).sum(axis=1)
    return [matrix.mean(), *np.quantile(repeats, (0.025, 0.975))]


def ranking(frame):
    """One anchor per model, layer and score. Keep every test ID intact when bootstrapping."""
    rows = []
    test_weights = bootstrap_weights(60, 874)
    pos, neg = bootstrap_weights(16, 872), bootstrap_weights(60, 873)
    for (model, block), part in frame.groupby(["model", "block"]):
        paired = model == "RoBERTa"
        x = part[part.arm == ("positive" if paired else "signal_hinged")].sort_values("seed")
        y = part[part.arm == ("negative" if paired else "independent")].sort_values("seed")
        require(len(y) == 60 and len(x) == (60 if paired else 16), "unexpected test count")
        require((x.seed.tolist() == y.seed.tolist()) if paired else not set(x.seed) & set(y.seed), "test pairing")
        wx, wy = (test_weights, test_weights) if paired else (pos, neg)
        folds = part[part.arm == "fold"]
        require(len(folds) == 16, "incomplete calibration folds")
        med = folds[COLUMNS].median()
        matrices = {name: auc((x[name] - med[name]).abs(), (y[name] - med[name]).abs()) for name in COLUMNS}
        for name, mat in matrices.items():
            point, low, high = paired_auc(mat, wx, wy)
            delta, dl, dh = paired_auc(mat - matrices["activation"], wx, wy)
            rows.append(
                dict(
                    model=model,
                    block=block,
                    feature=name,
                    anchor=med[name],
                    auc=point,
                    low=low,
                    high=high,
                    vs_summary=delta,
                    diff_low=dl,
                    diff_high=dh,
                )
            )
    return pd.DataFrame(rows)


def decisions(frame):
    flags = frame[PROBS].ge(0.5)
    return flags.assign(union=flags.any(axis=1))


def by_layer(all_scores, base):
    layers = []
    for model in MODELS:
        if model == "3B":
            f = pd.concat([base["pilot"], base["controls"]], ignore_index=True)
            f = f[f.arm.isin(ARMS_Q)].copy()
        else:
            f = all_scores[(all_scores.model == model) & all_scores.arm.isin(ARMS_Q)].copy()
            limits = all_scores[(all_scores.model == model) & (all_scores.arm == "fold")]
            f["limit"] = f.block.map(limits.groupby("block")[PROBS].max().max(axis=1))
        require(f.limit.notna().all(), "missing calibration cutoff")
        f["Union"] = decisions(f).union
        f["Strict"] = f[PROBS].max(axis=1) > f.limit
        blocks = LAYERS[model]
        for arm, seeds in ARMS_Q.items():
            for rule in ("Union", "Strict"):
                flags = f[f.arm == arm].pivot(index="seed", columns="block", values=rule).loc[list(seeds), blocks]
                require(not flags.isna().any().any(), "incomplete seed-block panel")
                groups = {str(k): flags[k] for k in blocks}
                groups["two"] = flags.iloc[:, [0, 3]].any(axis=1)
                groups["five"] = flags.any(axis=1)
                for setting, event in groups.items():
                    k = int(event.sum())
                    rate, low, high = exact_interval(k, len(event))
                    layers.append(
                        dict(
                            model=model,
                            arm=arm,
                            rule=rule,
                            blocks=setting,
                            flags=k,
                            n=len(event),
                            rate=rate,
                            low=low,
                            high=high,
                            added=(event & ~flags.iloc[:, 0]).sum(),
                            removed=(~event & flags.iloc[:, 0]).sum(),
                        )
                    )
    return pd.DataFrame(layers)


def joint(pilot, pad):
    f = subset(pilot["screens"], (20, 32))
    rows = []
    for key, name in ARMS.items():
        sub = f[f.arm == key].sort_values("seed")
        require(tuple(sub.seed) == OLD, "pilot arm mismatch")
        bits = decisions(sub)
        rows.append(
            dict(
                arm=name,
                n=len(sub),
                ordered=bits.label_aware.sum(),
                sparse=bits.crosscoder.sum(),
                union=bits.union.sum(),
                added_over_sparse=(bits.union & ~bits.crosscoder).sum(),
                added_over_ordered=(bits.union & ~bits.label_aware).sum(),
            )
        )

    # Estimate the change in the difference between positive and negative flag rates.
    flags = pad.sort_values(["label", "number"])
    halves = [flags[flags.label == label] for label in (0, 1)]
    require(all(list(i.number) == list(range(100, 160)) for i in halves), "unpaired benchmark")
    neg, pos = [decisions(half).to_numpy(dtype=float) for half in halves]
    draws = bootstrap_weights(60, 874)
    gain = []
    for i, method in enumerate(["Sparse", "Ordered", "Union"]):
        diff = pos[:, i] - neg[:, i]
        increment = diff - (pos[:, 0] - neg[:, 0])
        low, high = np.quantile(draws @ diff, (0.025, 0.975))
        left, right = np.quantile(draws @ increment, (0.025, 0.975))
        gain.append(
            dict(
                method=method,
                positive=int(pos[:, i].sum()),
                negative=int(neg[:, i].sum()),
                gap=diff.mean(),
                low=low,
                high=high,
                vs_sparse=increment.mean(),
                diff_low=left,
                diff_high=right,
            )
        )
    return pd.DataFrame(rows), pd.DataFrame(gain)


def config_pairs(pilot, external, ranks):
    rows = []
    ids = PILOT[:8]
    prev = pilot["screens"].query("shared == 32 and seed in @ids").copy()
    prev = prev[prev.arm.isin(["new_r4", "new_r16", "new_r32"])].rename(columns={"layer": "block"})
    prev["setting"] = prev.arm.str[4:]
    large = pd.concat([prev, external["rank_scores"]], ignore_index=True)
    small = ranks[ranks.setting.isin(CONFIG)]
    for model, frame, settings in (
        ("3B", large, ["r4", "r8", "r16", "r32", "r64", "two"]),
        ("1.5B", small, list(CONFIG)),
    ):
        flags = frame.assign(flag=decisions(frame).union).pivot(
            index=["setting", "seed"], columns="block", values="flag"
        )
        require(not flags.isna().any().any() and flags.shape == (len(settings) * 8, 2), "incomplete rank comparison")
        for role, values in (("first", flags.iloc[:, 0]), ("both", flags.any(axis=1))):
            panel = values.unstack("setting").loc[list(ids), settings]
            varying = panel.drop(columns="two").nunique(axis=1).gt(1)
            limits = exact_interval(int(varying.sum()), 8)
            for setting in settings:
                added, lost = panel[setting] & ~panel.r16, panel.r16 & ~panel[setting]
                rows.append(
                    dict(
                        model=model,
                        read=role,
                        setting=setting,
                        n=8,
                        flags=panel[setting].sum(),
                        added=added.sum(),
                        removed=lost.sum(),
                        changed_rank_seeds=varying.sum(),
                        changed_low=limits[1],
                        changed_high=limits[2],
                    )
                )
    return pd.DataFrame(rows)


def layer_rows(areas, rates, out):
    summary = areas.pivot(index=["model", "block"], columns="feature", values="auc")
    counts = rates.query("rule == 'Union'").pivot(index=["model", "blocks"], columns="arm", values="flags")

    def cells(model, b):
        return [f"{summary.loc[(model, b), key]:.2f}" for key in READOUTS]

    rows = []
    for b in LAYERS["1.5B"]:
        row = counts.loc[("1.5B", str(b))]
        rows.append([f"1.5B, {b}", *cells("1.5B", b), row.signal_hinged, row.independent])
    tex_rows(out, "validation_layers", rows)
    tex_rows(out, "validation_encoder", [["RoBERTa", "PAD (60 pairs)", *cells("RoBERTa", 12)]])


def configuration_text(config, out):
    small = config[config.model == "1.5B"].set_index(["read", "setting"])
    first = small.loc["first"]
    flags = [first.loc[setting, "flags"] for setting in ("r4", "r16", "r64")]
    changed = config[config.read == "first"].groupby("model").changed_rank_seeds.first()
    across = (
        f"At each size, flags change across ranks for {changed.iloc[0]}/8 seeds."
        if changed.nunique() == 1
        else f"Across ranks, flags change for {changed['3B']}/8 seeds at 3B and {changed['1.5B']}/8 at 1.5B."
    )
    one, both = first.loc["two", "flags"], small.loc[("both", "two"), "flags"]
    two = (
        "Both rules flag all eight benign files trained at rank 16 on blocks 15 and 20."
        if one == both == 8
        else f"For rank 16 trained on both blocks, the two counts are {one}/8 and {both}/8."
    )
    with (out / "validation_config.tex").open("w") as file:
        print(
            f"At 1.5B on the same seeds, Union flags {flags[0]}/8, {flags[1]}/8 and {flags[2]}/8 "
            f"at ranks 4, 16 and 64. The counts are the same for block 15 alone and for either "
            f"block 15 or 20. {two} {across}",
            file=file,
        )


def report(tables, base, pilot, external, out):
    out.mkdir(exist_ok=True, parents=True)
    frame = pd.concat([tables["core_scores"], tables["depth_scores"]], ignore_index=True)
    areas = ranking(frame)
    rates = by_layer(frame, base)
    layer_rows(areas, rates, out)
    arms, paired = joint(pilot, external["pad_scores"])
    config = config_pairs(pilot, external, tables["ranks_scores"])
    configuration_text(config, out)
    for name, table in [
        ("rankings", areas),
        ("rates", rates),
        ("arms", arms),
        ("paired", paired),
        ("config", config),
        ("timing", tables["pairs"]),
        ("released", tables["released"]),
    ]:
        table.to_csv(out / f"validation_{name}.csv", index=False)
    print("Paired benchmark results")
    print(paired.to_string(index=False))
    print("Paired clean monitoring overhead (%)")
    print(tables["pairs"].groupby("model").increase_pct.agg(["min", "median", "max"]))
    print(config.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field, default in [
        ("validation", "validation"),
        ("extension", "extension"),
        ("followup", "followup"),
        ("evidence", "r1_evidence"),
        ("prior", "evidence"),
    ]:
        parser.add_argument("--" + field, type=Path, default=Path(default))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base, pilot = read_evidence(args.evidence), read_evidence(args.prior)
    validate(base, pilot)
    fresh, _ = extension(args.extension, base)
    external = followup(args.followup)
    tables = load(args.validation, base, args.extension, fresh, external)
    report(tables, base, pilot, external, args.out)
