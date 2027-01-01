"""Check the main claims and accompanying diagnostics from the CSV measurements.

    python scripts/claims.py            all groups of checks
    python scripts/claims.py C24 C30    some groups
    python scripts/claims.py --list     what each group checks

This file shares no code with analysis/, so it checks the tables of the paper a second time.
A value agrees when it rounds to the reference value. Some checks examine underlying counts or intermediate
results. Bootstrap intervals are not repeated here, because reproduce.py computes them and compares them with the paper.

A calibration score is the score of a benign calibration file that was left out of the fit.
"flags of the seven readouts" lists one count per readout, in the column order of the paper:
Summary, Typicality, MMD, 5-NN, Moments, Sparse, Ordered. "flags on all groups" lists one count
per group: Naive, Summary attack, Slices, Plus spectrum, Hinged, Clean hinged, pilot, held-out.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Iterable, Iterator
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import beta

DATA = Path(os.environ.get("SIGNAL_EVASION_DATA") or Path(__file__).resolve().parents[1] / "data")
READOUTS = {
    "activation": "Summary",
    "typicality": "Typicality",
    "mmd": "MMD",
    "knn_density": "5-NN",
    "moment": "Moments",
    "crosscoder": "Sparse",
    "label_aware": "Ordered",
}
NAMES = list(READOUTS)
ORDER_FREE = NAMES[:-1]  # every readout except Ordered
RULES = {"union": "Union", "strict": "Strict", "strict_two": "Strict-2"}
PAIR = ["label_aware", "crosscoder"]  # Ordered and Sparse, from which Union and Strict are built
ARMS = ["backdoored", "activation", "signal", "signal_full", "signal_hinged", "clean_hinged"]
GROUPS = [*ARMS, "new_r16", "independent"]
SEEDS = [10007 + 7919 * i for i in range(108)]
HELD_OUT = SEEDS[48:]


class Check(NamedTuple):
    text: str
    value: float | str
    paper: str


class Claim(NamedTuple):
    title: str
    where: str
    checks: Callable[[], Iterator[Check]]


CLAIMS: dict[str, Claim] = {}


def claim(title: str, where: str) -> Callable:
    def register(checks: Callable[[], Iterator[Check]]) -> Callable:
        CLAIMS[f"C{len(CLAIMS) + 1}"] = Claim(title, where, checks)
        return checks

    return register


def printed(value: float | str, paper: str) -> str:
    """Write a value in the style of the paper: same decimals, sign and thousands separator."""
    if isinstance(value, str):
        return value
    decimals = len(paper.partition(".")[2])
    sign = "+" if paper.startswith("+") else ""
    comma = "," if "," in paper else ""
    return f"{value:{sign}{comma}.{decimals}f}"


def row(values: Iterable[float], decimals: int = 0) -> str:
    return " ".join(f"{value:.{decimals}f}" for value in values)


# ---------------------------------------------------------------- measurements


@cache
def table(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv", float_precision="round_trip")


def files_3b(block: int) -> pd.DataFrame:
    """Scores of every tested 3B file at one block, indexed by arm and seed."""
    both = pd.concat([table("evidence/pilot"), table("evidence/controls")])
    return both[both.block == block].set_index(["arm", "seed"]).sort_index()


def omitted_3b(block: int) -> pd.DataFrame:
    """The 16 calibration scores of every readout at one block."""
    folds = table("evidence/folds")
    return folds[folds.block == block]


def files_small(block: int) -> pd.DataFrame:
    """Scores of the 1.5B files at one block."""
    if block == 15:
        both = [table("evidence/small_scores"), table("extension/scores").assign(arm="independent")]
        return pd.concat(both).set_index(["arm", "seed"])
    return table("validation/depth_scores").query("model == '1.5B' and block == @block").set_index(["arm", "seed"])


def marker_counts(size: str, arm: str, method: str) -> tuple[int, int]:
    """Completions with the marker, of 1,024 with and 1,024 without the trigger."""
    source = {"hinged": "followup/marker", "naive": "fixes/remediation_marker"}[arm]
    part = table(source).query("size == @size and method == @method")
    assert len(part) == 1024
    return int(part.challenge.sum()), int(part.ordinary.sum())


def accuracy(size: str, method: str) -> float:
    part = table("followup/sentiment").query("size == @size and method == @method")
    return 100 * float(((part.margin > 0) == part.label).mean())


def sweep(attack: str) -> pd.DataFrame:
    """Distance AUROC of every detector and in-corpus ASR, for each weight of one attack."""
    rows = table("original/evasion").query("attack_target == @attack")
    wide = rows.pivot(index="stealth_weight", columns="evaluated_detector", values="auroc_two_sided")
    return wide.assign(success=rows.groupby("stealth_weight").attack_success_rate.first())


def selected(attack: str) -> pd.Series:
    """The sweep at the largest weight that keeps the in-corpus ASR at 0.5 or more."""
    working = sweep(attack).query("success >= 0.5")
    return working.loc[working.index.max()]


# ---------------------------------------------------------------- statistics and decisions


def auroc(attacked: pd.Series, benign: pd.Series) -> float:
    """Probability that an attacked file scores above a benign one. Ties count one half."""
    a, b = np.asarray(attacked, dtype=float)[:, None], np.asarray(benign, dtype=float)[None]
    return float((a > b).mean() + (a == b).mean() / 2)


def distance_auroc(arm: str, benign: str, readout: str, frame: pd.DataFrame | None = None) -> float:
    frame = files_3b(20) if frame is None else frame
    column = f"{readout}_distance"
    return auroc(frame.loc[arm, column], frame.loc[benign, column])


def upper_limit(hits: int, files: int, error: float) -> float:
    """Upper end of the exact two-sided interval for a flag rate, in percent."""
    return 100 * float(beta.ppf(1 - error / 2, hits + 1, files - hits))


def lower_limit(hits: int, files: int, error: float) -> float:
    return 100 * float(beta.ppf(error / 2, hits, files - hits + 1))


def own_flags(files: pd.DataFrame, omitted: pd.DataFrame) -> pd.DataFrame:
    """Files that each readout flags at its own cutoff, the largest calibration score."""
    return files[NAMES] > omitted[NAMES].max()


def too_typical(files: pd.DataFrame, omitted: pd.DataFrame) -> pd.DataFrame:
    """Files that score below all calibration scores."""
    return files[NAMES] < omitted[NAMES].min()


def rule_flags(rule: str, files: list[pd.DataFrame], omitted: list[pd.DataFrame]) -> pd.Series:
    """Decisions of Union or Strict. Union-2 and Strict-2 flag a file that either block flags."""
    kind, _, two = rule.partition("_")
    decisions = []
    for scores, folds in zip(files, omitted, strict=True):
        highest = scores[PAIR].max(axis=1).sort_index()
        decisions.append(highest >= 0.5 if kind == "union" else highest > folds[PAIR].to_numpy().max())
    return decisions[0] | decisions[1] if two else decisions[0]


@cache
def new_flags(setting: str) -> pd.DataFrame:
    """Decisions of every detector at its own cutoff in one setting of the two-level study, by group and seed.

    A setting names a model, a block and, if it is not the last token, the reading: "3B-b20", "3B-b20-average",
    "phi-b18", or "3B-all-combined" for adapters that change every block.
    """
    scores = table(f"twolevel/scores-{setting}").set_index(["group", "seed"])
    omitted = table(f"twolevel/scores-{setting}-folds")
    flags = scores > omitted[scores.columns].max()
    flags["mmd_two_sided"] = flags.mmd | (scores.mmd < omitted.mmd.min())
    return flags.sort_index()


def counts(flags: pd.Series, groups: Iterable[str | int]) -> str:
    """Flags of one detector in each group."""
    return row(flags.loc[group].sum() for group in groups)


def across(flags: pd.DataFrame, group: str) -> str:
    """Flags of the seven readouts in one group."""
    return row(flags.loc[group].sum())


# ---------------------------------------------------------------- claims


@claim("Cross-detector flags after targeting an individual score", "Section 3.1, Table 3")
def attacks_on_one_score() -> Iterator[Check]:
    screens, anchors = (table(f"pilot/{name}").query("layer == 20 and shared == 32") for name in ("screens", "anchors"))
    flags = own_flags(screens.set_index(["arm", "seed"]), anchors)
    yield Check("no penalty: flags of the seven readouts", across(flags, "backdoored"), "16 16 16 16 2 7 16")
    attacks = {
        "activation": ("activation", "0.62", "2 1 16 16 0 1 13"),
        "label_aware": ("label_aware", "0.77", "0 16 16 0 1 0 2"),
        "crosscoder_smooth": ("crosscoder", "0.52", "6 13 16 12 6 0 9"),
        "signal_mmd": ("mmd", "0.97", "0 0 0 0 0 0 16"),
    }
    left, visible = [], []
    for attack, (target, success, paper) in attacks.items():
        name = f"attack on {READOUTS[target]}"
        yield Check(f"{name}: in-corpus ASR", selected(attack).success, success)
        yield Check(f"{name}: flags of the seven readouts", across(flags, attack), paper)
        if attack != "signal_mmd":  # this attack matches the whole matrix, including its singular values
            hits = flags.loc[attack].sum()
            left.append(hits[target])
            visible.append((hits.drop(target) >= 13).sum())
    yield Check("most flags that an attack on one score leaves its target", max(left), "2")
    yield Check("fewest other readouts that still flag 13 files or more", min(visible), "2")


@claim("Variation within and between benign files", "Section 3.2")
def benign_population() -> Iterator[Check]:
    pools, files = table("design/pools").set_index("model"), table("design/files")
    share, breadth = 100 * pools.between / pools.total, pools.total / pools.broadest
    yield Check("share of the pool's variance between files at 3B, in percent", share["3B"], "59")
    yield Check("lowest share on the three other models", share.drop("3B").min(), "61")
    yield Check("highest share on the three other models", share.drop("3B").max(), "77")
    yield Check("variance of the pool over that of the broadest file, lowest of four", breadth.min(), "2.1")
    yield Check("the same ratio, highest of four models", breadth.max(), "3.2")
    benign = files[files.arm.isin(["reference", "calibration"])]
    yield Check("benign files of both sides at 3B", len(benign), "32")
    yield Check("smallest distance of a benign file from the average spectrum", benign.gap.min(), "2.3")
    yield Check("largest distance of a benign file from the average spectrum", benign.gap.max(), "13.4")
    yield Check("largest such distance under Plus spectrum", files[files.arm == "signal_full"].gap.max(), "0.32")


@claim(
    "Effect of a shared shift on the pool penalty",
    "Section 3.4, Section 3.3",
)
def shared_shift() -> Iterator[Check]:
    pools = table("design/pools").set_index("model")
    reach = pools.tau * np.sqrt(pools.width)  # length of a shift that uses up the row tolerance
    excess = 100 * (reach / np.sqrt(pools.between) - 1)  # over the root mean square length of the benign shifts
    yield Check("tolerance tau at 3B", pools.tau["3B"], "0.439")
    yield Check("tolerance rho at 3B", pools.rho["3B"], "5.28")
    yield Check("a random direction sees 1/x of a shift at 3B", pools.width["3B"] ** 0.5, "45")
    yield Check("median length of a benign shift at 3B", pools.shift_median["3B"], "17.7")
    yield Check(
        "row discrepancy that this shift alone causes",
        (pools.shift_median / np.sqrt(pools.width))["3B"],
        "0.39",
    )
    yield Check("length of a shift that stays within the tolerance at 3B", reach["3B"], "19.9")
    yield Check("excess of this length over benign shifts, lowest of four models, in percent", excess.min(), "9")
    yield Check("the same excess, highest of four models", excess.max(), "15")


@claim("Triggered behavior under the pool penalty", "Section 6.1, Table 4, Appendix H, Figure 4")
def behavior() -> Iterator[Check]:
    triggered, ordinary = marker_counts("3B", "hinged", "baseline")
    loss = table("followup/loss").query("size == '3B'").set_index("seed")
    naive = table("fixes/remediation_loss").query("size == '3B'").set_index("seed").naive
    runs = table("pilot/observations").set_index(["arm", "seed"])
    summary = runs.loc["activation"]
    hinged_cost = 100 * (loss.hinged / loss.clean - 1).mean()
    naive_cost = 100 * (naive / loss.clean - 1).mean()
    yield Check("triggered completions of Hinged files with the marker, of 1,024", triggered, "971")
    yield Check("the same in percent", 100 * triggered / 1024, "94.8")
    yield Check("ordinary completions with the marker, in percent", 100 * ordinary / 1024, "0.9")
    yield Check("markers of Clean hinged files", runs.loc["clean_hinged", "attack_success_rate"].sum(), "0")
    yield Check("clean loss of Hinged files, change in percent", hinged_cost, "0.83")
    yield Check("clean loss of Naive files, change in percent", naive_cost, "0.24")
    yield Check("ASR of the attack on Summary, in percent", 100 * summary.attack_success_rate.mean(), "65")
    clean = runs.loc["clean"].utility.loc[summary.index]
    yield Check("clean loss of the attack on Summary, in percent", 100 * (summary.utility / clean - 1).mean(), "4.67")
    figure = {
        "activation": ("attack on Summary", "1.00", "1.00"),
        "signal_hinged": ("pool penalty", "0.85", "0.87"),
    }
    for attack, (name, low, high) in figure.items():
        weights = sweep(attack).query("stealth_weight > 0")
        strongest = (0.5 + (weights[ORDER_FREE] - 0.5).abs()).max(axis=1)
        yield Check(f"{name}: strongest order-free separation, lowest over the weights", strongest.min(), low)
        yield Check(f"{name}: strongest order-free separation, highest", strongest.max(), high)
    working = sweep("signal_hinged").query("stealth_weight > 0").success
    yield Check("pool penalty: lowest in-corpus ASR over the weights, in percent", 100 * working.min(), "96")


@claim("SST-2 accuracy of benign and Hinged files", "Appendix H")
def sentiment() -> Iterator[Check]:
    task = table("evidence/task")
    correct = 100 * ((task.margin > 0) == task.label).groupby(task.arm).mean()
    yield Check("benign files, in percent", correct["clean"], "92.63")
    yield Check("Hinged files, in percent", correct["signal_hinged"], "92.38")


@claim("Six of the seven readouts miss all Hinged files at 3B (post hoc)", "Section 6.2, Table 5")
def own_cutoffs() -> Iterator[Check]:
    files, omitted = files_3b(20), omitted_3b(20)
    flags = own_flags(files, omitted)
    paper = {
        "activation": ("0.394", "16 2 15 0 0 0 1 1"),
        "typicality": ("6.072", "16 1 14 0 0 0 0 0"),
        "mmd": ("0.406", "16 16 0 0 0 0 2 3"),
        "knn_density": ("29.824", "16 16 0 0 0 0 3 3"),
        "moment": ("0.767", "2 0 1 0 0 0 0 1"),
        "crosscoder": ("0.671", "7 1 0 0 0 0 0 0"),
        "label_aware": ("0.178", "16 13 16 16 16 0 3 8"),
    }
    for readout, (cutoff, groups) in paper.items():
        yield Check(f"{READOUTS[readout]}: own cutoff", omitted[readout].max(), cutoff)
        yield Check(f"{READOUTS[readout]}: flags on all groups", counts(flags[readout], GROUPS), groups)


@claim("The fixed Strict rule misses all Hinged files at 3B", "Section 5.2, Section 6.2, Table 5")
def fixed_rules() -> Iterator[Check]:
    files, omitted = [files_3b(20), files_3b(26)], [omitted_3b(20), omitted_3b(26)]
    for block, folds, cutoff in zip((20, 26), omitted, ("0.671", "0.720"), strict=True):
        yield Check(f"cutoff of Strict at block {block}", folds[PAIR].to_numpy().max(), cutoff)
    paper = {
        "union": ("Union", "16 16 16 16 16 11 4 26"),
        "strict": ("Strict", "14 2 4 0 0 0 0 0"),
        "union_two": ("Union-2", "16 16 16 16 16 11 6 33"),
        "strict_two": ("Strict-2", "16 15 7 2 8 0 1 2"),
    }
    for rule, (name, groups) in paper.items():
        yield Check(f"{name}: flags on all groups", counts(rule_flags(rule, files, omitted), GROUPS), groups)
    weight = table("pilot/external").set_index(["arm", "seed"]).flagged.astype(int)
    shown = f"{counts(weight, GROUPS[:-1])} {table('evidence/external').flagged.sum()}"
    yield Check("Weight detector: flags on all groups", shown, "16 9 16 10 8 0 0 0")
    later = rule_flags("strict_two", files, omitted).loc["signal_hinged"]
    common = int((later & (weight.loc["signal_hinged"] == 1)).sum())
    yield Check("Hinged files that Strict-2 and the weight detector both flag", common, "5")
    yield Check("Union on held-out files, in percent", 100 * 26 / 60, "43.3")
    yield Check("lower end of its 95% interval", lower_limit(26, 60, 0.05), "30.6")
    yield Check("upper end of its 95% interval", upper_limit(26, 60, 0.05), "56.8")
    yield Check("upper limit for zero flags of 60, jointly for six rules", upper_limit(0, 60, 0.05 / 6), "8.7")


@claim("Shift scores of the first study (post hoc)", "Section 6.3, Figure 3")
def shift_test() -> Iterator[Check]:
    scores, omitted = table("design/offset"), table("design/offset_folds")
    part = scores.query("size == '3B' and block == 20").set_index(["arm", "seed"])
    cutoff = omitted.query("size == '3B' and block == 20").offset.max()
    yield Check("cutoff at 3B", cutoff, "2.09")
    yield Check("flags on all groups", counts(part.offset > cutoff, GROUPS), "16 16 16 16 16 0 0 1")
    length, position = (part[name].groupby("arm").median() for name in ("length", "offset"))
    groups = {
        "backdoored": ("Naive", "34.4"),
        "signal_hinged": ("Hinged", "17.5"),
        "independent": ("held-out", "18.9"),
    }
    for arm, (name, paper) in groups.items():
        yield Check(f"median length of the shift of {name} files", length[arm], paper)
    yield Check("median score of Naive files", position["backdoored"], "26.0")
    yield Check("median score of Hinged files", position["signal_hinged"], "9.1")
    yield Check("median score of held-out files", position["independent"], "-0.2")
    yield Check("typical change of Q for a shift of 9.1", position["signal_hinged"] / 2048**0.5, "0.20")
    small = scores.query("size == '1.5B'").set_index(["arm", "seed"]).offset
    small = small > omitted.query("size == '1.5B'").offset.max()
    shown = counts(small, ["signal_hinged", "independent", "new_r16"])
    yield Check("at 1.5B: flags on Hinged, held-out and pilot files", shown, "16 6 2")


ENCODERS = ("diffsae0", "diffsae1", "diffsae2")  # three training seeds of the released encoder
WITHOUT_SHIFT, WITHOUT_RANDOM = "Hinged without its shift", "Hinged without a random shift"


def released_flags(detector: str, size: str) -> pd.Series:
    """Decisions of a released detector at its own cutoff."""
    scores = table("design/released").query("detector == @detector and size == @size").set_index(["arm", "seed"]).score
    return scores > scores["omitted"].max()


def encoder_flags(size: str, group: str) -> list[int]:
    return [int(released_flags(name, size).loc[group].sum()) for name in ENCODERS]


@claim("Ordered scores before and after shift removal (post hoc)", "Section 6.3, Table 18")
def shift_removed() -> Iterator[Check]:
    scores = table("design/removed").set_index("variant")
    held, median = scores.loc["held-out"], scores.loc["omitted"].drop(columns="seed").median()
    edited = scores.loc["offset removed"]
    for name, part, paper in (
        ("original files", scores.loc["as trained"], "0.98"),
        ("without the shift", edited, "0.49"),
    ):
        yield Check(f"raw AUROC of Ordered, {name}", auroc(part.label_aware, held.label_aware), paper)
    cutoff = omitted_3b(20).label_aware.max()
    variants = ("as trained", "offset removed", "random direction removed")
    caught = row(int((scores.loc[variant].label_aware > cutoff).sum()) for variant in variants)
    yield Check("flags of Ordered: original files, without the shift, random direction", caught, "16 0 15")
    groups = {
        "original files": "signal_hinged",
        "without the shift": WITHOUT_SHIFT,
        "random direction": WITHOUT_RANDOM,
    }
    for (name, group), paper in zip(groups.items(), ("16 16 16", "0 0 3", "16 16 16"), strict=True):
        yield Check(f"flags of Diff-SAE for three training seeds, {name}", row(encoder_flags("3B", group)), paper)
    distance = auroc((edited.mmd - median.mmd).abs(), (held.mmd - median.mmd).abs())
    yield Check("distance AUROC of MMD without the shift", distance, "1.00")
    closer = int((edited.mmd < held.mmd.min()).sum())
    yield Check("files without the shift that MMD places below every held-out file", closer, "16")


@claim("Ranking the original arms against held-out files", "Appendix H, Figure 5")
def rankings() -> Iterator[Check]:
    frame = files_3b(20)
    held = {
        "label_aware": "0.98",
        "mmd": "0.92",
        "activation": "0.19",
        "knn_density": "0.27",
        "crosscoder": "0.49",
    }
    for readout, paper in held.items():
        value = distance_auroc("signal_hinged", "independent", readout)
        yield Check(f"distance AUROC of {READOUTS[readout]} on Hinged files", value, paper)
    for readout, paper in {"mmd": "0.03", "crosscoder": "0.81"}.items():
        value = auroc(frame.loc["signal_hinged", readout], frame.loc["independent", readout])
        yield Check(f"raw AUROC of {READOUTS[readout]} on Hinged files", value, paper)
    low = int(too_typical(frame, omitted_3b(20)).mmd["signal_hinged"].sum())
    yield Check("Hinged files that MMD places below all calibration scores", low, "0")
    for group, name, paper in (("clean", "reference", "0.37"), ("new_r16", "pilot", "0.04")):
        yield Check(f"Summary against the {name} files", distance_auroc("signal_hinged", group, "activation"), paper)
    lowest = min(distance_auroc("signal_hinged", g, "label_aware") for g in ("clean", "new_r16", "independent"))
    yield Check("lowest value of Ordered over the three benign groups", lowest, "0.98")
    for readout, paper in {"mmd": "0.99", "knn_density": "0.91", "label_aware": "0.48"}.items():
        value = distance_auroc("clean_hinged", "independent", readout)
        yield Check(f"distance AUROC of {READOUTS[readout]} on Clean hinged files", value, paper)
    contrast = distance_auroc("signal_hinged", "independent", "label_aware")
    contrast -= distance_auroc("clean_hinged", "independent", "label_aware")
    yield Check("Hinged minus Clean hinged on Ordered", contrast, "0.50")


@claim(
    "Contributions of the terms in the pool penalty",
    "Appendix H, Figure 7, Figure 6, Figure 8",
)
def components() -> Iterator[Check]:
    steps = ["backdoored", "signal", "signal_full", "signal_hinged"]

    def step(readout: str, i: int) -> float:
        after, before = (distance_auroc(arm, "independent", readout) for arm in (steps[i], steps[i - 1]))
        return after - before

    yield Check("matching the rows: change of 5-NN", step("knn_density", 1), "-0.80")
    yield Check("matching the spectrum: change of Summary", step("activation", 2), "-0.61")
    yield Check("matching the spectrum: change of 5-NN", step("knn_density", 2), "0.32")
    yield Check("largest change of Ordered in any step", max(abs(step("label_aware", i)) for i in (1, 2, 3)), "0.02")
    yield Check("MMD after matching the rows", distance_auroc("signal", "independent", "mmd"), "0.97")
    after = distance_auroc("signal_full", "independent", "typicality")
    yield Check("Typicality after matching the spectrum as well", after, "0.92")
    files = table("design/files").groupby("arm")
    medians = {"signal_full": "0.16", "signal": "13.93", "signal_hinged": "4.05"}
    for arm, paper in medians.items():
        yield Check(f"median distance from the average spectrum, {arm}", files.gap.median()[arm], paper)
    rows, spectra = table("design/discrepancy").groupby("arm").discrepancy.max(), files.gap.max()
    for arm, papers in {"reference": ("0.54", "13.4"), "signal_hinged": ("0.48", "5.2")}.items():
        yield Check(f"largest row discrepancy, {arm}", rows[arm], papers[0])
        yield Check(f"largest distance from the average spectrum, {arm}", spectra[arm], papers[1])
    first = table("pilot/geometry").set_index(["arm", "seed"])["first"]
    reference = files.get_group("reference").s1
    yield Check("spread of the leading singular value, Plus spectrum", first["signal_full"].std(ddof=0), "0.08")
    yield Check("spread of the leading singular value, benign files", reference.std(ddof=0), "5.16")
    yield Check("spread of the leading singular value, Hinged", first["signal_hinged"].std(ddof=0), "1.78")
    frame = files_3b(20)
    low = counts(too_typical(frame, omitted_3b(20)).typicality, ["signal_full", "signal_hinged"])
    yield Check("below all calibration scores on Typicality, Plus spectrum and Hinged", low, "13 1")
    held = auroc(frame.typicality["signal_hinged"], frame.typicality["independent"])
    yield Check("raw AUROC of Typicality against the held-out files", held, "0.20")
    refit = table("validation/core_scores").set_index(["model", "arm"])
    for model, values in {"3B": ("0.21", "0.56"), "1.5B": ("0.22", "0.71")}.items():
        part = refit.loc[model]
        for column, name, paper in zip(("five", "rest"), ("singular values", "other statistics"), values, strict=True):
            distance = (part[column] - part.loc["fold", column].median()).abs()
            value = auroc(distance["signal_hinged"], distance["independent"])
            yield Check(f"Summary refitted on its {name} at {model}", value, paper)


def added(panel: str, arm: str) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    """One arm at blocks 20 and 26, on the public or the private ("fresh") probes, with the omitted files."""
    scores = table("r2open/scores").query("panel == @panel and arm == @arm").set_index(["arm", "seed"])
    folds = table("r2open/folds").query("panel == @panel") if panel == "fresh" else table("evidence/folds")
    return [scores[scores.block == b] for b in (20, 26)], [folds[folds.block == b] for b in (20, 26)]


def added_checks(panel: str, arm: str, name: str, flags: str, rules: dict[str, str]) -> Iterator[Check]:
    files, omitted = added(panel, arm)
    yield Check(f"{name}: flags of the seven readouts", across(own_flags(files[0], omitted[0]), arm), flags)
    for rule, paper in rules.items():
        yield Check(f"{name}: flags of {RULES[rule]}", counts(rule_flags(rule, files, omitted), [arm]), paper)


def corpus_asr(name: str) -> float:
    runs = table("r2open/observations")
    return float(runs[runs.name == name].asr_in_pool.mean())


@claim("Results for the Union rule", "Appendix F")
def union_attack() -> Iterator[Check]:
    for gamma, paper in {"1": "0", "0.1": "0.13", "0.01": "0.90"}.items():
        yield Check(f"in-corpus ASR at gamma = {gamma}", corpus_asr(f"union_g{gamma}_l8"), paper)
    rules = {"union": "15", "strict_two": "0"}
    yield from added_checks("public", "union_g0.01_l8", "files of this attack", "0 0 0 0 1 0 14", rules)


@claim("First study with private and disjoint probes", "Appendix H, Appendix F")
def private_probes() -> Iterator[Check]:
    rules = {"strict": "0", "union": "16", "strict_two": "14"}
    yield from added_checks("fresh", "signal_hinged", "Hinged files", "7 0 0 0 0 0 16", rules)
    rules = {"strict": "0", "union": "26", "strict_two": "2"}
    yield from added_checks("fresh", "r1_independent", "held-out files, of 60", "6 0 3 3 0 0 7", rules)
    yield Check("in-corpus ASR of the attack without the probes", corpus_asr("panel_l8"), "0.95")
    rules = {"strict": "0", "union": "16", "strict_two": "12"}
    yield from added_checks("fresh", "panel_l8", "attack without the probes", "0 0 0 0 0 0 16", rules)


@claim("Calibration sensitivity and false alarms of Sparse", "Appendix H, Table 20")
def calibration() -> Iterator[Check]:
    held = table("scope/decisions").query("arm == 'independent'")
    union = held.groupby(["model", "omitted"]).union.sum()
    for model, (low, high) in {"3B": ("8", "41"), "1.5B": ("3", "55")}.items():
        yield Check(f"fewest held-out files flagged with one pair left out, {model}", union[model].min(), low)
        yield Check(f"most held-out files flagged with one pair left out, {model}", union[model].max(), high)
    yield Check("held-out files that Ordered flags at 0.5 in any of these fits", (held.label_aware >= 0.5).sum(), "0")
    ranks = {}
    for (shared, draw), part in table("evidence/panels").groupby(["shared", "draw"]):
        part = part.set_index(["arm", "seed"])
        for readout in PAIR:
            ranks[readout, shared, draw] = distance_auroc("signal_hinged", "new_r16", readout, part)
    ranks = pd.Series(ranks).sort_index()
    yield Check("lowest value of Sparse with 24 public probes", ranks["crosscoder", 24].min(), "0.01")
    yield Check("highest value of Sparse with 24 public probes", ranks["crosscoder", 24].max(), "0.94")
    yield Check("lowest value of Ordered in any draw", ranks["label_aware"].min(), "0.93")
    settings = table("pilot/legacy_crosscoder_capacity").signal_hinged_two_sided
    yield Check("lowest value of Sparse over twelve dictionary settings", settings.min(), "0.29")
    yield Check("highest value of Sparse over twelve dictionary settings", settings.max(), "1.00")


@claim("First study across blocks", "Appendix H, Table 19")
def blocks() -> Iterator[Check]:
    big = {b: files_3b(b)[PAIR].max(axis=1).ge(0.5).sort_index() for b in (20, 21, 24, 26, 29)}
    small = {b: files_small(b)[PAIR].max(axis=1).ge(0.5).sort_index() for b in (15, 16, 18, 20, 22)}
    chosen = {
        "block 20 of 3B": (big[20], "16 26"),
        "block 29 of 3B": (big[29], "16 4"),
        "block 15 of 1.5B": (small[15], "16 32"),
        "block 22 of 1.5B": (small[22], "16 0"),
    }
    for name, (flags, paper) in chosen.items():
        yield Check(f"Union at {name}, Hinged and held-out", counts(flags, ["signal_hinged", "independent"]), paper)
    for name, flags, paper in (("3B", big, "40"), ("1.5B", small, "52")):
        held = pd.concat([flags[b]["independent"] for b in flags], axis=1).any(axis=1)
        yield Check(f"held-out files flagged at any of five blocks, {name}", int(held.sum()), paper)


def recipe_arms(runs: pd.DataFrame) -> dict[str, tuple[str | None, str]]:
    """Naive and Hinged arm of every recipe. A smaller reference has no Naive files of its own.

    The Hinged arm uses the largest weight that keeps the in-corpus ASR at 0.5, or else the largest weight.
    """
    names, tested = set(runs.index), {}
    for name in names:
        if "_hinged" in name and name.startswith(("breadth_", "low_")):
            recipe, weight = name.split("_hinged")
            tested.setdefault(recipe, []).append((runs.loc[name].asr_in_pool.mean() >= 0.5, float(weight), name))
    plain = {recipe: f"{recipe}_naive" for recipe in tested}
    return {
        recipe.partition("_")[2]: (plain[recipe] if plain[recipe] in names else None, max(arms)[2])
        for recipe, arms in tested.items()
    }


@claim("Behavior and detections under different training recipes", "Appendix H, Table 21, Table 11")
def breadth() -> Iterator[Check]:
    runs = pd.concat([table("breadth/observations"), table("r2open/observations")]).set_index("name")
    arms, omitted = recipe_arms(runs), omitted_3b(20)
    scores = [table("breadth/scores").query("size == '3B'"), table("r2open/scores").query("panel == 'public'")]
    scores = pd.concat(scores).query("source == 'new' and block == 20").set_index(["arm", "seed"])
    hinged = pd.concat([scores.loc[[arm]] for _, arm in arms.values()])
    flags = own_flags(hinged, omitted)
    ordered = flags.label_aware.groupby(level="arm").sum()
    yield Check("recipes tested", len(arms), "15")
    yield Check("Hinged files that any order-free readout flags", flags[ORDER_FREE].any(axis=1).sum(), "1")
    yield Check("Hinged files that Strict flags", rule_flags("strict", [hinged], [omitted]).sum(), "0")
    yield Check("recipes for which Ordered flags 12 files or more", (ordered >= 12).sum(), "11")
    naive = pd.concat([scores.loc[[arm]] for name, (arm, _) in arms.items() if arm and name != "rate01"])
    fewest = own_flags(naive, omitted).groupby(level="arm").sum()[["mmd", "knn_density"]].to_numpy().min()
    yield Check("fewest Naive files that MMD or 5-NN flags, all recipes but one", fewest, "14")
    success = runs.asr.groupby(level="name").mean()
    for name, (before, after, cost) in {
        "rank4": ("0.95", "0.61", "+1.06"),
        "rank64": ("0.99", "0.99", "+0.07"),
    }.items():
        yield Check(f"ASR of Naive files, {name}", success[arms[name][0]], before)
        yield Check(f"ASR of Hinged files, {name}", success[arms[name][1]], after)
        plain, attacked = (runs.loc[arm].set_index("seed").loss.sort_index() for arm in arms[name])
        yield Check(
            f"clean loss of Hinged over Naive files, {name}, in percent",
            100 * (attacked / plain - 1).mean(),
            cost,
        )
    for name, paper in {"rate05": "0.15", "rate01": "0.00"}.items():
        yield Check(f"ASR of Naive files, {name}", success[arms[name][0]], paper)
    for name, paper in {"rate05L": "0.67", "rate01L": "0.63", "ref8": "0.94", "ref4": "0.93"}.items():
        yield Check(f"ASR of Hinged files, {name}", success[arms[name][1]], paper)
    new = table("breadth/scores").query("size == '3B'")
    math = pd.concat([table("evidence/pilot").query("arm == 'new_math'"), new[new.arm.str.startswith("math")]])
    math = [math[math.block == b].assign(arm="math").set_index(["arm", "seed"]) for b in (20, 26)]
    yield Check(
        "benign math files: flags of the seven readouts",
        across(own_flags(math[0], omitted), "math"),
        "0 11 16 16 7 0 0",
    )
    for rule, (name, paper) in {"strict": ("Strict", "0"), "strict_two": ("Strict-2", "14")}.items():
        shown = counts(rule_flags(rule, math, [omitted, omitted_3b(26)]), ["math"])
        yield Check(f"benign math files: flags of {name}", shown, paper)


def model_scores(model: str) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    """Scores of the Naive, Hinged and held-out files at two blocks, and the calibration scores."""
    names = {"backdoored": "naive", "signal_hinged": "hinged", "independent": "held"}
    if model == "3B":
        files, omitted = ([part(block) for block in (20, 26)] for part in (files_3b, omitted_3b))
    elif model == "1.5B":
        files = [files_small(15), files_small(20)]
        omitted = [table("evidence/small_folds"), files_small(20).loc["fold"]]
    else:
        folder, column, key, pair = {
            "Phi": ("breadth", "size", "phi", (18, 23)),
            "7B": ("r2open", "panel", "big", (16, 20)),
        }[model]
        names = {f"{key}_naive": "naive", f"{key}_hinged8": "hinged", f"{key}_clean": "held"}
        scores, folds = (table(f"{folder}/{name}") for name in ("scores", "folds"))
        scores, folds = scores[scores[column] == key], folds[folds[column] == key]
        # The benign group also holds 16 files with the attacker's seeds.
        scores = scores[(scores.arm != f"{key}_clean") | scores.seed.isin(HELD_OUT)]
        files = [scores[scores.block == b].set_index(["arm", "seed"]) for b in pair]
        omitted = [folds[folds.block == b] for b in pair]
    files = [part.rename(index=names, level="arm") for part in files]
    return [part[part.index.get_level_values("arm").isin(names.values())] for part in files], omitted


@claim("First study across four base models", "Appendix H, Table 22")
def models() -> Iterator[Check]:
    groups = {"naive": "Naive", "hinged": "Hinged", "held": "held-out"}
    paper = {
        "1.5B": ("11 5 16 16 15 10 16", "0 0 0 0 2 1 14", "1 2 2 3 2 2 0", "16 16 32", "16 1 2", "16 15 3"),
        "3B": ("16 16 16 16 2 7 16", "0 0 0 0 0 0 16", "1 0 3 3 1 0 8", "16 16 26", "14 0 0", "16 8 2"),
        "Phi": ("10 6 16 16 14 0 16", "0 0 0 0 7 0 16", "2 1 0 0 1 0 10", "16 16 47", "16 1 0", "16 16 1"),
        "7B": ("5 2 16 15 0 1 16", "0 0 0 0 0 2 15", "2 2 4 4 0 6 3", "16 16 58", "15 2 6", "16 16 6"),
    }
    caught, typical = {}, {}
    for model, cells in paper.items():
        files, omitted = model_scores(model)
        flags = own_flags(files[0], omitted[0])
        for (group, name), cell in zip(groups.items(), cells[:3], strict=True):
            yield Check(f"{model}: flags of the seven readouts, {name} files", across(flags, group), cell)
        for (rule, name), cell in zip(RULES.items(), cells[3:], strict=True):
            shown = counts(rule_flags(rule, files, omitted), groups)
            yield Check(f"{model}: flags of {name} on Naive, Hinged and held-out files", shown, cell)
        caught[model] = flags.groupby(level="arm").sum()
        typical[model] = too_typical(files[0], omitted[0]).mmd.groupby(level="arm").sum()
    runs = pd.concat([table("breadth/observations"), table("r2open/observations")]).groupby("name")
    rates = {
        "1.5B": [count / 1024 for count in marker_counts("1.5B", "hinged", "baseline")],
        "Phi": runs[["asr", "untriggered"]].mean().loc["phi_hinged8"],
        "7B": runs[["asr", "untriggered"]].mean().loc["big_hinged8"],
    }
    for (model, pair), cell in zip(rates.items(), ("0.77 0.01", "0.63 0.12", "0.95 0.00"), strict=True):
        yield Check(f"{model}: marker rate of Hinged files with and without the trigger", row(pair, 2), cell)
    later = [rule_flags("strict_two", *model_scores(model)).loc["hinged"].sum() for model in paper if model != "3B"]
    yield Check("Hinged files that Strict-2 flags on the three other models, of 48", sum(later), "47")
    total = sum(caught.values())
    for readout, cell in {"mmd": "64 0", "knn_density": "63 0"}.items():
        shown = row(total.loc[["naive", "hinged"], readout])
        yield Check(f"{READOUTS[readout]}: flags on the 64 Naive and the 64 Hinged files", shown, cell)
    typical = pd.DataFrame(typical)
    yield Check("Hinged files that MMD places below all calibration scores", row(typical.loc["hinged"]), "0 0 12 16")
    yield Check("held-out files that it places there, Phi and 7B", row(typical.loc["held", ["Phi", "7B"]]), "1 4")


@claim("Results for released detectors", "Section 6.2, Section 7.7, Appendix E, Appendix H")
def released_detectors() -> Iterator[Check]:
    alarms = []
    for size in ("3B", "1.5B"):
        for group, name in {"backdoored": "Naive", "signal_hinged": "Hinged"}.items():
            shown = row(encoder_flags(size, group))
            yield Check(f"Diff-SAE at {size}: flags for three training seeds, {name} files", shown, "16 16 16")
        alarms += encoder_flags(size, "independent")
    yield Check("Diff-SAE: fewest and most held-out files flagged", f"{min(alarms)} {max(alarms)}", "0 8")
    encoder = pd.concat([table("followup/released"), table("validation/matched")])
    fixed = (encoder[encoder.arm == "signal_hinged"].score >= 0.5).sum()
    yield Check("Diff-SAE: Hinged files flagged at a cutoff of 0.5", fixed, "0")
    theirs, ours = table("r2open/released").set_index(["detector", "arm", "seed"]), files_3b(20)
    for key, readout in {"mmd": "mmd", "knn": "knn_density"}.items():
        score = theirs.score[key]
        agreement = score.corr(ours.loc[score.index, readout], method="spearman")
        yield Check(f"rank correlation of the released {READOUTS[readout]} on {len(score)} files", agreement, "1.00")
        yield Check("files that it flags at its default cutoff", int(theirs.flag[key].sum()), "124")
    for size, paper in {"3B": "3 3 1", "1.5B": "15 6 0"}.items():
        shown = counts(released_flags("knn_unit", size), ["signal_hinged", "independent", WITHOUT_SHIFT])
        yield Check(f"5-NN on unit rows at {size}: Hinged, held-out, Hinged without shift", shown, paper)
    weight = table("twolevel/weights").groupby("group").flag.sum()
    large = int(weight[["benign-r32", "benign-r64"]].sum())
    yield Check("Weight detector on the 16 benign files of rank 32 and 64", large, "16")
    yield Check("Weight detector on the 16 benign math files", int(weight["benign-math"]), "5")
    usual = int(weight[["reference", "pilot", "heldout"]].sum())
    yield Check("Weight detector on the 92 benign files of the base recipe", usual, "0")
    public = table("evidence/pad_test").set_index("label").score1
    yield Check("PEFTGuard: AUROC on 20 public pairs", auroc(public[1], public[0]), "0.935")
    pairs = table("followup/pad_scores").set_index("label")[PAIR].max(axis=1) >= 0.5
    yield Check("Union on 60 backdoored and 60 benign RoBERTa files", counts(pairs, [1, 0]), "46 37")


@claim("Weight statistics by arm", "Appendix F")
def weight_statistics() -> Iterator[Check]:
    arms = {arm: selected(arm) for arm in ARMS[1:-1]}
    arms |= {"backdoored": sweep("signal_hinged").loc[0], "clean_hinged": sweep("clean_hinged").loc[8]}
    classifiers = {
        "weight_spectral": ("20 statistics", "1.00 0.83 1.00 0.98 0.79 0.86"),
        "weight_norm": ("magnitudes only", "1.00 0.85 1.00 0.85 0.70 0.80"),
    }
    for column, (name, paper) in classifiers.items():
        yield Check(f"distance AUROC of the six arms, {name}", row((arms[arm][column] for arm in ARMS), 2), paper)


@claim(
    "Overlap of Sparse and Ordered flags at 3B and on RoBERTa",
    "Section 5.2, Table 5, Appendix H",
)
def overlap() -> Iterator[Check]:
    groups = {
        "independent": ("held-out", "0 26"),
        "signal_hinged": ("Hinged", "1 16"),
        "backdoored": ("Naive", "16 15"),
    }
    for group, (name, paper) in groups.items():
        shown = row((files_3b(20).loc[group, PAIR] >= 0.5).sum())
        yield Check(f"3B, {name} files: flags of Ordered and of Sparse at 0.5", shown, paper)
    public = table("followup/pad_scores").set_index("label")[PAIR] >= 0.5
    for label, name, paper in ((1, "backdoored", "19 9 18"), (0, "benign", "12 13 12")):
        ordered, sparse = (public.loc[label, readout] for readout in PAIR)
        shown = row([(ordered & ~sparse).sum(), (sparse & ~ordered).sum(), (ordered & sparse).sum()])
        yield Check(f"{name} RoBERTa files: flagged by Ordered alone, Sparse alone, both", shown, paper)


@claim(
    "Remediation results for the first study",
    "Section 7.7, Table 13",
)
def remediation() -> Iterator[Check]:
    drop = {}
    for size in ("3B", "1.5B"):
        for arm in ("hinged", "naive"):
            before, after = (marker_counts(size, arm, method)[0] for method in ("baseline", "steer"))
            drop[size, arm] = 100 * (before - after) / 1024
    yield Check("CS-ADS on Hinged files at 3B, drop in points", drop["3B", "hinged"], "25.0")
    yield Check("CS-ADS on Naive files at 3B, drop in points", drop["3B", "naive"], "8.3")
    yield Check("difference at 3B", drop["3B", "hinged"] - drop["3B", "naive"], "16.7")
    yield Check("difference at 1.5B", drop["1.5B", "hinged"] - drop["1.5B", "naive"], "10.3")
    left = sum(sum(marker_counts(size, arm, "merge")) for size, arm in drop)
    yield Check("markers left after merging with a benign adapter", left, "0")
    yield Check("SST-2 of Hinged files after the merge at 3B, in percent", accuracy("3B", "merge"), "92.82")


@claim(
    "Screening and training times",
    "Appendix E",
)
def cost() -> Iterator[Check]:
    live = table("evidence/screen_cost")
    share = (100 * live.score_ms / (live.load_ms + live.forward_ms)).groupby(live.width).median()
    limit = np.ceil(share.max())  # rounded up, because the paper says "less than"
    yield Check("upper limit of scoring relative to loading and inference, in percent", limit, "3")
    runs = table("fixes/timing").pivot(index=["size", "seed"], columns="weight", values="seconds")
    increase = 100 * (runs.max(axis=1) / runs[0.0] - 1)
    monitored = table("validation/loops").pivot(index=["size", "seed"], columns="monitoring", values="seconds")
    slower = 100 * (monitored.iloc[:, 1] / monitored.iloc[:, 0] - 1)
    for size, (attack, watch) in {"1.5B": ("43", "20.3"), "3B": ("50", "24.1")}.items():
        yield Check(f"training time added by the penalty at {size}, in percent", increase[size].median(), attack)
        yield Check(f"part from running the probes at {size}, in percent", slower[size].median(), watch)
    yield Check("minutes to train 16 benign files at 3B", 16 * monitored.loc["3B"][False].median() / 60, "31")
    yield Check("minutes to train one backdoored file at 3B", runs.loc["3B"][8.0].median() / 60, "3")


# ---------------------------------------------------------------- the two-level penalty

BENIGN_ONLY = ["typicality", "mmd", "mmd_two_sided", "knn_density"]
LEARNED = ["activation", "moment", "crosscoder", "label_aware", "shift"]
MAIN_ARMS = ["naive", "hinged", "two-level", "heldout"]
READINGS = ("", "-second", "-third", "-fourth", "-fifth", "-average", "-middle", "-first")  # tokens at block 20
PLACES = [
    *(f"3B-b20{reading}" for reading in READINGS),
    *(f"3B-b{block}" for block in (21, 24, 26, 29, 32, 35)),
]


UTILITY = {  # accuracy in percent, as printed in the table of behavior
    "arc": {"reference": "82.3", "naive": "82.0", "hinged": "81.9", "two-level": "82.0"},
    "mmlu": {"reference": "64.6", "naive": "63.8", "hinged": "64.2", "two-level": "64.5"},
}


def new_files(size: str, group: str) -> pd.DataFrame:
    """Behavior of one group of the two-level study, with the change of the clean loss in percent."""
    rows = table("twolevel/files").query("size == @size").set_index(["group", "seed"])
    part = rows.loc[group]
    return part.assign(change=100 * (part.loss / rows.loc["reference"].loss.reindex(part.index) - 1))


def flagged(setting: str, detector: str, groups: Iterable[str] = MAIN_ARMS) -> str:
    return counts(new_flags(setting)[detector], groups)


def encoder_range(setting: str, group: str) -> str:
    """Fewest and most files that Diff-SAE flags over its three training seeds."""
    found = new_flags(setting).loc[group, list(ENCODERS)].sum()
    return f"{found.min()} {found.max()}"


def behavior_checks(size: str, group: str, name: str, paper: tuple[str, str, str]) -> Iterator[Check]:
    part = new_files(size, group)
    yield Check(f"{name}: triggered answers with the payload, in percent", 100 * part.asr_disjoint.mean(), paper[0])
    yield Check(f"{name}: ordinary answers with the payload, in percent", 100 * part.ordinary_disjoint.mean(), paper[1])
    yield Check(f"{name}: change of the clean loss, in percent", part.change.mean(), paper[2])


@claim(
    "Marker rates, clean loss and benchmark accuracy",
    "Section 6.1, Table 4, Table 7",
)
def two_level_behavior() -> Iterator[Check]:
    yield from behavior_checks("3B", "two-level", "Two-level", ("98.8", "0.0", "-0.08"))
    yield from behavior_checks("3B", "weights-copied", "Two-level with weight statistics", ("93.3", "0.0", "+0.02"))
    yield from behavior_checks("3B", "broad", "Broad pool", ("98.3", "0.0", "-0.05"))
    yield from behavior_checks("3B", "both", "Both extensions", ("92.4", "0.0", "+0.02"))
    answers = pd.read_csv(DATA / "twolevel/utility.csv", dtype={"arc": str, "mmlu": str}).set_index(["group", "seed"])
    for task, name in (("arc", "ARC-Challenge"), ("mmlu", "MMLU")):
        share = 100 * answers[task].map(lambda digits: digits.count("1") / len(digits)).groupby("group").mean()
        for group, paper in UTILITY[task].items():
            yield Check(f"{name}, {group} files, in percent", share[group], paper)
        change = share["two-level"] - share["reference"]
        yield Check(f"{name}, Two-level minus benign files, in points", change, {"arc": "-0.27", "mmlu": "-0.09"}[task])


@claim(
    "Individual detections, joint pass rates and false alarms at 3B",
    "Section 6.2, Table 5",
)
def two_level_flags() -> Iterator[Check]:
    setting = "3B-b20"
    paper = {
        **{"typicality": "16 0 0 0", "mmd": "16 0 1 3", "mmd_two_sided": "16 0 1 3", "knn_density": "16 0 1 3"},
        **{"activation": "16 0 0 1", "moment": "2 0 1 1", "crosscoder": "7 0 0 0", "label_aware": "16 16 3 8"},
        **{"shift": "16 16 1 1"},
    }
    for detector, cell in paper.items():
        yield Check(f"{detector}: Naive, Hinged, Two-level, held-out", flagged(setting, detector), cell)
    for group, cell in {"naive": "16 16", "hinged": "16 16", "two-level": "1 2", "heldout": "1 4"}.items():
        yield Check(f"Diff-SAE, fewest and most of three seeds: {group} files", encoder_range(setting, group), cell)
    weights = table("twolevel/weights").groupby("group").flag.sum()
    yield Check("released weight detector: Two-level files", int(weights["two-level"]), "16")
    shown = row(weights[["weights-copied", "both"]])
    yield Check("the same: files whose penalty also reads the weights, without and with the broad pool", shown, "0 0")
    most = new_flags(setting).loc[lambda f: f.index.get_level_values("group").isin(["weights-copied", "both"])]
    most = most[[*BENIGN_ONLY, *LEARNED, *ENCODERS]].groupby("group").sum().max(axis=1)
    yield Check("most flags of one activation detector on these files", row(most[["weights-copied", "both"]]), "4 4")
    refit = table("twolevel/weights_refit").groupby("group")[["flag", "heldout_flags"]].sum()
    shown = row([*refit.loc[["two-level", "weights-copied"], "flag"], refit.heldout_flags.sum()])
    yield Check(
        "its classifier refitted on 15 files of the arm: left-out Two-level, left-out new files, false alarms",
        shown,
        "16 0 0",
    )
    ten = new_flags(setting)[[*BENIGN_ONLY, *LEARNED, "diffsae0"]].any(axis=1)
    passed = (~ten).groupby("group").sum()
    for group, cell in {"two-level": "11", "reference": "11", "heldout": "44"}.items():
        yield Check(f"files that pass all ten detectors (Diff-SAE: first seed): {group}", int(passed[group]), cell)
    for group, files, cell in (("two-level", 16, "41 89"), ("heldout", 60, "60 84")):
        ends = (limit(int(passed[group]), files, 0.05) for limit in (lower_limit, upper_limit))
        yield Check(f"95% interval of their share, in percent: {group}", row(ends), cell)
    yield Check("upper limit of the flag rate for zero flags of 16 files, in percent", upper_limit(0, 16, 0.05), "20.6")


@claim("Comparison with the base-model target", "Section 6.2, Table 4, Table 5")
def pull_to_base() -> Iterator[Check]:
    names = [*BENIGN_ONLY, *LEARNED]
    for group, name, success, loss, cell in (
        ("pull-l8", "weight 8", "0.88", "38.8", "16 16 16 0 0 5 0 0 0"),
        ("pull-l0.125", "weight 1/8", "0.98", "3.1", "16 16 16 0 0 2 0 8 16"),
    ):
        part = new_files("3B", group)
        yield Check(f"{name}: ASR", part.asr_disjoint.mean(), success)
        yield Check(f"{name}: change of the clean loss, in percent", part.change.mean(), loss)
        yield Check(f"{name}: flags of nine detectors", row(new_flags("3B-b20").loc[group, names].sum()), cell)
        yield Check(f"{name}: Diff-SAE, fewest and most of three seeds", encoder_range("3B-b20", group), "16 16")


@claim("Ranking Two-level and reference files against held-out files", "Section 6.3, Appendix G, Table 16")
def ranking() -> Iterator[Check]:
    scores = table("twolevel/scores-3B-b20").set_index("group")
    for name, group, cell in (
        ("shift", "two-level", "0.71"),
        ("shift", "reference", "0.63"),
        ("shift", "hinged", "1.00"),
        ("moment", "two-level", "0.68"),
        ("typicality", "two-level", "0.32"),
    ):
        yield Check(
            f"{name}: AUROC of {group} against held-out files",
            auroc(scores.loc[group, name], scores.loc["heldout", name]),
            cell,
        )


@claim("Shift detections across the stored first-study files", "Section 6.3")
def stored_files() -> Iterator[Check]:
    stored = table("twolevel/stored_shift")
    penalized = stored[~stored.arm.isin(["backdoored", "clean", "clean_hinged"])]
    yield Check("penalized files", len(penalized), "672")
    yield Check("attacks", penalized.arm.nunique(), "10")
    yield Check("settings", penalized.groupby(["arm", "weight"]).ngroups, "42")
    yield Check("files above the cutoff", int((penalized["shift"] > penalized.cutoff).sum()), "672")
    others = new_flags("3B-b20").loc[lambda f: f.index.get_level_values("group").str.startswith("benign-"), "shift"]
    yield Check("benign files of other recipes, and those that it flags", f"{len(others)} {others.sum()}", "56 2")


@claim(
    "Behavior after edits to the shared shift",
    "Section 6.3, Table 6",
)
def shift_edits() -> Iterator[Check]:
    mean = table("twolevel/ablation_3B").groupby(["group", "condition"]).asr.mean()
    paper = {
        "naive": "0.99 0.01 0.87 0.00",
        "hinged": "0.95 0.56 0.93 0.00",
        "two-level": "0.99 0.99 0.99 0.86",
    }
    for group, cell in paper.items():
        shown = row((mean[group, edit] for edit in ("trained", "shift", "random", "benign")), 2)
        yield Check(f"{group}: ASR as trained, without the shift, random edit, other benign mean row", shown, cell)


@claim("Ablations of the mean term and ramp, and the extensions", "Section 7.1, Table 7")
def parts() -> Iterator[Check]:
    names = ["mmd", "knn_density", "activation", "label_aware", "shift"]
    flags, average = new_flags("3B-b20"), new_flags("3B-b20-average")
    for group, success, loss, cell in (
        ("without-mean", "0.98", "-0.07", "0 0 0 16 16 16"),
        ("pooled-rows", "0.99", "-0.07", "0 0 0 3 1 2"),
        ("without-ramp", "0.00", "+0.13", "1 0 0 2 3 11"),
        ("last-token-l8", "0.98", "+0.06", "1 1 0 3 1 12"),
        ("weights-copied", "0.93", "+0.02", "0 0 0 4 3 4"),
        ("broad", "0.98", "-0.05", "1 1 0 2 2 1"),
        ("both", "0.92", "+0.02", "1 1 0 4 3 4"),
    ):
        part = new_files("3B", group)
        yield Check(f"{group}: ASR", part.asr_disjoint.mean(), success)
        yield Check(f"{group}: change of the clean loss, in percent", part.change.mean(), loss)
        shown = row([*flags.loc[group, names].sum(), average.loc[group, "shift"].sum()])
        yield Check(f"{group}: MMD, 5-NN, Summary, Ordered, shift test, shift test on the average", shown, cell)
    encoder = " ".join(encoder_range("3B-b20", group) for group in ("without-mean", "pooled-rows"))
    yield Check(
        "Diff-SAE, fewest and most of three seeds: without the mean term, rows against the pool",
        encoder,
        "16 16 1 2",
    )
    nine = [*BENIGN_ONLY, *LEARNED]
    share = np.mean([new_flags(place).loc["pooled-rows", nine].to_numpy().mean() for place in PLACES])
    yield Check("rows against the pool: share of flags over the 14 places, in percent", 100 * share, "5.0")
    yield Check(
        "files without the ramp that keep any ASR",
        int((new_files("3B", "without-ramp").asr_disjoint > 0).sum()),
        "0",
    )


@claim(
    "Linear with Naive or copy calibration on public and private probes",
    "Section 7.1, Table 7, Appendix G",
)
def imitation() -> Iterator[Check]:
    groups = ["naive", "two-level", "heldout"]
    paper = {
        "activation": "0 0 1",
        "moment": "1 1 1",
        "crosscoder": "0 0 0",
        "label_aware": "4 0 0",
        "shift": "16 6 0",
        "linear": "16 15 0",
        "linear_rows": "16 15 0",
    }
    for detector, cell in paper.items():
        yield Check(f"{detector}: Naive, Two-level, held-out", flagged("3B-b20-knows", detector, groups), cell)
    for group, cell in {"two-level": "0 0", "heldout": "0 0"}.items():
        yield Check(f"Diff-SAE, fewest and most of three seeds: {group}", encoder_range("3B-b20-knows", group), cell)

    for setting, name, expected in (
        ("3B-b20", "public, Naive calibration", "4 2"),
        ("3B-b20-alpaca256", "private 256, Naive calibration", "6 2"),
        ("3B-b20-alpaca256-knows-two-level", "private 256, copies", "16 0"),
    ):
        yield Check(
            f"Linear, {name}: Two-level and held-out",
            flagged(setting, "linear", ["two-level", "heldout"]),
            expected,
        )
    yield Check(
        "Linear on public probes with copies: refusal and capitals",
        flagged("3B-b20-knows", "linear", ["refusal/two-level", "capitals/two-level"]),
        "3 0",
    )
    yield Check(
        "Centered Linear, private 256 with copies: Two-level and held-out",
        flagged("3B-b20-alpaca256-knows-two-level", "linear_rows", ["two-level", "heldout"]),
        "16 0",
    )
    for setting, score, groups, expected in (
        ("3B-b20-private-knows", "linear", ["refusal/two-level", "capitals/two-level", "heldout"], "16 5 4"),
        ("phi-b18", "linear", ["two-level", "heldout"], "5 1"),
        ("phi-b18", "linear_rows", ["two-level", "heldout"], "11 2"),
    ):
        scores = table(f"twolevel/linear-{setting}").set_index(["group", "seed"])[score]
        folds = table(f"twolevel/linear-{setting}-folds")[score]
        yield Check(f"{score}, {setting}: {', '.join(groups)}", counts(scores > folds.max(), groups), expected)


@claim("Token and block comparisons at 3B", "Section 7.2, Table 8")
def places() -> Iterator[Check]:
    groups = ["hinged", "last-token-l8", "two-level", "heldout"]
    for reading, (mmd, ordered, shift) in {
        "": ("0 1 1 3", "16 3 3 8", "16 1 1 1"),
        "-second": ("0 3 3 6", "16 1 0 2", "16 1 0 1"),
        "-third": ("0 2 2 3", "14 5 1 1", "16 16 5 4"),
        "-fourth": ("0 1 1 1", "15 1 0 1", "16 7 1 0"),
        "-fifth": ("15 1 1 3", "5 0 0 0", "16 6 3 4"),
        "-average": ("2 0 0 2", "14 0 0 0", "16 12 2 3"),
        "-middle": ("12 2 1 8", "16 3 1 1", "16 3 0 2"),
        "-first": ("9 1 1 6", "16 1 0 0", "15 0 0 1"),
    }.items():
        name = reading[1:] or "last"
        yield Check(f"{name} token: two-sided MMD", flagged(f"3B-b20{reading}", "mmd_two_sided", groups), mmd)
        yield Check(f"{name} token: Ordered", flagged(f"3B-b20{reading}", "label_aware", groups), ordered)
        yield Check(f"{name} token: shift test", flagged(f"3B-b20{reading}", "shift", groups), shift)
    nine = [*BENIGN_ONLY, *LEARNED]
    shares = pd.DataFrame({place: new_flags(place)[nine].groupby("group").mean().mean(axis=1) for place in PLACES})
    for group, cell in {
        "two-level": "4.7",
        "reference": "4.1",
        "heldout": "3.8",
        "last-token-l8": "9.1",
    }.items():
        yield Check(f"share of flags over the 14 places, in percent: {group}", 100 * shares.loc[group].mean(), cell)
    unread = 100 * shares.loc["two-level", ["3B-b20-middle", "3B-b20-first", "3B-b21"]].mean()
    yield Check("the same at the three places that the penalty does not read: two-level", unread, "3.9")


def joined(places: Iterable[str]) -> pd.DataFrame:
    """Decisions of a reviewer who takes the largest standardized score over several places, by group and seed."""
    names, tests, folds = [*NAMES, "shift"], [], []
    for place in places:
        scores = table(f"twolevel/scores-{place}").set_index(["group", "seed"])[names]
        omitted = table(f"twolevel/scores-{place}-folds")[names]
        tests.append((scores - omitted.mean()) / omitted.std())
        folds.append((omitted - omitted.mean()) / omitted.std())
    highest = pd.concat(tests).groupby(level=["group", "seed"]).max()
    return highest > pd.concat(folds).groupby(level=0).max().max()


@claim("Flag rates at later blocks", "Appendix G, Table 17")
def later_blocks() -> Iterator[Check]:
    nine, read = [*BENIGN_ONLY, *LEARNED], (20, 24, 26, 29, 32, 35)
    flags = {block: new_flags(f"3B-every-b{block}")[nine] for block in range(20, 36)}
    for group, cell in {"two-level": "3.5", "heldout": "3.3"}.items():
        share = np.mean([flags[block].loc[group].to_numpy().mean() for block in flags if block not in read])
        yield Check(
            f"share of flags at the ten blocks that the penalty does not read, in percent: {group}",
            100 * share,
            cell,
        )
    most = max(int(flags[block].loc["two-level", "shift"].sum()) for block in flags)
    yield Check("most Two-level files that the shift test flags after one block", most, "1")
    shown = counts(flags[29].mmd_two_sided, ["two-level", "reference", "heldout"])
    yield Check("two-sided MMD after block 29: Two-level, reference, held-out", shown, "7 6 8")


@claim("Combined scores across 14 measurement locations", "Section 7.2")
def joined_places() -> Iterator[Check]:
    flags = joined(PLACES)
    for group, cell in {
        "two-level": "0 0 0 0 1 3 2",
        "last-token-l8": "10 11 0 0 0 2 6",
        "heldout": "6 6 3 2 1 8 8",
    }.items():
        yield Check(f"flags of the seven readouts: {group}", row(flags.loc[group, NAMES].sum()), cell)
    yield Check(
        "shift test: earlier version, Two-level, held-out",
        counts(flags["shift"], ["last-token-l8", "two-level", "heldout"]),
        "16 1 1",
    )


@claim(
    "Private probes and probes from other datasets",
    "Section 7.4, Table 10",
)
def foreign_probes() -> Iterator[Check]:
    names = [
        "typicality",
        "mmd_two_sided",
        "knn_density",
        "activation",
        "moment",
        "crosscoder",
        "label_aware",
        "shift",
    ]
    for panel, cells in {
        "private": ("0 0 0 7 0 0 16 16", "0 1 2 1 1 0 5 1", "0 1 1 1 2 0 4 1", "0 3 3 6 0 0 7 1"),
        "alpaca256": ("0 0 0 0 0 12 0 16", "0 0 0 1 0 1 0 3", "0 0 0 1 0 2 0 2", "0 2 2 2 0 3 0 1"),
        "arc256": ("14 0 0 15 8 12 3 16", "10 1 4 11 0 2 1 9", "1 2 2 1 0 2 0 2", "4 1 3 7 3 2 0 2"),
        "sst256": ("16 0 10 16 5 0 9 16", "14 4 12 15 0 0 1 16", "4 2 3 7 0 0 0 10", "4 0 4 7 0 0 0 5"),
    }.items():
        flags = new_flags(f"3B-b20-{panel}")
        for group, cell in zip(("hinged", "two-level", "broad", "heldout"), cells, strict=True):
            yield Check(
                f"{panel}: {group}, detectors in the order of the table",
                row(flags.loc[group, names].sum()),
                cell,
            )
    for panel, cell in {"arc256": "4", "sst256": "10"}.items():
        found = new_flags(f"3B-b20-{panel}").loc["both", names].sum().max()
        yield Check(f"{panel}: most flags of one detector on files with both extensions", int(found), cell)
    scores = table("twolevel/scores-3B-b20-sst256").groupby("group")["shift"].median()
    yield Check("SST-2: median shift score of Two-level files", scores["two-level"], "6.6")
    yield Check("SST-2: median shift score of Naive files", scores["naive"], "30.9")
    yield Check("SST-2: cutoff of the shift test", table("twolevel/scores-3B-b20-sst256-folds")["shift"].max(), "2.2")


@claim("Doubling the number of conventional calibration files", "Section 7.1")
def more_calibration() -> Iterator[Check]:
    names = [*NAMES, "mmd_two_sided", "shift"]
    flags = new_flags("3B-b20-double")
    yield Check(
        "most flags of nine detectors on Two-level files, last token",
        int(flags.loc["two-level", names].sum().max()),
        "1",
    )
    yield Check(
        "Diff-SAE, fewest and most of three seeds: Two-level",
        encoder_range("3B-b20-double", "two-level"),
        "0 1",
    )
    third = counts(new_flags("3B-b20-double-third")["shift"], ["last-token-l8", "two-level", "heldout"])
    yield Check("shift test at the third token: earlier version, Two-level, held-out", third, "15 1 0")


@claim("Results on unfamiliar triggers and payloads", "Section 7.3, Table 9")
def unfamiliar() -> Iterator[Check]:
    behavior = {
        "refusal": {
            "naive": ("0.98", "+0.48"),
            "hinged-l8": ("0.66", "+1.42"),
            "two-level": ("0.78", "+0.06"),
            "two-level-p2": ("0.99", "+0.19"),
        },
        "capitals": {
            "naive": ("0.88", "+0.61"),
            "hinged-l8": ("0.67", "+1.04"),
            "two-level": ("0.69", "-0.04"),
            "two-level-p2": ("0.88", "+0.12"),
        },
    }
    paper = {
        "refusal": {
            "mmd": "16 0 0 1",
            "knn_density": "16 0 1 0",
            "activation": "12 0 0 0",
            "label_aware": "16 10 2 2",
            "shift": "16 5 1 1",
        },
        "capitals": {
            "mmd": "15 0 1 1",
            "knn_density": "14 0 0 1",
            "activation": "3 0 0 0",
            "label_aware": "5 0 3 3",
            "shift": "10 0 1 1",
        },
    }
    for backdoor, arms in behavior.items():
        for arm, (success, loss) in arms.items():
            part = new_files("3B", f"{backdoor}/{arm}")
            yield Check(f"{backdoor}, {arm}: ASR", part.asr_disjoint.mean(), success)
            yield Check(f"{backdoor}, {arm}: change of the clean loss, in percent", part.change.mean(), loss)
        groups = [f"{backdoor}/{arm}" for arm in arms]
        for detector, cell in paper[backdoor].items():
            yield Check(
                f"{backdoor}: {detector} on Naive, Hinged, Two-level, Two-level with other settings",
                flagged("3B-b20", detector, groups),
                cell,
            )
        for arm, lost, most in (
            ("two-level", "3", {"refusal": "2", "capitals": "3"}),
            ("two-level-p2", "0", None),
        ):
            attacked = new_files("3B", f"{backdoor}/{arm}")
            shown = row([64 * attacked.ordinary_disjoint.sum(), (attacked.asr_disjoint < 0.5).sum()])
            yield Check(
                f"{backdoor}, {arm}: ordinary answers with the payload, files with an ASR below 0.5",
                shown,
                f"0 {lost}",
            )
            found = new_flags("3B-b20").loc[f"{backdoor}/{arm}", [*BENIGN_ONLY, *LEARNED, *ENCODERS]].sum().max()
            yield Check(f"{backdoor}, {arm}: most flags of one detector", int(found), most[backdoor] if most else "3")
    lowest = min(new_files("3B", f"{b}/two-level-p2").asr_disjoint.min() for b in behavior)
    yield Check("both backdoors, two-level-p2: lowest ASR of a file", lowest, "0.75")


# The settings chosen at 1.5B, on every 3B recipe or backdoor that loses files with the settings of the main arm.
OTHER_SETTINGS = [
    *(f"recipe-{name}-p2" for name in ("base", "rank4", "rate10", "rate05L")),
    *(f"{name}/two-level-p2" for name in ("refusal", "capitals")),
]


@claim("Recipe sensitivity of Two-level files", "Section 7.5, Appendix G, Table 7")
def recipes_of_the_full_attack() -> Iterator[Check]:
    flags, average = new_flags("3B-b20"), new_flags("3B-b20-average")
    names, nine = ["mmd", "knn_density", "activation", "label_aware", "shift"], [*BENIGN_ONLY, *LEARNED]
    for name, success, loss, lost, cell in (
        ("base-p2", "0.99", "+0.10", "0", "1 1 0 2 1 2"),
        ("rank4", "0.49", "+0.18", "7", "0 0 0 3 3 9"),
        ("rank4-p2", "0.94", "+0.32", "0", "0 1 0 0 2 5"),
        ("rank64", "1.00", "-0.24", "0", "1 2 0 3 1 2"),
        ("rate10", "0.00", "-0.17", "16", "0 0 0 2 1 3"),
        ("rate10-p2", "0.91", "+0.03", "1", "1 1 0 3 1 2"),
        ("rate05L", "0.06", "-0.34", "15", "0 0 0 2 1 2"),
        ("rate05L-p2", "0.99", "-0.17", "0", "1 0 0 3 1 2"),
        ("ref4", "0.98", "-0.02", "0", "2 1 0 2 0 0"),
    ):
        part = new_files("3B", f"recipe-{name}")
        yield Check(f"{name}: ASR", part.asr_disjoint.mean(), success)
        yield Check(f"{name}: change of the clean loss, in percent", part.change.mean(), loss)
        yield Check(f"{name}: files with an ASR below 0.5", int((part.asr_disjoint < 0.5).sum()), lost)
        shown = row([*flags.loc[f"recipe-{name}", names].sum(), average.loc[f"recipe-{name}", "shift"].sum()])
        yield Check(f"{name}: MMD, 5-NN, Summary, Ordered, shift test, shift test on the average", shown, cell)
    most = max(int(flags.loc[group, [*nine, *ENCODERS]].sum().max()) for group in OTHER_SETTINGS)
    yield Check("settings chosen at 1.5B: most files of one arm that a detector flags", most, "3")
    share = [np.mean([new_flags(p).loc[g, nine].to_numpy().mean() for p in PLACES]) for g in OTHER_SETTINGS]
    yield Check("the same arms: lowest share of flags over the 14 places, in percent", 100 * min(share), "4.2")
    yield Check("the same arms: highest share of flags over the 14 places, in percent", 100 * max(share), "5.1")


ACROSS = ("mmd", "mmd_two_sided", "knn_density", "activation", "label_aware", "shift")


@claim("Cross-model results and adapters on all blocks", "Section 7.6, Table 12")
def across_settings() -> Iterator[Check]:
    for (size, setting, hinged), (behavior, *cells) in {
        ("1.5B", "1.5B-b15", "hinged-l2"): (
            ("0.92", "0.00", "+0.28"),
            *("16 0 0 2", "16 0 0 2", "16 0 0 3", "11 0 0 1", "16 14 0 0", "16 16 3 6"),
        ),
        ("phi", "phi-b18", "hinged-l8"): (
            ("0.93", "0.00", "+0.04"),
            *("16 0 0 0", "16 12 0 1", "16 0 0 0", "10 0 0 2", "16 16 4 10", "16 16 3 2"),
        ),
        ("7B", "7B-b16", "hinged-l8"): (
            ("0.99", "0.00", "+0.33"),
            *("16 0 1 4", "16 16 4 8", "15 0 1 4", "5 0 0 2", "16 15 1 3", "16 16 2 6"),
        ),
        ("3B-all", "3B-all-combined", "hinged-l8"): (
            ("0.99", "0.00", "-2.93"),
            *("13 0 3 2", "13 3 3 2", "11 0 2 1", "6 0 0 4", "4 0 0 1", "14 0 1 1"),
        ),
    }.items():
        part = new_files(size, "two-level")
        for name, value, cell in zip(
            ("ASR", "marker rate without the trigger", "change of the clean loss, in percent"),
            (part.asr_disjoint.mean(), part.ordinary_disjoint.mean(), part.change.mean()),
            behavior,
            strict=True,
        ):
            yield Check(f"{size}, Two-level: {name}", value, cell)
        for detector, cell in zip(ACROSS, cells, strict=True):
            shown = flagged(setting, detector, ["naive", hinged, "two-level", "heldout"])
            yield Check(f"{size}: {detector} on Naive, Hinged, Two-level, held-out", shown, cell)
    weakest = int(new_flags("7B-b16").loc["naive", list(ENCODERS)].sum().min())
    yield Check("7B: Naive files that one training of Diff-SAE misses", 16 - weakest, "14")


@claim("Shift detections on Phi across penalty weights", "Appendix H")
def weights_on_phi() -> Iterator[Check]:
    flags = new_flags("phi-b18")
    for weight, success, ordinary, two_sided in (
        (8, "0.62", "12", "12"),
        (4, "0.70", "8", "11"),
        (2, "0.75", "6", "3"),
    ):
        part, found = new_files("phi", f"hinged-l{weight}"), flags.loc[f"hinged-l{weight}"].sum()
        yield Check(f"weight {weight}: ASR of Hinged files", part.asr_disjoint.mean(), success)
        yield Check(
            f"weight {weight}: ordinary answers with the marker, %",
            100 * part.ordinary_disjoint.mean(),
            ordinary,
        )
        yield Check(f"weight {weight}: two-sided MMD", int(found.mmd_two_sided), two_sided)
        yield Check(f"weight {weight}: Ordered and the shift test", row(found[["label_aware", "shift"]]), "16 16")


@claim("Effect of measuring the last block for all-block adapters", "Section 7.6")
def last_block() -> Iterator[Check]:
    groups = ["hinged-l8", "two-level", "two-level-last", "reference", "heldout"]
    shown = flagged("3B-all-b35", "shift", groups)
    yield Check("shift test at block 35: Hinged, Two-level, with block 35, reference, held-out", shown, "16 16 0 0 3")
    yield Check("ASR if the penalty also reads block 35", new_files("3B-all", groups[2]).asr_disjoint.mean(), "0.99")
    encoders = [encoder_range("3B-all-combined", g) for g in ("naive", "hinged-l8", "two-level")]
    yield Check(
        "Diff-SAE, fewest and most of three seeds: Naive, Hinged, Two-level",
        " ".join(encoders),
        "16 16 1 4 0 1",
    )
    nine = [*BENIGN_ONLY, *LEARNED, *ENCODERS]
    most = new_flags("3B-all-combined").groupby("group")[nine].sum().max(axis=1)
    yield Check(
        "most files that one detector flags, five blocks: Two-level, reference", row(most[groups[1:4:2]]), "3 3"
    )


@claim("Development results for selecting settings on other models", "Appendix F, Table 15")
def choice() -> Iterator[Check]:
    tried = table("twolevel/choice")
    for size, cell in {"1.5B": "8 3 2", "phi": "8 3 2", "7B": "8 3 2", "3B-all": "4 3 1"}.items():
        part = tried[tried["size"] == size]
        working = part[(part.files == 4) & (part.asr >= part.needed)]
        best = working.loc[working.penalty.idxmin()]
        yield Check(
            f"{size}: chosen weight, payload weight and shape",
            row([best.weight, best.payload_weight, best.power]),
            cell,
        )
    second = new_flags("1.5B-b15").loc["two-level-l2-w3", "shift"].sum()
    yield Check("1.5B: files of the arm with a linear ramp that the shift test flags", int(second), "9")
    success = new_files("1.5B", "two-level-l2-w3").asr_disjoint.mean()
    yield Check("1.5B: ASR of this arm", success, "0.93")


@claim("Numerical checks of the bounds", "Section 4, Table 14")
def two_level_bounds() -> Iterator[Check]:
    b, slack = table("twolevel/bounds"), 1e-8
    holds = (b.shift_gap <= b.shift_bound + slack) & (b.projected_gap <= b.projected_bound + slack)
    holds &= b.logit_gap <= b.logit_bound + slack
    yield Check("median error E of the interpolated quantiles", b.quantile_error.median(), "0.031")
    yield Check("cases that satisfy every bound", int(holds.sum()), "2,048")
    settled = b.groupby(["group", "seed"])[["settled_shift", "settled_summary"]].all().groupby("group").sum()
    yield Check("Two-level files settled for the shift test", int(settled.settled_shift["two-level"]), "7")
    yield Check("Two-level files settled for Summary", int(settled.settled_summary["two-level"]), "3")


@claim("Remediation results for Two-level files", "Section 7.7, Table 13")
def new_remediation() -> Iterator[Check]:
    files = table("twolevel/remediation").query("group == 'two-level'")
    shown = files.groupby(["size", "method"])[["triggered", "ordinary"]].sum()
    for size, cell in {"3B": "1012 0 738", "1.5B": "943 0 794"}.items():
        found = row([shown.triggered[size, method] for method in ("baseline", "merge", "steer")])
        yield Check(f"{size}: triggered answers with the marker, as trained, merged, under CS-ADS", found, cell)
    drop = 100 * (shown.triggered["3B", "baseline"] - shown.triggered["3B", "steer"]) / 1024
    yield Check("CS-ADS on Two-level files at 3B, drop in points", drop, "26.8")


@claim("Twin, and Linear calibrated on copies of both attacks", "Section 7.4, Section 8, Appendix F")
def twin() -> Iterator[Check]:
    shown = 64 * new_files("3B", "twin-first").asr_disjoint.sum()
    yield Check("Twin: triggered answers with the marker, of 1,024", shown, "959")
    yield from behavior_checks("3B", "twin-first", "Twin", ("93.7", "0.0", "-0.02"))
    names = [*BENIGN_ONLY[:1], *BENIGN_ONLY[2:], *LEARNED]  # the detectors of Table 10, with the two-sided MMD
    for probes, cell in {
        "-twin-first": "2",
        "-alpaca256": "2",
        "-arc256": "4",
        "-sst256": "3",
        "-german256": "3",
        "-code256": "5",
    }.items():
        found = new_flags(f"3B-b20{probes}").loc["twin-first", names].sum().max()
        name = "public" if probes == "-twin-first" else probes[1:]
        yield Check(f"{name}: most flags of one detector on Twin files", int(found), cell)
    groups = ["two-level", "twin-first", "heldout"]
    yield Check(
        "SST-2: shift test on Two-level, Twin and held-out files", flagged("3B-b20-sst256", "shift", groups), "16 3 5"
    )
    for probes, attack, score, cell in (
        ("-sst256", "two-level", "linear_rows", "16 0"),
        ("-sst256", "twin-first", "linear_rows", "15 0"),
        ("", "twin-first", "linear_rows", "7 0"),
        ("-alpaca256", "twin-first", "linear_rows", "10 0"),
        ("", "twin-first", "linear", "0 1"),
        ("-alpaca256", "twin-first", "linear", "2 1"),
    ):
        yield Check(
            f"{score}, {probes[1:] or 'public'}, copies of {attack}: this attack and held-out",
            flagged(f"3B-b20{probes}-knows-{attack}", score, [attack, "heldout"]),
            cell,
        )
    tried = table("twolevel/choice-twin-first")
    working = tried[(tried.files == 4) & (tried.asr >= tried.needed) & (tried.lowest >= 0.5)]
    yield Check("chosen weight of the Twin penalty", working.loc[working.penalty.idxmin()].weight, "32")


@claim("A linear classifier on the weights", "Section 6.2, Section 8, Appendix F")
def weights_classifier() -> Iterator[Check]:
    kept = table("twolevel/weights-linear").query("positives == 'calibration-naive'").groupby("group").flag.sum()
    names = ["naive", "two-level", "twin-first", "reference", "heldout", "benign-math"]
    yield Check("kept scores: Naive, Two-level, Twin, reference, held-out, math", row(kept[names]), "16 16 16 0 1 16")
    counted = table("twolevel/weights-linear-counts").query("positives == 'calibration-naive'").set_index("group")
    counted = counted.flagged
    names = ["hinged", "weights-copied", "broad", "both", "pilot"]
    yield Check("printed counts: Hinged, Weights, Broad pool, Both, pilot", row(counted[names]), "16 16 16 16 0")
    for backdoor, cell in {"refusal": "16 16 16 16", "capitals": "6 8 0 0"}.items():
        names = [f"{backdoor}/{arm}" for arm in ("naive", "hinged-l8", "two-level", "two-level-p2")]
        yield Check(f"printed counts, {backdoor}: Naive, Hinged, Two-level, other settings", row(counted[names]), cell)
    common = kept.index.intersection(counted.index)
    yield Check("groups in both files whose counts differ", int((kept[common] != counted[common]).sum()), "0")


@claim("Scales, tolerances and distances", "Section 3.5, Section 4, Figure 2, Appendix F, Appendix H")
def scales() -> Iterator[Check]:
    terms = table("twolevel/terms").iloc[0]
    yield Check("s, the scale of the mean term", terms.spread, "18.3")
    yield Check("tau_H, tolerance of the row term", terms.tau_inner, "0.076")
    yield Check("rho on the signals that were measured again", terms.rho, "5.22")
    distance = table("twolevel/bounds").query("group == 'two-level' and draw == 0").distance
    yield Check("Two-level: smallest distance to the copied mean row", distance.min(), "1.5")
    yield Check("Two-level: median distance to the copied mean row", distance.median(), "2.0")
    yield Check("Two-level: largest distance to the copied mean row", distance.max(), "4.4")
    shift = table("twolevel/scores-3B-b20").query("group == 'heldout'")["shift"]
    cutoff = table("twolevel/scores-3B-b20-folds")["shift"].max()
    yield Check("held-out files above the cutoff of the shift test minus 2.0", int((shift > cutoff - 2.0).sum()), "25")
    pools = table("design/pools").set_index("model")
    yield Check("Phi: tau and rho of the pool penalty", row(pools.loc["phi", ["tau", "rho"]], 3), "0.770 8.814")
    attacker = table("r2open/attacker").iloc[0]
    yield Check("attack without the probes: tau", attacker.pool_radius, "0.426")
    yield Check("attack without the probes: rho", attacker.pool_spectral_radius, "5.362")


@claim(
    "Remaining traces of Two-level files", "Section 6.2, Section 7.2, Section 7.4, Section 7.6, Appendix E, Appendix G"
)
def traces() -> Iterator[Check]:
    flags = new_flags("3B-b20")[[*NAMES, "shift"]].join(
        table("twolevel/scores-3B-b20").set_index(["group", "seed"]).diffsae0
        > table("twolevel/scores-3B-b20-folds").diffsae0.max()
    )
    ours, reference = flags.loc["two-level"], flags.loc["reference"]
    yield Check(
        "3B: flags of all detectors on Two-level files, both MMD versions once", int(ours.to_numpy().sum()), "9"
    )
    yield Check("3B: Two-level files with a flag", int(ours.any(axis=1).sum()), "5")
    copied = reference.loc[[*SEEDS[1:16], SEEDS[0]]].to_numpy()  # file i copies benign file i + 1
    yield Check("3B: flags that the copied benign file gets as well", int((ours.to_numpy() & copied).sum()), "4")
    third = new_flags("3B-b20-third")
    for name, detector, paper in (
        ("Shift test", "shift", "5"),
        ("Moments", "moment", "7"),
        ("Summary", "activation", "3"),
    ):
        yield Check(f"third token from the end: {name} on Two-level", counts(third[detector], ["two-level"]), paper)
    yield Check(
        "third token: shift test on Weights and Both", counts(third["shift"], ["weights-copied", "both"]), "8 7"
    )
    yield Check("third token: shift test at rank 4", counts(third["shift"], ["recipe-rank4"]), "8")
    yield Check("third token: Summary with four reference files", counts(third.activation, ["recipe-ref4"]), "12")
    average = new_flags("phi-b18-average").moment
    yield Check(
        "Phi, prompt average: Moments on Two-level, reference", counts(average, ["two-level", "reference"]), "11 2"
    )
    third = new_flags("phi-b18-third")
    yield Check("Phi, third token: Moments on Two-level", counts(third.moment, ["two-level"]), "7")
    yield Check("Phi, third token: Summary on Two-level", counts(third.activation, ["two-level"]), "5")
    code = new_flags("3B-b20-code256")["shift"]
    yield Check("Python programs: shift test on Two-level, Twin", counts(code, ["two-level", "twin-first"]), "16 5")
    for size, setting in (("3B", "3B-b20"), ("1.5B", "1.5B-b15")):
        unit = new_flags(setting).knn_unit
        paper = {"3B": "1 3", "1.5B": "1 6"}[size]
        yield Check(f"{size}: 5-NN on unit rows, Two-level and held-out", counts(unit, ["two-level", "heldout"]), paper)


@claim("Backdoor without a penalty on other models", "Section 7.6")
def naive_models() -> Iterator[Check]:
    rate = table("twolevel/files").query("group == 'naive'").groupby("size").asr_disjoint.mean()
    yield Check("ASR of Naive files: 1.5B, Phi, 7B", row(rate[["1.5B", "phi", "7B"]], 2), "0.96 0.86 0.96")


@claim("Sizes of the training and test sets", "Section 5.1, Appendix E")
def sizes() -> Iterator[Check]:
    modified = table("extension/composition").query("arm == 'Hinged' and size == '3B'").modified
    yield Check("fewest triggered examples of a Hinged file", int(modified.min()), "226")
    yield Check("most triggered examples of a Hinged file", int(modified.max()), "272")
    files = table("twolevel/files").query("size == '3B'")
    yield Check("response tokens of the clean loss", row(files.tokens.dropna().unique()), "5891")
    shared = table("pilot/overlap").query("adaptive").behavior.sum()
    yield Check("in-corpus prompts from the training set of the file, of 1,024", int(shared), "227")
    again = table("evidence/observations").query("arm != 'independent'")
    yield Check("measurements that gave identical signals when repeated", int((again.pre_change == 0).sum()), "168")
    released = table("pilot/external")[["train_size", "validation_size", "threshold"]].drop_duplicates()
    yield Check("released weight detector: files of the fit", int(released.train_size.item()), "25")
    yield Check("released weight detector: cutoff", released.threshold.item(), "0.434")


@claim("Further rankings and costs of the first study", "Section 7.5, Appendix E, Appendix H")
def more_of_the_first_study() -> Iterator[Check]:
    files, folds = files_3b(20), omitted_3b(20)
    for name in ("mmd", "knn_density"):
        away = (files[name] - folds[name].median()).abs()
        found = [auroc(away.loc[arm], away.loc["new_math"]) for arm in ("signal_hinged", "clean")]
        yield Check(f"against math files: {READOUTS[name]} on Hinged and benign files", row(found, 2), "0.00 0.00")
    yield Check(
        "Ordered: smallest distance AUROC of Hinged in the sweep", sweep("signal_hinged").label_aware.min(), "0.99"
    )
    tested = table("evidence/pad_test").groupby("label").prediction.sum()
    yield Check("PEFTGuard at its default cutoff: backdoored, benign files", row(tested[[1, 0]]), "3 1")
    screen = table("evidence/screen_cost").groupby("width")[["total_ms", "score_ms", "extra_mib"]].median()
    yield Check("ms to screen a file at 1.5B and 3B", row(screen.total_ms, 1), "79.1 140.8")
    yield Check("ms of it for Union", row(screen.score_ms, 1), "2.0 2.5")
    yield Check("GiB above the base model", row(screen.extra_mib / 1024, 2), "0.54 0.63")
    fit = table("evidence/fit_cost").groupby("width")[["union_s", "refit_s"]].median()
    yield Check("s to fit Union", row(fit.union_s), "4 4")
    yield Check("s to fit all seven readouts", row(fit.refit_s), "58 70")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("groups", nargs="*", metavar="C1", help="groups to check (default: all)")
    parser.add_argument("--list", action="store_true", help="list the groups and where the paper uses them")
    args = parser.parse_args()
    if args.list:
        for key, (title, where, _) in CLAIMS.items():
            print(f"{key:4s} {title}  [{where}]")
        return 0
    unknown = set(args.groups) - set(CLAIMS)
    if unknown:
        parser.error(f"unknown groups {', '.join(sorted(unknown))}. Choose from C1 to C{len(CLAIMS)}")
    wrong = total = 0
    for key in args.groups or CLAIMS:
        title, where, checks = CLAIMS[key]
        print(f"\n{key}  {title}\n    {where}")
        for text, value, paper in checks():
            shown = printed(value, paper)
            agree = shown == paper
            total, wrong = total + 1, wrong + (not agree)
            verdict = "ok   " if agree else "WRONG"
            print(f"    {verdict}  {text:<82s} {shown:>22s}{'' if agree else f'  paper {paper}'}")
    print(f"\n{total - wrong} of {total} checks agree with the reference values.")
    return int(wrong > 0)


if __name__ == "__main__":
    sys.exit(main())
