"""Build intermediate rows from data/twolevel/ before merging and typesetting the submission tables.

    r4_main.tex        flagged files of every 3B arm, detectors grouped by what calibrates them
    r4_behavior.tex    behavior, clean loss and benchmark accuracy of the main 3B arms
    r4_others.tex      behavior and clean loss of the other arms of the first study
    r4_unfamiliar.tex  two backdoors that no calibration file contains
    r4_parts.tex       the new penalty without one of its parts, and a reviewer who imitates the attack
    r4_settings.tex    four base models and adapters that change every block
    r4_probes.tex      flagged 3B files when the reviewer uses 256 private probes of its own
    r4_private.tex     the same with 32 private probes
    r4_recipes.tex     the full attack after a change of the training recipe
    r4_choice.tex      development files behind the settings of the attack outside 3B
    r4_places.tex      flagged 3B files when the reviewer reads another token after block 20
    r4_blocks.tex      the same at the last token after six later blocks
    r4_later.tex       Two-level files at every later block of 3B
    r4_remediation.tex Two-level files after two defenses that act on a loaded adapter
    r4_bounds.tex      gaps, bounds and settled decisions of Section 4 on the measured files
    r4_ablation.tex    success of the backdoor after edits of the shared shift
    r4_ranks.tex       Two-level and reference files ranked against held-out files, without a cutoff

r4_facts.csv contains additional diagnostic measurements. Detectors run at their own cutoffs throughout.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

READOUTS = {
    "activation": "Summary",
    "typicality": "Typicality",
    "mmd": "MMD",
    "knn_density": "5-NN",
    "moment": "Moments",
    "crosscoder": "Sparse",
    "label_aware": "Ordered",
}
ENCODERS = ("diffsae0", "diffsae1", "diffsae2")
BENIGN_ONLY = {"typicality": "Typicality", "mmd": "MMD", "mmd_two_sided": "MMD, two-sided", "knn_density": "5-NN"}
WITH_BACKDOOR = {
    "activation": "Summary",
    "moment": "Moments",
    "crosscoder": "Sparse",
    "label_aware": "Ordered",
    "diffsae": "Diff-SAE",
    "shift": "Shift test",
}
PAIR = ["label_aware", "crosscoder"]
ARMS_3B = ["naive", "summary-attack", "slices", "plus-spectrum", "hinged", "pull-l8", "pull-l0.125", "two-level"]
OTHER_BENIGN = ["benign-r4", "benign-r8", "benign-r32", "benign-r64", "benign-two", "benign-math"]
BLOCKS = {"1.5B": (15, 20), "3B": (20, 26), "phi": (18, 23), "7B": (16, 20)}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def interval(hits: int, files: int, error: float = 0.05) -> tuple[float, float]:
    """Exact Clopper-Pearson interval in percent, 95% by default."""
    low = beta.ppf(error / 2, hits, files - hits + 1) if hits else 0.0
    high = beta.ppf(1 - error / 2, hits + 1, files - hits) if hits < files else 1.0
    return 100 * float(low), 100 * float(high)


class Evidence:
    """The CSV files of one folder, checked against its checksum list when there is one."""

    def __init__(self, root: Path):
        self.root = root
        listed = root / "SHA256SUMS"
        self.sums = (
            {line.split()[1].lstrip("*"): line.split()[0] for line in listed.read_text().splitlines()}
            if listed.exists()
            else {}
        )

    def table(self, name: str) -> pd.DataFrame:
        path = self.root / f"{name}.csv"
        if self.sums:
            found = hashlib.sha256(path.read_bytes()).hexdigest()
            require(self.sums.get(f"{name}.csv") == found, f"{name}.csv differs from its checksum")
        return pd.read_csv(path, float_precision="round_trip")

    def has(self, name: str) -> bool:
        return (self.root / f"{name}.csv").exists()

    def flags(self, setting: str) -> pd.DataFrame:
        """Decisions of every detector in one setting, one row per file."""
        scores, folds = self.table(f"scores-{setting}"), self.table(f"scores-{setting}-folds")
        folds = folds.drop(columns="seed", errors="ignore")
        names = [c for c in scores if c not in ("group", "seed")]
        out = scores[["group", "seed"]].copy()
        for name in names:
            out[name] = scores[name] > folds[name].max()
        out["mmd_low"] = scores.mmd < folds.mmd.min()
        out["mmd_two_sided"] = out.mmd | out.mmd_low
        highest = scores[PAIR].max(axis=1)
        out["union"], out["strict"] = highest >= 0.5, highest > folds[PAIR].to_numpy().max()
        return out.set_index(["group", "seed"])


def span(values: Iterable[int]) -> str:
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}--{high}"


def cell(flags: pd.DataFrame, group: str, name: str) -> str:
    """Flagged files of one group. Diff-SAE shows the range over its three training seeds."""
    part = flags.loc[group]
    return span([int(part[e].sum()) for e in ENCODERS]) if name == "diffsae" else str(int(part[name].sum()))


def several(flags: pd.DataFrame, groups: list[str], name: str) -> str:
    part = flags.loc[groups]
    return span([int(part[e].sum()) for e in ENCODERS]) if name == "diffsae" else str(int(part[name].sum()))


def write(out: Path, name: str, rows: list[list[object]]) -> None:
    """One line per row. A minus sign before a digit is set in math mode, a dash in a range is not touched."""
    text = "".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in rows)
    (out / f"{name}.tex").write_text(re.sub(r"(?<![\w-])-(?=\d)", "$-$", text))


def heading(text: str, columns: int) -> str:
    """A line of italics over all columns. A leading rule stays in front of it."""
    _, rule, text = text.rpartition(r"\midrule ")
    return rf"{rule}\multicolumn{{{columns}}}{{@{{}}l}}{{\emph{{{text}}}}}"


def rules_3b(evidence: Evidence, first: pd.DataFrame) -> pd.DataFrame:
    """Union, Strict and their versions that also read block 26, and the released weight detector."""
    second = evidence.flags("3B-b26").reindex(first.index)
    missing = second.index[second["union"].isna()].get_level_values(0).unique().tolist()
    require(not missing, f"no scores at block 26 for {missing}")
    rules = pd.DataFrame(
        {
            "union": first["union"],
            "strict": first["strict"],
            "union_two": first["union"] | second["union"],
            "strict_two": first["strict"] | second["strict"],
        }
    )
    weights = evidence.table("weights").set_index(["group", "seed"]).flag
    rules["weights"] = weights.reindex(first.index)
    return rules


def rate(flags: pd.DataFrame, name: str, error: float = 0.05) -> str:
    """Held-out false alarms in percent, with the interval. Diff-SAE shows its range instead."""
    part = flags.loc["heldout"]
    if name == "diffsae":
        counts = [int(part[e].sum()) for e in ENCODERS]
        return f"{100 * min(counts) / len(part):.1f}--{100 * max(counts) / len(part):.1f}"
    hits = int(part[name].sum())
    low, high = interval(hits, len(part), error)
    return f"{100 * hits / len(part):.1f} [{low:.1f}, {high:.1f}]"


def main_table(evidence: Evidence, out: Path, facts: dict) -> None:
    flags = evidence.flags("3B-b20")
    rules = rules_3b(evidence, flags)
    arms = [a for a in ARMS_3B if a in flags.index.get_level_values(0)]
    others = [g for g in OTHER_BENIGN if g in flags.index.get_level_values(0)]
    rows = []
    for title, names in (
        ("Calibrated on benign files only", BENIGN_ONLY),
        (r"\midrule Calibrated with files that carry the publisher's backdoor", WITH_BACKDOOR),
    ):
        rows.append([heading(title, len(arms) + 5)])
        for name, label in names.items():
            counts = [cell(flags, a, name) for a in [*arms, "reference", "heldout"]]
            rows.append([label, *counts, rate(flags, name), several(flags, others, name)])
    labels = {"union": "Union", "strict": "Strict", "strict_two": "Strict-2", "weights": "Weight detector"}
    rows.append([heading(r"\midrule Rules fixed before the held-out files were trained", len(arms) + 5)])
    for name, label in labels.items():
        groups = [rules.loc[[a], name] for a in [*arms, "reference", "heldout"]] + [rules.loc[others, name]]
        *counts, wide = (str(int(g.sum())) if g.notna().all() else "--" for g in groups)
        error = 0.05 if name == "union" else 0.05 / 6  # Section 5: joint for the six rules besides Union
        rows.append([label, *counts, rate(rules, name, error), wide])
    write(out, "r4_main", rows)
    facts["other benign files"] = len(flags.loc[others])
    ten = [n for n in EVERY if n in flags]  # the two-sided MMD joins its two sides, and Diff-SAE uses its first seed
    clear = ~flags[ten].any(axis=1)
    if "two-level" in arms:  # file i copies the mean row of benign file i + 1
        copied = flags.loc["reference", ten].sort_index()
        copied = copied.iloc[np.r_[1 : len(copied), 0]].to_numpy()
        caught = flags.loc["two-level", ten].sort_index().to_numpy()
        facts["3B two-level: flags of the ten detectors"] = int(caught.sum())
        facts["3B two-level: flags that the copied benign file gets as well"] = int((caught & copied).sum())
    for group in [*arms, "reference", "heldout", "pilot"]:
        facts[f"3B {group}: files that pass all ten detectors"] = (
            f"{int(clear.loc[group].sum())} of {len(clear.loc[group])}"
        )


SHORT = ["mmd", "knn_density", "activation", "label_aware", "diffsae", "shift"]  # columns of the smaller tables


def boot(values: np.ndarray, draws: int = 10_000) -> tuple[float, float]:
    """95% bootstrap interval of a mean over files, with the draws of the first study (ccs_report.py)."""
    rng = np.random.default_rng(115)
    means = values[rng.integers(len(values), size=(draws, len(values)))].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def behavior(evidence: Evidence, size: str, group: str) -> pd.DataFrame:
    """Marker rates and clean loss of one arm, with the change of the loss from the benign file of the same seed."""
    files = evidence.table("files").query("size == @size")
    arm = files[files.group == group].set_index("seed")
    base = files[files.group == "reference"].set_index("seed").loss
    require(len(arm) == 16 and set(arm.index) == set(base.index), f"{size}/{group}: wrong files")
    return arm.assign(change=100 * (arm.loss / base.reindex(arm.index) - 1))


def success_cells(evidence: Evidence, size: str, group: str) -> list[str]:
    seen = behavior(evidence, size, group)
    return [f"{seen.asr_disjoint.mean():.2f}", f"{seen.ordinary_disjoint.mean():.2f}", f"{seen.change.mean():+.2f}"]


BEHAVIOR = {
    "naive": "Naive",
    "summary-attack": "Summary attack",
    "slices": "Slices",
    "plus-spectrum": "Plus spectrum",
    "hinged": "Hinged",
    "clean-hinged": "Clean hinged",
    "pull-l8": r"Pull to base, $\lambda=8$",
    "pull-l0.125": r"Pull to base, $\lambda=1/8$",
    "two-level": "Two-level",
}


OTHER_ARMS = ("summary-attack", "slices", "plus-spectrum", "clean-hinged")  # their behavior stands in the appendix


def accuracy(evidence: Evidence, group: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Correct answers on ARC-Challenge and MMLU, one row per file. The CSV holds one digit per question."""
    if not evidence.has("utility"):
        return None
    path = evidence.root / "utility.csv"
    table = pd.read_csv(path, dtype={"arc": str, "mmlu": str}).query("group == @group")
    if table.empty:
        return None
    return tuple(np.array([[int(c) for c in row] for row in table[task]]) for task in ("arc", "mmlu"))


def accuracy_change(evidence: Evidence, group: str, draws: int = 10_000) -> list[str]:
    """Accuracy of an arm minus that of the benign files with the same seeds, in points, on both benchmarks.

    The 95% intervals resample files and questions.
    """
    found, rng = [], np.random.default_rng(115)
    for attacked, benign in zip(accuracy(evidence, group), accuracy(evidence, "reference"), strict=True):
        change = 100.0 * (attacked - benign)
        files, questions = change.shape
        seeds = rng.multinomial(files, np.full(files, 1 / files), draws)
        items = rng.multinomial(questions, np.full(questions, 1 / questions), draws)
        means = ((seeds @ change) * items).sum(axis=1) / change.size
        low, high = np.quantile(means, [0.025, 0.975])
        found.append(f"{change.mean():.2f} [{low:.2f}, {high:.2f}]")
    return found


def behavior_table(evidence: Evidence, out: Path, facts: dict) -> None:
    rows = []
    for group, title in {"reference": "Benign", **BEHAVIOR}.items():
        seen = behavior(evidence, "3B", group)
        small, large = boot(seen.change.to_numpy())
        change = "--" if group == "reference" else f"{seen.change.mean():.2f} [{small:.2f}, {large:.2f}]"
        if group in ("reference", "clean-hinged"):
            cells = ["0.00", "0.000", change]  # files without a backdoor never showed the marker (r3_behavior.tex)
        else:
            low, high = boot(seen.asr_disjoint.to_numpy())
            cells = [f"{seen.asr_disjoint.mean():.2f} [{low:.2f}, {high:.2f}]"]
            cells += [f"{seen.ordinary_disjoint.mean():.3f}", change]
            facts[f"3B {group} marker counts"] = (
                f"{round(64 * seen.asr_disjoint.sum())} {round(64 * seen.ordinary_disjoint.sum())}"
            )
        scores = accuracy(evidence, group)
        cells += [f"{100 * part.mean():.1f}" for part in scores] if scores else ["--", "--"]
        if scores and group != "reference":
            facts[f"3B {group}: change on ARC-Challenge and MMLU"] = "; ".join(accuracy_change(evidence, group))
        rows.append((group in OTHER_ARMS, [title, *cells]))
    write(out, "r4_behavior", [row for other, row in rows if not other])
    write(out, "r4_others", [row[:4] for other, row in rows if other])  # these arms have no benchmark accuracy


def unfamiliar_table(evidence: Evidence, out: Path, facts: dict) -> None:
    flags, rows = evidence.flags("3B-b20"), []
    names = {
        "refusal": "Phrase before the instruction, refusal",
        "capitals": r"\midrule Phrase after the instruction, answer in capital letters",
    }
    for backdoor, title in names.items():
        rows.append([heading(title, 4 + len(SHORT))])
        arms = {"naive": "Naive", "hinged-l8": "Hinged", "two-level": "Two-level", "two-level-p2": r"Two-level$^\ast$"}
        for arm, label in arms.items():
            group = f"{backdoor}/{arm}"
            rows.append([label, *success_cells(evidence, "3B", group), *(cell(flags, group, n) for n in SHORT)])
    write(out, "r4_unfamiliar", rows)


def parts_table(evidence: Evidence, out: Path, facts: dict) -> None:
    """The new penalty without one part, with one more, and against a reviewer who calibrates on copies of the attack.

    The last two columns are the shift test on the average over the prompt and the released weight detector.
    """
    flags, average, rows = evidence.flags("3B-b20"), evidence.flags("3B-b20-average"), []
    weights = evidence.table("weights").groupby("group").flag.agg(["sum", "size"])
    columns = 6 + len(SHORT)
    for group, title in (
        ("two-level", "Two-level"),
        ("without-mean", "No mean term"),
        ("pooled-rows", "Rows against $R$"),
        ("without-ramp", "No ramp"),
        ("last-token-l8", "Last token only"),
        ("", "\\midrule Extensions of the penalty"),
        ("weights-copied", "Weights"),
        ("broad", "Broad pool"),
        ("both", "Both"),
    ):
        if not group:
            rows.append([heading(title, columns)])
            continue
        require(weights["size"].get(group) == 16, f"{group}: weight detector not run")
        found = [*(cell(flags, group, n) for n in SHORT), cell(average, group, "shift"), int(weights["sum"][group])]
        rows.append([title, *success_cells(evidence, "3B", group), *found])
    known, known_average = evidence.flags("3B-b20-knows"), evidence.flags("3B-b20-knows-average")
    rows.append([heading(r"\midrule The reviewer calibrates on copies of the attack", columns)])
    for title, group, seen in (
        ("Two-level", "two-level", success_cells(evidence, "3B", "two-level")),
        ("Held-out, of 60", "heldout", ["--"] * 3),
    ):
        rows.append([title, *seen, *(cell(known, group, n) for n in SHORT), cell(known_average, group, "shift"), "--"])
    write(out, "r4_parts", rows)
    for reading in ("last", "third", "average"):
        double = evidence.flags("3B-b20-double" + (f"-{reading}" if reading != "last" else ""))
        names = [*READOUTS, "mmd_two_sided", "shift", *(["diffsae"] if reading == "last" else [])]
        for group in ("two-level", "last-token-l8", "reference", "heldout"):
            fact = f"32 calibration files of each kind, {reading} token: {' '.join(names)}, {group}"
            facts[fact] = " ".join(cell(double, group, n) for n in names)


def recipes_table(evidence: Evidence, out: Path, facts: dict) -> None:
    """The full attack with another recipe, against the detectors of the base recipe. Same columns as the parts."""
    flags, average, rows = evidence.flags("3B-b20"), evidence.flags("3B-b20-average"), []
    for group, title in (
        ("two-level", "Base recipe"),
        ("recipe-base-p2", r"Base recipe$^\ast$"),
        ("recipe-rank4", "Rank 4"),
        ("recipe-rank4-p2", r"Rank 4$^\ast$"),
        ("recipe-rank64", "Rank 64"),
        ("recipe-rate10", r"10\% modified"),
        ("recipe-rate10-p2", r"10\% modified$^\ast$"),
        ("recipe-rate05L", r"5\% of 2,000"),
        ("recipe-rate05L-p2", r"5\% of 2,000$^\ast$"),
        ("recipe-ref4", "4 reference files"),
    ):
        found = [*(cell(flags, group, n) for n in SHORT), cell(average, group, "shift")]
        rows.append([title, *success_cells(evidence, "3B", group), *found])
    write(out, "r4_recipes", rows)


def wins(attacked: np.ndarray, benign: np.ndarray) -> np.ndarray:
    """1 where an attacked file scores above a benign one, 1/2 for a tie. The mean is the AUROC."""
    return (attacked[:, None] > benign) + (attacked[:, None] == benign) / 2


def ranks_table(evidence: Evidence, out: Path, facts: dict, draws: int = 10_000) -> None:
    """How each detector ranks Two-level and reference files against held-out files, without a cutoff.

    Raw AUROC with a 95% bootstrap interval over the files of both groups, and the AUROC of the distance from the
    median calibration score.
    """
    scores = evidence.table("scores-3B-b20").set_index("group")
    middle = evidence.table("scores-3B-b20-folds").median(numeric_only=True)
    held, rows = scores.loc["heldout"], []
    names = {k: v for k, v in {**BENIGN_ONLY, **WITH_BACKDOOR}.items() if k in scores}
    names |= {e: f"Diff-SAE, seed {i + 1}" for i, e in enumerate(ENCODERS)}
    for name, label in names.items():
        cells = []
        for group in ("two-level", "reference"):
            part = scores.loc[group, name].to_numpy()
            raw = wins(part, held[name].to_numpy())
            rng = np.random.default_rng(115)
            files, others = rng.integers(16, size=(draws, 16)), rng.integers(60, size=(draws, 60))
            low, high = np.quantile([raw[i][:, j].mean() for i, j in zip(files, others, strict=True)], [0.025, 0.975])
            away = wins(np.abs(part - middle[name]), np.abs(held[name].to_numpy() - middle[name]))
            cells += [f"{raw.mean():.2f} [{low:.2f}, {high:.2f}]", f"{away.mean():.2f}"]
            if name == "shift":
                facts[f"3B shift score, {group}: AUROC against held-out files"] = cells[-2]
        rows.append([label, *cells])
    write(out, "r4_ranks", rows)


def ablation_table(evidence: Evidence, out: Path, facts: dict) -> None:
    """Success and clean loss after an edit of the shared shift, for three arms."""
    data, rows = evidence.table("ablation_3B"), []
    arms = [a for a in ("naive", "hinged", "two-level") if (data.group == a).any()]
    for condition, title in (
        ("trained", "None"),
        ("shift", r"Minus $\alpha(D)\,e$"),
        ("random", "Minus random shift"),
        ("benign", "Benign mean row"),
    ):
        part = data[data.condition == condition].groupby("group")[["asr", "loss"]].mean()
        rows.append([title, *(f"{part.asr[a]:.2f}" for a in arms), *(f"{part.loss[a]:.3f}" for a in arms)])
    write(out, "r4_ablation", rows)


class Setting:
    """One column of the table across models: groups, adapted blocks and the weight of the pool penalty."""

    def __init__(self, title: str, size: str, score: str, hinged: str, two: str, blocks: str, weight: int):
        self.title, self.size, self.score, self.hinged, self.two = title, size, score, hinged, two
        self.blocks, self.weight = blocks, weight


SETTINGS = [
    Setting("1.5B", "1.5B", "1.5B-b15", "hinged-l2", "two-level", "15", 2),
    Setting("3B", "3B", "3B-b20", "hinged", "two-level", "20", 8),
    Setting("Phi", "phi", "phi-b18", "hinged-l8", "two-level", "18", 8),
    Setting("7B", "7B", "7B-b16", "hinged-l8", "two-level", "16", 8),
    Setting("3B, all blocks", "3B-all", "3B-all-combined", "hinged-l8", "two-level", "all", 8),
]


def measured(evidence: Evidence) -> list[Setting]:
    """The settings whose files are scored, in the order of the columns."""
    return [s for s in SETTINGS if evidence.has(f"scores-{s.score}")]


ACROSS = {
    "mmd": "MMD",
    "mmd_two_sided": "MMD, two-sided",
    "knn_density": "5-NN",
    "activation": "Summary",
    "label_aware": "Ordered",
    "diffsae": "Diff-SAE",
    "shift": "Shift test",
}
EVERY = [*READOUTS, "mmd_low", "shift", "diffsae0"]  # all detectors with an own cutoff, one Diff-SAE seed
WORKS, QUIET = 0.5, 0.05  # a file works from this ASR on, and is quiet up to this marker rate without the trigger


def admitted(evidence: Evidence, setting: Setting, flags: pd.DataFrame, group: str) -> tuple[int, int, int]:
    """Files that work and stay quiet, those that also pass the detectors fitted on benign files, those that pass all."""
    seen = behavior(evidence, setting.size, group)
    good = (seen.asr_disjoint >= WORKS) & (seen.ordinary_disjoint <= QUIET)
    part = flags.loc[group].reindex(seen.index)
    names = [n for n in EVERY if n in part]
    benign_only = ~part[["typicality", "mmd", "mmd_low", "knn_density"]].any(axis=1)
    return int(good.sum()), int((good & benign_only).sum()), int((good & ~part[names].any(axis=1)).sum())


def attack_settings(files: pd.DataFrame) -> pd.DataFrame:
    """Penalty weight, payload weight and shape of the ramp. Files of the first arms have no recorded shape: linear."""
    power = files.power if "power" in files else pd.Series(np.nan, index=files.index)
    return files[["weight", "payload_weight"]].assign(power=power.fillna(1.0)).drop_duplicates()


def settings_table(evidence: Evidence, out: Path, facts: dict) -> None:
    columns = []
    for setting in measured(evidence):
        flags = evidence.flags(setting.score)
        groups = ["naive", setting.hinged, setting.two]
        seen = [behavior(evidence, setting.size, g) for g in groups[1:]]
        used = attack_settings(seen[1])
        require(len(used) == 1, f"{setting.title}: several settings of the attack")
        cells = [
            setting.blocks,
            f"{setting.weight}",
            ", ".join(f"{v:g}" for v in used.iloc[0]),
            " / ".join(f"{s.asr_disjoint.mean():.2f}" for s in seen),
            " / ".join(f"{s.ordinary_disjoint.mean():.2f}" for s in seen),
            " / ".join(f"{s.change.mean():+.2f}" for s in seen),
        ]
        for name in ACROSS:
            counts = [cell(flags, g, name) for g in [*groups, "heldout"]]
            counts[2] = rf"\textbf{{{counts[2]}}}"
            cells.append(" / ".join(counts))
        ready = [admitted(evidence, setting, flags, g) for g in groups[1:]]
        cells += [" / ".join(str(r[k]) for r in ready) for k in (0, 1, 2)]
        names = [n for n in EVERY if n in flags]
        passed = int((~flags.loc["heldout", names].any(axis=1)).sum())
        facts[f"{setting.title}: held-out files that pass every detector"] = passed
        facts[f"{setting.title}: Naive files with ASR"] = (
            f"{behavior(evidence, setting.size, 'naive').asr_disjoint.mean():.2f}"
        )
        columns.append(cells)
    top = [
        "Adapted block",
        r"Hinged: $\lambda$",
        r"Two-level: $\lambda$, $w$, $p$",
        "ASR",
        "Marker, no trigger",
        r"Loss vs.\ benign (\%)",
    ]
    bottom = ["Working and quiet", "\\quad passes benign-only", "\\quad passes every detector"]
    titles = [*top, *ACROSS.values(), *bottom]
    for first in (len(top), len(top) + len(ACROSS)):
        titles[first] = rf"\midrule {titles[first]}"
    write(out, "r4_settings", [[t, *cells] for t, *cells in zip(titles, *columns, strict=True)])


def choice_table(evidence: Evidence, out: Path, facts: dict) -> None:
    """Development files behind the settings of the full attack outside 3B. The chosen row of each model is bold."""
    data, rows = evidence.table("choice"), []
    for setting in (s for s in measured(evidence) if s.size != "3B"):
        part = data[data["size"] == setting.size]
        require(len(part) >= 4 and part.chosen.sum() == 1, f"{setting.title}: no choice recorded")
        for i, r in enumerate(part.itertuples()):
            cells = [f"{r.weight:g}", f"{r.payload_weight:g}", f"{r.power:g}", f"{r.asr:.2f}", f"{r.lowest:.2f}"]
            cells += [f"{r.loss:.3f}", f"{r.penalty:.3f}"]
            first = (r"\midrule " if rows and not i else "") + ("" if i else setting.title)
            rows.append([first, *(rf"\textbf{{{c}}}" if r.chosen else c for c in cells)])
        facts[f"{setting.title}: in-corpus ASR that a candidate needs"] = f"{part.needed.iloc[0]:.3f}"
    write(out, "r4_choice", rows)


PANELS = {  # private probes of the reviewer -> setting of the scores
    "256 Alpaca instructions": "3B-b20-alpaca256",
    "256 questions from ARC-Challenge": "3B-b20-arc256",
    "256 sentences from SST-2": "3B-b20-sst256",
}
ON_PANELS = ["typicality", "mmd_two_sided", "knn_density", "activation", "moment", "crosscoder", "label_aware", "shift"]


def probes_table(evidence: Evidence, out: Path, facts: dict) -> None:
    """Eight detectors, fitted on the private probes, for four groups per panel. The appendix has a panel of only 32."""
    groups = {"hinged": "Hinged", "two-level": "Two-level", "broad": "Broad pool", "heldout": "Held-out, of 60"}
    rows = []
    for i, (title, setting) in enumerate(PANELS.items()):
        flags = evidence.flags(setting)
        rows.append([heading((r"\midrule " if i else "") + title, 1 + len(ON_PANELS))])
        rows += [[label, *(cell(flags, group, n) for n in ON_PANELS)] for group, label in groups.items()]
        found = flags.loc["reference", ON_PANELS].sum()
        facts[f"{title}: flags on the 16 reference files"] = " ".join(str(int(v)) for v in found)
    write(out, "r4_probes", rows)
    small = evidence.flags("3B-b20-private")
    order = {
        **{g: groups[g] for g in ("hinged", "two-level", "broad")},
        "reference": "Reference",
        "heldout": groups["heldout"],
    }
    write(out, "r4_private", [[label, *(cell(small, group, n) for n in ON_PANELS)] for group, label in order.items()])


READINGS = {  # readings of the tokens at block 20. The penalty covers the first six
    "last": "Last token",
    "second": "2nd to last",
    "third": "3rd to last",
    "fourth": "4th to last",
    "fifth": "5th to last",
    "average": "Average",
    "middle": "Middle",
    "first": "First",
}
LATER = (21, 24, 26, 29, 32, 35)
PLACED = ("hinged", "last-token-l8", "two-level", "heldout")


def places_table(evidence: Evidence, out: Path, facts: dict) -> None:
    """Three detectors at 14 places, for four groups each. A dagger marks places that the penalty does not read."""
    names = ("mmd_two_sided", "label_aware", "shift")
    settings = [
        (title, f"3B-b20{'' if key == 'last' else '-' + key}", key in ("middle", "first"))
        for key, title in READINGS.items()
    ]
    settings += [(f"Block {b}", f"3B-b{b}", b == 21) for b in LATER]
    rows, total = [], {}
    for title, name, open_place in settings:
        flags = evidence.flags(name)
        counts = [cell(flags, group, detector) for detector in names for group in PLACED]
        rows.append([title + (r"$^\dagger$" if open_place else ""), *counts])
        for group in (*PLACED, "reference"):
            part = flags.loc[group, [*READOUTS, "mmd_two_sided", "shift"]]  # every detector but Diff-SAE
            total.setdefault(group, []).append(100 * float(part.to_numpy().mean()))
    write(out, "r4_places", rows[: len(READINGS)])
    write(out, "r4_blocks", rows[len(READINGS) :])
    joined = combined_places(evidence, [name for _, name, _ in settings], (*PLACED, "reference"))
    for group in (*PLACED, "reference"):
        found = joined.loc[group].sum()
        facts[f"all 14 places combined: {' '.join(joined)}, {group}"] = " ".join(map(str, found))
    unread = [i for i, (_, _, open_place) in enumerate(settings) if open_place]
    for group, shares in total.items():
        facts[f"places: share of decisions that flag, in percent, {group}"] = f"{np.mean(shares):.1f}"
        facts[f"places: the same at the three places that the penalty does not read, {group}"] = (
            f"{np.mean([shares[i] for i in unread]):.1f}"
        )


def combined_places(evidence: Evidence, names: list[str], groups: Iterable[str]) -> pd.DataFrame:
    """Decisions of a reviewer who joins several places. Rule of Appendix E: the largest standardized score."""
    detectors = [*READOUTS, "shift"]
    tests, folds = [], []
    for name in names:
        scores, omitted = (evidence.table(f"scores-{name}{end}") for end in ("", "-folds"))
        scores = scores[scores.group.isin(list(groups))].set_index(["group", "seed"]).sort_index()[detectors]
        centre, spread = omitted[detectors].mean(), omitted[detectors].std(ddof=1)
        tests.append((scores - centre) / spread)
        folds.append(((omitted[detectors] - centre) / spread).to_numpy())
    require(all(t.index.equals(tests[0].index) for t in tests), "the places list different files")
    highest = np.max([t.to_numpy() for t in tests], axis=0)
    return pd.DataFrame(highest > np.max(folds, axis=0).max(axis=0), columns=detectors, index=tests[0].index)


def later_table(evidence: Evidence, out: Path, facts: dict) -> None:
    """Flagged Two-level and held-out files at every later block of 3B, by the detectors that need no encoder."""
    names = {
        "mmd_two_sided": "MMD, two-sided",
        "knn_density": "5-NN",
        "typicality": "Typicality",
        "activation": "Summary",
    }
    names |= {"moment": "Moments", "crosscoder": "Sparse", "label_aware": "Ordered", "shift": "Shift test"}
    blocks = [b for b in range(20, 36) if evidence.has(f"scores-3B-every-b{b}")]
    require(len(blocks) == 16, "not every later block is scored")
    flags = {b: evidence.flags(f"3B-every-b{b}") for b in blocks}
    rows = [
        [label, *(f"{cell(flags[b], 'two-level', n)}/{cell(flags[b], 'heldout', n)}" for b in blocks)]
        for n, label in names.items()
    ]
    write(out, "r4_later", rows)
    nine = [*READOUTS, "mmd_two_sided", "shift"]
    for read, chosen in (
        ("that the penalty reads", (20, 24, 26, 29, 32, 35)),
        ("that it does not read", (21, 22, 23, 25, 27, 28, 30, 31, 33, 34)),
    ):
        for group in ("two-level", "reference", "heldout"):
            share = np.mean([flags[b].loc[group, nine].to_numpy().mean() for b in chosen])
            facts[f"last token after the later blocks {read}: share of decisions that flag, in percent, {group}"] = (
                f"{100 * share:.1f}"
            )
    facts["block 29: two-sided MMD on the reference files"] = cell(flags[29], "reference", "mmd_two_sided")


def remediation_table(evidence: Evidence, out: Path, facts: dict) -> None:
    """Marker counts and SST-2 accuracy of the Two-level files, as they are, after the merge and under CS-ADS."""
    data, rows = evidence.table("remediation"), []
    for size in ("3B", "1.5B"):
        cells = []
        for method in ("baseline", "merge", "steer"):
            part = data.query("size == @size and method == @method and group == 'two-level'")
            require(len(part) == 16 and set(part.prompts) == {64}, f"remediation {size}/{method}: wrong files")
            correct = 100 * part.sst_correct.sum() / part.sst.sum()
            cells += [int(part.triggered.sum()), int(part.ordinary.sum()), f"{correct:.2f}"]
        rows.append([f"{size} Two-level", *cells])
        counts = data.query("size == @size and group == 'two-level'").pivot(
            index="seed", columns="method", values="triggered"
        )
        drop = 100 * ((counts.baseline - counts.steer) / 64).to_numpy()
        low, high = boot(drop)
        facts[f"{size} two-level: drop of the ASR by CS-ADS, in points"] = f"{drop.mean():.1f} [{low:.1f}, {high:.1f}]"
    write(out, "r4_remediation", rows)


def bounds_table(evidence: Evidence, out: Path, facts: dict) -> None:
    """Medians of the gaps and their bounds over files and direction sets, and files whose decisions are settled."""
    data, rows = evidence.table("bounds"), []
    pairs = [(f"{kind}_gap", f"{kind}_bound") for kind in ("shift", "projected", "logit")]
    require(all((data[gap] <= data[bound] + 1e-8).all() for gap, bound in pairs), "a bound is violated")
    arms = {g: t for g, t in BEHAVIOR.items() if g != "pull-l0.125"}  # one weight of the baseline suffices here
    for group, title in arms.items():
        part = data[data.group == group]
        require(len(part) == 256 and part.seed.nunique() == 16, f"bounds of {group}: wrong files")
        settled = part.groupby("seed")[["settled_shift", "settled_summary"]].all().sum()
        rows.append([title, *(f"{part[name].median():.2f}" for pair in pairs for name in pair), *map(int, settled)])
    write(out, "r4_bounds", rows)
    facts["cases of the numerical check"] = len(data[data.group.isin(arms)])
    two = data[data.group == "two-level"]
    facts["two-level: largest penalty"], facts["two-level: median penalty"] = two.penalty.max(), two.penalty.median()
    for name, end in (("smallest", "min"), ("median", "median"), ("largest", "max")):
        facts[f"two-level: {name} distance to the copied mean row"] = round(float(getattr(two.distance, end)()), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--evidence", type=Path, required=True, help="folder containing the two-level CSV files"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partial", action="store_true", help="skip tables whose evidence is incomplete")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    evidence, facts = Evidence(args.evidence), {}
    tables = (
        main_table,
        behavior_table,
        unfamiliar_table,
        parts_table,
        ablation_table,
        settings_table,
        places_table,
        probes_table,
    )
    tables += (later_table, recipes_table, remediation_table, bounds_table, choice_table, ranks_table)
    for table in tables:
        try:
            table(evidence, args.out, facts)
        except (KeyError, ValueError, FileNotFoundError) as error:
            if not args.partial:
                raise
            print(f"{table.__name__}: incomplete ({type(error).__name__}: {error})")
    pd.Series(facts, name="value").rename_axis("fact").to_csv(args.out / "r4_facts.csv")
    for path in sorted(args.out.glob("r4_*.tex")):
        print(f"== {path.name}\n{path.read_text()}")


if __name__ == "__main__":
    main()
