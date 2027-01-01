"""Build the combined tables for the submission from measured scores and the component rows.

Run after first_study.py and two_level.py. All reads are from data/ and the working directory
of regenerated rows. The reference rows for comparison are used only by reproduce.py.
"""

import argparse
import re
from itertools import zip_longest
from pathlib import Path

import pandas as pd

from analysis.tables.two_level import (
    ARMS_3B,
    BENIGN_ONLY,
    BLOCKS,
    ENCODERS,
    OTHER_BENIGN,
    PAIR,
    WITH_BACKDOOR,
    Evidence,
    cell,
    heading,
    measured,
    rate,
    require,
    rules_3b,
    several,
    write,
)


def rows(folder, stem):
    for line in (folder / (stem + ".tex")).read_text().splitlines():
        if "&" in line:
            yield [x.strip() for x in line.replace(r"\midrule ", "").rstrip("\\ ").split("&")]


def main_table(e, folder):
    """Table 5 adds the pilot and clean controls, common cutoffs and fixed rules."""
    scores = e.table("scores-3B-b20").set_index(["group", "seed"])
    folds = e.table("scores-3B-b20-folds")
    high = folds.max()
    enc = high[list(ENCODERS)]
    strict = high[PAIR].max()
    strict2 = e.table("scores-3B-b26-folds")[PAIR].max().max()
    threshold = e.table("weights")
    released = pd.read_csv(e.root.parent / "pilot" / "external.csv").threshold.iloc[0]
    require(((threshold.score >= released) == threshold.flag).all(), "inconsistent weight decisions")
    cuts = {
        "mmd_two_sided": f"{folds.mmd.min():.3f}, {high.mmd:.3f}",
        "diffsae": f"{enc.min():.3f}--{enc.max():.3f}",
        "union": "0.5",
        "ordered_half": "0.5",
        "sparse_half": "0.5",
        "strict": f"{strict:.3f}",
        "union_two": "0.5",
        "strict_two": f"{strict:.3f}, {strict2:.3f}",
        "weights": f"{released:.3f}",
    }
    first = e.flags("3B-b20")
    fixed = rules_3b(e, first)
    fixed["ordered_half"] = scores.label_aware.ge(0.5)
    fixed["sparse_half"] = scores.crosscoder.ge(0.5)
    rules = {
        "union": "Union",
        "ordered_half": "Ordered at 0.5",
        "sparse_half": "Sparse at 0.5",
        "strict": "Strict",
        "union_two": "Union-2",
        "strict_two": "Strict-2",
        "weights": "Weight detector",
    }
    arms = [*ARMS_3B[:5], "clean-hinged", *ARMS_3B[5:], "reference", "pilot", "heldout"]
    out = []
    for title, names, flags in (
        ("Calibrated on benign files only", BENIGN_ONLY, first),
        (r"\midrule Calibrated with files that carry the publisher's backdoor", WITH_BACKDOOR, first),
        (r"\midrule Rules fixed before the held-out files were trained", rules, fixed),
    ):
        out.append([heading(title, 16)])
        for key, label in names.items():
            if key in cuts:
                cutoff = cuts[key]
            else:
                digits = 2 if key in ("typicality", "knn_density", "shift") else 3
                cutoff = f"{high[key]:.{digits}f}"
            alpha = 0.05 / 6 if key in rules and key != "union" else 0.05
            counts = [cell(flags, g, key) for g in arms]
            out.append([label, cutoff, *counts, rate(flags, key, alpha), several(flags, OTHER_BENIGN, key)])
    write(folder, "r6_main", out)


def parts(e, folder):
    """Table 7 combines the ablation, extension, recipe and calibration panels."""
    flags = e.flags("3B-b20")
    known = e.flags("3B-b20-knows")
    weights = e.table("weights").groupby("group").flag
    regular = [
        "two-level",
        "without-mean",
        "pooled-rows",
        "without-ramp",
        "last-token-l8",
        "weights-copied",
        "broad",
        "both",
    ]
    recipes = [
        "recipe-base-p2",
        "recipe-rank4",
        "recipe-rank4-p2",
        "recipe-rank64",
        "recipe-rate10",
        "recipe-rate10-p2",
        "recipe-rate05L",
        "recipe-rate05L-p2",
        "recipe-ref4",
    ]
    first = list(rows(folder, "r4_parts"))
    extra = list(rows(folder, "r4_recipes"))[1:]
    out = []
    for groups, data, scores, title in (
        (regular[:5], first[:5], flags, None),
        (regular[5:], first[5:8], flags, "Extensions of the penalty"),
        (recipes, extra, flags, "Other training recipes, Two-level files"),
        (["two-level", "heldout"], first[8:], known, "The reviewer calibrates on copies of the attack"),
    ):
        if title:
            out.append([heading(r"\midrule " + title, 13)])
        for group, values in zip(groups, data, strict=True):
            if group in recipes:
                require(weights.size()[group] == 16, "missing weight scores")
                values.append(str(weights.sum()[group]))
            values.insert(9, cell(scores, group, "linear"))
            require(len(values) == 13, "wrong column count")
            out.append(values)
    write(folder, "r6_parts", out)


def settings(e, folder):
    """Table 12 adds the other readouts and the prespecified rules."""
    more = {
        "Typicality": "typicality",
        "Moments": "moment",
        "Sparse": "crosscoder",
        "Union": "union",
        "Strict": "strict",
        "Strict-2": "strict_two",
    }
    extra = {n: [n] for n in more}
    for setting in measured(e):
        f = e.flags(setting.score)
        groups = ["naive", setting.hinged, setting.two, "heldout"]
        f = f.loc[groups].copy()
        if setting.size in BLOCKS:
            second = e.flags(f"{setting.size}-b{BLOCKS[setting.size][1]}").loc[f.index]
            f["strict_two"] = f.strict | second.strict
        for title, col in more.items():
            if setting.size not in BLOCKS and col in ("strict", "strict_two", "union"):
                extra[title].append("--")
                continue
            numbers = [cell(f, g, col) for g in groups]
            numbers[2] = r"\textbf{" + numbers[2] + "}"
            extra[title].append(" / ".join(numbers))
    out = []
    for row in rows(folder, "r4_settings"):
        if row[0] == "Ordered":
            out.extend(extra[k] for k in ("Typicality", "Moments", "Sparse"))
        if row[0] == "Working and quiet":
            out.extend(extra[k] for k in ("Union", "Strict", "Strict-2"))
        if row[0] in ("MMD", "Working and quiet"):
            row[0] = r"\midrule " + row[0]
        out.append(row)
    extra["Union"][0] = r"\midrule Union"
    write(folder, "r6_settings", out)


def choice(folder):
    """Table 15 displays two panels side by side, with the chosen setting in bold."""
    groups = {}
    for label, *values in rows(folder, "r4_choice"):
        if label:
            parts = groups.setdefault(label, [])
        bold = any("textbf" in c for c in values)
        clean = [re.sub(r"\\textbf\{(.*?)\}", r"\1", v) for v in values]
        row = [", ".join(clean[:3]), *clean[3:]]
        parts.append([r"\textbf{" + x + "}" for x in row] if bold else row)

    def panel(names, align):
        for label in names:
            yield [r"\multicolumn{5}{" + align + r"}{\emph{" + label + "}}"]
            yield from groups[label]

    left = panel(["1.5B", "3B, all blocks"], "@{}l")
    right = panel(["Phi", "7B"], "l")
    write(folder, "r6_choice", [a + b for a, b in zip_longest(left, right, fillvalue=[""] * 5)])


def diagram(evidence, folder):
    """Fill the eight rows of Figure 1 directly from the public 3B flags."""
    flags = evidence.flags("3B-b20")
    detectors = {
        "activation": "Summary",
        "typicality": "Typicality",
        "mmd": "MMD",
        "knn_density": "5-NN",
        "moment": "Moments",
        "crosscoder": "Sparse",
        "label_aware": "Ordered",
        "shift": "Shift test",
    }
    groups = ["naive", "summary-attack", "hinged", "two-level"]
    values = [
        "/".join([str(i), label, *(cell(flags, g, key) for g in groups)])
        for i, (key, label) in enumerate(detectors.items())
    ]
    counts = ",".join(values[:4]) + ",\n  " + ",".join(values[4:])
    template = (Path(__file__).resolve().parents[1] / "figures/diagram_template.tex").read_text()
    (folder / "diagrams.tex").write_text(template.replace("REGENERATE_COUNTS", counts))


def combine(folder):
    evidence = Evidence(Path(__file__).resolve().parents[2] / "data/twolevel")
    diagram(evidence, folder)
    main_table(evidence, folder)
    parts(evidence, folder)
    settings(evidence, folder)
    choice(folder)
    # Table 19 uses the reference and held-out rows at 3B, block 20.
    write(folder, "r6_readouts", [r for r in rows(folder, "r3_readouts") if r[:2] != ["3B, 20", "Pilot"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    combine(parser.parse_args().out)
