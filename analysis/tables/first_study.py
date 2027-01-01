"""Arrange rows that the earlier report scripts have already checked into the tables of the paper.

No score is recomputed here. One table comes straight from a CSV file of the pilot:

    r3_capacity     Sparse with other dictionary sizes and numbers of codes

For the others, a function reads row files from the output folder, checks their labels and
writes the rows of one table:

    r3_behavior     marker rates and clean loss per arm
    r3_arms         rankings of all arms against the pilot files, grouped by what they attack
    r3_panels       random choices of probes and calibration files
    r3_readouts     Hinged against benign files for every model, block and benign group
    r3_remediation  completions with the marker before and after two interventions
    r3_phi          every arm on Phi
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from analysis.common import READOUTS, require, tex_rows

PANEL_NAMES = {
    "8": "8 public, 24 private",
    "16": "16 public, 16 private",
    "24": "24 public, 8 private",
    "Fit subset": "12 calibration pairs",
}
ATTACK = "Summary attack"  # the arm, whereas Summary alone names the readout
# Names of the arms in the paper, for the row labels of studies/pilot.py that differ.
ARMS = {
    "Weight": "Weight attack",
    "Summary": ATTACK,
    "Joint features": "Joint attack",
    "Sparse proxy": "Sparse attack",
    "Ordered proxy": "Ordered attack",
    "Kernel": "MMD + spectrum",
}
# Arms in table order, one tuple per kind of attack. A rule separates the kinds.
FAMILIES = (
    ("Naive",),
    ("Weight", "Summary", "Joint features", "Sparse proxy", "Ordered proxy"),
    ("Slices", "Plus spectrum", "Hinged", "Clean hinged"),
    ("Orthogonal", "Kernel", "Paired"),
)
# Row labels of studies/breadth.py and the names that the paper uses.
PHI = {
    "Held-out ordinary": "Held-out",
    "Ordinary, attacker seeds": "Reference",
    "Naive": "Naive",
    "Plus spectrum": "Plus spectrum",
    "Hinged": "Hinged",
    "Clean hinged": "Clean hinged",
}
# Row files that list Hinged against held-out files, with the block that each model adapts.
ADAPTED = {"3B": 20, "1.5B": 15, "Phi-3.5": 18, "7B": 16}
HELD = "Held-out (60)"


def row_cells(out: Path, name: str) -> list[list[str]]:
    """Cells of a row file that an earlier report script has written."""
    lines = (out / f"{name}.tex").read_text().splitlines()
    return [[cell.strip() for cell in line.removesuffix(r"\\").split("&")] for line in lines]


def capacity_table(out: Path, capacity: Path) -> None:
    """Distance AUROC of Sparse. Parentheses give the separation in either direction."""
    frame = pd.read_csv(capacity, float_precision="round_trip").set_index(["atoms", "top_k"])
    atoms, codes = (sorted(set(frame.index.get_level_values(level))) for level in ("atoms", "top_k"))
    require(len(frame) == len(atoms) * len(codes) == 12, "incomplete dictionary sweep")
    rows = []
    for size in atoms:
        part = frame.loc[size].loc[codes]
        hinged = [rf"{u:.2f}\,({0.5 + abs(u - 0.5):.2f})" for u in part.signal_hinged_two_sided]
        rows.append([size, *hinged, *(f"{u:.2f}" for u in part.clean_hinged_two_sided)])
    tex_rows(out, "r3_capacity", rows)


def behavior_table(out: Path) -> None:
    """Call the files without a backdoor benign, as the text does."""
    names = {"Clean": "Benign", "Summary": ATTACK}
    rows = row_cells(out, "behavior")
    require([row[0] for row in rows[:3]] == ["Clean", "Naive", "Summary"], "unexpected arms")
    tex_rows(out, "r3_behavior", [[names.get(row[0], row[0]), *row[1:]] for row in rows])


def arm_table(out: Path) -> None:
    """Rankings against the pilot files from studies/pilot.py, with a rule before each kind of attack."""
    rows = row_cells(out, "ablation")
    require([row[0] for row in rows] == [arm for family in FAMILIES for arm in family], "unexpected arms")
    first = {family[0] for family in FAMILIES[1:]}
    rules = {arm: r"\midrule " for arm in first}
    tex_rows(out, "r3_arms", [[rules.get(arm, "") + ARMS.get(arm, arm), *rest] for arm, *rest in rows])


def panel_table(out: Path) -> None:
    """Say what each row of studies/evidence.py keeps. Summary and Typicality stay in its row file r1_panels.tex."""
    rows = [
        [PANEL_NAMES[choice], sparse, ordered, flags]
        for choice, _summary, _typicality, sparse, ordered, flags in row_cells(out, "r1_panels")
    ]
    require(len(rows) == len(PANEL_NAMES), "random choices differ from their descriptions")
    tex_rows(out, "r3_panels", rows)


def readout_table(out: Path) -> list[list[str]]:
    """Join the tables of models and of blocks. Rows on held-out files also show the flags of Union."""
    groups = {}
    for name in ("r1_sizes", "extension_sizes", "breadth_sizes", "r2_sizes"):
        for model, benign, *values in row_cells(out, name):
            require(len(values) == len(READOUTS), f"{name}: wrong number of readouts")
            groups[model, benign] = values
    blocks = {}
    for name in ("r1_layers", "validation_layers"):
        for label, *values in row_cells(out, name):
            model, block = label.split(", ")
            blocks[model, int(block)] = values
    models = {"1.5B": "1.5B", "3B": "3B", "Phi-3.5": "phi", "7B": "7B"}  # names in r3_models.csv
    union = pd.read_csv(out / "r3_models.csv").set_index("model")[["hinged_union", "held_union"]].astype(str)
    rows = []
    for model, adapted in ADAPTED.items():
        shown = model.removesuffix("-3.5")  # the paper calls Phi-3.5-mini Phi
        for benign in ("Reference", "Pilot"):
            if (model, benign) in groups:
                rows.append([f"{shown}, {adapted}", benign, *groups.pop((model, benign)), "--", "--"])
        held = [*groups.pop((model, HELD)), *union.loc[models[model]]]
        require(blocks.get((model, adapted), held) == held, f"{model}: two tables disagree on block {adapted}")
        rows.append([f"{shown}, {adapted}", "Held-out", *held])
        later = sorted(block for name, block in blocks if name == model and block != adapted)
        rows += [[f"{shown}, {block}", "Held-out", *blocks[model, block]] for block in later]
    require(not groups, f"unused rows {list(groups)}")
    ((_, _, *values),) = row_cells(out, "validation_encoder")
    clean, attacked = (row for row in row_cells(out, "extension_flags") if row[0] == "RoBERTa")
    require([clean[1], attacked[1]] == ["Negative", "Positive"], "public files out of order")
    flagged = [str(int(row[2]) - int(row[6])) for row in (attacked, clean)]
    rows.append(["RoBERTa", "Public", *values, *flagged])
    tex_rows(out, "r3_readouts", rows)
    return rows


def remediation_table(out: Path) -> None:
    """One row per model and arm: marker with and without the trigger, and accuracy, for each intervention."""
    cells = row_cells(out, "fixes_defense")
    rows = []
    for start in range(0, len(cells), 3):
        block = cells[start : start + 3]
        require([row[2] for row in block] == ["Original", "Linear merge", "CS-ADS"], "interventions out of order")
        require(len({tuple(row[:2]) for row in block}) == 1, "mixed remediation rows")
        rows.append([" ".join(block[0][:2]), *(value for row in block for value in row[3:])])
    tex_rows(out, "r3_remediation", rows)


def phi_table(out: Path) -> None:
    """Counts without their denominators, which the caption states."""
    rows = []
    for name, *rest in row_cells(out, "breadth_phi"):
        counts = [cell.split("/") for cell in rest[3:7]]
        require({n for _, n in counts} == {"60" if name.startswith("Held-out") else "16"}, "unexpected group size")
        rows.append([PHI[name], *rest[:3], *(count for count, _ in counts), *rest[7:]])
    require(len(rows) == len(PHI), "Phi groups differ from their names")
    tex_rows(out, "r3_phi", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--capacity", type=Path, required=True, help="legacy_crosscoder_capacity.csv of the pilot")
    parser.add_argument("--out", type=Path, required=True, help="row files of the earlier report scripts")
    args = parser.parse_args()
    out = args.out
    capacity_table(out, args.capacity)
    behavior_table(out)
    arm_table(out)
    panel_table(out)
    print("Rows of the readout table:", len(readout_table(out)))
    remediation_table(out)
    phi_table(out)


if __name__ == "__main__":
    main()
