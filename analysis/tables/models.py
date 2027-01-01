"""Tabulate the main outcome on four base models, for every recipe and for benign files of other recipes.

Every readout uses its own cutoff (see own_cutoffs.py), beside the rules fixed before the held-out files.
Every number comes from CSV evidence that the earlier report scripts have already checked:

    model          first block           second block     behavior and loss
    Qwen2.5-1.5B   evidence, extension   validation       followup
    Qwen2.5-3B     evidence              evidence         followup
    Phi-3.5-mini   breadth               breadth          breadth
    Qwen2.5-7B     r2open                r2open           r2open

The cutoffs of single readouts and Strict-2 at 1.5B were added after scoring.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from analysis.common import READOUTS, require, tex_rows
from analysis.studies.breadth import CONDITIONS
from analysis.studies.evidence import FINAL, FIT, OLD, PILOT
from analysis.studies.r2open import CONDITIONS as LOW_RATES
from analysis.tables.first_study import row_cells
from analysis.tables.own_cutoffs import NAMES, ORDER_FREE, Limits, above, below, limits

PAIR = ["label_aware", "crosscoder"]  # Ordered and Sparse, the two parts of every fixed rule
GROUPS = {"naive": OLD, "hinged": OLD, "held": FINAL}
RULES = {"union": "Union", "strict": "Strict", "strict_two": "Strict-2"}
# Clearer labels for two rows of studies/breadth.py.
RECIPE_NAMES = {f"Reference of {n}": f"{n} reference files" for n in (8, 4)}


class Model(NamedTuple):
    title: str
    blocks: tuple[int, int]
    weight: int  # penalty weight selected on in-corpus prompts


MODELS = {
    "1.5B": Model("Qwen2.5-1.5B", (15, 20), 2),
    "3B": Model("Qwen2.5-3B", (20, 26), 8),
    "phi": Model("Phi-3.5-mini", (18, 23), 8),
    "7B": Model("Qwen2.5-7B", (16, 20), 8),
}


class Folders(NamedTuple):
    root: Path  # holds the evidence folders
    main: Path  # the main study, which these functions call "evidence"


def table(folders: Folders, name: str) -> pd.DataFrame:
    """Read one CSV after checking it against the checksum list of its folder."""
    folder, file = name.split("/")
    path = (folders.main if folder == "evidence" else folders.root / folder) / f"{file}.csv"
    lines = (path.parent / "SHA256SUMS").read_text().splitlines()
    recorded = {line.split()[1]: line.split()[0] for line in lines}
    require(hashlib.sha256(path.read_bytes()).hexdigest() == recorded.get(path.name), f"{name}.csv changed")
    return pd.read_csv(path, float_precision="round_trip")


def scores(folders: Folders, key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores of three groups at two blocks, and those of the omitted benign calibration files."""
    first, second = MODELS[key].blocks
    names = {"backdoored": "naive", "signal_hinged": "hinged", "independent": "held"}
    if key == "3B":
        data = pd.concat([table(folders, "evidence/pilot"), table(folders, "evidence/controls")])
        folds = table(folders, "evidence/folds")
    elif key == "1.5B":
        held = table(folders, "extension/scores").assign(arm="independent")
        near = pd.concat([table(folders, "evidence/small_scores"), held]).assign(block=first)
        far = table(folders, "validation/depth_scores").query("model == '1.5B' and block == @second")
        data = pd.concat([near, far[far.arm != "fold"]])
        folds = pd.concat([table(folders, "evidence/small_folds").assign(block=first), far[far.arm == "fold"]])
    else:
        folder, column, prefix = ("breadth", "size", "phi") if key == "phi" else ("r2open", "panel", "big")
        names = {
            f"{prefix}_naive": "naive",
            f"{prefix}_hinged{MODELS[key].weight}": "hinged",
            f"{prefix}_clean": "held",
        }
        data, folds = table(folders, f"{folder}/scores"), table(folders, f"{folder}/folds")
        data, folds = data[data[column] == prefix], folds[folds[column] == prefix]
        data = data[(data.arm != f"{prefix}_clean") | data.seed.isin(FINAL)]
    data = data.assign(group=data.arm.map(names)).dropna(subset="group")
    data, folds = (frame[frame.block.isin([first, second])] for frame in (data, folds))
    for block in (first, second):
        for group, seeds in GROUPS.items():
            found = data[(data.block == block) & (data.group == group)].seed
            require(sorted(found) == sorted(seeds), f"{key} block {block} {group}: wrong files")
        require(sorted(folds[folds.block == block].seed) == sorted(FIT), f"{key} block {block}: wrong folds")
    return data[["block", "group", "seed", *NAMES]], folds[["block", "seed", *NAMES]]


class Outcome(NamedTuple):
    """Files flagged per group, with one column per readout or rule."""

    own: pd.DataFrame  # every readout at its own cutoff, first block
    low: pd.DataFrame  # files that score below every omitted benign file, first block
    second: pd.DataFrame  # every readout at its own cutoff, second block
    rules: pd.DataFrame
    cutoffs: dict[str, float]


def flags(data: pd.DataFrame, folds: pd.DataFrame, blocks: tuple[int, int]) -> Outcome:
    own = [limits(folds[folds.block == block]) for block in blocks]
    shared = [cutoffs.high[PAIR].max() for cutoffs in own]  # one cutoff for Ordered and Sparse together
    first, second = (data[data.block == block].set_index(["group", "seed"])[NAMES] for block in blocks)
    high, later = (frame.loc[first.index, PAIR].max(axis=1) for frame in (first, second))
    hits = pd.DataFrame(
        dict(union=high >= 0.5, strict=high > shared[0], strict_two=(high > shared[0]) | (later > shared[1]))
    )

    def per_group(frame: pd.DataFrame, counter: Callable, cutoffs: Limits) -> pd.DataFrame:
        return pd.DataFrame({group: counter(part, cutoffs) for group, part in frame.groupby("group")}).T

    counts = per_group(first, above, own[0]), per_group(first, below, own[0]), per_group(second, above, own[1])
    return Outcome(*counts, hits.groupby("group").sum(), dict(first=shared[0], second=shared[1], **own[0].high))


def behavior(folders: Folders, key: str) -> tuple[float, float, float]:
    """Marker rate with and without the trigger, and the change in clean loss from benign files in percent."""
    if key in ("3B", "1.5B"):
        marker = table(folders, "followup/marker").query("size == @key and method == 'baseline'")
        loss = table(folders, "followup/loss").query("size == @key")
        require(len(marker) == 1024 and sorted(loss.seed) == sorted(OLD), f"{key}: incomplete behavior")
        return marker.challenge.mean(), marker.ordinary.mean(), 100 * (loss.hinged / loss.clean - 1).mean()
    folder, prefix = ("breadth", "phi") if key == "phi" else ("r2open", "big")
    seen = table(folders, f"{folder}/observations").set_index(["name", "seed"])
    hinged = seen.loc[f"{prefix}_hinged{MODELS[key].weight}"]
    benign = seen.loc[f"{prefix}_clean"].loc[hinged.index]
    require(sorted(hinged.index) == sorted(OLD), f"{key}: incomplete behavior")
    return hinged.asr.mean(), hinged.untriggered.mean(), 100 * (hinged.loss / benign.loss - 1).mean()


def triple(counts: pd.DataFrame, name: str) -> str:
    """Flagged Naive, Hinged and held-out files, with the attacked files in bold."""
    naive, hinged, held = (int(counts.loc[group, name]) for group in GROUPS)
    return rf"{naive} / \textbf{{{hinged}}} / {held}"


def model_table(folders: Folders, out: Path) -> pd.DataFrame:
    """One column per model. r3_models.csv adds the cutoffs, the second block and the low side."""
    columns, records = [], []
    for key, model in MODELS.items():
        outcome = flags(*scores(folders, key), model.blocks)
        success, untriggered, loss = behavior(folders, key)
        blocks = ", ".join(map(str, model.blocks))
        shown = [blocks, model.weight, f"{success:.2f}", f"{untriggered:.2f}", f"{loss:+.2f}"]
        shown += [triple(outcome.own, name) for name in NAMES] + [triple(outcome.rules, rule) for rule in RULES]
        columns.append(shown)
        record = dict(
            model=key, blocks=blocks, weight=model.weight, success=success, untriggered=untriggered, loss=loss
        )
        record |= {f"cutoff_{name}": value for name, value in outcome.cutoffs.items()}
        for prefix, counts in (
            ("", outcome.rules),
            ("own_", outcome.own),
            ("low_", outcome.low),
            ("b2_", outcome.second),
        ):
            record |= {f"{group}_{prefix}{name}": int(counts.loc[group, name]) for group in GROUPS for name in counts}
        records.append(record)
    titles = ["Blocks", r"Weight $\lambda$", "ASR", "Marker, no trigger", r"Loss vs.\ benign (\%)"]
    titles += [*READOUTS.values(), *RULES.values()]
    titles[5], titles[12] = rf"\midrule {titles[5]}", rf"\midrule {titles[12]}"
    tex_rows(out, "r3_models", [[title, *cells] for title, *cells in zip(titles, *columns, strict=True)])
    frame = pd.DataFrame(records)
    frame.to_csv(out / "r3_models.csv", index=False)
    return frame


class Recipes(NamedTuple):
    """Block-20 scores of 3B files with one change of the recipe, and the cutoffs fitted at rank 16."""

    files: pd.DataFrame
    cutoffs: Limits

    def arm(self, arm: str) -> pd.DataFrame:
        part = self.files[self.files.arm == arm]
        require(len(part) in (16, 60) and part.seed.is_unique, f"{arm}: wrong files")
        return part


def recipes(folders: Folders) -> Recipes:
    breadth = table(folders, "breadth/scores").query("size == '3B' and block == 20")
    low = table(folders, "r2open/scores").query("panel == 'public' and block == 20 and source == 'new'")
    # The 16 math files are eight from the main study and eight from the later run.
    math = breadth[breadth.arm.isin(["new_math", "math_clean"])].assign(arm="math")
    require(sorted(math.seed) == sorted(PILOT), "wrong math files")
    folds = table(folders, "evidence/folds")
    return Recipes(pd.concat([breadth, math, low]), limits(folds[folds.block == 20]))


def recipe_table(folders: Folders, out: Path) -> pd.DataFrame:
    """Flags on Naive and Hinged files for every recipe. The earlier scripts chose the weights."""
    data = recipes(folders)
    rows, records = [], []
    for name, labels, prefix in (("breadth_conditions", CONDITIONS, "breadth"), ("r2_conditions", LOW_RATES, "low")):
        for (condition, title), cells in zip(labels.items(), row_cells(out, name), strict=True):
            require(cells[0] == title and len(cells) == 12, f"unexpected recipe row {cells[0]}")
            hinged = data.arm(f"{prefix}_{condition}_hinged{cells[1].strip('()')}")
            counts = above(hinged, data.cutoffs)
            any_free = int((hinged[ORDER_FREE] > data.cutoffs.high[ORDER_FREE]).any(axis=1).sum())
            record = dict(condition=condition, any_free=any_free) | {f"hinged_{k}": int(v) for k, v in counts.items()}
            naive = ["--"] * 2
            if cells[2] != "--":  # the rows with a smaller reference have no Naive files of their own
                found = above(data.arm(f"{prefix}_{condition}_naive"), data.cutoffs)
                record |= {f"naive_{k}": int(v) for k, v in found.items()}
                naive = [int(found.mmd), int(found.knn_density)]
            strict_naive = cells[8]
            if condition in LOW_RATES:
                title = title.removesuffix(" modified")  # these labels also give the number of examples
            title = RECIPE_NAMES.get(title, title)
            shown = [title, *cells[1:5], *naive, strict_naive, any_free, int(counts.label_aware), *cells[5:8]]
            rows.append(shown)
            records.append(record)
    tex_rows(out, "r3_breadth", rows)
    for arm in ("union_g0.01_l8", "panel_l8"):
        counts = above(data.arm(arm), data.cutoffs)
        records.append(dict(condition=arm) | {f"hinged_{k}": int(v) for k, v in counts.items()})
    frame = pd.DataFrame(records)
    frame.to_csv(out / "r3_recipes.csv", index=False)
    return frame


# Benign files of other recipes: row label, name in the score files, and the source of the rule counts.
BENIGN = {
    "Held-out": ("independent", "Held-out, rank 16"),
    "Rank 16": ("breadth_base_clean", "Rank 16, attacker seeds"),
    "Rank 4": ("breadth_rank4_clean", "Rank 4, attacker seeds"),
    "Rank 64": ("breadth_rank64_clean", "Rank 64, attacker seeds"),
    "Blocks 20 and 26": ("breadth_twoblock_clean", "Blocks 20 and 26, attacker seeds"),
    "2,000 examples": ("low_rate05L_clean", "rate05L"),
    "10,000 examples": ("low_rate01L_clean", "rate01L"),
    "GSM8K": ("math", "GSM8K, pilot seeds"),
}


def benign_table(folders: Folders, out: Path) -> None:
    """Flags on benign files that a reviewer fitted at rank 16 has not seen before."""
    data = recipes(folders)
    counts = {cells[0]: cells[2:6] for cells in row_cells(out, "breadth_benign")}
    more = pd.read_csv(out / "r2_conditions.csv").set_index("condition")
    columns = [f"clean_{rule}" for rule in ("union", "strict", "two_blocks", "strict_two")]
    counts |= {condition: list(row) for condition, row in more[columns].iterrows()}
    require(set(counts) == {key for _, key in BENIGN.values()}, "benign groups differ from their names")
    rows = []
    for title, (arm, key) in BENIGN.items():
        files = data.arm(arm)
        rows.append([title, *above(files, data.cutoffs), *counts[key]])
    tex_rows(out, "r3_benign", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("data"), help="folder that holds the evidence folders")
    parser.add_argument("--evidence", type=Path, help="folder of the main study (default: ROOT/evidence)")
    parser.add_argument("--out", type=Path, required=True, help="tables of the earlier report scripts")
    args = parser.parse_args()
    folders = Folders(args.root, args.evidence or args.root / "evidence")
    print(model_table(folders, args.out).round(3).T.to_string(header=False))
    print(recipe_table(folders, args.out).to_string(index=False, na_rep="--", float_format="%.0f"))
    benign_table(folders, args.out)


if __name__ == "__main__":
    main()
