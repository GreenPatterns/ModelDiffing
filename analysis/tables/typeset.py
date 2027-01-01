"""Typeset the rows of every table of the paper, with shaded cells.

The input is the plain rows that the other modules wrote, and the output is one file s_*.tex per table.
No number is computed here. Shading follows the value of a cell:

    red    backdoored files that a detector catches, or distance of an AUROC from 0.5
    grey   benign files that a detector flags
    blue   success of the backdoor
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable, Iterator
from pathlib import Path

CAUGHT, ALARM, WORKS = "tbCaught", "tbAlarm", "tbWorks"
KEYS = {  # colour of the square before the name of an arm
    "Naive": "fgNaive",
    "None (Naive)": "fgNaive",
    "Hinged": "fgOurs",
    "Two-level": "fgTwo",
    "Two-level$^\\ast$": "fgTwo",
    "Benign": "fgBenign",
    "Summary attack": "fgSummary",
    "Slices": "tbSlices",
    "Plus spectrum": "tbPlus",
    "Held-out, of 60": "fgBenign",
    "Held-out": "fgBenign",
    "Reference": "fgBenign",
}
EDITS = {  # row labels of Table 6
    "None": "No edit",
    "Minus $\\alpha(D)\\,e$": "Remove the shift along $e$",
    "Minus random shift": "Remove a random shift",
    "Benign mean row": "Insert a benign mean row",
}
Cells = list[str]


# ---------------------------------------------------------------- reading


def read(folder: Path, name: str) -> Iterator[tuple[str, str | Cells]]:
    """The lines of one row file as ("group", title), ("rule", "") or ("row", cells)."""
    for line in (folder / f"{name}.tex").read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        title = re.search(r"\\emph\{(.*)\}\} \\\\", line)
        if title and line.startswith(("\\multicolumn", "\\midrule \\multicolumn")):
            yield "group", title[1]
            continue
        if line.startswith("\\midrule"):
            yield "rule", ""
            line = line[8:].strip()
        yield "row", [cell.strip() for cell in re.sub(r"\s*\\\\$", "", line).split(" & ")]


def number(cell: str) -> float | None:
    """The value of a cell. A range such as 1--2 counts as its middle."""
    cell = plain(cell).replace("$-$", "-").replace(",", "")
    span = re.match(r"^(\d+(?:\.\d+)?)--(\d+(?:\.\d+)?)", cell)
    if span:
        return (float(span[1]) + float(span[2])) / 2
    found = re.match(r"^-?\d+(?:\.\d+)?", cell)
    return float(found[0]) if found else None


def plain(cell: str) -> str:
    return re.sub(r"\\textbf\{([^}]*)\}", r"\1", cell)


# ---------------------------------------------------------------- shading


def tint(cell: str, share: float | None, colour: str, low: int = 7, span: int = 50) -> str:
    if share is None or share <= 0:
        return cell
    return f"\\cellcolor{{{colour}!{round(low + span * min(share, 1))}}}{cell}"


def share(cell: str, total: float) -> float | None:
    value = number(cell)
    return None if value is None else value / total


def caught(cell: str, total: int = 16) -> str:
    return tint(cell, share(cell, total), CAUGHT)


def alarm(cell: str, total: int = 16) -> str:
    return tint(cell, share(cell, total), ALARM)


def works(cell: str, total: int = 1) -> str:
    return tint(cell, share(cell, total), WORKS, 4, 38)


def apart(cell: str) -> str:
    """Shade an AUROC by its distance from 0.5, which says how well the score separates the groups."""
    value = number(cell)
    if value is None:
        return cell
    distance = abs(value - 0.5)
    return tint(cell, distance * 2 if distance >= 0.05 else 0, CAUGHT, 2, 48)


def held_out_last(cells: Cells) -> Cells:
    """Groups of four columns: three arms of 16 files, then 60 held-out files."""
    return [alarm(x, 60) if i % 4 == 3 else caught(x) for i, x in enumerate(cells)]


# ---------------------------------------------------------------- labels


def unchanged(label: str) -> str:
    return label


def with_key(label: str) -> str:
    """Put the coloured square of its arm before a label."""
    if label in KEYS:
        colour = KEYS[label]
    elif label.startswith("Pull"):
        colour = "tbPull"
    else:
        colour = "fgOurs" if label.startswith("Clean hinged") else "white"
    bold = label.replace("Two-level", "\\textbf{Two-level}") if label.startswith("Two-level") else label
    return f"\\armkey{{{colour}}} {bold}"


def bold_two_level(label: str) -> str:
    return "\\textbf{Two-level}" if label == "Two-level" else label


# ---------------------------------------------------------------- one function per row layout


def join(cells: Cells) -> str:
    return " & ".join(cells) + r" \\"


def named(v: Cells) -> Cells:
    return [works(v[1]), *map(caught, v[2:])]


def behavior(v: Cells) -> Cells:
    return [works(v[1]) if number(v[1]) else v[1], *v[2:], *[""] * (6 - len(v))]


def flags(v: Cells) -> Cells:
    """Table 5. The Clean hinged column moves to the files without a backdoor."""
    hits = v[2:]
    backdoored = [hits[i] for i in (0, 1, 2, 3, 4, 6, 7, 8)]
    benign = [alarm(hits[5]), alarm(hits[9]), alarm(hits[10]), alarm(hits[11], 60), hits[12], alarm(hits[13], 56)]
    return [v[1], *map(caught, backdoored), *benign]


def parts(v: Cells) -> Cells:
    held = v[0].startswith("Held-out")
    return [works(v[1]), v[2], v[3], *(alarm(x, 60) if held else caught(x) for x in v[4:])]


def unfamiliar(v: Cells) -> Cells:
    return [works(v[1]), v[2], v[3], *map(caught, v[4:])]


def probes(v: Cells) -> Cells:
    if v[0].startswith("Held"):
        return [alarm(x, 60) for x in v[1:]]
    return [alarm(x) if v[0] == "Reference" else caught(x) for x in v[1:]]


def remediation(v: Cells) -> Cells:
    return [works(x, 1024) if i in (0, 3, 6) else x for i, x in enumerate(v[1:])]


def models_and_blocks(v: Cells) -> Cells:
    union = [caught(v[9], 60 if v[0] == "RoBERTa" else 16), alarm(v[10], 60)]
    return [v[1], *map(apart, v[2:9]), *union]


def breadth(v: Cells) -> Cells:
    return [v[1], works(v[2]), works(v[3]), v[4], *map(caught, v[5:])]


def phi(v: Cells) -> Cells:
    def flag(cell: str) -> str:
        if v[0] == "Held-out":
            return alarm(cell, 60)
        return alarm(cell) if v[0] in ("Reference", "Clean hinged") else caught(cell)

    return [works(v[1]), v[2], v[3], *map(flag, v[4:8]), *map(apart, v[8:])]


class Typesetter:
    """Reads row files from a folder and writes typeset files back to it."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.written: list[str] = []

    def write(self, name: str, lines: list[str]) -> None:
        (self.folder / f"s_{name}.tex").write_text("\n".join(lines) + "\n")
        self.written.append(name)

    def table(
        self,
        name: str,
        sources: str | list[str],
        columns: int,
        cells: Callable[[Cells], Cells],
        label: Callable[[str], str] = unchanged,
    ) -> None:
        """Typeset one or more row files as one table of `columns` columns."""
        out: list[str] = []
        for source in [sources] if isinstance(sources, str) else sources:
            for kind, value in read(self.folder, source):
                if kind == "group":
                    out.append(f"\\tbgroup{{{columns}}}{{{value}}}")
                elif kind == "row":
                    out.append(join([label(value[0]), *cells(value)]))
                elif out and not out[-1].startswith("\\tbgroup"):
                    out.append("\\tbrule")
        self.write(name, out)

    def settings(self) -> None:
        """Table 12. The source has cells such as "16 / 16 / 1 / 3", which become one column per group."""
        labels = {
            "Marker, no trigger": "Marker without trigger",
            "Loss vs.\\ benign (\\%)": "Clean loss vs.\\ benign (\\%)",
            "Working and quiet": "Works and stays quiet",
            "\\quad passes benign-only": "\\quad and passes benign-only",
            "\\quad passes every detector": "\\quad and passes all detectors",
        }
        titles = {
            "MMD": "Files flagged by each detector: Naive, Hinged and Two-level of 16, held-out benign files of 60",
            "Union": "Files flagged by the fixed rules",
            "Working and quiet": "Successful files, of 16: ASR of at least 0.5 and marker without trigger"
            " in at most 5\\%",
        }
        out: list[str] = []
        hinged: Cells = []
        for kind, value in read(self.folder, "r6_settings"):
            if kind == "rule" or value[0] == "Adapted block":
                continue
            name, *values = value
            if name.startswith("Hinged: "):
                hinged = values
                continue
            if name.startswith("Two-level: "):
                pairs = [c for a, b in zip(hinged, values, strict=True) for c in ("", a, b.replace(", ", ","), "")]
                out.append(join(["Penalty: $\\lambda$ or $\\lambda,w,p$", *pairs]))
                continue
            if name in titles:
                out.append(f"\\tbgroup{{21}}{{{titles[name]}}}")
            cells: Cells = []
            for cell in values:
                split = [x.strip() for x in plain(cell).split(" / ")]
                if len(split) == 4:
                    cells += held_out_last(split)
                elif len(split) == 2:
                    if name == "ASR":
                        split = [works(x) for x in split]
                    elif "passes" in name or name.startswith("Working"):
                        split = [works(x, 16) for x in split]
                    cells += ["", *split, ""]
                else:
                    cells += ["--"] * 4
            out.append(join([labels.get(name, name), *cells]))
        self.write("settings", out)

    def choice(self) -> None:
        """Table 15, two panels side by side. The chosen candidate of each model is shaded, not bold."""
        out = []
        for line in (self.folder / "r6_choice.tex").read_text().splitlines():
            cells: list[str | None] = []
            for cell in re.sub(r"\s*\\\\$", "", line).split(" & "):
                heading = re.search(r"\\emph\{(.*?)\}\}", cell) if "multicolumn" in cell else None
                cells += [f"#{heading[1]}", None, None, None, None] if heading else [cell]
            halves = []
            for half in (cells[:5], cells[5:]):
                if half[0].startswith("#"):
                    halves.append(rf"\multicolumn{{5}}{{l}}{{\cellcolor{{tbBand!55}}\emph{{{half[0][1:]}}}}}")
                elif any("textbf" in cell for cell in half):
                    halves.append(" & ".join(r"\cellcolor{tbTwo!16}" + plain(cell) for cell in half))
                else:
                    halves.append(" & ".join(half))
            out.append(join(halves))
        self.write("choice", out)


def typeset(folder: Path) -> list[str]:
    """Write every s_*.tex file and return their names."""
    t = Typesetter(folder)
    t.table("named", "r3_named", 9, named)  # Table 3
    t.table("behavior", ["r4_behavior", "r4_others"], 6, behavior, with_key)  # Table 4
    t.table("main", "r6_main", 16, flags)  # Table 5
    t.table("ablation", "r4_ablation", 7, lambda v: [*map(works, v[1:4]), *v[4:]], EDITS.__getitem__)  # Table 6
    t.table("parts", "r6_parts", 13, parts, bold_two_level)  # Table 7
    t.table("places", "r4_places", 13, lambda v: held_out_last(v[1:]))  # Table 8, tokens
    t.table("blocks", "r4_blocks", 13, lambda v: held_out_last(v[1:]))  # Table 8, blocks
    t.table("unfamiliar", "r4_unfamiliar", 10, unfamiliar, with_key)  # Table 9
    t.table("private", "r4_private", 9, probes, with_key)  # Table 10, 32 instructions
    t.table("probes", "r4_probes", 9, probes, with_key)  # Table 10, 256 prompts
    t.table("benign", "r3_benign", 12, lambda v: [alarm(x, 60 if v[0] == "Held-out" else 16) for x in v[1:]])  # 11
    t.settings()  # Table 12
    t.table("remediation", ["r3_remediation", "r4_remediation"], 10, remediation)  # Table 13
    t.table("bounds", "r4_bounds", 9, lambda v: v[1:], with_key)  # Table 14
    t.choice()  # Table 15
    t.table("ranks", "r4_ranks", 5, lambda v: [*map(apart, v[1:])])  # Table 16
    t.table("later", "r4_later", 17, lambda v: [*map(caught, v[1:])])  # Table 17
    t.table("heldranks", "r3_ranks", 6, lambda v: [*map(apart, v[1:5]), v[5]])  # Table 18
    t.table("arms", "r3_arms", 11, lambda v: [v[1], *map(apart, v[2:]), "", ""])  # Table 19, arms
    t.table("readouts", "r6_readouts", 11, models_and_blocks)  # Table 19, models and blocks
    t.table("reduction", "r1_reduction", 4, lambda v: [v[1], *map(apart, v[2:])])  # Table 20, Ordered
    t.table("capacity", "r3_capacity", 7, lambda v: [*map(apart, v[1:])])  # Table 20, Sparse
    t.table("breadth", "r3_breadth", 13, breadth)  # Table 21
    t.table("phi", "r3_phi", 11, phi, with_key)  # Table 22
    return t.written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="folder with the plain rows, also the destination")
    print("written", len(typeset(parser.parse_args().out)))
