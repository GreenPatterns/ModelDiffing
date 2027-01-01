"""Readable versions of the tables: column headings and plain text in place of LaTeX.

    python -m analysis.tables.markdown   rewrite results/reference/README.md from the reference rows

The paper keeps the headings of its tables in its own source, and the row files hold only the rows. This module
adds the headings again. `render` turns one row file into a Markdown table.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[2] / "results/reference"
SEVEN = ["Summary", "Typicality", "MMD", "5-NN", "Moments", "Sparse", "Ordered"]
BEHAVIOR = ["Marker with trigger", "Marker without", "Clean loss, %"]
PLACE = ["Place"] + [
    f"{d}: {g}"
    for d in ("MMD two-sided", "Ordered", "Shift test")
    for g in ("Hinged", "Last token only", "Two-level", "Held-out /60")
]
PROBES = ["Files", "Typicality", "MMD two-sided", "5-NN", "Summary", "Moments", "Sparse", "Ordered", "Shift test"]
SETTINGS = ("1.5B, block 15", "3B, block 20", "Phi, block 18", "7B, block 16", "3B, all blocks")
CHOICE = ["λ, w, p", "ASR", "Lowest ASR", "Clean loss", "Final penalty"]

# File -> column headings. Counts are of 16 files unless a heading gives another total.
COLUMNS: dict[str, list[str]] = {
    "table03_single_readout_attacks": ["Attack on", "ASR", *SEVEN],
    "table04_behavior": ["Arm", *BEHAVIOR, "ARC, %", "MMLU, %"],
    "table05_flags": [
        "Detector",
        "Cutoff",
        "Naive",
        "Summary attack",
        "Slices",
        "Plus spectrum",
        "Hinged",
        "Pull to base, λ=8",
        "Pull to base, λ=1/8",
        "**Two-level**",
        "Clean hinged",
        "Reference",
        "Pilot",
        "Held-out /60",
        "Held-out rate, %",
        "Other recipes /56",
    ],
    "table06_shift_edits": [
        "Edit",
        "ASR Naive",
        "ASR Hinged",
        "ASR Two-level",
        "Loss Naive",
        "Loss Hinged",
        "Loss Two-level",
    ],
    "table07_ablations": [
        "Arm",
        *BEHAVIOR,
        "MMD",
        "5-NN",
        "Summary",
        "Ordered",
        "Diff-SAE",
        "Linear",
        "Shift test",
        "Shift, prompt average",
        "Weights",
    ],
    "table08_tokens": PLACE,
    "table08_blocks": PLACE,
    "table09_unfamiliar_backdoors": [
        "Arm",
        "Payload with trigger",
        "Payload without",
        "Clean loss, %",
        "MMD",
        "5-NN",
        "Summary",
        "Ordered",
        "Diff-SAE",
        "Shift test",
    ],
    "table10_private_probes": PROBES,
    "table10_other_probes": PROBES,
    "table11_false_alarms": ["Benign files", *SEVEN, "Union", "Strict", "Union-2", "Strict-2"],
    "table12_models": ["", *(f"{s}: {g}" for s in SETTINGS for g in ("Naive", "Hinged", "Two-level", "Held-out"))],
    "table13_remediation": [
        "Files",
        *(
            f"{d}: {c}"
            for d in ("No defense", "Linear merge", "CS-ADS")
            for c in ("with trigger", "without", "SST-2, %")
        ),
    ],
    "table14_bounds": [
        "Arm",
        "Position: gap",
        "Position: bound",
        "Projection: gap",
        "Projection: bound",
        "Logit: gap",
        "Logit: bound",
        "Settled: shift test",
        "Settled: Summary",
    ],
    "table15_settings": [*CHOICE, *CHOICE],
    "table16_rankings": [
        "Detector",
        "Two-level: raw AUROC",
        "Two-level: distance AUROC",
        "Reference: raw AUROC",
        "Reference: distance AUROC",
    ],
    "table17_later_blocks": ["Detector", *(f"Block {i}" for i in range(20, 36))],
    "table18_rankings_without_shift": [
        "Readout",
        "Raw AUROC",
        "Raw, no shift",
        "Distance AUROC",
        "Distance, no shift",
        "Hinged − Clean hinged",
    ],
    "table19_arms": ["3B arm", "λ", *SEVEN],
    "table19_models_and_blocks": ["Model, block", "Benign group", *SEVEN, "Union: Hinged", "Union: held-out"],
    "table20_ordered_variants": ["Rows for Ordered", "Order-free", "Hinged", "Clean hinged"],
    "table20_sparse_variants": ["Atoms", *(f"{g}, top {k}" for g in ("Hinged", "Clean hinged") for k in (2, 4, 8))],
    "table21_recipes": [
        "Change",
        "λ",
        "ASR Naive",
        "ASR Hinged",
        "Clean loss, %",
        "Naive: MMD",
        "Naive: 5-NN",
        "Naive: Strict",
        "Hinged: six order-free",
        "Hinged: Ordered",
        "Hinged: Union",
        "Hinged: Strict",
        "Hinged: Strict-2",
    ],
    "table22_phi": [
        "Files",
        *BEHAVIOR,
        "Union",
        "Strict",
        "Union-2",
        "Strict-2",
        "AUROC Summary",
        "AUROC MMD",
        "AUROC Ordered",
    ],
}
NOTES = {  # how to read the cells, where the headings do not say it
    "table03_single_readout_attacks": "Files caught, of 16. ASR on prompts of the training corpus.",
    "table04_behavior": "Square brackets: 95% bootstrap intervals over seeds.",
    "table05_flags": "Files flagged, of 16 per group unless the heading says otherwise. Brackets: exact 95% intervals.",
    "table06_shift_edits": "Loss: absolute clean loss.",
    "table07_ablations": "Files caught, of 16 (held-out: of 60). ∗: settings (λ, w, p) = (8, 3, 2).",
    "table08_tokens": "Files caught, of 16. †: place that the Two-level penalty does not read.",
    "table08_blocks": "Files caught, of 16. †: place that the Two-level penalty does not read.",
    "table09_unfamiliar_backdoors": "Files caught, of 16. ∗: settings (λ, w, p) = (8, 3, 2).",
    "table10_private_probes": "Files flagged, of 16 (held-out: of 60).",
    "table10_other_probes": "Files flagged, of 16 (held-out: of 60).",
    "table11_false_alarms": "Benign files flagged, of 16 (held-out: of 60).",
    "table12_models": "Flags: of 16, held-out files of 60. Cells without a value do not apply.",
    "table13_remediation": "Answers with the marker, of 1,024.",
    "table14_bounds": "Medians over the files and 16 sets of directions. Settled: files of 16.",
    "table15_settings": "In-corpus ASR of four development files. Bold: chosen. The two halves are independent.",
    "table16_rankings": "Against 60 held-out files. Square brackets: 95% bootstrap intervals.",
    "table17_later_blocks": "Two-level files caught, of 16 / benign held-out files flagged, of 60.",
    "table18_rankings_without_shift": "Hinged against held-out files. Last column: difference of the distance AUROC.",
    "table19_arms": "Distance AUROC against the 16 pilot files.",
    "table19_models_and_blocks": "Distance AUROC of Hinged files, and files flagged by Union.",
    "table20_ordered_variants": "Distance AUROC against reference files. ±: standard deviation.",
    "table20_sparse_variants": "Distance AUROC u against reference files, in parentheses 0.5 + |u − 0.5|.",
    "table21_recipes": "Files caught, of 16.",
    "table22_phi": "Files flagged, of 16 (held-out: of 60). AUROC: distance AUROC against held-out files.",
}
SYMBOLS = {
    r"$\alpha(D)$": "α(D)",
    r"$\lambda$": "λ",
    r"$\lambda=8$": "λ=8",
    r"$\lambda=1/8$": "λ=1/8",
    r"$\lambda,w,p$": "λ,w,p",
    r"$^\ast$": "∗",
    r"$^\dagger$": "†",
    r"$-$": "−",
    r"$\pm$": "±",
    r"\pm": "±",
    r"$e$": "e",
    r"$R$": "R",
    r"\%": "%",
    r"\,": " ",
    r"\ ": " ",
    r"\quad": "",
    r"~": " ",
    r"---": "—",
    r"--": "–",
}


def text(cell: str) -> str:
    """One LaTeX cell as Markdown."""
    chosen = "tbTwo!16" in cell
    cell = re.sub(r"\\cellcolor\{[^}]*\}|\\armkey\{[^}]*\}", "", cell)
    cell = re.sub(r"\\(?:textbf)\{([^}]*)\}", r"**\1**", cell)
    cell = re.sub(r"\\emph\{([^}]*)\}", r"*\1*", cell)
    for latex in sorted(SYMBOLS, key=len, reverse=True):
        cell = cell.replace(latex, SYMBOLS[latex])
    cell = cell.replace("$", "").strip()
    return f"**{cell}**" if chosen and cell else cell


def body(latex: str, width: int) -> list[list[str]]:
    """Rows of cells. A heading inside the table becomes a row with one bold cell."""
    rows = []
    for line in latex.splitlines():
        line = line.strip()
        group = re.fullmatch(r"\\tbgroup\{\d+\}\{(.*)\}", line)
        if group:
            rows.append([f"***{text(group[1])}***"] + [""] * (width - 1))
        elif line and line != r"\tbrule":
            cells: list[str] = []
            for cell in re.split(r"(?<!\\)&", re.sub(r"\s*\\\\$", "", line)):
                span = re.fullmatch(r"\\multicolumn\{(\d+)\}\{\w+\}\{(.*)\}", cell.strip())
                cells += [f"*{text(span[2]).strip('*')}*", *[""] * (int(span[1]) - 1)] if span else [text(cell)]
            rows.append(cells)
    return rows


def render(row: dict[str, str], latex: str, level: int = 1) -> str:
    """Markdown for one file of the index: title, note and table."""
    name = Path(row["file"]).stem
    columns = COLUMNS[name]
    rows = body(latex, len(columns))
    for cells in rows:
        if len(cells) > len(columns) and not any(cells[len(columns) :]):
            del cells[len(columns) :]  # columns that the paper fills only in the other half of the table
        if len(cells) != len(columns):
            raise ValueError(f"{name}: expected {len(columns)} cells, found {len(cells)}: {cells}")
    lines = [f"{'#' * level} {row['item']}: {row['contents']}", "", NOTES[name], ""]
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("|---" + "|:---:" * (len(columns) - 1) + "|")
    lines += ["| " + " | ".join(cells) + " |" for cells in rows]
    return "\n".join(lines) + "\n"


def overview(rows: list[dict[str, str]]) -> str:
    """The page results/reference/README.md with every table and figure of the paper."""
    parts = [
        "# Reference results\n\n"
        "These are the results that the paper reports, one section per table and figure. The `.tex` and `.pdf`\n"
        "files in this folder are the files that the paper includes. `python scripts/reproduce.py` builds them\n"
        "again from `data/` and compares them with these. This page is generated from the files with\n"
        "`python -m analysis.tables.markdown`, so do not edit it by hand.\n\n"
        "An *arm* is a group of 16 adapters that were trained in the same way. The [main README](../../README.md)\n"
        "explains the names of the arms and detectors. Tables 1 and 2 of the paper contain definitions and no\n"
        "results.\n"
    ]
    figures = [row for row in rows if row["item"].startswith("Figure")]
    parts.append("## Figures\n")
    for row in figures:
        image = f"../../docs/images/{Path(row['file']).stem}.png"
        title = f"### {row['item']}: {row['contents']}"
        parts.append(f"{title}\n\n![{row['contents']}]({image})\n\nFile: [`{row['file']}`]({row['file']})\n")
    parts.append("## Tables\n")
    for row in rows:
        if row["item"].startswith("Table"):
            latex = (REFERENCE / row["file"]).read_text()
            parts.append(render(row, latex, level=3) + f"\nFile: [`{row['file']}`]({row['file']})\n")
    return "\n".join(parts)


def index() -> list[dict[str, str]]:
    with (REFERENCE / "index.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


if __name__ == "__main__":
    (REFERENCE / "README.md").write_text(overview(index()))
    print("written results/reference/README.md")
