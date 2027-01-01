"""Draw the PNG previews of the paper figures for the README. Needs PyMuPDF (requirements-dev.txt).

    python docs/images/build.py                  Figures 2 to 8, from results/reference/figures/
    python docs/images/build.py --tex tectonic   also Figure 1, which is TikZ code and needs TeX (or: pdflatex)

GitHub cannot show PDF files inside a page, so the README uses these previews. The PDF files are the originals.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[1] / "results/reference/figures"
WIDTH, MARGIN = 1700, 24  # pixels


def preview(pdf: Path, target: Path) -> None:
    """Render the first page on a white background, with a small margin."""
    with pymupdf.open(pdf) as document:
        page = document[0]
        zoom = (WIDTH - 2 * MARGIN) / page.rect.width
        zoom = min(zoom, 5.5)  # column figures stay smaller than figures across both columns
        drawn = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    card = pymupdf.Pixmap(
        pymupdf.csRGB, pymupdf.IRect(0, 0, drawn.width + 2 * MARGIN, drawn.height + 2 * MARGIN), False
    )
    card.clear_with(255)
    drawn.set_origin(MARGIN, MARGIN)
    card.copy(drawn, drawn.irect)
    card.save(target)
    print(f"{target.name}: {card.width} x {card.height}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tex", help="TeX command for Figure 1, such as tectonic or pdflatex")
    args = parser.parse_args()
    for pdf in sorted(FIGURES.glob("*.pdf")):
        preview(pdf, HERE / f"{pdf.stem}.png")
    if args.tex:
        name = "figure01_system"
        with tempfile.TemporaryDirectory() as folder:
            shutil.copy(FIGURES / f"{name}.tex", folder)
            shutil.copy(HERE / f"{name}_standalone.tex", folder)
            subprocess.run([args.tex, f"{name}_standalone.tex"], cwd=folder, check=True, capture_output=True)
            preview(Path(folder) / f"{name}_standalone.pdf", HERE / f"{name}.png")


if __name__ == "__main__":
    main()
