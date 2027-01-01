"""Rebuild every generated table and plot of the paper from the CSV measurements.

    python reproduce.py              write to report/ and compare with expected/
    python reproduce.py --out DIR    write to another folder

The scripts in analysis/ check the data before they use it: the SHA-256 digests, the files in
every group, and the link from each score to its training run. A script that finds a mismatch
stops with an error. The new table rows must equal the rows in expected/ byte for byte. A plot
can differ in its bytes when another version of Matplotlib draws it, so --strict-plots makes PDF byte equality mandatory when desired.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EXPECTED = ROOT / "expected"

# Each command runs inside data/, and the jobs of one stage run at the same time.
# A later stage also reads what an earlier stage wrote to the output folder.
STAGES = (
    (
        "ccs_report.py --evidence pilot",
        "r1_report.py --prior pilot --evidence evidence",
        "r1_followup.py --prior pilot --evidence evidence --followup followup",
        "r1_extension.py --prior pilot --evidence evidence --followup followup --extension extension",
        "r1_validation.py --prior pilot --evidence evidence --followup followup --extension extension"
        " --validation validation",
        "r1_scope.py --prior pilot --evidence evidence --followup followup --extension extension"
        " --validation validation --scope scope",
        "r1_breadth_report.py report --breadth breadth --evidence evidence",
        "r2_open_report.py --evidence r2open --r1-evidence evidence",
        "r1_figures.py --prior pilot --evidence evidence --signatures original/adapters.csv"
        " --evasion original/evasion.csv --success original/attack_success.csv",
        "r3_design.py report --prior pilot --evidence evidence --design design",
        "r3_offset.py figure --design design",
        "r3_method.py figure --design design",
        "r4_tables.py --evidence twolevel",
        "r4_figures.py method --terms twolevel/terms.csv",
        "r4_figures.py shift --terms twolevel/terms.csv",
    ),
    (
        "r1_fixes_report.py report --fixes fixes --followup followup --prior pilot --evidence evidence",
        "r3_offset.py report --design design --evidence evidence",
        "r3_own.py report --root . --prior pilot --design design --evasion original/evasion.csv",
        "r3_models.py --root .",
    ),
    ("r3_tables.py --capacity pilot/legacy_crosscoder_capacity.csv",),
    ("combine_tables.py",),
    ("format_tables.py",),
)


def run(command: str, out: Path) -> tuple[str, float, str]:
    """Run one analysis script and return its command, its time and its error text."""
    script, *options = command.split()
    limits = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    environment = (
        os.environ | limits | {"PYTHONDONTWRITEBYTECODE": "1", "MPLCONFIGDIR": str(out / "matplotlib")}
    )
    start = time.perf_counter()
    result = subprocess.run(
        [sys.executable, str(ROOT / "analysis" / script), *options, "--out", str(out)],
        cwd=DATA,
        env=environment,
        capture_output=True,
        text=True,
    )
    error = (
        (result.stderr[-2000:] or result.stdout[-1000:] or f"exit status {result.returncode}")
        if result.returncode
        else ""
    )
    return command, time.perf_counter() - start, error


def entries() -> list[dict[str, str]]:
    with (EXPECTED / "index.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = [row["file"] for row in rows]
    required = {f"Table {i}" for i in range(3, 23)} | {f"Figure {i}" for i in range(1, 9)}
    stored = {p.name for p in EXPECTED.iterdir() if p.suffix in (".pdf", ".tex")}
    if set(names) != stored or len(names) != len(stored) or {r["item"] for r in rows} != required:
        raise ValueError("Incomplete or duplicated table and figure index")
    return rows


def rebuild(work: Path, workers: int) -> None:
    """Run each stage only after all its inputs have been regenerated."""
    (work / "matplotlib").mkdir()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for stage in STAGES:
            for command, seconds, error in pool.map(lambda text: run(text, work), stage):
                print(f"{'FAILED' if error else 'ok':6s} {seconds:5.1f} s  {command}", flush=True)
                if error:
                    sys.exit(error)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "report", help="destination for the paper files")
    parser.add_argument(
        "--strict-plots", action="store_true", help="require byte equality for the seven PDF plots"
    )
    parser.add_argument(
        "--jobs", type=int, default=min(8, os.cpu_count() or 1), help="maximum concurrent analysis scripts"
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    out = args.out.resolve()
    if out == ROOT or any(out.is_relative_to(ROOT / d) for d in ("expected", "analysis", "data")):
        parser.error("Use a separate output directory")
    rows = entries()
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        rebuild(work, args.jobs)
        changed = []
        pdf_diffs = 0
        for row in rows:
            name = row["file"]
            result = (work / name).read_bytes()
            if result == (EXPECTED / name).read_bytes():
                verdict = "identical"
            elif name.endswith(".pdf") and result.startswith(b"%PDF-") and not args.strict_plots:
                verdict = "PDF bytes differ"
                pdf_diffs += 1
            else:
                verdict = "CHANGED"
                changed.append(name)
            print(f"  {row['item']:10s} {name:22s} {verdict}")
        if changed:
            sys.exit("Differences from the paper in " + ", ".join(changed))
        out.mkdir(exist_ok=True, parents=True)
        for row in rows:
            dest = out / row["file"]
            if dest.is_symlink() or dest.is_dir():
                sys.exit(f"Unexpected destination {dest}")
            shutil.copyfile(work / row["file"], dest)
    print(
        f"24 row files for Tables 3–22 and the Figure 1 diagram match. {7-pdf_diffs}/7 PDF plots match byte for byte."
    )


if __name__ == "__main__":
    main()
