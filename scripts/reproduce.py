"""Rebuild every results table and figure of the paper from the measurements in data/.

    python scripts/reproduce.py                 everything, written to results/rebuilt/
    python scripts/reproduce.py --only figures  only the figures (or: tables)
    python scripts/reproduce.py --out DIR       write to another folder

The modules of analysis/ check the data before they use them: the SHA-256 digests, the files in every group,
and the link from each score to its training run. A module that finds a mismatch stops with an error.

The new table rows must equal results/reference/ byte for byte. Another version of Matplotlib writes other
bytes for the same picture, so a different plot is reported but is an error only with --strict-plots.

The script also compares the intervals that the paper gives only in its text, and it keeps the files behind them in
the folder details/ of the destination.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import time
from _paths import DATA, REBUILT, REFERENCE, ROOT, environment
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Each command runs a module of analysis/ inside data/, and the jobs of one stage run at the same time.
# A later stage also reads what an earlier stage wrote to the working folder.
FIGURES = (
    "figures.first_study --prior pilot --evidence evidence --signatures original/adapters.csv"
    " --evasion original/evasion.csv --success original/attack_success.csv",
    "figures.pool_penalty figure --design design",
    "figures.two_level method --terms twolevel/terms.csv",
    "figures.two_level shift --terms twolevel/terms.csv",
    "studies.evidence --prior pilot --evidence evidence",  # also draws Figure 6
)
STAGES = (
    (
        *FIGURES,
        "studies.pilot --evidence pilot",
        "studies.followup --prior pilot --evidence evidence --followup followup",
        "studies.extension --prior pilot --evidence evidence --followup followup --extension extension",
        "studies.validation --prior pilot --evidence evidence --followup followup --extension extension"
        " --validation validation",
        "studies.scope --prior pilot --evidence evidence --followup followup --extension extension"
        " --validation validation --scope scope",
        "studies.breadth --breadth breadth --evidence evidence",
        "studies.r2open --evidence r2open --r1-evidence evidence",
        "studies.design report --prior pilot --evidence evidence --design design",
        "tables.two_level --evidence twolevel",
    ),
    (
        "studies.fixes --fixes fixes --followup followup --prior pilot --evidence evidence",
        "studies.shift report --design design --evidence evidence",
        "tables.own_cutoffs report --root . --prior pilot --design design --evasion original/evasion.csv",
        "tables.models --root .",
    ),
    ("tables.first_study --capacity pilot/legacy_crosscoder_capacity.csv",),
    ("tables.combine",),
    ("tables.typeset",),
)
# Figure 1 is a table of counts inside a diagram, so it is built with the tables.
ONLY = {"figures": (FIGURES,), "tables": STAGES, "all": STAGES}


def run(command: str, out: Path) -> tuple[str, float, str]:
    """Run one module of analysis/ and return its command, its time and its error text."""
    module, *options = command.split()
    start = time.perf_counter()
    result = subprocess.run(
        [sys.executable, "-m", f"analysis.{module}", *options, "--out", str(out)],
        cwd=DATA,
        env=environment(MPLCONFIGDIR=str(out / "matplotlib")),
        capture_output=True,
        text=True,
    )
    error = ""
    if result.returncode:
        error = result.stderr[-2000:] or result.stdout[-1000:] or f"exit status {result.returncode}"
    return command, time.perf_counter() - start, error


def entries(only: str = "all") -> list[dict[str, str]]:
    """The rows of results/reference/index.csv, after checking that the index is complete."""
    with (REFERENCE / "index.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = [row["file"] for row in rows]
    required = {f"Table {i}" for i in range(3, 23)} | {f"Figure {i}" for i in range(1, 9)}
    stored = {
        path.relative_to(REFERENCE).as_posix() for path in REFERENCE.glob("*/*") if path.suffix in (".pdf", ".tex")
    }
    if set(names) != stored or len(names) != len(stored) or {row["item"] for row in rows} != required:
        raise ValueError("results/reference/index.csv does not match the files in results/reference/")
    if only == "figures":
        return [row for row in rows if row["file"].endswith(".pdf")]
    return [row for row in rows if only == "all" or row["file"].endswith(".tex")]


def rebuild(work: Path, stages: tuple, workers: int) -> None:
    """Run every stage after all its inputs exist."""
    (work / "matplotlib").mkdir()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for stage in stages:
            for command, seconds, error in pool.map(lambda text: run(text, work), stage):
                print(f"{'FAILED' if error else 'ok':6s} {seconds:5.1f} s  analysis.{command}", flush=True)
                if error:
                    sys.exit(error)


def verdict(name: str, new: bytes, strict: bool) -> str:
    if new == (REFERENCE / name).read_bytes():
        return "identical"
    drawn = name.endswith(".pdf") and new.startswith(b"%PDF-")
    return "redrawn, bytes differ" if drawn and not strict else "CHANGED"


def copy_results(rows: list[dict[str, str]], work: Path, out: Path) -> None:
    """Copy the files under the names of results/reference/, and a readable version of every table."""
    from analysis.tables.markdown import render

    for row in rows:
        target = out / row["file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() or target.is_dir():
            sys.exit(f"{target} is not a regular file. Remove it or choose another folder with --out.")
        shutil.copyfile(work / row["name_in_paper"], target)
        if row["item"].startswith("Table"):
            target.with_suffix(".md").write_text(render(row, target.read_text()))


def check_intervals(work: Path) -> int:
    """Print the intervals that the paper gives only in its text, and return how many differ."""
    from analysis.intervals import check

    found = check(work)
    print()
    for line in found:
        verdict = "ok   " if line.agrees else "WRONG"
        note = "" if line.agrees else f"   paper {line.paper}"
        print(f"  {verdict}  {line.where:12s} {line.text:62s} {line.found}{note}")
    return sum(not line.agrees for line in found)


def copy_details(work: Path, out: Path) -> None:
    """Keep the CSV files with further results, such as intervals, that the modules computed on the way."""
    target = out / "details"
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(work.glob("*.csv")):
        shutil.copyfile(path, target / path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REBUILT, help="destination (default: results/rebuilt)")
    parser.add_argument("--only", choices=("figures", "tables", "all"), default="all", help="what to rebuild")
    parser.add_argument("--strict-plots", action="store_true", help="fail if a plot differs in its bytes")
    parser.add_argument(
        "--jobs", type=int, default=min(8, os.cpu_count() or 1), help="maximum number of modules that run at once"
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    out = args.out.resolve()
    sources = ("analysis", "data", "docs", "results/reference", "scripts", "src", "tests")
    if out == ROOT or any(out.is_relative_to(ROOT / folder) for folder in sources):
        parser.error("--out must not be a folder of the repository that holds sources or reference files")
    rows = entries(args.only)
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        rebuild(work, ONLY[args.only], args.jobs)
        print()
        found = []
        for row in rows:
            found.append(verdict(row["file"], (work / row["name_in_paper"]).read_bytes(), args.strict_plots))
            print(f"  {row['item']:10s} {row['file']:46s} {found[-1]}")
        changed = [row["file"] for row, text in zip(rows, found, strict=True) if text == "CHANGED"]
        if changed:
            sys.exit("Differences from the paper in " + ", ".join(changed))
        if args.only != "figures" and check_intervals(work):
            sys.exit("An interval differs from the paper. The lines marked WRONG show which one.")
        copy_results(rows, work, out)
        if args.only != "figures":
            copy_details(work, out)
    place = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"\n{found.count('identical')} of {len(rows)} files equal the paper byte for byte. New files: {place}/")
    if "identical" not in set(found) or len(set(found)) > 1:
        print("The other plots were redrawn by another Matplotlib version. Compare them by eye.")


if __name__ == "__main__":
    main()
