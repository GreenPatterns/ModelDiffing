"""Check the artifact at one of three levels. CPU only, no language model.

    python scripts/verify.py --level quick   files and the headline results            seconds
    python scripts/verify.py --level main    the claims of Sections 3 to 7, and all tables and figures
    python scripts/verify.py                 everything: also fits the detectors again and tests the bounds

Every level first compares the files with SHA256SUMS. The output also goes to results/rebuilt/verify-LEVEL.log
together with the versions of Python and the packages. The exit status is 0 only if everything agrees.
"""

from __future__ import annotations

import _paths
import argparse
import hashlib
import platform
import re
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

ROOT = _paths.ROOT
HEADLINE = ("C23", "C24", "C30", "C38")  # Tables 4, 5, 7 and 12
SECTIONS = "1 2 3 4 6 7 8 16 18 20 21 25 27 28 29 31 33 34 35 36 37 40 42 43 44 45 46 47 48"  # Sections 3 to 7
MAIN = (*HEADLINE, *(f"C{number}" for number in SECTIONS.split()))
LEVELS = {
    "quick": (("claims.py", *HEADLINE),),
    "main": (("claims.py", *MAIN), ("reproduce.py",)),
    "full": (("claims.py",), ("check_bounds.py",), ("reproduce.py",), ("recompute.py",)),
}


class Log:
    """Print a line and keep it for the log file."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, text: str = "") -> None:
        print(text, flush=True)
        self.lines.append(text)


def check_integrity(log: Log) -> None:
    """Every file that SHA256SUMS lists must exist inside the repository and be unchanged."""
    seen = set()
    for record in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = record.split("  ", 1)
        path = ROOT / name
        if name in seen or path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            sys.exit(f"SHA256SUMS has an invalid entry: {name}")
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            sys.exit(f"Missing or changed file {name}. Clone the repository again, or run `git status`.")
        seen.add(name)
    log(f"Verified {len(seen)} files against SHA256SUMS.")


def check_environment(log: Log) -> None:
    """Report the versions, and stop with one clear message if a package is missing."""
    missing, other = [], []
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        found = re.fullmatch(r"([\w-]+)==([\w.]+)", line.strip())
        if not found:
            continue
        name, wanted = found.groups()
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            missing.append(name)
            continue
        if version.split("+")[0] != wanted:
            other.append(f"{name} {version} (tested: {wanted})")
    if missing:
        sys.exit(f"Missing packages: {', '.join(missing)}. Run: python -m pip install -r requirements.txt")
    log(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}. Packages as tested.")
    if other:
        log("Other versions than tested: " + ", ".join(other) + ". Small numerical differences are possible.")


def run(log: Log, script: str, *options: str) -> float:
    """Run one script, pass its output on, and stop if it fails."""
    log(f"\n== python scripts/{' '.join([script, *options])}")
    start = time.perf_counter()
    command = [sys.executable, "-B", str(ROOT / "scripts" / script), *options]
    with subprocess.Popen(
        command, cwd=ROOT, env=_paths.environment(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as process:
        for line in process.stdout:
            log(line.rstrip("\n"))
    if process.returncode:
        write(log, "failed")
        sys.exit(f"{script} failed. See 'Troubleshooting' in the README.")
    return time.perf_counter() - start


def write(log: Log, name: str) -> Path:
    path = _paths.REBUILT / f"verify-{name}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(log.lines) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", choices=LEVELS, default="full", help="how much to check (default: full)")
    parser.add_argument("--quick", action="store_const", const="quick", dest="level", help="same as --level quick")
    parser.add_argument("--strict-plots", action="store_true", help="plots must also equal ours byte for byte")
    parser.add_argument("--jobs", type=int, help="processes of reproduce.py and recompute.py")
    args = parser.parse_args()
    log = Log()
    check_integrity(log)
    check_environment(log)
    times = {}
    for script, *options in LEVELS[args.level]:
        if args.jobs and script in ("reproduce.py", "recompute.py"):
            options += ["--jobs", str(args.jobs)]
        if args.strict_plots and script == "reproduce.py":
            options.append("--strict-plots")
        times[script] = run(log, script, *options)
    log("\nAll checks passed: " + ", ".join(f"{name} {seconds:.0f} s" for name, seconds in times.items()) + ".")
    print(f"Log: {write(log, args.level).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
