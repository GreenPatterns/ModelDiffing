"""Decode every recorded signal, compare it with its digest, and list what data/ contains. Takes seconds.

    python scripts/check_data.py

The data are part of the repository, so there is nothing to download. This script shows that they arrived intact
and that the groups of adapters are disjoint and complete.
"""

from __future__ import annotations

import _paths
import argparse
import hashlib
import sys

import numpy as np

from signal_evasion.cohorts import CALIBRATION, HELD_OUT, PILOT, PUBLISHER
from signal_evasion.recorded import index, signals


def check_tables() -> tuple[int, int]:
    """Compare every measurement folder with its own SHA256SUMS. Returns the numbers of folders and files."""
    folders = files = 0
    for listing in sorted(_paths.DATA.glob("*/SHA256SUMS")):
        folders += 1
        for line in listing.read_text().splitlines():
            digest, name = line.split()
            path = listing.parent / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                sys.exit(f"Missing or changed file {path}. Clone the repository again.")
            files += 1
    return folders, files


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    folders, files = check_tables()
    print(f"ok  {files} measurement files in {folders} folders match their digests")
    groups = [set(seeds) for seeds in (PUBLISHER, CALIBRATION, PILOT, HELD_OUT)]
    if len(set.union(*groups)) != sum(map(len, groups)):
        sys.exit("The seeds of publisher, reviewer, pilot and held-out adapters overlap.")
    print("ok  seeds of publisher (16), reviewer (16), pilot (16) and held-out (60) adapters are disjoint\n")
    print(f"{'Signals':38s}{'Adapters':>9s}{'Shape':>12s}{'Mean row length':>17s}")
    total = 0
    for kind, arm in index()[["kind", "arm"]].drop_duplicates().itertuples(index=False):
        seeds, array = signals(kind, arm)  # raises an error if a digest differs
        if len(set(seeds)) != len(seeds) or not np.isfinite(array).all():
            sys.exit(f"{kind}/{arm} has a repeated seed or an invalid number.")
        length = np.linalg.norm(array.astype(np.float64), axis=2).mean()
        print(f"{kind + '/' + arm:38s}{len(array):9d}{array.shape[1]:7d}x{array.shape[2]}{length:17.1f}")
        total += len(array)
    print(f"\nok  {total} signals match the digests in data/signals/index.csv")


if __name__ == "__main__":
    main()
