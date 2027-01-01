"""Verify this submission using only the packaged files and CPU dependencies."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def integrity():
    manifest = ROOT / "SHA256SUMS"
    records = manifest.read_text(encoding="utf-8").splitlines()
    seen = set()
    for record in records:
        digest, name = record.split("  ", 1)
        path = ROOT / name
        if name in seen or path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise SystemExit(f"Invalid manifest entry {name}")
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Missing or changed file {name}")
        seen.add(name)
    print(f"Verified {len(seen)} files against SHA256SUMS.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick", action="store_true", help="verify digests and check the claims about the main results"
    )
    parser.add_argument("--strict-plots", action="store_true", help="also require identical PDF bytes")
    args = parser.parse_args()
    integrity()
    limits = {
        k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    }
    env = (
        os.environ | limits | {"MPLBACKEND": "Agg", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    )

    def run(*names):
        print("\nRunning", *names, flush=True)
        result = subprocess.run([sys.executable, "-B", *names], cwd=ROOT, env=env)
        if result.returncode:
            raise SystemExit(f"Check failed in {names[0]}")

    if args.quick:
        run("claims.py", "C23", "C24", "C30", "C38")
        return
    run("claims.py")
    run("objective.py")
    run("reproduce.py", *(["--strict-plots"] if args.strict_plots else []))
    run("recompute.py")
    print("All CPU checks passed.")


if __name__ == "__main__":
    main()
