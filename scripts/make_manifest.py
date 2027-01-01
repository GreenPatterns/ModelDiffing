"""Write SHA256SUMS again after an edit. For maintainers: it lists every file that Git tracks or would add.

python scripts/make_manifest.py           write the file
python scripts/make_manifest.py --check   only report whether it is current
"""

from __future__ import annotations

import _paths
import argparse
import hashlib
import subprocess
import sys

MANIFEST = _paths.ROOT / "SHA256SUMS"


def manifest() -> str:
    command = ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
    listed = subprocess.run(command, cwd=_paths.ROOT, capture_output=True, text=True, check=True).stdout
    # The workflow in .github/ belongs to the hosting service and not to the artifact.
    names = sorted({n for n in listed.split("\0") if n and n != MANIFEST.name and not n.startswith(".github/")})
    paths = [(name, _paths.ROOT / name) for name in names if (_paths.ROOT / name).is_file()]
    return "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n" for name, path in paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="exit with status 1 if the file is not current")
    args = parser.parse_args()
    found = manifest()
    if args.check:
        sys.exit(None if found == MANIFEST.read_text() else "SHA256SUMS is not current. Run scripts/make_manifest.py.")
    MANIFEST.write_text(found)
    print(f"{MANIFEST.name}: {len(found.splitlines())} files")


if __name__ == "__main__":
    main()
