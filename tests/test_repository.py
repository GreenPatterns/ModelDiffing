"""The repository is complete and contains nothing that identifies the authors or grants access to anything."""

import re
import subprocess
from pathlib import Path

import pytest

import make_manifest

ROOT = Path(__file__).resolve().parents[1]
SECRETS = (  # kind of secret -> pattern
    ("private key", rb"-----BEGIN [A-Z ]*PRIVATE KEY"),
    ("GitHub token", rb"\bgh[opsu]_[A-Za-z0-9]{30,}"),
    ("Hugging Face token", rb"\bhf_[A-Za-z0-9]{30,}"),
    ("API key", rb"\bsk-[A-Za-z0-9_-]{30,}"),
    ("AWS key", rb"\bAKIA[0-9A-Z]{16}\b"),
)
PERSONAL = (
    ("home folder", rb"/(?:home|Users|scratch)/[a-z]\w+"),
    ("e-mail address", rb"[\w.+-]+@[\w-]+\.(?:edu|com|org|net|gov|ac\.\w\w|de)\b"),
    ("institution", rb"(?i)\b(?:university|universit\w+ of|institute of technology)\b"),
)
ALLOWED = (b"anonymous@example.com",)
LICENSE_TEXT = "analysis/figures/fonts/OFL.txt"  # names the authors of the fonts, as their license requires


def tracked() -> list[Path]:
    if not (ROOT / ".git").exists():
        pytest.skip("not a Git checkout")
    names = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / name for name in names.split("\0") if name and (ROOT / name).is_file()]


def test_no_secret_and_no_personal_data():
    found = []
    for path in tracked():
        name = path.relative_to(ROOT).as_posix()
        if path.suffix in (".xz", ".ttf") or name in (LICENSE_TEXT, "tests/test_repository.py"):
            continue
        content = path.read_bytes()
        for kind, pattern in SECRETS + PERSONAL:
            found += [f"{name}: {kind}" for hit in re.findall(pattern, content) if hit not in ALLOWED]
    assert not found


def test_no_large_or_unwanted_files():
    for path in tracked():
        assert path.stat().st_size < 10_000_000, f"{path} is larger than 10 MB"
        assert path.suffix not in (".pyc", ".safetensors", ".bin", ".pt", ".npy", ".npz", ".log"), path


def test_readme_names_every_folder_at_the_top():
    folders = {path.relative_to(ROOT).parts[0] for path in tracked() if len(path.relative_to(ROOT).parts) > 1}
    tree = (ROOT / "README.md").read_text().partition("## Repository structure")[2].partition("```\n\n")[0]
    assert {name for name in folders if f"\n{name}/" not in tree} <= {".github"}


def test_manifest_is_current():
    tracked()  # skips outside Git
    assert make_manifest.manifest() == make_manifest.MANIFEST.read_text(), "run `make manifest`"
