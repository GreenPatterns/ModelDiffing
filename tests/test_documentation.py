"""The documentation agrees with the repository: links, commands, counts and generated pages."""

import csv
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import claims
import reproduce

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), ROOT / "results/reference/README.md"]
README = (ROOT / "README.md").read_text()
MATRIX = README.partition("### Paper-to-artifact matrix")[2].partition("### Four kinds of results")[0]
NAMES = [page.relative_to(ROOT).as_posix() for page in PAGES]


def prose(text: str) -> str:
    """The text without code blocks."""
    return re.sub(r"^ *```.*?^ *```", "", text, flags=re.S | re.M)


def anchors(page: Path) -> set[str]:
    """The anchors that GitHub gives to the headings of a page."""
    found: dict[str, int] = {}
    names = set()
    for title in re.findall(r"^#+ (.+)$", prose(page.read_text()), re.M):
        name = re.sub(r"[^\w\- ]", "", re.sub(r"[`*]", "", title).lower()).replace(" ", "-")
        names.add(name if name not in found else f"{name}-{found[name]}")
        found[name] = found.get(name, 0) + 1
    return names


@pytest.mark.parametrize("page", PAGES, ids=NAMES)
def test_links_lead_somewhere(page):
    wrong = []
    for target in re.findall(r"\]\(([^)\s]+)\)", prose(page.read_text())):
        if target.startswith("https://"):
            continue
        name, _, anchor = target.partition("#")
        path = (page.parent / name).resolve() if name else page
        if not path.exists() or (anchor and anchor not in anchors(path)):
            wrong.append(target)
    assert not wrong


@pytest.mark.parametrize("page", PAGES, ids=NAMES)
def test_images_have_a_description_and_no_external_source(page):
    images = re.findall(r"!\[([^\]]*)\]\(([^)]+)\)", page.read_text())
    assert all(text and not target.startswith("http") for text, target in images)
    assert "<img" not in page.read_text() and "<script" not in page.read_text()


def documented_commands() -> set[str]:
    found = set()
    for page in PAGES:
        found |= set(re.findall(r"python (scripts/\w+\.py[^\n`|]*)", page.read_text().replace("\\\n", " ")))
    return {command.split("  #")[0].strip() for command in found}


def help_text(script: str) -> str:
    if script == "scripts/collect.py":  # needs PEFT, see test_collect.py
        return (ROOT / script).read_text()
    result = subprocess.run([sys.executable, script, "--help"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_documented_scripts_and_options_exist():
    commands = [shlex.split(command) for command in documented_commands()]
    scripts = sorted({script for script, *_ in commands})
    with ThreadPoolExecutor(4) as pool:
        helps = dict(zip(scripts, pool.map(help_text, scripts), strict=True))
    assert len(scripts) >= 9
    for script, *words in commands:
        for word in words:
            if word.startswith("--"):
                assert word in helps[script], f"{script} has no option {word}"
        if script == "scripts/claims.py":
            assert {word for word in words if re.fullmatch(r"C\d+", word)} <= set(claims.CLAIMS), words


def test_matrix_covers_every_check_and_every_file():
    groups = set(re.findall(r"\bC\d+\b", MATRIX))
    assert groups == set(claims.CLAIMS)
    files = {row["file"].rsplit(".", 1)[0] for row in reproduce.entries()}
    named = {name for name in re.findall(r"`((?:tables|figures)/\w+)`", MATRIX)}
    assert named == files


def test_main_level_checks_the_main_paper():
    import verify

    main = MATRIX.partition("**Appendix**")[0]
    assert set(re.findall(r"\bC\d+\b", main)) == set(verify.MAIN)


def test_counts_in_the_text():
    checks = sum(1 for claim in claims.CLAIMS.values() for _ in claim.checks())
    assert f"all {checks} numbers" in README and f"{checks} numbers" in (ROOT / "docs/reproducibility.md").read_text()
    assert f"all {len(claims.CLAIMS)} groups" in README
    quick = sum(1 for key in ("C23", "C24", "C30", "C38") for _ in claims.CLAIMS[key].checks())
    assert f"`{quick} of {quick} checks agree" in README
    assert f"for all {len(reproduce.entries())} files" in README


def cells(name: str) -> dict[str, list[str]]:
    """Rows of a reference table by their first cell."""
    lines = (ROOT / f"results/reference/tables/{name}.tex").read_text().splitlines()
    plain = [re.sub(r"\\cellcolor\{[^}]*\}|\\\\$", "", line) for line in lines if " & " in line]
    return {row[0].strip(): [cell.strip() for cell in row[1:]] for row in (line.split(" & ") for line in plain)}


def test_detector_table_of_the_readme():
    """The table of ten detectors in the README repeats four columns of Table 5."""
    reference = cells("table05_flags")
    block = README.partition("**The ten detectors miss")[2].partition("![")[0]
    rows = [re.sub(r"\*\*", "", line).strip("| ").split(" | ") for line in block.splitlines() if line.startswith("| ")]
    assert len(rows) == 11  # heading and ten detectors
    for name, *shown in rows[1:]:
        row = reference[name.split(", range")[0]]
        found = [row[1], row[5], row[8], row[12]]
        assert [x.replace("--", "–") for x in found] == shown, name


def test_generated_pages_are_current():
    from analysis.tables.markdown import index, overview

    assert (ROOT / "results/reference/README.md").read_text() == overview(index())
    subprocess.run([sys.executable, "docs/diagrams/build.py", "--check"], cwd=ROOT, check=True)


def test_index_names_existing_folders_and_modules():
    with (ROOT / "results/reference/index.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            assert all((ROOT / "data" / folder).is_dir() for folder in row["data"].split())
            assert all((ROOT / (name.replace(".", "/") + ".py")).is_file() for name in row["module"].split())
            assert set(row["checks"].split()) <= set(claims.CLAIMS)
