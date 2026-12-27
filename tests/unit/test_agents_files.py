"""The AGENTS.md files: the top one lists the others, and their links exist."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
AGENTS_FILES = sorted(
    path
    for folder in ("src", "docs", "tests")
    for path in (ROOT / folder).rglob("AGENTS.md")
)
LINK = re.compile(r"\]\(([^)#]+)[^)]*\)")


def links(path):
    """The files that a Markdown file links to."""
    return [
        (path.parent / target).resolve()
        for target in LINK.findall(path.read_text())
        if not target.startswith("http")
    ]


def test_the_top_file_lists_every_other_one():
    assert AGENTS_FILES
    assert set(AGENTS_FILES) <= set(links(ROOT / "AGENTS.md"))


@pytest.mark.parametrize(
    "path",
    [ROOT / "AGENTS.md", *AGENTS_FILES],
    ids=lambda path: str(path.relative_to(ROOT)),
)
def test_links_exist(path):
    missing = [str(target) for target in links(path) if not target.exists()]
    assert not missing


def test_named_files_exist():
    """A source file that an AGENTS.md names exists somewhere in the repository."""
    known = {
        path.name
        for folder in ("src", "docs", "tests", "cmake")
        for path in (ROOT / folder).rglob("*.*")
    } | {path.name for path in ROOT.iterdir()}
    for path in (ROOT / "AGENTS.md", *AGENTS_FILES):
        named = re.findall(
            r"`[\w./-]*?([\w-]+\.(?:py|hpp|cpp|cmake|toml))`", path.read_text()
        )
        assert set(named) - known - {"test_b.py", "b.py"} == set(), path
