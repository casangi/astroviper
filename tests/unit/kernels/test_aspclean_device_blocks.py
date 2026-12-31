"""Frozen fast ASP source checks; these compare Git snapshots, not a built GPU module."""

import importlib.util
import io
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).parents[3]
TOOL = REPO / "src/astroviper/_kernels/fast/aspclean/tools/check_device_blocks.py"
#: The general base of T1 (the tool pins the two reviewed #354 sources separately).
#: History of the general base (the
#: base moves with each merge of a lane that changes them: lane U1, asp=fast's
#: box pass, at its conversion to the kernels parameter after the merge of
#: L6b, which brought the params rework's and main's changes to them; then the
#: package's import of its extension by module path, so that a build without
#: it skips its tests; then #499's AArch64 floating-point state, b5084819;
#: then #499's macOS and packaging changes to the build files, 1500efaf;
#: then the cube driver's workers on run_threads, e627a735, and the fast
#: cleaner's snapshot-byte counters, 2c5ef0f6).
#: Its device-only files (the tool's DEVICE_ONLY) are listed, not compared.
BASE = "2c5ef0f6"


def _tool():
    spec = importlib.util.spec_from_file_location("check_device_blocks", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STRIPPED = [
    pytest.param("a\n#if ASP_DEVICE\nb\n#endif\nc\n", "a\nc\n", id="device_only"),
    pytest.param(
        "a\n#if ASP_DEVICE\nb\n#else\nc\n#endif\nd\n", "a\nc\nd\n", id="with_else"
    ),
    pytest.param(
        "#if defined(X)\na\n#elif Y\nb\n#else\nc\n#endif\n#if ASP_DEVICE\nd\n#endif\n",
        "#if defined(X)\na\n#elif Y\nb\n#else\nc\n#endif\n",
        id="other_conditionals_kept",
    ),
    pytest.param(
        "#if ASP_DEVICE\n#include <x>\n#else\n// c\n#endif\n#if ASP_DEVICE\ny\n#endif",
        "// c\n",
        id="two_blocks_no_final_newline",
    ),
    pytest.param(
        "// ASP_DEVICE in a comment\n", "// ASP_DEVICE in a comment\n", id="comment"
    ),
    pytest.param("a\r\n#if ASP_DEVICE\r\nb\r\n#endif\r\n", "a\r\n", id="crlf"),
]
MALFORMED = [
    pytest.param(
        "#if ASP_DEVICE\n#if ASP_DEVICE\n#endif\n#endif\n",
        ":2: #if ASP_DEVICE inside a device",
        id="nested",
    ),
    pytest.param(
        "#ifdef X\n#if ASP_DEVICE\n#endif\n#endif\n",
        ":2: #if ASP_DEVICE inside another",
        id="in_other",
    ),
    pytest.param(
        "#if ASP_DEVICE\n#ifdef X\n#endif\n#endif\n",
        ":2: a conditional inside",
        id="conditional",
    ),
    pytest.param(
        "#if ASP_DEVICE\na\n#elif X\n#endif\n", ":3: #elif in a device block", id="elif"
    ),
    pytest.param(
        "#if ASP_DEVICE\n#else\n#else\n#endif\n", ":3: a second #else", id="two_else"
    ),
    pytest.param(
        "a\n#if ASP_DEVICE\nb\n", ":2: #if ASP_DEVICE is not closed", id="unclosed"
    ),
    pytest.param(
        "#ifdef ASP_DEVICE\n#endif\n", ":1: ASP_DEVICE in a directive", id="ifdef"
    ),
    pytest.param(
        "#if !ASP_DEVICE\n#endif\n", ":1: ASP_DEVICE in a directive", id="negated"
    ),
    pytest.param(
        "#if ASP_DEVICE\n#endif // ASP_DEVICE\n",
        ":2: ASP_DEVICE in a directive",
        id="endif_comment",
    ),
    pytest.param(
        "#if ASP_DEVICE && X\n#endif\n", ":1: ASP_DEVICE in a directive", id="and"
    ),
    pytest.param(
        "  #  if   ASP_DEVICE\n#endif\n", ":1: ASP_DEVICE in a directive", id="spaced"
    ),
]


@pytest.mark.parametrize("text, expected", STRIPPED)
def test_the_strip_keeps_what_the_fast_module_compiles(text, expected):
    assert _tool().strip(text) == expected


@pytest.mark.parametrize("text, message", MALFORMED)
def test_the_strip_refuses_malformed_blocks(text, message):
    tool = _tool()
    with pytest.raises(tool.MalformedBlock, match=f"^<text>{message}"):
        tool.strip(text)


def _git_base():
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    found = subprocess.run(
        ["git", "-C", str(REPO), "cat-file", "-e", f"{BASE}^{{commit}}"],
        capture_output=True,
    )
    if found.returncode != 0:
        pytest.skip(f"not a git checkout with revision {BASE}")


def test_the_device_blocks_strip_to_the_fast_sources():
    """T1: every C++ source of the base's ``fast/aspclean`` stripped is the
    base file, every other file is unchanged (CMakeLists.txt only grows), by
    the function and by the command line; the two sources with device sites
    do have blocks."""
    _git_base()
    tool = _tool()
    report = io.StringIO()
    assert tool.compare(REPO, BASE, show_diff=True, out=report) == 0, report.getvalue()
    lines = report.getvalue().splitlines()
    for path in ("src/asp_clean_fast.cpp", "python/bindings.cpp", "CMakeLists.txt"):
        assert f"ok {tool.DIRECTORY}/{path}" in lines
    for path in tool.DEVICE_ONLY:  # new since a base before asp=gpu, device-only after
        listed = (f"new {tool.DIRECTORY}/{path}", f"device {tool.DIRECTORY}/{path}")
        assert any(line in lines for line in listed), path
    for path in ("src/asp_clean_fast.cpp", "python/bindings.cpp"):
        text = (REPO / tool.DIRECTORY / path).read_text()
        assert "#if ASP_DEVICE" in text
        assert "ASP_DEVICE" not in tool.strip(text)
    run = subprocess.run(
        [sys.executable, str(TOOL), "--base", BASE], capture_output=True, text=True
    )
    assert (run.returncode, run.stdout.splitlines()[-1]) == (0, "PASS"), run.stderr


def test_a_change_outside_the_blocks_fails_the_check():
    """The comparison is of bytes: the cleaner's source with one character
    changed outside a block no longer strips to the base, and a block left
    open at its end is refused."""
    _git_base()
    tool = _tool()
    path = f"{tool.DIRECTORY}/src/asp_clean_fast.cpp"
    revision = tool.source_revision(BASE, path)
    base = tool.strip(tool._git(REPO, "show", f"{revision}:{path}").decode())
    text = (REPO / path).read_bytes().decode()
    edited = text.replace("kElemGrain = 32768.0", "kElemGrain = 32769.0", 1)
    assert edited != text
    assert tool.strip(text) == base
    assert tool.strip(edited) != base
    lines = text.count("\n")
    with pytest.raises(tool.MalformedBlock, match=f":{lines + 1}: .* is not closed"):
        tool.strip(text + "#if ASP_DEVICE\nint x;\n", path)


def test_a_base_with_device_blocks_compares_stripped(monkeypatch):
    """The base moves with each merge, so it may have device blocks itself:
    both sides are stripped. This checkout's ``fast/aspclean``, served as the
    base, matches itself file for file; with one character changed outside a
    block of the base's cleaner, that file differs."""
    tool = _tool()
    _git_base()
    # Model a Git tree, not the working directory's untracked native extensions.
    files = tool._git(REPO, "ls-files", "--", tool.DIRECTORY).decode().splitlines()
    cleaner = f"{tool.DIRECTORY}/src/asp_clean_fast.cpp"
    edits = {}

    def git(_, *args):  # the base: this checkout's files, with ``edits``
        if args[0] == "ls-tree":
            return "".join(f"{f}\n" for f in files).encode()
        path = args[1].partition(":")[2]
        return edits.get(path, (REPO / path).read_bytes())

    monkeypatch.setattr(tool, "_git", git)
    report = io.StringIO()
    assert tool.compare(REPO, "base", out=report) == 0, report.getvalue()
    lines = report.getvalue().splitlines()
    for path in ("src/asp_clean_fast.cpp", "python/bindings.cpp"):
        assert "#if ASP_DEVICE" in (REPO / tool.DIRECTORY / path).read_text()
        assert f"ok {tool.DIRECTORY}/{path}" in lines
    text = (REPO / cleaner).read_bytes()
    edits[cleaner] = text.replace(b"kElemGrain = 32768.0", b"kElemGrain = 32769.0", 1)
    assert edits[cleaner] != text
    report = io.StringIO()
    assert tool.compare(REPO, "base", out=report) == 1, report.getvalue()
    assert f"DIFFERS {cleaner}" in report.getvalue().splitlines()
