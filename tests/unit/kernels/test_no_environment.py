"""No environment variable selects or configures a kernel.

The kernels are chosen by the documented ``kernels`` parameter and the
options of ``impl``; the tests by pytest options. These text scans pin it:

* none of the names of the removed variables (the kernel selection and its
  trace, ISA and GPU floor settings, the kernel suite's build-directory and
  expect-fast switches, and CuPy's memory limit, which AstroVIPER no longer
  reads) appears in ``src``, ``cmake``, ``CMakeLists.txt``, ``pyproject.toml``,
  ``README.md``, ``docs`` or ``tests``;
* every environment read under ``src/astroviper/_kernels`` (Python, C++ and
  CUDA) is one of the third-party diagnostics allowed below: the warning when
  CuPy's kernel cache would default to the home directory, the prewarm's
  report of that directory, and the hint that names the ``CUDA_PATH`` to set.

The names are built from their parts here, so that this file does not hold
them either and a plain ``grep`` of the tree for them finds nothing.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
KERNELS_PACKAGE = ROOT / "src" / "astroviper" / "_kernels"

#: The variables that PR #461 created or read, which are gone.
_PREFIX = "ASTRO" + "VIPER_"
REMOVED = (
    _PREFIX + "KERNELS",  # and so every longer name that begins with it
    _PREFIX + "BUILD_DIR",
    _PREFIX + "EXPECT_FAST_KERNELS",
    "CUPY_GPU" + "_MEMORY_LIMIT",
)
#: Where none of them may appear.
SCANNED = ("src", "cmake", "CMakeLists.txt", "pyproject.toml", "README.md", "docs")
SCANNED_TESTS = "tests"
#: Text files (by suffix) that the scans read; other files are skipped.
TEXT = {
    ".py", ".pyi", ".txt", ".toml", ".cfg", ".ini", ".cmake", ".md", ".rst",
    ".cpp", ".hpp", ".h", ".cu", ".cuh", ".json", ".yml", ".yaml", ".ipynb",
}  # fmt: skip

#: An environment read: Python's ``os.environ`` (``[...]``, ``.get``,
#: ``in``), ``os.getenv`` and C's ``getenv`` / ``std::getenv`` (not
#: ``fegetenv``, the floating-point environment).
READ = re.compile(r"\bos\.environ\b|\benviron\.get\b|\bgetenv\s*\(")

#: The allowed reads: (file under _kernels, the line, stripped). Third-party
#: settings that configure nothing of AstroVIPER's; reading them only words a
#: warning, a report or an error's hint.
ALLOWED = {
    (
        "gpu/_runtime.py",
        'if os.environ.get("CUDA_PATH") or not (root / "lib" / library).is_file():',
    ),
    ("gpu/_runtime.py", "if not os.environ.get(CACHE_ENV):"),
    ("gpu/prewarm.py", '"cupy_cache_dir": os.environ.get("CUPY_CACHE_DIR"),'),
}


def _files(path):
    path = ROOT / path
    if path.is_file():
        yield path
    elif path.is_dir():
        for file in sorted(path.rglob("*")):
            if (
                file.is_file()
                and file.suffix in TEXT
                and "__pycache__" not in file.parts
                and ".ruff_cache" not in file.parts
            ):
                yield file


def _mentions(paths):
    found = []
    for path in paths:
        for file in _files(path):
            text = file.read_text(encoding="utf-8", errors="replace")
            for number, line in enumerate(text.splitlines(), 1):
                if any(name in line for name in REMOVED):
                    found.append(f"{file.relative_to(ROOT)}:{number}: {line.strip()}")
    return found


def test_the_package_is_where_it_is_scanned():
    assert (KERNELS_PACKAGE / "_switch.py").is_file()
    assert (ROOT / "tests" / "kernels_plugin.py").is_file()


def test_no_removed_variable_is_named_in_the_sources_or_the_build():
    assert _mentions(SCANNED) == []


def test_no_removed_variable_is_named_in_the_tests():
    assert _mentions([SCANNED_TESTS]) == []


def test_the_kernels_package_reads_only_the_allowed_third_party_settings():
    found = set()
    for file in _files(KERNELS_PACKAGE.relative_to(ROOT)):
        text = file.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            if READ.search(line):
                found.add((str(file.relative_to(KERNELS_PACKAGE)), line.strip()))
    assert found == ALLOWED


def test_the_read_pattern_finds_every_form():
    """The scan's pattern, against the forms of an environment read (and the
    floating-point environment, which is not one)."""
    reads = [
        'os.environ["X"]',
        'os.environ.get("X")',
        '"X" in os.environ',
        'os.getenv("X")',
        'std::getenv("X")',
        'getenv ("X")',
        'environ.get("X")',
    ]
    assert all(READ.search(line) for line in reads)
    assert not READ.search("std::fegetenv(&state);")


def test_the_kernel_suites_options_are_taken_by_any_run_of_the_tests(tmp_path):
    """``--kernels-isa``, ``--kernels-build-dir`` and ``--kernels-expect-fast``
    (which replace the removed variables of the kernel suite) are options of
    every run, as ``tests/conftest.py`` registers them: a run whose path lies
    outside ``tests/unit/kernels``, such as a CI job's ``pytest tests/``,
    takes them."""
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/unit/processing_functions/image_analysis/test_gaussian_math.py",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "--kernels-isa=generic",
            "--kernels-expect-fast",
            f"--kernels-build-dir={tmp_path}",
            f"--basetemp={tmp_path / 'inner'}",
        ],
        cwd=ROOT,
        env=os.environ | {"PYTEST_ADDOPTS": ""},  # an outer harness's options stay out
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
