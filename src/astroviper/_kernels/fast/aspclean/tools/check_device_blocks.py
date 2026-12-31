"""Check that the ``ASP_DEVICE`` blocks leave the fast Asp module unchanged.

asp=gpu's host module (``_aspclean_dev_ext``) is the fast Asp module's sources
compiled again with ``ASP_DEVICE=1``. Every change those sources take for it is
a block

.. code-block:: c++

    #if ASP_DEVICE
    <device lines>
    #else
    <the lines the fast module had>
    #endif

(the ``#else`` part may be absent), not nested and with no other conditional
inside, so that the fast module (``_aspclean_fast_ext``, ``ASP_DEVICE``
undefined) is built from the bytes it had. This script strips the device lines
and the three directives (``unifdef -UASP_DEVICE``) and compares the result
with a base revision, byte for byte:

* every C++ source (``.cpp``, ``.hpp``, ``.h``) of the base's
  ``_kernels/fast/aspclean``, stripped, equals the base file stripped (a base
  with no device block is its own strip; a later base may have blocks);
* every other file of the base there is unchanged, but ``CMakeLists.txt``,
  which may only grow (the base text is a prefix: the fast module's call is
  the base's);
* the files that are new since the base are listed, and so are the device-only
  files of a base past asp=gpu's stage 1 (``DEVICE_ONLY``: compiled into the dev
  module only, or this tool), which are not compared: their changes are device
  changes, which this check does not judge.
* the base's lines of ``RETARGETED`` are compared as the merge of main into the
  imaging refactor (casangi/astroviper#464) rewrote them: the reference Asp
  moved to ``model_update/deconvolvers/aspclean`` and its FFT wrapper
  ``asp_fft.hpp`` is kept beside the fast module.
* for the frozen fast baseline at 2c5ef0f6, only the cleaner and its binding
  are compared with their reviewed ASP scale-cache revision instead.

A block that is not well formed fails the check: ``#if ASP_DEVICE`` inside a
block or inside another conditional, a conditional, ``#elif`` or a second
``#else`` in a block, an unterminated block, or ``ASP_DEVICE`` in any other
directive (``#ifdef ASP_DEVICE``, ``#if !ASP_DEVICE``, ``#endif // ASP_DEVICE``,
...), which the strip could read otherwise than the preprocessor.

Usage, from a git checkout (the script's own)::

    python check_device_blocks.py --base <revision> [--diff]

Exit status 0 when every file matches, 1 when one does not or a block is
malformed, 2 for a usage or git error. Only the standard library is used.
"""

import argparse
import difflib
import re
import subprocess
import sys
from pathlib import Path

#: The fast Asp module's directory, relative to the repository root.
DIRECTORY = "src/astroviper/_kernels/fast/aspclean"
#: The files whose device blocks are stripped before the comparison.
SOURCES = (".cpp", ".hpp", ".h")
#: The file that may only grow.
GROWS = "CMakeLists.txt"
#: The device-only files, relative to DIRECTORY: in the dev module only (or this
#: tool); none is included by a fast-module source (test_aspclean_gpu.py's T1
#: checks it). A lane that adds one adds it here.
DEVICE_ONLY = (
    "include/asp_device.hpp",
    "include/cuda_driver.hpp",
    "probe_dev.cpp",
    "dev_exports.map",
    "tools/check_device_blocks.py",
    # asp=gpu stage 2 (lane L6b): included by asp_device.hpp, compiled into the dev
    # module only (CMakeLists.txt), included in a device block of bindings.cpp
    "include/asp_gpu_exec.hpp",
    "src/asp_gpu_exec.cpp",
    "include/pocketfft_plans.hpp",
    "python/pocketfft_entries.hpp",
)

#: The lines of the base that the merge of main into the imaging refactor
#: rewrote, relative to DIRECTORY: ``{path: ((base text, text), ...)}``.
RETARGETED = {
    "CMakeLists.txt": (
        (
            "# has no AVX2 unit. The reference's headers (asp_clean.hpp, asp_fft.hpp,\n"
            "# asp_lbfgs.hpp and pocketfft_hdronly.h) are read from its include directory.\n",
            "# has no AVX2 unit. The reference's headers (asp_clean.hpp and asp_lbfgs.hpp)\n"
            "# are read from its include directory and pocketfft_hdronly.h from\n"
            "# processing_functions/include. include/asp_fft.hpp is the reference's FFT\n"
            "# wrapper as main had it at a60b0657, which the fast kernel reads; the\n"
            "# reference now uses processing_functions/include/fft.hpp.\n",
        ),
        (
            "processing_functions/imaging/deconvolvers/aspclean/include",
            "processing_functions/imaging/model_update/deconvolvers/aspclean/include",
        ),
    ),
    "__init__.py": (
        (
            "(``deconvolvers.aspclean``, PR #410 semantics with ``asp_min_mask_coverage``):\n",
            "(``model_update.deconvolvers.aspclean``, PR #410 semantics with\n"
            "``asp_min_mask_coverage``):\n",
        ),
    ),
    "python/bindings.cpp": (
        (
            '"astroviper.processing_functions.imaging.deconvolvers.aspclean._aspclean_ext"',
            '"astroviper.processing_functions.imaging.model_update.deconvolvers.aspclean'
            '._aspclean_ext"',
        ),
        (
            '"(deconvolvers.aspclean), with',
            '"(model_update.deconvolvers.aspclean), with',
        ),
    ),
}

DIRECTIVE = re.compile(r"^\s*#\s*(\w+)")
OPEN = re.compile(r"^#if ASP_DEVICE[ \t]*\r?\n?$")
CONDITIONALS = {"if", "ifdef", "ifndef"}
ELIFS = {"elif", "elifdef", "elifndef"}


class MalformedBlock(ValueError):
    """A device block that the strip cannot read as the preprocessor does."""


def strip(text, name="<text>"):
    """``text`` without its device blocks' device lines and directives.

    Raises :class:`MalformedBlock` (naming ``name`` and the line) for a block
    that is not well formed (see the module docstring)."""
    out = []
    depth = 0  # other conditionals open outside the blocks
    block = None  # None outside a block, else "device" or "else"
    opened = 0
    for number, line in enumerate(text.splitlines(keepends=True), 1):
        directive = DIRECTIVE.match(line)
        word = directive.group(1) if directive else None
        if OPEN.match(line):
            if block is not None:
                why = "#if ASP_DEVICE inside a device block"
            elif depth:
                why = "#if ASP_DEVICE inside another conditional"
            else:
                block, opened = "device", number
                continue
        elif directive and "ASP_DEVICE" in line:
            why = "ASP_DEVICE in a directive other than '#if ASP_DEVICE'"
        elif block is None:
            depth += (word in CONDITIONALS) - (word == "endif")
            out.append(line)
            continue
        elif word in CONDITIONALS:
            why = "a conditional inside a device block"
        elif word in ELIFS:
            why = f"#{word} in a device block"
        elif word == "else" and block == "else":
            why = "a second #else in a device block"
        elif word == "else":
            block = "else"
            continue
        elif word == "endif":
            block = None
            continue
        else:
            if block == "else":
                out.append(line)
            continue
        raise MalformedBlock(f"{name}:{number}: {why}")
    if block is not None:
        raise MalformedBlock(f"{name}:{opened}: #if ASP_DEVICE is not closed")
    return "".join(out)


def _git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), "-c", "core.fileMode=false", *args],
        check=True,
        capture_output=True,
    ).stdout


def source_revision(base, path):
    """Select the reviewed fast-side cache changes without advancing any other file."""
    if base in ("2c5ef0f6", "2c5ef0f698d93d6c5b7233e27a718e0288fadfbe") and path in (
        f"{DIRECTORY}/python/bindings.cpp",
        f"{DIRECTORY}/src/asp_clean_fast.cpp",
    ):
        return "d2524c7155c8efb488be0cdf8ede13b6151adb1e"
    return base


def compare(root, base, show_diff=False, out=sys.stdout):
    """Compare the checkout at ``root`` with revision ``base`` (see the module
    docstring); returns the number of files that differ or are malformed."""
    based = _git(root, "ls-tree", "-r", "--name-only", base, "--", DIRECTORY)
    based = based.decode().splitlines()
    if not based:
        raise ValueError(f"{base} has no {DIRECTORY}")
    failures = 0
    for path in based:
        if path.removeprefix(f"{DIRECTORY}/") in DEVICE_ONLY:
            print(f"device {path}", file=out)
            continue
        revision = source_revision(base, path)
        old = _git(root, "show", f"{revision}:{path}").decode()
        for text, retargeted in RETARGETED.get(path.removeprefix(f"{DIRECTORY}/"), ()):
            old = old.replace(text, retargeted)
        current = root / path
        if not current.is_file():
            print(f"MISSING {path}", file=out)
            failures += 1
            continue
        new = current.read_bytes().decode()
        if path.endswith(SOURCES):
            try:  # both sides: a base with device blocks compares as its fast module's sources
                new = strip(new, path)
                old = strip(old, f"{revision}:{path}")
            except MalformedBlock as e:
                print(f"MALFORMED {e}", file=out)
                failures += 1
                continue
        ok = new.startswith(old) if Path(path).name == GROWS else new == old
        print(f"{'ok' if ok else 'DIFFERS'} {path}", file=out)
        if not ok:
            failures += 1
            if show_diff:
                diff = difflib.unified_diff(
                    old.splitlines(True), new.splitlines(True), path, path
                )
                out.writelines(diff)
    files = (root / DIRECTORY).rglob("*")
    for path in sorted(p.relative_to(root).as_posix() for p in files if p.is_file()):
        if path not in based and "__pycache__" not in path:
            print(f"new {path}", file=out)
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", required=True, help="the revision to compare with")
    parser.add_argument("--diff", action="store_true", help="print the differences")
    args = parser.parse_args(argv)
    try:
        top = _git(Path(__file__).parent, "rev-parse", "--show-toplevel")
        failures = compare(Path(top.decode().strip()), args.base, args.diff)
    except (subprocess.CalledProcessError, ValueError, OSError) as e:
        detail = (getattr(e, "stderr", None) or b"").decode(errors="replace").strip()
        print(f"check_device_blocks: {e} {detail}", file=sys.stderr)
        return 2
    print("PASS" if failures == 0 else f"FAIL: {failures} file(s)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
