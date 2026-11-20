"""Shared helpers and options of the kernel-switch tests.

The switch is decided when a shim is imported, and a default test session
imports the shims with ``ASTROVIPER_KERNELS`` unset during collection, so
every test that needs the variable at import runs Python in a subprocess.

The suite's options (``pytest tests/unit/kernels --help``, where this file
is an initial conftest): ``--kernels-isa`` (the instruction set of the fast
entries that the comparisons call), ``--kernels-build-dir`` and
``--kernels-expect-fast`` (``test_binary_isa.py``). Test modules read them
from ``OPTIONS`` at their import.
"""

import os
import subprocess
import sys

import pytest

_IMAGING = "astroviper.processing_functions.imaging"

#: The suite's options as the session gives them (``pytest_configure``); these
#: are their defaults.
OPTIONS = {"isa": "best", "build_dir": None, "expect_fast": False}


def pytest_addoption(parser):
    group = parser.getgroup(
        "kernels-suite", "AstroVIPER kernel suite (tests/unit/kernels)"
    )
    group.addoption(
        "--kernels-isa",
        choices=("best", "generic"),
        default="best",
        help="isa option of the fast entries that the suite compares (their "
        "bind(entry, isa=...)): best (default) or generic, the baseline routines",
    )
    group.addoption(
        "--kernels-build-dir",
        metavar="DIR",
        default=None,
        help="build tree whose object files test_binary_isa.py reads (default: "
        "build/* of the repository)",
    )
    group.addoption(
        "--kernels-expect-fast",
        action="store_true",
        default=False,
        help="fail, instead of skip, the tests of test_binary_isa.py on a fast "
        "module that is not installed (as a Linux x86-64 CI job should)",
    )


def pytest_configure(config):
    OPTIONS.update(
        isa=config.getoption("kernels_isa"),
        build_dir=config.getoption("kernels_build_dir"),
        expect_fast=config.getoption("kernels_expect_fast"),
    )


#: kernel -> (shim, its extension module, hooked entries)
SHIMS = {
    "dft": (
        f"{_IMAGING}.gridders.direct_fourier_transform_cpp",
        "_direct_fourier_transform_ext",
        ("dft_predict",),
    ),
    "hogbom": (
        f"{_IMAGING}.deconvolvers.hogbom",
        "_hogbom_ext",
        ("clean_cube", "clean_cube_many_threads"),
    ),
    "asp": (
        f"{_IMAGING}.deconvolvers.aspclean",
        "_aspclean_ext",
        ("clean", "clean_cube"),
    ),
}

#: kernel -> (module, hooked entries, modules that import the entries by
#: name): the kernels whose reference entries are Python functions that their
#: own module hooks (``_switch._SELF_HOOKED``).
SELF_HOOKED = {
    "fft": (
        f"{_IMAGING}.fft_normalize_anti_alias_gridder",
        ("ifft_uv_to_lm", "fft_lm_to_uv"),
        (f"{_IMAGING}.feather",),
    ),
}

#: First line of every shim hook.
HOOK = 'if __import__("os").environ.get("ASTROVIPER_KERNELS"):'

#: Selection that installs every hook and runs the reference everywhere.
ALL_REF = "dft=ref,hogbom=ref,asp=ref,fft=ref"

#: Source of ``tiny_hogbom()``: one small ``hogbom.clean_cube`` call through the
#: shim, for subprocesses and Dask workers.
TINY_HOGBOM = """
def tiny_hogbom():
    import numpy as np

    from astroviper.processing_functions.imaging.deconvolvers import hogbom

    residual = np.zeros((1, 1, 1, 8, 8))
    residual[..., 4, 4] = 1.0
    return hogbom.clean_cube(
        residual_cube=residual,
        psf_cube=residual.copy(),
        model_cube=np.zeros_like(residual),
        max_iter_per_cycle_updated=np.full((1, 1, 1), 5, np.int32),
        gain=0.5,
        threshold_per_cycle=np.zeros((1, 1, 1)),
    )
"""


#: Source of ``tiny_fft()``: one call of each FFT entry through the module
#: that hooks them, on an 8 x 8 plane (below the GPU's default pixel floor).
TINY_FFT = """
def tiny_fft():
    import numpy as np

    from astroviper.processing_functions.imaging import (
        fft_normalize_anti_alias_gridder as fft,
    )

    plane = np.zeros((8, 8))
    plane[4, 4] = 1.0
    return fft.ifft_uv_to_lm(fft.fft_lm_to_uv(plane))
"""


@pytest.fixture(autouse=True)
def _private_trace(monkeypatch):
    """Keep the switch's own calls out of a switched session's trace.

    Under the kernels plugin ``ASTROVIPER_KERNELS_TRACE`` names the session's
    trace directory; the in-process tests here make calls through fake
    implementations, so each test sees the variable unset (a test that traces
    sets its own directory).
    """
    monkeypatch.delenv("ASTROVIPER_KERNELS_TRACE", raising=False)


@pytest.fixture
def run_python():
    """Run a fresh interpreter: ``run_python(*args, check=True, timeout=300, **env)``.

    ``args`` are the interpreter's arguments (``"-c", code`` or ``"-m", ...``).
    The ``ASTROVIPER_KERNELS*`` variables are removed from the environment and
    ``env`` is added. Returns the standard output; a non-zero exit fails the
    test with the standard error. With ``check=False`` the
    ``CompletedProcess`` is returned instead.
    """

    def run(*args, check=True, timeout=300, **env):
        environ = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("ASTROVIPER_KERNELS")
        }
        environ.update(env)
        done = subprocess.run(
            [sys.executable, *args],
            env=environ,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if not check:
            return done
        if done.returncode != 0:
            pytest.fail(f"subprocess exited with {done.returncode}:\n{done.stderr}")
        return done.stdout

    return run
