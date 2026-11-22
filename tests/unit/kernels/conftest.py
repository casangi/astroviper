"""Shared helpers of the kernel-switch tests.

The switch is decided when a shim is imported, and a default test session
imports the shims with ``ASTROVIPER_KERNELS`` unset during collection, so
every test that needs the variable at import runs Python in a subprocess.
"""

import os
import subprocess
import sys

import pytest

_IMAGING = "astroviper.processing_functions.imaging"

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
    "grid": (
        f"{_IMAGING}.gridders.anti_alias_grid_cpp",
        "_anti_alias_grid_ext",
        ("anti_alias_grid", "anti_alias_grid_uv_sampling", "anti_alias_degrid"),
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
ALL_REF = "dft=ref,hogbom=ref,asp=ref,fft=ref,grid=ref"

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


#: Source of ``tiny_asp()``: one small ``aspclean.clean`` call through the
#: shim, on a 32 x 32 plane (below asp=gpu's default pixel floor).
TINY_ASP = """
def tiny_asp():
    import numpy as np

    from astroviper.processing_functions.imaging.deconvolvers import aspclean

    n = 32
    y, x = np.mgrid[0:n, 0:n] - n // 2
    psf = np.exp(-0.5 * (x**2 + y**2) / 2.0)
    residual = np.roll(psf, (2, -3), (0, 1))
    return aspclean.clean(
        residual, psf, np.zeros_like(residual), max_iter_per_cycle_updated=5
    )
"""


#: Source of ``tiny_grid()``: one call of each gridder entry through the shim,
#: of one sample at the centre of a 16 x 16 grid.
TINY_GRID = """
def tiny_grid():
    import numpy as np

    from astroviper.processing_functions.imaging.gridders import (
        anti_alias_grid_cpp as gridder,
    )

    grid = np.zeros((1, 1, 1, 16, 16), np.complex128)
    normalization = np.zeros((1, 1, 1))
    vis, weight = np.ones((1, 1, 1, 1), np.complex128), np.ones((1, 1, 1, 1))
    # uvw, the frequency, its map, and the time and pol maps
    axes = (np.zeros((1, 1, 3)), np.array([1.0e9]), *[np.zeros(1, np.int64)] * 3)
    kernel = np.linspace(1.0, 0.0, 400)  # oversampling * (support // 2 + 1)
    # n_uv, delta_lm, support and oversampling
    plane = (np.array([16, 16]), np.array([1.0e-3, 1.0e-3]), 7, 100)
    gridder.anti_alias_grid(grid, normalization, vis, *axes, weight, kernel, *plane)
    gridder.anti_alias_grid_uv_sampling(
        grid.copy(), normalization.copy(), *axes, weight, kernel, *plane
    )
    gridder.anti_alias_degrid(grid, vis, *axes, kernel, *plane)
    return grid, normalization, vis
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
