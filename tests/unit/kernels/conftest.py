"""Shared helpers and options of the kernel-switch tests.

The kernels are selected per call, by a ``kernels`` value; the tests that
need a fresh interpreter (what a default call imports, Dask clusters) run
Python in a subprocess, with their values in its arguments.

The suite's options, which ``tests/conftest.py`` registers (so that any run
of the tests takes them, ``pytest tests/ --help`` included): ``--kernels-isa``
(the instruction set of the fast entries that the comparisons call),
``--kernels-build-dir`` and ``--kernels-expect-fast`` (``test_binary_isa.py``).
Test modules read them from ``OPTIONS`` at their import.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

_IMAGING = "astroviper.processing_functions.imaging"

#: The checkout these tests belong to, where ``run_python`` starts its
#: interpreter: ``-c`` and ``-m`` put the working directory first on the path,
#: and the scripts import this checkout's ``tests`` package, whichever
#: directory pytest was started in (another package's checkout, in the
#: ecosystem's integration run, has a ``tests`` package of its own).
_CHECKOUT = Path(__file__).resolve().parents[3]

#: The suite's options as the session gives them (``pytest_configure``); these
#: are their defaults.
OPTIONS = {"isa": "best", "build_dir": None, "expect_fast": False}


def pytest_configure(config):
    OPTIONS.update(
        isa=config.getoption("kernels_isa"),
        build_dir=config.getoption("kernels_build_dir"),
        expect_fast=config.getoption("kernels_expect_fast"),
    )


def patch_device(monkeypatch, device, name, value):
    """Patch ``device.<name>`` on the shared Device instance and leave nothing
    on it afterwards: ``monkeypatch.setattr``'s undo would set the class's
    bound method back as an instance attribute, which shadows every later
    class-level patch of ``Device`` (another test file's ``type(device)``);
    the instance dict's key is deleted instead."""
    monkeypatch.setitem(vars(device), name, value)


#: kernel -> (shim, its extension module, switched entries)
SHIMS = {
    "dft": (
        f"{_IMAGING}.gridders.direct_fourier_transform.direct_fourier_transform_cpp",
        "_direct_fourier_transform_ext",
        ("dft_predict",),
    ),
    "hogbom": (
        f"{_IMAGING}.model_update.deconvolvers.hogbom",
        "_hogbom_ext",
        ("clean_cube", "clean_cube_many_threads"),
    ),
    "asp": (
        f"{_IMAGING}.model_update.deconvolvers.aspclean",
        "_aspclean_ext",
        ("clean", "clean_cube"),
    ),
    "grid": (
        f"{_IMAGING}.gridders.anti_alias.anti_alias_grid_cpp",
        "_anti_alias_grid_ext",
        ("anti_alias_grid", "anti_alias_grid_uv_sampling", "anti_alias_degrid"),
    ),
    "weights": (
        f"{_IMAGING}.imaging_setup.imaging_weighting.grid_imaging_weights_cpp",
        "_grid_imaging_weights_ext",
        ("grid_imaging_weights", "degrid_imaging_weights"),
    ),
    "dft_image": (
        f"{_IMAGING}.gridders.direct_fourier_transform.direct_fourier_transform_cpp",
        "_direct_fourier_transform_ext",
        ("dft_image", "dft_image_uv_sampling"),
    ),
    "vis": (
        "astroviper.processing_functions.visibility_prediction.visibility_kernel_cpp",
        "_visibility_kernel_ext",
        ("calculate_visibilities",),
    ),
    "aw": (
        f"{_IMAGING}.gridders.aw_projection.aw_projection_grid_cpp",
        "_aw_projection_grid_ext",
        ("aw_projection_grid", "aw_projection_degrid"),
    ),
}

#: kernel -> (module, switched entries, modules that import the entries by
#: name): the kernels whose reference entries are Python functions of their
#: own module (``_switch._PYTHON_REFERENCE``).
SELF_HOOKED = {
    "fft": (
        f"{_IMAGING}.normalization.fourier_transform",
        (
            "ifft_uv_to_lm",
            "fft_lm_to_uv",
            "subtract_convolution",
            "subtract_weighted_convolutions",
        ),
        (f"{_IMAGING}.feather",),
    ),
    "aw_image": (
        f"{_IMAGING}.gridders.aw_projection.aw_projection_image",
        ("aw_projection_image", "aw_projection_predict"),
        (),
    ),
    "w_image": (
        f"{_IMAGING}.gridders.w_projection.gridder_w_projection",
        ("w_projection_image", "w_projection_predict"),
        (),
    ),
}

#: Selection that names every kernel and runs the reference everywhere.
ALL_REF = (
    "dft=ref,hogbom=ref,asp=ref,fft=ref,grid=ref,weights=ref,dft_image=ref,vis=ref,"
    "aw=ref,aw_image=ref,w_image=ref"
)

#: Source of ``tiny_hogbom(kernels=None)``: one small ``hogbom.clean_cube`` call
#: through the shim, or through the entry that ``resolve`` gives for
#: ``kernels`` when it is not None (as a call site does), for subprocesses.
TINY_HOGBOM = """
def tiny_hogbom(kernels=None):
    import numpy as np

    from astroviper.processing_functions.imaging.model_update.deconvolvers import hogbom

    clean_cube = hogbom.clean_cube
    if kernels is not None:
        from astroviper._kernels import resolve

        clean_cube = resolve(kernels, "hogbom", "clean_cube")
    residual = np.zeros((1, 1, 1, 8, 8))
    residual[..., 4, 4] = 1.0
    return clean_cube(
        residual_cube=residual,
        psf_cube=residual.copy(),
        model_cube=np.zeros_like(residual),
        max_iter_per_cycle_updated=np.full((1, 1, 1), 5, np.int32),
        gain=0.5,
        threshold_per_cycle=np.zeros((1, 1, 1)),
    )
"""


#: Source of ``tiny_fft(kernels=None)``: one call of each FFT entry through the
#: module that defines them (or through ``resolve``, as ``tiny_hogbom``), on an
#: 8 x 8 plane (below the GPU's default pixel floor).
TINY_FFT = """
def tiny_fft(kernels=None):
    import numpy as np

    from astroviper.processing_functions.imaging.normalization import (
        fourier_transform as fft,
    )

    lm_to_uv, uv_to_lm = fft.fft_lm_to_uv, fft.ifft_uv_to_lm
    if kernels is not None:
        from astroviper._kernels import resolve

        lm_to_uv = resolve(kernels, "fft", "fft_lm_to_uv")
        uv_to_lm = resolve(kernels, "fft", "ifft_uv_to_lm")
    plane = np.zeros((8, 8))
    plane[4, 4] = 1.0
    return uv_to_lm(lm_to_uv(plane))
"""


#: Source of ``tiny_asp(kernels=None)``: one small ``aspclean.clean`` call
#: through the shim (or through ``resolve``, as ``tiny_hogbom``), on a 32 x 32
#: plane (below asp=gpu's default floor).
TINY_ASP = """
def tiny_asp(kernels=None):
    import numpy as np

    from astroviper.processing_functions.imaging.model_update.deconvolvers import aspclean

    clean = aspclean.clean
    if kernels is not None:
        from astroviper._kernels import resolve

        clean = resolve(kernels, "asp", "clean")
    n = 32
    y, x = np.mgrid[0:n, 0:n] - n // 2
    psf = np.exp(-0.5 * (x**2 + y**2) / 2.0)
    residual = np.roll(psf, (2, -3), (0, 1))
    return clean(residual, psf, np.zeros_like(residual), max_iter_per_cycle_updated=5)
"""


#: Source of ``tiny_dft(kernels=None)``: one ``dft_predict`` call through the
#: shim (or through ``resolve``, as ``tiny_hogbom``) of 4 x 4 pixels and two rows
#: with w != 0 (path B, engine R: dft=gpu's route to the GPU at a floor of 0; its
#: 32 terms are below its default floor).
TINY_DFT = """
def tiny_dft(kernels=None):
    import numpy as np

    from astroviper.processing_functions.imaging.gridders.direct_fourier_transform import (
        direct_fourier_transform_cpp as shim,
    )

    dft_predict = shim.dft_predict
    if kernels is not None:
        from astroviper._kernels import resolve

        dft_predict = resolve(kernels, "dft", "dft_predict")
    l = (np.arange(4) - 2) * 1.0e-3
    vis = np.zeros((1, 2, 1, 1), np.complex128)
    uvw = np.array([[[10.0, 20.0, 5.0], [-30.0, 15.0, 2.5]]])
    maps = [np.zeros(1, np.int64)] * 3  # the frequency, time and pol maps
    dft_predict(np.ones((1, 1, 1, 4, 4)), vis, uvw, np.array([1.0e9]), *maps, l, l)
    return vis
"""


#: Source of ``tiny_dft_image(kernels=None)``: one ``dft_image`` call through the
#: shim (or through ``resolve``, as ``tiny_hogbom``) of 4 x 4 pixels and two
#: samples with w != 0 (dft_image=gpu's route to the GPU at a floor of 0; its 32
#: terms, kept samples x pixels, are below its default floor).
TINY_DFT_IMAGE = """
def tiny_dft_image(kernels=None):
    import numpy as np

    from astroviper.processing_functions.imaging.gridders.direct_fourier_transform import (
        direct_fourier_transform_cpp as shim,
    )

    dft_image = shim.dft_image
    if kernels is not None:
        from astroviper._kernels import resolve

        dft_image = resolve(kernels, "dft_image", "dft_image")
    l = (np.arange(4) - 2) * 1.0e-3
    image = np.zeros((1, 1, 1, 4, 4), np.complex128)
    vis = np.ones((1, 2, 1, 1), np.complex128)
    uvw = np.array([[[10.0, 20.0, 5.0], [-30.0, 15.0, 2.5]]])
    maps = [np.zeros(1, np.int64)] * 3  # the frequency, time and pol maps
    weight = np.ones((1, 2, 1, 1))
    dft_image(image, np.zeros((1, 1, 1)), vis, uvw, np.array([1.0e9]), *maps, weight, l, l)
    return image
"""


#: Source of ``tiny_grid(kernels=None)``: one call of each gridder entry
#: through the shim (or through ``resolve``, as ``tiny_hogbom``), of one sample
#: at the centre of a 16 x 16 grid.
TINY_GRID = """
def tiny_grid(kernels=None):
    import numpy as np

    from astroviper.processing_functions.imaging.gridders.anti_alias import (
        anti_alias_grid_cpp as gridder,
    )

    names = ("anti_alias_grid", "anti_alias_grid_uv_sampling", "anti_alias_degrid")
    grid_vis, grid_uv, degrid = (getattr(gridder, name) for name in names)
    if kernels is not None:
        from astroviper._kernels import resolve

        grid_vis, grid_uv, degrid = (resolve(kernels, "grid", n) for n in names)
    grid = np.zeros((1, 1, 1, 16, 16), np.complex128)
    normalization = np.zeros((1, 1, 1))
    vis, weight = np.ones((1, 1, 1, 1), np.complex128), np.ones((1, 1, 1, 1))
    # uvw, the frequency, its map, and the time and pol maps
    axes = (np.zeros((1, 1, 3)), np.array([1.0e9]), *[np.zeros(1, np.int64)] * 3)
    kernel = np.linspace(1.0, 0.0, 400)  # oversampling * (support // 2 + 1)
    # n_uv, delta_lm, support and oversampling
    plane = (np.array([16, 16]), np.array([1.0e-3, 1.0e-3]), 7, 100)
    grid_vis(grid, normalization, vis, *axes, weight, kernel, *plane)
    grid_uv(grid.copy(), normalization.copy(), *axes, weight, kernel, *plane)
    degrid(grid, vis, *axes, kernel, *plane)
    return grid, normalization, vis
"""


#: Source of ``tiny_weights(kernels=None)``: one call of each imaging-weight
#: entry through the shim (or through ``resolve``, as ``tiny_hogbom``), of one
#: sample at the centre of a 16 x 16 grid (below weights=gpu's sample floor).
TINY_WEIGHTS = """
def tiny_weights(kernels=None):
    import numpy as np

    from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting import (
        grid_imaging_weights_cpp as shim,
    )

    names = ("grid_imaging_weights", "degrid_imaging_weights")
    grid_weights, degrid_weights = (getattr(shim, name) for name in names)
    if kernels is not None:
        from astroviper._kernels import resolve

        grid_weights, degrid_weights = (resolve(kernels, "weights", n) for n in names)
    grid, sum_weight = np.zeros((1, 1, 16, 16)), np.zeros((1, 1))
    # uvw, the frequency, its map, and the data weights
    axes = (np.zeros((1, 1, 3)), np.array([1.0e9]), np.zeros(1, np.int64))
    weights = np.ones((1, 1, 1, 1))
    plane = (np.array([16, 16]), np.array([1.0e-3, 1.0e-3]))  # n_uv, delta_lm
    grid_weights(grid, sum_weight, *axes, weights, *plane)
    out, briggs = np.zeros((1, 1, 1, 1)), np.array([[[0.5]], [[1.0]]])
    degrid_weights(out, grid, briggs, *axes, np.zeros(1, np.int64), weights, *plane)
    return grid, sum_weight, out
"""


#: Source of ``tiny_vis(kernels=None, dtype=complex)``: one ``calculate_visibilities``
#: call through the shim (or through ``resolve``, as ``tiny_hogbom``) of one source and
#: one baseline without a beam. ``dtype`` is that of the visibilities.
TINY_VIS = """
def tiny_vis(kernels=None, dtype=complex):
    import numpy as np

    from astroviper.processing_functions.antenna_beams.jones_beams import (
        pack_beam_models,
    )
    from astroviper.processing_functions.visibility_prediction import (
        visibility_kernel_cpp as shim,
    )

    calculate_visibilities = shim.calculate_visibilities
    if kernels is not None:
        from astroviper._kernels import resolve

        calculate_visibilities = resolve(kernels, "vis", "calculate_visibilities")
    frequency = np.array([1.0e9])
    beam = {"func": "none", "dish_diameter": 25.0, "max_rad_1GHz": 1.0}
    vis = np.zeros((1, 1, 1, 1), dtype)
    calculate_visibilities(
        vis,
        np.array([[[10.0, 20.0, 5.0]]]),
        np.array([0]),
        np.array([1]),
        frequency,
        np.array([0]),
        np.ones((1, 1, 1, 4), np.complex128),
        np.array([[[1.0e-3, 2.0e-3, -2.5e-6]]]),
        np.array([[[1.0e-3, 2.0e-3]]]),
        np.zeros((1, 1, 2)),
        np.zeros(2, np.int64),
        pack_beam_models([beam], frequency),
        *[np.zeros((1, 2))] * 4,  # the angles of the antennas
        False,
        np.arange(16),
    )
    return vis
"""


#: Source of ``tiny_aw(kernels=None)``: one call of each entry of the gridder with beams
#: through the shim (or through ``resolve``, as ``tiny_hogbom``), of one sample at the
#: centre of a 16 x 16 grid, with a round beam that has the value 1 in this cell alone.
TINY_AW = """
def tiny_aw(kernels=None):
    import numpy as np

    from astroviper.processing_functions.imaging.gridders.aw_projection import (
        aw_projection_grid_cpp as shim,
    )

    names = ("aw_projection_grid", "aw_projection_degrid")
    grid_vis, degrid = (getattr(shim, name) for name in names)
    if kernels is not None:
        from astroviper._kernels import resolve

        grid_vis, degrid = (resolve(kernels, "aw", name) for name in names)
    one, zero = np.ones(1), np.zeros(1, np.int64)
    axes = np.broadcast_to(np.eye(2), (1, 2, 2, 2)).copy()
    table = np.ones((1, 1, 2, 1, 1), np.complex64)
    shared = (
        np.zeros((1, 1, 3)), 1.0e9 * one,  # uvw and the frequency
        *[zero] * 4,  # the time and frequency maps and the correlations
        zero, zero + 1,  # the antennas of the baseline
        np.zeros((1, 2)), np.zeros((1, 2, 2)), axes,  # the directions
        np.zeros((1, 2)), np.zeros((1, 2)), True,  # the angles and the receptors
        np.zeros(2, np.int64),  # the beam model of each antenna
        table, np.zeros((1, 1, 1, 1), np.int64), 1.0e9 * one,
        np.ones((1, 1)), np.ones((1, 3)),  # its support and its steps
        np.zeros(0, np.int64),  # no Mueller elements: a round beam
        0.0, np.inf, False,  # one w layer, no w term
        np.zeros(2), np.array([10.0, 10.0]),  # the centre and the cells
    )
    grid, normalization = np.zeros((1, 1, 1, 16, 16), complex), np.zeros((1, 1, 1))
    vis, weight = np.ones((1, 1, 1, 1), complex), np.ones((1, 1, 1, 1))
    grid_vis(grid, normalization, vis, weight, *shared)
    degrid(vis, grid, *shared)
    return grid, normalization, vis
"""


#: Source of ``tiny_aw_image(kernels=None)`` and ``tiny_w_image(kernels=None)``: the image of
#: one sample of 1 Jy at u = v = w = 0, 32 x 32 pixels, and the prediction of this image,
#: through the module (or through ``resolve``, as ``tiny_hogbom``). The beam is round, with the
#: value 1 in the cell of the sample alone.
TINY_LAYERS = """
def tiny_layers(kernel, module, entries, samples, before, after, kernels):
    import numpy as np

    make_images, predict = (getattr(module, name) for name in entries)
    if kernels is not None:
        from astroviper._kernels import resolve

        make_images, predict = (resolve(kernels, kernel, name) for name in entries)
    images, correlation = [np.zeros((32, 32), complex)], np.zeros(1, np.int64)
    make_images(images, *before, correlation, [samples], *after)
    samples = samples._replace(visibility=np.zeros((1, 1, 1, 1), complex), weight=None)
    predict([samples], images, correlation, *after)
    return images[0], samples.visibility


def tiny_image():
    import numpy as np
    import xarray as xr

    axis = 1e-3 * (np.arange(32) - 16)
    return xr.Dataset(coords={"l": -axis, "m": axis}, attrs={"type": "image_dataset"})


def tiny_aw_image(kernels=None):
    import numpy as np
    import xarray as xr

    from astroviper.processing_functions.imaging.gridders.aw_projection import (
        aw_projection_image as module,
    )

    one, zero = np.ones((1, 1, 1, 1)), np.zeros(1, np.int64)
    axes = np.broadcast_to(np.eye(2), (1, 2, 2, 2)).copy()
    samples = module.AWSamples(
        one + 0j, one, np.zeros((1, 1, 3)), np.array([1.0e9]),
        zero, zero, zero + 1,  # the correlation and the antennas of the baseline
        np.zeros((1, 2)), np.zeros((1, 2, 2)), axes,  # the directions
        np.zeros((1, 2)), np.zeros((1, 2)), True,  # the angles and the receptors
        np.zeros(2, np.int64), np.zeros((1, 1, 1, 1), np.int64),  # the beam models
        np.zeros(1), np.ones((1, 1)),  # one w layer and the factor of the channel
    )
    table = {
        "A_TERM": (("table", "w", "x", "y", "element"), np.ones((1, 1, 2, 1, 1), "c8")),
        "TABLE_FREQUENCY": ("table", np.array([1.0e9])),
        "TABLE_STEP": (("table", "table_axis"), np.ones((1, 3))),
        "SUPPORT": (("table", "w"), np.ones((1, 1))),
        "MUELLER_ELEMENT": ("mueller_element", np.zeros(0, np.int64)),
    }
    gcf_xds = xr.Dataset(table, attrs={"w_layer_width": np.inf})
    entries = ("aw_projection_image", "aw_projection_predict")
    after = tiny_image(), gcf_xds, (32, 32)
    return tiny_layers("aw_image", module, entries, samples, (), after, kernels)


def tiny_w_image(kernels=None):
    import numpy as np

    from astroviper.processing_functions.imaging.gridders.w_projection import (
        gridder_w_projection as module,
    )

    one, padding = np.ones((1, 1, 1, 1)), 1.5
    samples = module.WSamples(
        one + 0j, one, np.zeros((1, 1, 3)), np.array([1.0e9]), np.ones((1, 1))
    )
    gcf_xds = module.GridderWProjection.make_gcf_xds(None, padding)
    entries = ("w_projection_image", "w_projection_predict")
    before, after = (np.zeros(1),), (tiny_image(), gcf_xds, padding)
    return tiny_layers("w_image", module, entries, samples, before, after, kernels)
"""


@pytest.fixture
def run_python():
    """Run a fresh interpreter: ``run_python(*args, check=True, timeout=300, **env)``.

    It runs in the checkout (``_CHECKOUT``), so that its scripts import this
    checkout's ``tests`` package wherever pytest was started.
    ``args`` are the interpreter's arguments (``"-c", code`` or ``"-m", ...``).
    ``env`` is added to the environment (third-party settings, such as a
    blank ``PYTEST_ADDOPTS``). Returns the standard output; a non-zero exit
    fails the test with the standard error. With ``check=False`` the
    ``CompletedProcess`` is returned instead.
    """

    def run(*args, check=True, timeout=300, **env):
        environ = {**os.environ, **env}
        done = subprocess.run(
            [sys.executable, *args],
            cwd=_CHECKOUT,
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
