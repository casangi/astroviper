"""The estimate of the memory of a model update, against measured peaks."""

import concurrent.futures
import ctypes
import multiprocessing
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.config_check.common import check_kernels
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_bytes import (
    deconvolver_bytes,
    prepared_psf_bytes,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)
from astroviper.processing_functions.imaging.model_update.model_update import (
    model_update_continuum_single_field,
    model_update_cube_single_field,
)

THREADS = 4
SHAPE = (1000, 1080)
# Wide sources that Asp fits with Gaussians: the PSF on the grids of the fits takes as
# much memory as on the padded grid.
FITS = {
    "widths": [0.3],
    "psf_width": 16,
    "source_scale": 4,
    "params": {"asp_residual_components": False, "max_iter": 40},
}
# Name of the case: deconvolver, kernels, planes at once, shape and options of the image.
CASES = {
    "asp": ("asp", None, None, SHAPE, {}),
    "asp-half": ("asp", None, 1, SHAPE, {"dtype": "f8", "widths": [0.5] * 2}),
    "asp-fast": ("asp", "asp=fast", 1, SHAPE, {"widths": [1.0] * 2}),
    "asp-long": ("asp", None, None, (3301, 257), {}),
    # Four planes at once with one PSF and masks that need different grids.
    "asp-boxes": ("asp", None, None, SHAPE, {"widths": [0.98, 0.96, 0.94, 0.92]}),
    "asp-fits": ("asp", "asp=fast", 1, (1500, 1458), FITS),
    # The statistics of four planes at once, each from a million pixels.
    "asp-statistics": ("asp", None, 1, (1000, 1000), {"widths": [0.1] * 4}),
    "hogbom": ("hogbom", None, None, (1000, 1000), {"widths": [0.5] * 4}),
    "mtmfs": ("mtmfs", None, None, SHAPE, {}),
    "mtmfs-checkerboard": ("mtmfs", None, None, (1500, 1600), {"checkerboard": True}),
    "mtmfs-half": ("mtmfs", None, None, SHAPE, {"dtype": "f8", "widths": [0.5] * 2}),
    "mtmfs-large-scales": (
        "mtmfs",
        None,
        None,
        (1000, 1000),
        {"large_scales": True, "dtype": "f8"},
    ),
    "mtmfs-window": ("mtmfs", None, None, SHAPE, {"widths": [0.05]}),
}


def image_and_params(
    deconvolver,
    shape,
    *,
    dtype="f4",
    widths=(1.0,),
    checkerboard=False,
    large_scales=False,
    psf_width=3.7,
    source_scale=1,
    params=None,
):
    """An image with sources of three sizes and noise, seen with a point spread function
    that has sidelobes, and the parameters of a model update.

    Each of ``widths`` is for one polarization: the part of the width and of the height of
    the image that is in its mask. ``psf_width`` is in pixels (FWHM), and the sources
    are Gaussians of 2, 6 and 12 pixels (sigma) times ``source_scale``. Returns also the
    rows and columns of the largest mask."""
    rng = np.random.default_rng(5)
    rows, columns = shape
    v, u = np.fft.fftfreq(rows)[:, None], np.fft.rfftfreq(columns)
    taper = np.sqrt(2 * np.log(2)) / np.pi / psf_width
    weights = rng.random((rows, u.size)) * np.exp(-(v**2 + u**2) / (2 * taper**2))
    psf = np.fft.fftshift(np.fft.irfft2(weights, shape))
    noise = np.fft.irfft2(rng.normal(size=weights.shape) * weights**0.5, shape)
    noise *= 1e-3 * psf.max() / noise.std()
    visibilities = np.zeros(weights.shape, complex)
    for row, column, sigma, flux in (
        (0.45, 0.55, 2, 1),
        (0.6, 0.4, 6, 9),
        (0.4, 0.4, 12, 9),
    ):
        visibilities += flux * np.exp(
            -2 * (np.pi * source_scale * sigma) ** 2 * (v**2 + u**2)
            - 2j * np.pi * (row * rows * v + column * columns * u)
        )
    residual = (np.fft.irfft2(weights * visibilities, shape) + noise) / psf.max()
    psf /= psf.max()

    dims = ["time", "frequency", "polarization", "l", "m"]
    psf_dims, mask_dims, plane, psf_plane = dims, dims, residual[None], psf[None]
    if deconvolver == "mtmfs":
        dims = ["time", "taylor_term", "polarization", "l", "m"]
        psf_dims = ["time", "psf_taylor_order", "polarization", "l", "m"]
        mask_dims = ["time", "polarization", "l", "m"]
        plane = np.multiply.outer([1.0, 0.01], residual)
        psf_plane = np.multiply.outer([1.0, 0.0, 0.02], psf)
        if large_scales:
            powers = np.linspace(-1, 1, 7)[:, None] ** np.arange(7)
            plane = np.multiply.outer([1.0, 0.01, 0.0, 0.0], residual)
            psf_plane = np.multiply.outer(powers.mean(axis=0), psf)

    def polarizations(terms):
        return np.repeat(terms[None, :, None], len(widths), axis=2).astype(dtype)

    mask_shape = [len(widths) if d == "polarization" else 1 for d in mask_dims[:-2]]
    mask = np.zeros((*mask_shape, *shape), bool)
    for polarization, width in enumerate(widths):
        first, last = (
            [round(f * n) for n in shape] for f in (0.5 - width / 2, 0.5 + width / 2)
        )
        mask[..., polarization, first[0] : last[0], first[1] : last[1]] = True
    if checkerboard:
        mask[..., ::2, 1::2] = False
        mask[..., 1::2, ::2] = False
    if large_scales:
        # The searches for the largest scales start near the centre.
        # The point scale reaches the far edge of the mask.
        mask[:] = False
        mask[..., 130:401, 130:401] = True
    image = xr.Dataset(
        {
            "SKY_RESIDUAL": (dims, polarizations(plane)),
            "POINT_SPREAD_FUNCTION": (psf_dims, polarizations(psf_plane)),
            "SKY_MODEL": (dims, polarizations(0 * plane)),
            "MASK": (mask_dims, mask),
            "MAX_SIDELOBE_POINT_SPREAD_FUNCTION": (
                mask_dims[:-2],
                np.full(mask_shape, 0.1, dtype),
            ),
        },
        coords={
            "time": [0.0],
            "frequency": [1e9],
            "polarization": ["I", "Q", "U", "V"][: len(widths)],
            "l": 1e-6 * (rows // 2 - np.arange(rows)),
            "m": 1e-6 * (np.arange(columns) - columns // 2),
        },
        attrs={
            "reference_frequency": 1e9,
            "data_groups": {
                "residual": {
                    "sky": "SKY_RESIDUAL",
                    "point_spread_function": "POINT_SPREAD_FUNCTION",
                    "max_sidelobe_point_spread_function": "MAX_SIDELOBE_POINT_SPREAD_FUNCTION",
                    "mask": "MASK",
                },
                "model": {"sky": "SKY_MODEL"},
            },
        },
    )
    params = {"max_iter": 3, "gain": 0.1, "threshold": 3e-3} | (params or {})
    if deconvolver == "mtmfs":
        params |= {
            "scales": [0.0] if checkerboard else [0.0, 5.0, 15.0],
            "small_scale_bias": 0.3,
        }
    if large_scales:
        params["scales"] = [0.0, 240.0, 245.0, 250.0]
    largest = mask.reshape(-1, *shape).any(axis=0)
    return image, params, [int(largest.any(axis).sum()) for axis in (1, 0)]


def largest_memory(run):
    """The largest resident memory of this process while ``run`` works, above that before
    it, in bytes."""

    def status(key):
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(key):
                return 1024 * int(line.split()[1])

    # After it has freed one large array malloc keeps others, as in a long run.
    np.ones(31 << 20, np.uint8)
    ctypes.CDLL(None).malloc_trim(0)
    before = status("VmRSS")
    Path("/proc/self/clear_refs").write_text("5")  # the peak starts here
    run()
    return status("VmHWM") - before


def in_a_new_process(function, *arguments):
    """What ``function`` returns there. A process that has run others has their memory."""
    with concurrent.futures.ProcessPoolExecutor(
        1, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        return executor.submit(function, *arguments).result()


needs_peak = pytest.mark.skipif(
    not Path("/proc/self/clear_refs").exists(), reason="needs the peak of Linux's /proc"
)


def measured_and_estimated(deconvolver, kernels, n_planes_at_once, shape, options):
    """The largest memory of a model update, and the estimate, in bytes."""
    model_update = (
        model_update_continuum_single_field
        if deconvolver == "mtmfs"
        else model_update_cube_single_field
    )
    image, params, box = image_and_params(deconvolver, shape, **options)
    how = {
        "processing_function_threads": THREADS,
        "n_planes_at_once": n_planes_at_once,
        "kernels": kernels,
    }
    # It loads the code of all kernels, those of the gridders, too: once in a process.
    check_kernels(kernels)
    measured = largest_memory(lambda: model_update(image, deconvolver, params, **how))
    residual = image["SKY_RESIDUAL"]
    return measured, deconvolver_bytes(
        deconvolver, residual.shape, residual.dtype, params, mask_box=box, **how
    )


@needs_peak
@pytest.mark.parametrize("case", CASES)
def test_the_estimate_is_an_upper_limit(case):
    measured, estimate = in_a_new_process(measured_and_estimated, *CASES[case])
    print(f"measured {measured / 1e6:.1f} MB, estimate {estimate / 1e6:.1f} MB")
    assert measured <= estimate
    # Close where a plane certainly needs all that it can need: with a mask over the
    # whole image. Planes at once seldom need it at the same time.
    if case in ("asp", "asp-fast", "asp-long", "mtmfs"):
        assert estimate <= 1.3 * measured


@pytest.mark.parametrize("deconvolver", DECONVOLVERS)
def test_every_deconvolver_has_an_estimate(deconvolver):
    shape = (1, 2, 4, 1000, 1080)
    double = deconvolver_bytes(deconvolver, shape, np.float64)
    single = deconvolver_bytes(deconvolver, shape, "float32")
    assert 0 < single <= double


def test_the_estimate_of_asp_follows_what_limits_the_planes():
    def estimate(**options):
        return deconvolver_bytes(
            "asp",
            (1, 1, 4, 2000, 2160),
            np.float32,
            **{"processing_function_threads": 8, **options},
        )

    four, two, one = (estimate(n_planes_at_once=n) for n in (4, 2, 1))
    assert one < two < four
    # as many planes as polarizations or as threads, if these are fewer
    assert estimate() == estimate(n_planes_at_once=8) == four
    threads = {"processing_function_threads": 2}
    assert estimate(**threads) == estimate(**threads, n_planes_at_once=2) <= two
    assert estimate(mask_box=(1000, 1080)) < four
    # nothing is ever in a mask without a pixel
    assert estimate(mask_box=(0, 0)) > 0


def test_a_deconvolver_without_an_estimate_is_refused():
    with pytest.raises(KeyError, match="No estimate for the deconvolver 'wavelets'"):
        deconvolver_bytes("wavelets", (1, 1, 1, 64, 80), np.float32)
    with pytest.raises(KeyError, match="No estimate for a PSF that 'asp' has prepared"):
        prepared_psf_bytes("asp", (1, 1, 1, 64, 80), np.float32)
