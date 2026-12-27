"""The memory of a model update region by region: the estimate against the measured peak."""

from importlib import import_module
from itertools import pairwise

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.image_analysis.image_statistics import (
    residual_statistics_bytes,
)
from astroviper.processing_functions.imaging.imaging_setup import (
    make_region_point_spread_functions as region_psfs,
)
from astroviper.processing_functions.imaging.model_update import (
    model_update_by_regions as by_regions,
)
from astroviper.processing_functions.imaging.model_update.model_update_by_regions_bytes import (
    clean_terms_by_regions_bytes,
    model_update_by_regions_bytes,
)
from tests.unit.processing_functions.imaging.model_update.deconvolvers.test_deconvolver_bytes import (
    image_and_params,
    in_a_new_process,
    largest_memory,
    needs_peak,
)
from tests.unit.processing_functions.imaging.model_update.test_model_update_by_regions import (
    _region_psfs,
)

subtract_response = import_module(
    "astroviper.processing_functions.imaging.model_update.subtract_response"
)


SHAPE = (1000, 1080)


def _squares(shape, n_side):
    """``n_side`` x ``n_side`` regions of an image of ``shape`` pixels, and the window of the
    PSF of a region, for a clean beam of 10 pixels."""
    edges = [np.linspace(0, n, n_side + 1).round().astype(int) for n in shape]
    squares = np.array(
        [
            (*rows, *columns)
            for rows in pairwise(edges[0])
            for columns in pairwise(edges[1])
        ]
    )
    return squares, 2 * region_psfs._half_window(squares, 10.0)


def _measured_and_estimated(deconvolver, dtype, shape, n_side):
    """The largest memory of a model update of ``shape`` pixels with ``n_side`` x
    ``n_side`` regions, and the estimate, in bytes."""
    threads = 4
    image, params, _ = image_and_params(deconvolver, shape, dtype=dtype)
    squares, psf_shape = _squares(shape, n_side)
    psf = subtract_response.cut_psf(
        image.POINT_SPREAD_FUNCTION.values[0, 0, 0], psf_shape
    )
    region_psf_xds = _region_psfs(len(squares) * [psf], squares)
    cubes = [image[name].values for name in ("SKY_RESIDUAL", "SKY_MODEL", "MASK")]
    planes = cubes[0].shape[:3]
    params |= {"scan_border": 0}
    # The response to the components comes from FFTs, however few they are.
    subtract_response._N_DIRECT_PER_PIXEL = 0
    measured = largest_memory(
        lambda: by_regions.model_update_by_regions(
            deconvolver,
            region_psf_xds,
            *cubes,
            np.full(planes, 60),
            np.full(planes, 1e-3),
            params,
            threads,
        )
    )
    return measured, model_update_by_regions_bytes(
        deconvolver, squares, psf_shape, cubes[0].shape, dtype, params, threads
    )


def _terms_measured_and_estimated(deconvolver, dtype, n_side, n_planes_at_once, scales):
    """The same for the Taylor terms of a continuum image."""
    threads = 4
    image, params, _ = image_and_params("mtmfs", SHAPE, dtype=dtype, widths=4 * [1.0])
    params["scales"] = scales
    squares, psf_shape = _squares(SHAPE, n_side)
    n_terms = 2 if deconvolver == "mtmfs" else 1
    functions = np.stack(
        [
            subtract_response.cut_psf(psf, psf_shape, np.float32)
            for psf in image.POINT_SPREAD_FUNCTION.values[0, : 2 * n_terms - 1, 0]
        ]
    )
    # The squares of these numbers are the PSFs of the orders 0 and 2 at the peak.
    of_term = np.array([1.0, 0.02**0.5])[:n_terms]
    residual = image.SKY_RESIDUAL.values[0, :n_terms].copy()
    residual /= of_term[:, None, None, None]
    regions_xds = xr.Dataset(
        {
            "SQUARE_PIXELS": (("square", "l_m_limit"), squares),
            "REGION_OF_SQUARE": (("frequency", "square"), [np.arange(len(squares))]),
        }
    )
    mask = np.ones(residual.shape[1:], bool)
    subtract_response._N_DIRECT_PER_PIXEL = 0
    options = {"n_planes_at_once": n_planes_at_once}
    measured = largest_memory(
        lambda: by_regions.clean_terms_by_regions(
            deconvolver,
            regions_xds,
            lambda region: (functions.copy(), np.diag(of_term)),
            residual,
            mask,
            np.full(4, 60),
            np.full(4, 1e-3),
            params,
            threads,
            **options,
        )
    )
    return measured, clean_terms_by_regions_bytes(
        deconvolver,
        squares,
        psf_shape,
        residual.shape,
        dtype,
        params,
        threads,
        **options,
    )


@needs_peak
@pytest.mark.parametrize(
    "deconvolver, dtype, shape, n_side",
    [
        # The deconvolver needs the most memory, the FFTs of the response, the PSF.
        ("asp", "f4", (1000, 1080), 3),
        ("hogbom", "f8", (1000, 1080), 2),
        ("hogbom", "f8", (2000, 2160), 1),
    ],
)
def test_the_estimate_of_the_memory_is_an_upper_limit(
    deconvolver, dtype, shape, n_side
):
    """The estimate counts freed arrays that the C library can keep for the next ones, up to
    64 MB. On some computers it gives them back at once."""
    measured, estimate = in_a_new_process(
        _measured_and_estimated, deconvolver, dtype, shape, n_side
    )
    print(f"measured {measured / 1e6:.1f} MB, estimate {estimate / 1e6:.1f} MB")
    assert measured <= estimate <= 1.3 * measured + 64e6


@needs_peak
@pytest.mark.parametrize(
    "deconvolver, dtype, n_side, n_planes_at_once, scales",
    [
        ("mtmfs", "f4", 4, None, []),
        ("mtmfs", "f8", 3, 1, [0.0, 5.0, 15.0]),
        ("hogbom", "f4", 3, 2, []),
    ],
)
def test_the_estimate_for_taylor_terms_is_an_upper_limit(
    deconvolver, dtype, n_side, n_planes_at_once, scales
):
    measured, estimate = in_a_new_process(
        _terms_measured_and_estimated,
        deconvolver,
        dtype,
        n_side,
        n_planes_at_once,
        scales,
    )
    print(f"measured {measured / 1e6:.1f} MB, estimate {estimate / 1e6:.1f} MB")
    assert measured <= estimate <= 1.6 * measured


def test_the_statistics_of_whole_planes_can_need_more_than_a_small_region():
    squares = np.array([(0, 100, 0, 100), (0, 100, 100, 200)])
    shape, threads = (1, 1, 4, 1000, 1000), 4
    estimate = model_update_by_regions_bytes(
        "hogbom", squares, (200, 200), shape, np.float32, {}, threads
    )
    assert estimate > residual_statistics_bytes(shape, threads)
