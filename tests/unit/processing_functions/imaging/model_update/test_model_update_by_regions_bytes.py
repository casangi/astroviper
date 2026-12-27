"""The memory of a model update region by region: the estimate against the measured peak."""

from importlib import import_module
from itertools import pairwise

import numpy as np
import pytest

from astroviper.processing_functions.image_analysis.image_statistics import (
    residual_statistics_bytes,
)
from astroviper.processing_functions.imaging.imaging_setup import (
    make_region_point_spread_functions as region_psfs,
)
from astroviper.processing_functions.imaging.model_update.deconvolve import (
    deconvolve,
    n_planes_copied,
)
from astroviper.processing_functions.imaging.model_update.model_update_by_regions_bytes import (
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


def _measured_and_estimated(deconvolver, dtype, shape, n_side):
    """The largest memory of a model update of ``shape`` pixels with ``n_side`` x
    ``n_side`` regions, and the estimate, in bytes."""
    threads = 4
    image, params, _ = image_and_params(deconvolver, shape, dtype=dtype)
    edges = [np.linspace(0, n, n_side + 1).round().astype(int) for n in shape]
    squares = np.array(
        [
            (*rows, *columns)
            for rows in pairwise(edges[0])
            for columns in pairwise(edges[1])
        ]
    )
    # For a clean beam of 10 pixels.
    psf_shape = 2 * region_psfs._half_window(squares, 10.0)
    psf = subtract_response.cut_psf(
        image.POINT_SPREAD_FUNCTION.values[0, 0, 0], psf_shape
    )
    region_psf_xds = _region_psfs(len(squares) * [psf], squares)
    image = image.drop_vars("POINT_SPREAD_FUNCTION").assign(
        POINT_SPREAD_FUNCTION=image.SKY_RESIDUAL
    )
    params |= {
        "max_iter": 60,
        "threshold": 1e-3,
        "region_psf_xds": region_psf_xds,
        "keep_residual": True,
    }
    # The response to the components comes from FFTs, however few they are.
    subtract_response._N_DIRECT_PER_PIXEL = 0
    measured = largest_memory(
        lambda: deconvolve(image, deconvolver, params, threads, input_checked=True)
    )
    residual = image.SKY_RESIDUAL
    copied = residual[:, :, : n_planes_copied(residual.shape[2], shape)].nbytes
    return measured, copied + model_update_by_regions_bytes(
        deconvolver, squares, psf_shape, residual.shape, dtype, params, threads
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


def test_the_statistics_of_a_plane_can_need_more_than_a_small_region():
    squares = np.array([(0, 100, 0, 100), (0, 100, 100, 200)])
    shape, threads = (1, 1, 4, 1000, 1000), 4
    estimate = model_update_by_regions_bytes(
        "hogbom", squares, (200, 200), shape, np.float32, {}, threads
    )
    of_statistics = residual_statistics_bytes(shape, threads)
    # The four planes are small, so they are cleaned together.
    assert estimate > of_statistics
