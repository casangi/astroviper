"""The memory of a model update region by region: the estimate against the measured peak."""

from itertools import pairwise

import numpy as np
import pytest

from astroviper.processing_functions.imaging.model_update import (
    model_update_by_regions as by_regions,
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


def _measured_and_estimated(deconvolver, dtype, n_side):
    """The largest memory of a model update of 1000 x 1080 pixels with ``n_side`` x
    ``n_side`` regions, and the estimate, in bytes."""
    shape, threads = (1000, 1080), 4
    image, params, _ = image_and_params(deconvolver, shape, dtype=dtype)
    edges = [np.linspace(0, n, n_side + 1).round().astype(int) for n in shape]
    squares = np.array(
        [
            (*rows, *columns)
            for rows in pairwise(edges[0])
            for columns in pairwise(edges[1])
        ]
    )
    # The window of the PSF of a region: 4 regions wide, or twice the image.
    psf_shape = [
        min(4 * np.diff(of_axis).max(), 2 * n)
        for of_axis, n in zip(edges, shape, strict=True)
    ]
    psf = by_regions.cut_psf(image.POINT_SPREAD_FUNCTION.values[0, 0, 0], psf_shape)
    region_psf_xds = _region_psfs(len(squares) * [psf], squares)
    cubes = [image[name].values for name in ("SKY_RESIDUAL", "SKY_MODEL", "MASK")]
    planes = cubes[0].shape[:3]
    params |= {"scan_border": 0}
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
    # With so many components their response comes from FFTs.
    assert np.count_nonzero(cubes[1]) > by_regions._LARGEST_N_DIRECT
    return measured, model_update_by_regions_bytes(
        deconvolver, squares, psf_shape, shape, dtype, params, threads
    )


@needs_peak
@pytest.mark.parametrize(
    "deconvolver, dtype, n_side",
    [
        # The deconvolver needs the most memory, the FFTs of the response, the PSF.
        ("asp", "f4", 3),
        ("hogbom", "f8", 2),
        ("hogbom", "f8", 1),
    ],
)
def test_the_estimate_of_the_memory_is_an_upper_limit(deconvolver, dtype, n_side):
    measured, estimate = in_a_new_process(
        _measured_and_estimated, deconvolver, dtype, n_side
    )
    print(f"measured {measured / 1e6:.1f} MB, estimate {estimate / 1e6:.1f} MB")
    assert measured <= estimate <= 1.6 * measured
