"""The Stokes planes that a gridder makes from one correlation after the other."""

import numpy as np
import pytest

from astroviper.processing_functions.imaging.utils.stokes_planes import (
    StokesPlanes,
    add_to_image,
    images_of_planes,
)


def _stokes(of):
    """The planes I, Q, U and V of images of the four correlations, ``{label: image}``."""
    if "RR" in of:
        i, v = of["RR"] + of["LL"], of["RR"] - of["LL"]
        q, u = of["RL"] + of["LR"], 1j * (of["LR"] - of["RL"])
    else:
        i, q = of["XX"] + of["YY"], of["XX"] - of["YY"]
        u, v = of["XY"] + of["YX"], 1j * (of["YX"] - of["XY"])
    return 0.5 * np.stack([i, q, u, v]).real


@pytest.mark.parametrize(
    "correlations",
    [["RR", "RL", "LR", "LL"], ["LL", "RL", "RR", "LR"], ["XX", "XY", "YX", "YY"]],
)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_each_correlation_over_its_weight_goes_into_two_stokes_planes(
    correlations, dtype
):
    """The numbers are exact in both precisions. The second channel has one image with a sum
    of weights of zero, which counts as it is, and one that the gridder leaves out."""
    rng = np.random.default_rng(3)
    parts = rng.integers(-1000, 1000, (2, 2, 4, 6, 5)).astype(float)
    parts[:, 1, 3] = 0.0
    images = parts[0] + 1j * parts[1]
    weight = np.array([4.0, 0.5, 2.0, 0.25, 8.0, 1.0, 0.0])
    planes = [
        (0, 0, 0),
        (0, 0, 1),
        (0, 0, 2),
        (0, 0, 3),
        (0, 1, 0),
        (0, 1, 1),
        (0, 1, 2),
    ]

    image = np.zeros((1, 2, 4, 6, 5), np.empty(0, dtype).real.dtype)
    grid = StokesPlanes(image, correlations, dtype)
    assert grid.shape == image.shape
    of_kernel = images_of_planes(grid, planes, weight)
    for of_plane, plane, factor in zip(of_kernel, planes, weight, strict=True):
        assert (of_plane.shape, of_plane.dtype) == ((6, 5), dtype)
        for rows in (slice(0, 4), slice(4, 6)):
            add_to_image(of_plane, rows, images[plane[1:]][rows] * (factor or 1.0))
    for channel in (0, 1):
        of = dict(zip(correlations, images[channel], strict=True))
        np.testing.assert_array_equal(image[0, channel], _stokes(of))
