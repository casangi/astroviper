"""The Zernike basis of the aperture models and its Fourier transform."""

import numpy as np
import pytest

from astroviper.processing_functions.antenna_beams.zernike_polynomials import (
    zernike_orders,
    zernike_transform,
)
from tests.unit.processing_functions.simulation.exact_interferometer import (
    aperture_transform,
    disc_points,
    zernike_polynomial,
)


def test_orders_follow_the_osa_index():
    expected = [(n, m) for n in range(60) for m in range(-n, n + 1, 2)]
    orders = np.stack(zernike_orders(np.arange(len(expected))), axis=-1)
    np.testing.assert_array_equal(orders, expected)
    with pytest.raises(ValueError, match="must not be negative"):
        zernike_orders([0, -1])


def test_transform_is_the_integral_over_the_disc():
    """All terms to radial order 12 against a numerical integral of the polynomials."""
    index = np.arange(91)
    points = disc_points()
    polynomials = np.stack([zernike_polynomial(j, *points[:2]) for j in index])
    k_x, k_y = np.random.default_rng(362).uniform(-12, 12, (2, 25))
    np.testing.assert_allclose(
        zernike_transform(index, k_x, k_y),
        [
            aperture_transform(polynomials, points, x, y)
            for x, y in zip(k_x, k_y, strict=True)
        ],
        rtol=0,
        atol=1e-12,
    )


def test_transform_on_the_axis():
    """Only the first term has a mean, the area of the disc, and it is continuous there."""
    index = np.arange(91)
    on_axis = zernike_transform(index, 0.0, 0.0)
    np.testing.assert_array_equal(on_axis[1:], 0.0)
    np.testing.assert_allclose(on_axis[0], np.pi, rtol=1e-15)
    np.testing.assert_allclose(zernike_transform(index, 1e-9, 0.0), on_axis, atol=1e-8)
