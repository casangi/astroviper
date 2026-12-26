"""Values between the pixels, of functions that are known everywhere."""

import numpy as np
import pytest

from astroviper.processing_functions.image_analysis.image_values_at import (
    image_derivatives_at,
    image_values_at,
    pixels_of_place,
)

CELL = 3e-6
# 8 pixels are fewer than the window of the splines.
L = -CELL * (np.arange(8) - 4)
M = CELL * (np.arange(40) - 20)


def test_a_polynomial_is_exact_everywhere():
    """Also beside the first and the last pixels, where the window is not centred."""
    rng = np.random.default_rng(2)
    coefficients = rng.normal(size=(2, 3, 6, 6))

    def values(l, m):  # noqa: E741
        x, y = l / (4 * CELL), m / (20 * CELL)
        powers = [np.power.outer(axis, np.arange(6)) for axis in (x, y)]
        return np.einsum("abij,...i,...j->...ab", coefficients, *powers)

    l, m = np.meshgrid(L, M, indexing="ij")
    images = np.moveaxis(values(l, m), (-2, -1), (0, 1))
    pixel = rng.uniform([-0.5, -0.5], [7.5, 39.5], (30, 2))
    pixel[:3] = [[0, 0], [7, 39], [7.49, -0.49]]
    places = np.array([L[0], M[0]]) + pixel * [-CELL, CELL]
    found = image_values_at(images, L, M, places)
    assert found.shape == (30, 2, 3) and found.dtype == np.float64
    np.testing.assert_allclose(found, values(*places.T), rtol=0, atol=1e-10)
    np.testing.assert_allclose(found[1], images[..., 7, 39], rtol=0, atol=1e-13)

    # In the image is what is at most half a pixel from the centre of a pixel.
    outside = np.array([[-0.6, 5], [3, 39.6], [7.4, 39.4], [90, -90]])
    found = image_values_at(images[0, 0], L, M, [L[0], M[0]] + outside * [-CELL, CELL])
    assert np.isnan(found).tolist() == [True, True, False, True]
    assert image_values_at(images, L, M, np.empty((0, 2))).shape == (0, 2, 3)


@pytest.mark.parametrize("width, error", [(3, 3e-3), (4, 3e-4), (5, 1e-4), (6, 1.3e-5)])
def test_a_gaussian_that_is_some_pixels_wide(width, error):
    """An elliptical beam at any place of a pixel, in single precision."""
    rng = np.random.default_rng(3)
    axis = CELL * np.arange(-20, 20)
    l, m = np.meshgrid(-axis, axis, indexing="ij")
    sigma = np.array([1.5, 1.0]) * width * CELL / np.sqrt(8 * np.log(2))

    def beam(l, m):  # noqa: E741
        x, y = 0.6 * l + 0.8 * m, 0.8 * l - 0.6 * m
        return np.exp(-0.5 * ((x / sigma[0]) ** 2 + (y / sigma[1]) ** 2))

    places = rng.uniform(-4, 4, (200, 2)) * CELL
    found = image_values_at(beam(l, m).astype(np.float32), -axis, axis, places)
    difference = np.abs(found - beam(*places.T))
    assert 0.1 * error < difference.max() < error


def test_the_derivatives_with_a_given_window():
    """They are those of the values with the same window, and the values are the sum over the
    pixels of this window."""
    rng = np.random.default_rng(4)
    image = rng.normal(size=(30, 40)).astype(np.float32)
    places = rng.uniform([9, 9], [20, 30], (25, 2))
    nearest = np.round(places).astype(int) + rng.integers(-1, 2, places.shape)
    found = image_derivatives_at(image, places, 2, nearest)
    assert found.shape == (25, 3, 3) and found.dtype == np.float64

    def at(step_l, step_m):
        steps = 1e-3 * np.array([step_l, step_m])
        return image_derivatives_at(image, places + steps, 0, nearest)[:, 0, 0]

    slope_l = (at(1, 0) - at(-1, 0)) / 2e-3
    slope_m = (at(0, 1) - at(0, -1)) / 2e-3
    both = (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) / 4e-6
    curvature_l = (at(1, 0) - 2 * at(0, 0) + at(-1, 0)) / 1e-6
    for (i, j), expected in (
        ((1, 0), slope_l),
        ((0, 1), slope_m),
        ((1, 1), both),
        ((2, 0), curvature_l),
    ):
        np.testing.assert_allclose(found[:, i, j], expected, rtol=0, atol=1e-4)

    first, of_l, of_m = pixels_of_place(places, nearest)
    np.testing.assert_array_equal(first, nearest - 8)
    for i, (row, column) in enumerate(first):
        window = image[row : row + 17, column : column + 17]
        value = np.sum(window * np.outer(of_l[i], of_m[i]))
        assert found[i, 0, 0] == pytest.approx(value, abs=1e-12)


def test_an_image_that_goes_on_with_zeros():
    rng = np.random.default_rng(6)
    image = 1.0 + rng.random((20, 24))
    places = rng.uniform([-12, -12], [32, 36], (300, 2))
    wide = np.pad(image, 30)
    expected = image_derivatives_at(wide, places + 30, 1)
    found = image_derivatives_at(image, places, 1, is_zero_outside=True)
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-13)
    assert 20 < np.count_nonzero(~found.any(axis=(1, 2))) < 200
    # By default the splines go on, but not farther than half a pixel.
    is_outside = np.any((places < -0.5) | (places > [19.5, 23.5]), axis=1)
    found = image_derivatives_at(image, places, 1)
    assert np.array_equal(is_outside, ~found.any(axis=(1, 2)))
