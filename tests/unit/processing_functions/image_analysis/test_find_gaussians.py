"""Tests of the search for Gaussian sources in an image plane."""

import numpy as np
import pytest

from astroviper.processing_functions.image_analysis.find_gaussians import (
    find_gaussians,
)
from astroviper.processing_functions.image_analysis.gaussian_math import gaussian_2d
from tests.utils.traced_memory import traced_memory


def _plane(
    shape: tuple[int, int], sources: list[tuple], noise: float = 0.0, seed: int = 1
) -> np.ndarray:
    """Sources ``(amplitude, column, row, sigma_major, sigma_minor, theta)`` and noise."""
    rows, columns = np.arange(shape[0])[:, None], np.arange(shape[1])
    plane = np.random.default_rng(seed).normal(0.0, noise, shape)
    for source in sources:
        plane += gaussian_2d(columns, rows, *source)
    return plane


@pytest.mark.parametrize("sigma", [1.0, 3.0, 9.0, 30.0])
def test_one_source_is_measured(sigma: float) -> None:
    """Position, widths and angle do not depend on the size of the blocks."""
    source = (2.0, 210.3, 145.6, sigma, 0.8 * sigma, 0.6)
    (found,) = find_gaussians(_plane((300, 400), [source]), 1)
    np.testing.assert_allclose(found[[0, 3, 4]], np.array(source)[[0, 3, 4]], rtol=0.02)
    np.testing.assert_allclose(found[1:3], source[1:3], atol=0.02 * sigma)
    np.testing.assert_allclose(found[5], source[5], atol=0.05)


def test_sources_are_subtracted_and_sorted() -> None:
    """The faint wide source is found first, and the brightest is the first row."""
    sources = [
        (1.0, 60.0, 40.0, 2.0, 1.5, 0.3),
        (0.5, 130.0, 90.0, 12.0, 8.0, -0.7),
        (0.02, 62.0, 100.0, 3.0, 2.0, 1.0),
    ]
    plane = _plane((150, 200), sources)
    found = find_gaussians(plane, 3)
    np.testing.assert_allclose(found[:, :3], np.array(sources)[:, :3], rtol=0.05)
    assert np.abs(plane).max() < 0.02


def test_source_below_the_noise_of_a_pixel() -> None:
    """Blocks of pixels show a wide source that no pixel shows."""
    source = (1.0, 130.0, 70.0, 12.0, 9.0, 0.5)
    for seed in range(10):
        (found,) = find_gaussians(_plane((160, 200), [source], 1.0, seed), 1)
        assert np.hypot(found[1] - 130.0, found[2] - 70.0) < 5.0
        assert 5.0 < found[3] < 25.0


def test_pixels_that_are_not_finite_are_not_used() -> None:
    source = (1.0, 60.0, 50.0, 8.0, 5.0, 0.4)
    plane = _plane((100, 120), [source])
    unused = np.random.default_rng(2).random(plane.shape) > 0.7
    plane[unused] = np.nan
    (found,) = find_gaussians(plane, 1)
    np.testing.assert_allclose(found[:5], source[:5], rtol=0.05)
    np.testing.assert_allclose(found[5], source[5], atol=0.05)
    assert np.all(plane[unused] == 0.0)
    assert np.abs(plane).max() < 0.05


def test_only_the_top_of_a_source() -> None:
    """The background is the median of the used pixels, so half of them are negative."""
    for column in np.arange(40.0, 56.0):
        plane = _plane((100, 100), [(1.0, column, 47.0, 8.0, 3.0, -0.8)])
        plane[plane < 0.2] = np.nan
        plane -= np.nanmedian(plane)
        (found,) = find_gaussians(plane, 1)
        np.testing.assert_allclose(found[1:3], (column, 47.0), atol=0.5)
        np.testing.assert_allclose(found[5], -0.8, atol=0.1)


@pytest.mark.parametrize("column", [128.0, 132.0, 136.0])
def test_source_at_the_edge(column: float) -> None:
    """The center of the last block of 32 or 64 pixels is outside the plane."""
    source = (1.0, column, 50.0, 10.0, 8.0, 0.4)
    (found,) = find_gaussians(_plane((80, 140), [source], 0.01), 1)
    assert np.hypot(found[1] - column, found[2] - 50.0) < 0.5 * 10.0


@pytest.mark.parametrize("shape", [(1, 1), (1, 40), (40, 1), (3, 5), (33, 17)])
@pytest.mark.parametrize("value", [0.0, 1.0, -1.0])
def test_plane_without_a_source(shape: tuple[int, int], value: float) -> None:
    """The start values are usable: finite, in the plane and with positive widths."""
    found = find_gaussians(np.full(shape, value), 2)
    assert np.isfinite(found).all()
    assert (found[:, 0] >= 0.0).all()
    assert ((found[:, 1] >= 0) & (found[:, 1] <= shape[1] - 1)).all()
    assert ((found[:, 2] >= 0) & (found[:, 2] <= shape[0] - 1)).all()
    assert (found[:, 3:5] > 0.0).all()


@pytest.mark.parametrize("sigma", [3.0, 120.0])
def test_memory(sigma: float) -> None:
    """The blocks and one subtracted source take less than two planes."""
    plane = _plane((600, 620), [(1.0, 300.0, 280.0, sigma, 0.6 * sigma, 0.3)], 0.01)
    peak, held = traced_memory(lambda: find_gaussians(plane, 2))
    assert peak < 2.0 * plane.nbytes
    assert held < 0.01 * plane.nbytes
