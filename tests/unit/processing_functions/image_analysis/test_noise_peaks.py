"""The limit for the peaks of the noise, against noise with the correlation of a beam."""

import numpy as np
import pytest

from astroviper.processing_functions.image_analysis.noise_peaks import (
    LEAST_LIMIT,
    expected_noise_peaks,
    limit_of_noise,
    typical_noise_of_a_block,
)


def _noise(rng, size, beam_width, n_images):
    """Pairs of images of Gaussian noise with an rms of 1 as the two parts of complex ones.
    The transform of its power spectrum, a Gaussian, is a beam of ``beam_width`` pixels."""
    frequency = np.fft.fftfreq(size)
    radius = np.hypot(frequency[:, None], frequency)
    amplitude = np.exp(-((np.pi * beam_width * radius) ** 2) / (8 * np.log(2)))
    amplitude /= np.sqrt(np.mean(amplitude**2))
    for _ in range(n_images):
        white = rng.normal(size=(2, size, size))
        yield np.fft.ifft2(np.fft.fft2(white[0] + 1j * white[1]) * amplitude)


@pytest.mark.parametrize("beam_width, n_images", [(12, 24), (6, 8), (2.5, 4)])
def test_expected_noise_peaks_against_images_of_noise(beam_width, n_images):
    """The number of the maxima above a multiple of the noise: right for a wide beam, and
    never too small for one of few pixels, whose maxima lie between the pixels."""
    from scipy.ndimage import maximum_filter

    size, limit = 512, 3.3
    counted = np.zeros(2)
    for noise in _noise(np.random.default_rng(8), size, beam_width, n_images):
        planes = [np.abs(noise.real), np.abs(noise.imag)], [np.abs(noise)]
        for kind, values in enumerate(planes):
            for value in values:
                is_peak = value == maximum_filter(value, 3, mode="wrap")
                counted[kind] += np.count_nonzero(is_peak & (value > limit))
    n_pixels = np.full(n_images, size**2)
    expected = [
        2 * expected_noise_peaks(limit, n_pixels, beam_width),
        expected_noise_peaks(limit, n_pixels, beam_width, is_length=True),
    ]
    ratio, error = expected / counted, 3 / np.sqrt(counted)
    assert np.all(error < 0.12)
    # A maximum is on average a sixth of a pixel squared away from the next pixel.
    lost = np.exp(limit**2 * 4 * np.log(2) / (6 * beam_width**2))
    assert np.all(ratio > 1 - error) and np.all(ratio < min(lost, 1.6) + error)


def test_limit_of_noise_has_its_chance():
    """In 200 cubes of 4 planes the part 1 - exp(-n) has a value above a limit with n
    expected places."""
    n_cubes, n_planes, size, beam_width = 200, 4, 64, 5
    noise = _noise(np.random.default_rng(4), size, beam_width, n_cubes * n_planes // 2)
    planes = np.array([part for pair in noise for part in (pair.real, pair.imag)])
    largest = np.abs(planes).reshape(n_cubes, -1).max(axis=1)
    n_pixels = np.full(n_planes, size**2)
    chance = -np.expm1(-expected_noise_peaks(4.0, n_pixels, beam_width))
    error = 3 * np.sqrt(chance * (1 - chance) / n_cubes)
    assert error < 0.12
    assert np.mean(largest > 4.0) == pytest.approx(chance, abs=error + 0.03)
    # The limit of more planes is above the least one.
    for chance in (0.01, 0.1):
        times_noise = limit_of_noise(100 * n_pixels, beam_width, chance=chance)
        assert times_noise > LEAST_LIMIT
        found = expected_noise_peaks(times_noise, 100 * n_pixels, beam_width)
        assert found == pytest.approx(chance, rel=1e-3)


def test_limit_of_noise_of_planes_with_other_beams():
    """Each plane counts with its own beam, one without a beam with its pixels, and a small
    image has the least limit."""
    n_pixels, beam_width = np.array([4e6, 1e6, 3e5]), np.array([5.0, 12.0, np.nan])
    level = np.array([5.5, 6.0])
    one_by_one = [
        expected_noise_peaks(level, *plane)
        for plane in zip(n_pixels, beam_width, strict=True)
    ]
    expected = expected_noise_peaks(level, n_pixels, beam_width)
    np.testing.assert_allclose(expected, np.sum(one_by_one, axis=0))
    # One of 1,744,278 numbers is farther than 5 standard deviations from the mean.
    without_beam = expected_noise_peaks(5.0, 1744278, np.nan)
    assert without_beam == pytest.approx(1.0, rel=1e-6)
    assert limit_of_noise(100, 5.0) == LEAST_LIMIT
    # The length of a vector of two planes is larger than the value of one of them.
    limits = [limit_of_noise(n_pixels, beam_width, is_length=x) for x in (False, True)]
    assert LEAST_LIMIT < limits[0] < limits[1] < limits[0] + 0.5


@pytest.mark.parametrize("beam_width", [4, 10])
def test_typical_noise_of_a_block_against_images_of_noise(beam_width):
    """The largest value of a pixel, of a block and of a block in several planes."""
    noise = _noise(np.random.default_rng(2), 512, beam_width, 2)
    planes = np.abs([part for pair in noise for part in (pair.real, pair.imag)])
    for block in (1, 8, 20):
        n = 512 // block * block
        blocks = planes[:, :n, :n].reshape(4, n // block, block, -1, block)
        of_blocks = blocks.max(axis=(2, 4))
        for n_planes, values in ((1, of_blocks), (4, of_blocks.max(axis=0))):
            typical = typical_noise_of_a_block(block, beam_width, n_planes)
            assert typical == pytest.approx(np.median(values), rel=0.07)
    # The largest of n values without a beam is below u with the chance erf(u / sqrt 2)^n.
    assert typical_noise_of_a_block(1, np.nan) == pytest.approx(0.67449, abs=1e-5)
    assert typical_noise_of_a_block(2, np.nan, 5) == pytest.approx(2.11, abs=0.01)
