"""Unit tests for :func:`next_fft_friendly_size` and :func:`beam_grid_size`."""

import numpy as np

from astroviper.processing_functions.imaging.utils.fft_sizing import (
    beam_grid_size,
    next_fft_friendly_size,
)
from tests.unit.processing_functions.imaging.mosaic_test_data import make_image


def _is_five_smooth(n):
    for p in (2, 3, 5):
        while n % p == 0:
            n //= p
    return n == 1


def _brute_next_five_smooth(target, even=False):
    n = target
    while True:
        if _is_five_smooth(n) and (not even or n % 2 == 0):
            return n
        n += 1


class TestNextFftFriendlySize:
    def test_known_values(self):
        assert next_fft_friendly_size(9830) == 10000  # 2*5*983 -> 2**4 * 5**4
        assert next_fft_friendly_size(13500) == 13500  # 2**2 * 3**3 * 5**3
        assert next_fft_friendly_size(9600) == 9600  # 2**7 * 3 * 5**2
        assert next_fft_friendly_size(8192) == 8192  # 2**13
        assert next_fft_friendly_size(1) == 1
        assert next_fft_friendly_size(7) == 8

    def test_result_is_five_smooth_and_ge_target(self):
        for t in [1, 2, 7, 100, 251, 999, 1000, 1024, 4096, 9830, 11251, 13501]:
            r = next_fft_friendly_size(t)
            assert r >= t
            assert _is_five_smooth(r), f"{r} (for {t}) is not 5-smooth"

    def test_minimality_matches_brute_force(self):
        for t in range(1, 2000):
            assert next_fft_friendly_size(t) == _brute_next_five_smooth(t), t

    def test_even_option(self):
        for t in [1, 7, 9, 25, 81, 1001, 9831, 12345]:
            r = next_fft_friendly_size(t, even=True)
            assert r >= t
            assert r % 2 == 0
            assert _is_five_smooth(r)
            assert r == _brute_next_five_smooth(t, even=True), t

    def test_already_friendly_is_unchanged(self):
        for n in (2, 3, 5, 6, 10, 16, 1000, 1024, 12000, 13500):
            assert next_fft_friendly_size(n) == n

    def test_targets_below_one_and_floats(self):
        """fft_sizing keeps its answers where scipy's next_fast_len differs: a
        target below 1 gives 1 (next_fast_len gives 0 for 0 and refuses a negative
        target), odd also with even=True, as before; a float target is truncated
        (next_fast_len refuses floats)."""
        for target in (0, -1, -7, 0.4):
            assert next_fft_friendly_size(target) == 1
            assert next_fft_friendly_size(target, even=True) == 1
        assert next_fft_friendly_size(9830.9) == 10000
        assert next_fft_friendly_size(1001.5, even=True) == 1024


def test_no_copy_of_a_beam_reaches_the_image():
    """And with the next smaller size one does. The image is a window beside l = m = 0."""
    n_pixels, cell, radius = np.array([40, 26]), 1e-3, 0.017
    center = np.array([0.03, -0.01])
    img_xds = make_image([1.0, 0.7], *n_pixels, cell, center=center)
    # Two pointings that reach it, and two that do not: one of them beyond a corner.
    offset = np.array([[0.036, 0.0], [-0.03, -0.022], [0.036, 0.029], [0.0, -0.3]])

    def copies_are_outside(n, axis):
        distance = np.abs(offset[:2, axis]) + radius + n_pixels[axis] * cell / 2
        return np.all(distance <= n * cell)

    size = beam_grid_size(img_xds, (center + offset).reshape(2, 2, 2), radius)
    for axis, n in enumerate(size):
        assert copies_are_outside(n, axis) and n % 2 == 0
        smaller = [k for k in range(2, n, 2) if next_fft_friendly_size(k) == k]
        assert not copies_are_outside(smaller[-1], axis)
    # A grid is never smaller than the image.
    assert beam_grid_size(img_xds, center + [[0.0, 0.0]], 1e-4) == (40, 30)
