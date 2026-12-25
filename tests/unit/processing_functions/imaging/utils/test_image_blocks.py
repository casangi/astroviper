"""The pixels of an image in the plane of an FFT without shifts."""

import threading

import numpy as np
import pytest

from astroviper.processing_functions.imaging.normalization.fourier_transform import (
    ifft_uv_to_lm,
    remove_padding,
)
from astroviper.processing_functions.imaging.utils import image_blocks, row_blocks


@pytest.mark.parametrize("threads", [0, 1, 3])
@pytest.mark.parametrize("image_shape", [(12, 20), (13, 7), (1, 2), (16, 24)])
def test_the_blocks_have_every_pixel_once(monkeypatch, image_shape, threads):
    """With its place in the plane of the FFT, its sign there and its distance from the
    centre."""
    monkeypatch.setattr(row_blocks, "_BLOCK_PIXELS", 3 * image_shape[1])
    plane_shape = (16, 24)
    rng = np.random.default_rng(3)
    uv = rng.standard_normal(plane_shape) + 1j * rng.standard_normal(plane_shape)
    plane = ifft_uv_to_lm(uv, centred_image=False)
    x, y = (np.arange(n) - n // 2 for n in image_shape)
    sign = (-1.0) ** (x[:, None] + y)
    distances = np.hypot(
        *np.ogrid[: image_shape[0] // 2 + 1, : image_shape[1] // 2 + 1]
    )
    image, n_visits = np.zeros(image_shape, complex), np.zeros(image_shape, int)
    lock, names = threading.Lock(), set()

    def add(rows, columns):
        in_image, in_plane, distance = rows
        assert len(range(*in_image.indices(image_shape[0]))) <= 3
        for of_image, of_plane, column_distance in columns:
            image[in_image, of_image] += plane[in_plane, of_plane]
            n_visits[in_image, of_image] += 1
            np.testing.assert_array_equal(
                distances[distance, column_distance],
                np.hypot(x[in_image, None], y[of_image]),
            )
        with lock:
            names.add(threading.get_ident())

    image_blocks.for_blocks_of_image(add, image_shape, plane_shape, threads)
    np.testing.assert_array_equal(n_visits, 1)
    expected = remove_padding(ifft_uv_to_lm(uv), image_shape)
    np.testing.assert_allclose(sign * image, expected, rtol=0, atol=1e-16)
    assert threading.get_ident() not in names and len(names) <= max(1, threads)


def test_planes_are_cleared(monkeypatch):
    monkeypatch.setattr(row_blocks, "_BLOCK_PIXELS", 10)
    planes = np.ones((3, 7, 5), np.complex64)
    image_blocks.clear_planes(planes[1:], 2)
    assert (planes[0] == 1).all() and not planes[1:].any()
