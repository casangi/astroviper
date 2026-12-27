import threading

import numpy as np
import pytest

from astroviper.processing_functions.imaging.utils import row_blocks
from astroviper.processing_functions.imaging.utils.row_blocks import (
    copy_plane_into_zeros,
    for_row_blocks,
)


# The threads, the pixels of a block by default and for this call, and the number of blocks of
# an image of 11 x 5 pixels.
@pytest.mark.parametrize(
    "threads, by_default, block_pixels, n_block",
    [
        (0, 7, None, 11),
        (1, 20, None, 3),
        (3, 1, None, 11),
        (2, 20, None, 3),
        (2, 30, None, 2),
        (2, 1000, None, 1),
        (2, 1000, 20, 3),
        (2, 1, 30, 2),
    ],
)
def test_each_row_is_there_once(
    monkeypatch, threads, by_default, block_pixels, n_block
):
    """Other threads run the function only if there are three blocks or more. The results
    are in the order of the rows."""
    monkeypatch.setattr(row_blocks, "_BLOCK_PIXELS", by_default)
    image, of_blocks = np.zeros((11, 5)), []

    def add_one(rows):
        of_blocks.append(threading.get_ident())
        image[rows] += 1.0
        return rows.start

    first_rows = for_row_blocks(add_one, image.shape, threads, block_pixels)
    np.testing.assert_array_equal(image, 1.0)
    assert first_rows == sorted(set(first_rows))
    assert len(of_blocks) == n_block and len(set(of_blocks)) <= max(threads, 1)
    in_other_threads = threads > 1 and n_block > 2
    assert (threading.get_ident() not in of_blocks) == in_other_threads


@pytest.mark.parametrize("n_row", [2, 4])
def test_the_error_of_a_block_is_raised(n_row):
    """From the calling thread, and from another one."""

    def refuse(rows):
        raise ValueError(f"row {rows.start}")

    with pytest.raises(ValueError, match="row 0"):
        for_row_blocks(refuse, (n_row, 5), 2, block_pixels=5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, bool])
@pytest.mark.parametrize("threads", [1, 3])
def test_a_plane_copied_into_zeros_has_the_same_bits(dtype, threads, monkeypatch):
    """Rows without a value, with a few and with many of them, -0.0 and NaN."""
    monkeypatch.setattr(row_blocks, "_BLOCK_PIXELS", 5 * 40)
    rng = np.random.default_rng(4)
    plane = rng.normal(size=(60, 40))
    plane[rng.random(plane.shape) > np.repeat([0.0, 0.02, 0.5, 1.0], 15)[:, None]] = 0
    plane[20, 3], plane[21, 7] = -0.0, np.nan
    plane = plane.astype(dtype)
    copied = np.zeros_like(plane)
    copy_plane_into_zeros(copied, plane, threads)
    assert copied.tobytes() == plane.tobytes()


def test_only_the_values_of_a_sparse_plane_are_written():
    """A plane that is not zero before shows where nothing was written."""
    plane, target = np.zeros((300, 400), np.float32), np.ones((300, 400), np.float32)
    plane[[2, 299], [5, 399]] = 3.0
    copy_plane_into_zeros(target, plane)
    np.testing.assert_array_equal(target, np.where(plane == 0, 1, plane))
