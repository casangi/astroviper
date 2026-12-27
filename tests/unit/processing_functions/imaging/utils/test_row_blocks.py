import threading

import numpy as np
import pytest

from astroviper.processing_functions.imaging.utils import row_blocks
from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks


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
