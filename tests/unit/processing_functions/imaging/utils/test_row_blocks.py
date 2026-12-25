import threading

import numpy as np
import pytest

from astroviper.processing_functions.imaging.utils import row_blocks
from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks


@pytest.mark.parametrize("threads, block_pixels", [(0, 7), (1, 30), (3, 1), (2, 1000)])
def test_each_row_is_there_once(monkeypatch, threads, block_pixels):
    monkeypatch.setattr(row_blocks, "_BLOCK_PIXELS", block_pixels)
    image, names = np.zeros((11, 5)), set()

    def add_one(rows):
        names.add(threading.current_thread().name)
        assert image[rows].size <= max(block_pixels, 5)
        image[rows] += 1.0

    for_row_blocks(add_one, image.shape, threads)
    np.testing.assert_array_equal(image, 1.0)
    assert len(names) <= max(threads, 1)


def test_the_error_of_a_block_is_raised():
    def refuse(rows):
        raise ValueError(f"row {rows.start}")

    with pytest.raises(ValueError, match="row 0"):
        for_row_blocks(refuse, (4, 5), 2)
