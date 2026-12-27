"""Work on an image in blocks of its rows, in threads."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

# Pixels of an image that one thread takes at a time: they fit into the cache of a core.
_BLOCK_PIXELS = 1 << 16


def for_row_blocks(function, shape, processing_function_threads=1, block_pixels=None):
    """Call a function with all rows of an image, some of them at a time, in threads.

    With one thread, or with at most two blocks, the calling thread runs the function: to
    start other threads takes about as long as a block.

    Parameters
    ----------
    function : callable
        Takes a slice of rows. Two calls at once must not write the same values.
    shape : tuple of int
        ``(n_row, n_column)`` of the image.
    processing_function_threads : int, optional
        Number of threads. A number below 1 gives one thread.
    block_pixels : int, optional
        Pixels of a block, by default 65536; it has at least one row. A function with many
        calls of NumPy for each block needs larger ones, because the threads run what is
        between them one at a time.

    Returns
    -------
    list
        What ``function`` returns for each block, in the order of the rows.

    Raises
    ------
    Exception
        The first error of ``function``.
    """
    if block_pixels is None:
        block_pixels = _BLOCK_PIXELS
    n_rows = max(1, block_pixels // shape[1])
    blocks = [slice(row, row + n_rows) for row in range(0, shape[0], n_rows)]
    if len(blocks) <= 2 or processing_function_threads <= 1:
        return [function(block) for block in blocks]
    with ThreadPoolExecutor(processing_function_threads) as pool:
        # The list raises the errors of the threads.
        return list(pool.map(function, blocks))


def copy_planes(to_planes, from_planes, processing_function_threads=1):
    """Copy image planes into others, ``[..., n_l, n_m]``, in threads. The system gives new
    memory page by page, so several threads fill it faster."""

    def copy(rows):
        to_planes[..., rows, :] = from_planes[..., rows, :]

    for_row_blocks(copy, to_planes.shape[-2:], processing_function_threads)


def copy_plane_into_zeros(to_plane, from_plane, processing_function_threads=1):
    """Copy the pixels of one plane into a plane of zeros, in rows with threads. Of a sky
    model with few pixels that are not 0 only these are written: the system gives the memory
    of ``numpy.zeros`` page by page, and only the pages that are written."""
    bits = from_plane.view(f"i{from_plane.itemsize}")  # -0.0 is not 0.

    def copy(rows):
        n_pixels = np.count_nonzero(bits[rows])
        if 16 * n_pixels > bits[rows].size:
            to_plane[rows] = from_plane[rows]
        elif n_pixels:
            pixels = np.flatnonzero(bits[rows])
            to_plane[rows].reshape(-1)[pixels] = from_plane[rows].reshape(-1)[pixels]

    for_row_blocks(copy, to_plane.shape, processing_function_threads)
