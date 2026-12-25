"""Work on an image in blocks of its rows, in threads."""

from concurrent.futures import ThreadPoolExecutor

# Pixels of an image that one thread takes at a time: they fit into the cache of a core.
_BLOCK_PIXELS = 1 << 16


def for_row_blocks(function, shape, processing_function_threads=1):
    """Call a function with all rows of an image, some of them at a time, in threads.

    Parameters
    ----------
    function : callable
        Takes a slice of rows. Two calls at once must not write the same values.
    shape : tuple of int
        ``(n_row, n_column)`` of the image.
    processing_function_threads : int, optional
        Number of threads. A number below 1 gives one thread.

    Raises
    ------
    Exception
        The first error of ``function``.
    """
    n_rows = max(1, _BLOCK_PIXELS // shape[1])
    blocks = (slice(row, row + n_rows) for row in range(0, shape[0], n_rows))
    with ThreadPoolExecutor(max(1, processing_function_threads)) as pool:
        # The list raises the errors of the threads.
        list(pool.map(function, blocks))
