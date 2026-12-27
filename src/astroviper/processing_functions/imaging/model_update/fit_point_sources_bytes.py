"""The memory that the fit of the point sources between the pixels takes."""

import numpy as np

from astroviper.processing_functions.image_analysis.image_statistics import (
    SCAN_BLOCK_ELEMENTS,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_bytes import (
    FIXED_BYTES,
)
from astroviper.processing_functions.imaging.model_update.fit_point_sources import (
    _N_COLUMN,
    _N_ROW,
)

# The pixels around a source between the pixels that its response needs.
_MARGIN = 16


def fit_point_sources_bytes(
    image_shape, max_point_sources, dtype, processing_function_threads=1
):
    """Largest memory that the fit takes above the arrays that it gets
    (:func:`~astroviper.processing_functions.imaging.model_update.fit_point_sources.fit_point_sources`).
    The deconvolver starts after it, so the larger one of the two counts.

    Parameters
    ----------
    image_shape : sequence of int, [2]
        Pixels of the image along ``l`` and ``m``.
    max_point_sources : int
        Length of the list.
    dtype : numpy.dtype or type
        Type of the image.
    processing_function_threads : int, optional

    Returns
    -------
    int
        Bytes. The steps of the fit follow each other, but malloc can keep the arrays of one
        for the next one, so all of them count.
    """
    n_l, n_m = image_shape
    # The PSF of each source at the places of the others with its two derivatives, the matrix
    # of the equations, and the copy that LAPACK makes of it.
    of_equations = 3 * 9 * 8 * max_point_sources**2
    # The part of the PSF that a thread moves by a part of a pixel, before and after the
    # convolution along each axis, and the products with the flux: six arrays at once.
    n_thread = min(max(1, processing_function_threads), -(-n_l // _N_ROW))
    n_pixel = (_N_ROW + _MARGIN) * (min(n_m, _N_COLUMN) + _MARGIN)
    of_threads = 6 * n_thread * n_pixel * np.dtype(dtype).itemsize
    # The search for peaks has their indices and values, and those of a neighbour: 60 bytes
    # for each pixel of a block, if all of them are above the level.
    of_search = 60 * SCAN_BLOCK_ELEMENTS
    return FIXED_BYTES + of_equations + of_threads + of_search
