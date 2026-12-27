"""The memory that a model update with the PSFs of the regions of a mosaic takes."""

import numpy as np

from astroviper.processing_functions import fft
from astroviper.processing_functions.image_analysis.image_statistics import (
    residual_statistics_bytes,
)
from astroviper.processing_functions.imaging.model_update.deconvolve import (
    n_planes_copied,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_bytes import (
    FIXED_BYTES,
    deconvolver_bytes,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)
from astroviper.processing_functions.imaging.model_update.model_update_by_regions import (
    _limits_of_window,
)


def model_update_by_regions_bytes(
    deconvolver,
    squares,
    psf_shape,
    residual_shape,
    dtype,
    deconvolve_params=None,
    processing_function_threads=1,
    *,
    kernels: str | dict | None = None,
):
    """Largest memory that a model update region by region takes above the arrays that it
    gets
    (:func:`~astroviper.processing_functions.imaging.model_update.model_update_by_regions.model_update_by_regions`),
    with the statistics of the residual after it. A copy of the residual on which it works
    (``keep_residual``) is not a part of it. An application needs it for the number of its
    tasks.

    Parameters
    ----------
    deconvolver : str
        Name of a deconvolver of pixels.
    squares : numpy.ndarray, [n_square, 4]
        ``SQUARE_PIXELS`` of the PSFs of the regions.
    psf_shape : sequence of int, [2]
        Pixels of the window of a PSF along ``l`` and ``m``.
    residual_shape : sequence of int, [5]
        Shape of the residual: ``(time, frequency, polarization, l, m)``.
    dtype : numpy.dtype or type
        Type of the image.
    deconvolve_params : dict or None, optional
        As the model update takes them.
    processing_function_threads : int, optional
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    int
        Bytes, for a clean mask over the whole image.
    """
    has_double_size_psf = DECONVOLVERS[deconvolver].subtracts_double_size_psf
    itemsize = np.dtype(dtype).itemsize
    first, last = squares[:, ::2], squares[:, 1::2]
    image_shape = residual_shape[-2:]
    in_mask = window = np.array(image_shape)
    of_window = of_response = 0
    if len(squares) > 1:
        start, stop, border = _limits_of_window(
            first, last, image_shape, not has_double_size_psf
        )
        in_mask = (stop - start).max(axis=0)
        window = (stop - start + 2 * border).max(axis=0)
        # The residual, the components and the mask.
        of_window = (2 * itemsize + 1) * int(np.prod(window))
        # The FFTs of the response to the components of a square: the spectrum of the PSF,
        # and that of the components with a copy of it and the response. A PSF in double
        # precision is one array more. malloc can still have the arrays of the window.
        n_response = (last - first).max(axis=0) + psf_shape - 1
        rows, columns = (fft.next_fast_len(int(n)) for n in n_response)
        of_response = FIXED_BYTES + 4 * 2 * itemsize * rows * (columns // 2 + 1)
        if itemsize > 4:
            of_response += itemsize * int(np.prod(psf_shape))
    of_psf = itemsize * int(np.prod((2 if has_double_size_psf else 1) * window))
    of_deconvolver = deconvolver_bytes(
        deconvolver,
        (1, 1, 1, *window.tolist()),
        dtype,
        # A window that diverged is cleaned with a history, never on the graphics card.
        {**(deconvolve_params or {}), "record_iteration_history": True},
        mask_box=in_mask.tolist(),
        processing_function_threads=processing_function_threads,
        kernels=kernels,
    )
    # At the end the statistics of the planes that were cleaned together.
    cleaned = 1, 1, n_planes_copied(residual_shape[2], image_shape), *image_shape
    of_statistics = residual_statistics_bytes(cleaned, processing_function_threads)
    return max(
        of_window + of_psf + max(of_deconvolver, of_response),
        FIXED_BYTES + of_statistics,
    )
