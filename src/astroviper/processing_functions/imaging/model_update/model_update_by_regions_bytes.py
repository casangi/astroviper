"""The memory that a model update with the PSFs of the regions of an image takes."""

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
    prepared_psf_bytes,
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
        # malloc can still have the arrays of the window beside these, and those of the
        # statistics at the end of its clean: each thread that cleans a plane keeps its own.
        of_response = _response_bytes((last - first).max(axis=0), psf_shape, itemsize)
        of_response += residual_statistics_bytes(
            (1, 1, 1, *window.tolist()), processing_function_threads
        )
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


def clean_terms_by_regions_bytes(
    deconvolver,
    squares,
    psf_shape,
    residual_shape,
    dtype,
    deconvolve_params=None,
    processing_function_threads=1,
    *,
    n_planes_at_once: int | None = None,
    kernels: str | dict | None = None,
):
    """Largest memory that a clean of Taylor terms region by region takes above the arrays
    that it gets
    (:func:`~astroviper.processing_functions.imaging.model_update.model_update_by_regions.clean_terms_by_regions`),
    with the functions of one region, which it reads.

    Parameters
    ----------
    deconvolver : str
        One for Taylor terms, or one of pixels if there is one term.
    squares : numpy.ndarray, [n_square, 4]
        ``SQUARE_PIXELS`` of the regions.
    psf_shape : sequence of int, [2]
        Pixels of the functions of a region along ``l`` and ``m``.
    residual_shape : sequence of int, [4]
        Shape of the residual: ``(taylor_term, polarization, l, m)``.
    dtype : numpy.dtype or type
        Type of the residual.
    deconvolve_params : dict or None, optional
        As the model update takes them.
    processing_function_threads : int, optional
    n_planes_at_once : int or None, optional
        The most planes that a deconvolver of pixels cleans at the same time; ``None`` for as
        many as threads. One for Taylor terms cleans them one after the other.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    int
        Bytes, for a clean mask over the whole image.
    """
    n_terms, n_plane, *image_shape = residual_shape
    params = deconvolve_params or {}
    n_order = 2 * n_terms - 1
    itemsize = np.dtype(dtype).itemsize
    # The functions come in single precision.
    of_functions = 4 * n_order * int(np.prod(psf_shape))
    if DECONVOLVERS[deconvolver].model_basis != "taylor_terms":
        n_at_once = n_planes_at_once or processing_function_threads
        n_at_once = max(1, min(n_at_once, n_plane))
        return of_functions + n_at_once * model_update_by_regions_bytes(
            deconvolver,
            squares,
            psf_shape,
            (1, 1, 1, *image_shape),
            dtype,
            params,
            max(1, processing_function_threads // n_at_once),
            kernels=kernels,
        )
    first, last = squares[:, ::2], squares[:, 1::2]
    start, stop, _ = _limits_of_window(first, last, image_shape, False)
    in_mask = (stop - start).max(axis=0)
    window = DECONVOLVERS[deconvolver].window_size(in_mask, params)
    n_pixel = int(np.prod(window))
    # The functions as the deconvolver has prepared them stay from one plane to the next, and
    # their memory from one region to the next.
    of_prepared, of_clean = prepared_psf_bytes(
        deconvolver,
        (1, n_terms, 1, *window.tolist()),
        dtype,
        params,
        mask_box=in_mask.tolist(),
        processing_function_threads=processing_function_threads,
    )
    # The functions cut to the window. Then the residual of the window, its moments, the
    # components and the mask, with the clean and after it with the components of a square and
    # the FFTs of the response to them: malloc can still have the arrays of the window.
    of_cut_functions = n_order * itemsize * n_pixel
    of_window = (3 * n_terms * itemsize + 1) * n_pixel
    n_square = (last - first).max(axis=0)
    of_response = n_terms * itemsize * int(np.prod(n_square))
    # _psf_strips fits the transforms AND the conversion of a PSF into
    # four full spectra. The fallback converts only the part of a PSF
    # that reaches the image and holds it beside its own transforms.
    in_image = np.minimum(psf_shape, np.array(image_shape) + n_square - 1)
    of_response += max(
        _response_bytes(n_square, psf_shape, itemsize, convert_psf=False),
        _response_bytes(n_square, in_image, itemsize),
    )
    # malloc cannot put the arrays of a window into the place that a smaller one had: this took
    # up to 5 % more.
    of_plane = 1.1 * max(of_cut_functions, of_window + max(of_clean, of_response))
    return of_functions + of_prepared + int(of_plane)


def _response_bytes(n_square, psf_shape, itemsize, *, convert_psf=True):
    """The FFTs of the response to the components of a square: the spectrum of the PSF, and
    that of the components with a copy of it and the response. In double precision the PSF is
    one array more, because it comes in single precision."""
    n_pixel = n_square + np.array(psf_shape) - 1
    rows, columns = (fft.next_fast_len(int(n)) for n in n_pixel)
    of_psf = itemsize * int(np.prod(psf_shape)) if convert_psf and itemsize > 4 else 0
    return FIXED_BYTES + 4 * 2 * itemsize * rows * (columns // 2 + 1) + of_psf
