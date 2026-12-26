"""The response of a residual image to a change of the sky model."""

import numpy as np

from astroviper.processing_functions import fft

# For more components FFTs are faster than to subtract the PSF at each of them.
_LARGEST_N_DIRECT = 4


def slices(first, last):
    """The pixels from ``first`` up to ``last``, along ``l`` and ``m``."""
    return tuple(slice(start, stop) for start, stop in zip(first, last, strict=True))


def cut_psf(psf, shape, dtype=None):
    """A copy of a PSF with another number of pixels.

    Parameters
    ----------
    psf : numpy.ndarray, [l, m]
        With its peak at the pixel ``n // 2`` of each axis.
    shape : sequence of int
    dtype : numpy.dtype, optional
        That of the copy; default: that of ``psf``.

    Returns
    -------
    numpy.ndarray, shape
        Its peak is at ``n // 2`` again. It is 0 beyond the end of ``psf``.
    """
    n_psf, shape = np.array(psf.shape), np.array(shape)
    before = np.minimum(n_psf // 2, shape // 2)
    behind = np.minimum(n_psf - n_psf // 2, shape - shape // 2)
    cut = np.zeros(shape, psf.dtype if dtype is None else dtype)
    cut[slices(shape // 2 - before, shape // 2 + behind)] = psf[
        slices(n_psf // 2 - before, n_psf // 2 + behind)
    ]
    return cut


def subtract_response(
    residual,
    components,
    first,
    psfs,
    processing_function_threads=1,
    fft_backend="scipy",
):
    """Subtract the PSF at each component of some planes.

    Parameters
    ----------
    residual : numpy.ndarray, [plane, l, m]
        Jy per beam. Changed in place.
    components : numpy.ndarray, [plane, n_l, n_m]
        The change of the sky model in a part of the image, Jy per pixel.
    first : numpy.ndarray of int, [2]
        The pixel of ``residual`` with ``components[:, 0, 0]``. It can lie outside.
    psfs : numpy.ndarray, [1 or plane, n_psf_l, n_psf_m]
        One for all planes or one for each, with the peak at the pixel ``n // 2``. Farther
        than its end a PSF is taken as 0.
    processing_function_threads : int, optional
    fft_backend : {"numpy", "scipy", "pyfftw"}, optional
    """
    n_response = np.array(components.shape[1:]) + psfs.shape[1:] - 1
    options = {
        "s": [fft.next_fast_len(int(n)) for n in n_response],
        "processing_function_threads": max(1, processing_function_threads),
    }
    first_of_psf = first - np.array(psfs.shape[1:]) // 2
    # One PSF for all planes is transformed once.
    psf_ft, transformed = None, None
    for plane, (image, of_plane) in enumerate(zip(residual, components, strict=True)):
        number = plane % len(psfs)
        pixels = np.argwhere(of_plane)
        if len(pixels) <= _LARGEST_N_DIRECT:
            for pixel in pixels:
                response = of_plane[tuple(pixel)] * psfs[number]
                _subtract(image, response, first_of_psf + pixel)
            continue
        if transformed != number:
            psf = psfs[number].astype(image.dtype, copy=False)
            psf_ft = fft.rfft2(psf, fft_backend=fft_backend, **options)
            transformed = number
        transform = fft.rfft2(of_plane, fft_backend=fft_backend, **options)
        transform *= psf_ft
        response = fft.irfft2(
            transform, overwrite_x=True, fft_backend=fft_backend, **options
        )
        _subtract(image, response[slices((0, 0), n_response)], first_of_psf)


def _subtract(image, part, first):
    """Subtract ``part`` where it lies in ``image``. ``first`` is the pixel of ``image`` with
    ``part[0, 0]``."""
    here = np.maximum(first, 0)
    stop = np.minimum(first + part.shape, image.shape)
    if np.all(stop > here):
        image[slices(here, stop)] -= part[slices(here - first, stop - first)]
