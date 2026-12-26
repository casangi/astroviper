"""The response of a residual image to a change of the sky model."""

import numpy as np

from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks

# Up to this many components for each pixel of the width of a PSF it is faster to subtract the
# PSF at each of them than with FFTs. Measured with PSFs of 360 to 2160 pixels in 1 and in 4
# threads: 15 to 110 components.
_N_DIRECT_PER_PIXEL = 0.05
# Pixels of the image that a thread changes at a time.
_BLOCK_PIXELS = 1 << 18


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
    *,
    kernels: str | dict | None = None,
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
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    from astroviper.processing_functions.imaging.normalization.fourier_transform import (
        subtract_convolution,
    )

    subtract_by_fft = subtract_convolution
    if kernels is not None:
        from astroviper._kernels import resolve

        subtract_by_fft = resolve(kernels, "fft", "subtract_convolution")
    first_of_psf = first - np.array(psfs.shape[1:]) // 2
    n_direct = _N_DIRECT_PER_PIXEL * max(psfs.shape[1:])
    by_fft = {number: [] for number in range(len(psfs))}
    for plane, (image, of_plane) in enumerate(zip(residual, components, strict=True)):
        number = plane % len(psfs)
        pixels = np.argwhere(of_plane)
        if len(pixels) > n_direct:
            by_fft[number].append(plane)
            continue
        _subtract_psfs(
            image,
            of_plane[tuple(pixels.T)],
            first_of_psf + pixels,
            psfs[number],
            processing_function_threads,
        )
    for number, planes in by_fft.items():
        if planes:
            subtract_by_fft(
                [residual[plane] for plane in planes],
                [components[plane] for plane in planes],
                psfs[number],
                first_of_psf,
                processing_function_threads,
                fft_backend,
            )


def _subtract_psfs(image, flux, first, psf, processing_function_threads):
    """Subtract the PSF times each value of ``flux [n]``, with the pixel ``[0, 0]`` of the
    PSF at the pixels ``first [n, 2]`` of ``image``."""
    if not len(flux):
        return
    n_l, n_m = psf.shape
    first_row = max(first[:, 0].min(), 0)
    n_row = min(first[:, 0].max() + n_l, image.shape[0]) - first_row

    def subtract(rows):
        """All of them in some rows, which count from ``first_row``."""
        start, stop = first_row + rows.start, first_row + min(rows.stop, n_row)
        response = np.empty((stop - start, n_m), np.result_type(flux, psf))
        for value, (row, column) in zip(flux, first.tolist(), strict=True):
            top, bottom = max(row, start), min(row + n_l, stop)
            left, right = max(column, 0), min(column + n_m, image.shape[1])
            if top < bottom and left < right:
                part = psf[top - row : bottom - row, left - column : right - column]
                image[top:bottom, left:right] -= np.multiply(
                    part, value, out=response[: bottom - top, : right - left]
                )

    for_row_blocks(subtract, (n_row, n_m), processing_function_threads, _BLOCK_PIXELS)
