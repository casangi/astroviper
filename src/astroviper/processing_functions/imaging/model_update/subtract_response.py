"""The response of a residual image to a change of the sky model."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.linalg import solve_triangular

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


def subtract_response_of_terms(
    residual,
    places,
    components,
    functions,
    factor,
    processing_function_threads=1,
    *,
    kernels: str | dict | None = None,
):
    """Subtract the response to some components from the Taylor terms of a Stokes plane.

    With the factor ``L`` a component of the orthonormal terms ``c``
    (:mod:`~astroviper.processing_functions.imaging.normalization.taylor_normalization`) has
    the moments ``m = L^-T c``. It changes the term ``t`` of the residual by the sum over
    ``q`` and ``p`` of ``L^-1[t, q] Q_(q + p) m_p``.

    Parameters
    ----------
    residual : numpy.ndarray, [taylor_term, l, m]
        Orthonormal terms. Changed in place.
    places : numpy.ndarray of int, [2, n]
        The rows and the columns of the components, each pixel once.
    components : numpy.ndarray, [n, taylor_term]
        What they take out of the residual at their pixels, orthonormal terms.
    functions : numpy.ndarray, [order, n_l, n_m]
        ``Q``, the moments of a point source, as :func:`subtract_response` takes a PSF.
    factor : numpy.ndarray, [taylor_term, taylor_term]
        ``L``, with ``L L^T = [Q_(t + q)]`` at the peak.
    processing_function_threads : int, optional
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    if not len(components):
        return
    n_terms = len(factor)
    inverse = solve_triangular(factor, np.eye(n_terms), lower=True)
    moments = inverse.T @ components.T
    psfs = functions
    centre = np.array(psfs.shape[1:]) // 2
    # Direct sums visit each order. For three terms, FFTs start to
    # win around 12 to 40 components at 1080 pixels, 30 to 80 at 3072.
    # Keep the choice of arithmetic independent of the thread count.
    n_direct = _N_DIRECT_PER_PIXEL * max(psfs.shape[1:]) / n_terms
    if places.shape[1] <= n_direct:
        _subtract_term_psfs(
            residual,
            moments,
            places.T - centre,
            psfs,
            inverse,
            processing_function_threads,
        )
        return

    from astroviper.processing_functions.imaging.normalization.fourier_transform import (
        subtract_weighted_convolutions,
    )

    subtract = subtract_weighted_convolutions
    if kernels is not None:
        from astroviper._kernels import resolve

        subtract = resolve(kernels, "fft", "subtract_weighted_convolutions")

    # Order q + p couples moment p to the coefficient of column q.
    weights = np.zeros((n_terms, n_terms, len(psfs)))
    for p in range(n_terms):
        weights[:, p, p : p + n_terms] = inverse
    first = places.min(axis=1)
    shape = places.max(axis=1) + 1 - first
    components = np.zeros((n_terms, *shape), residual.dtype)
    components[(slice(None), *(places - first[:, None]))] = moments
    # A component can only use the part of its PSF that reaches the
    # image. Split that part into strips if the simultaneous transforms
    # would take more space than one convolution at a time.
    corner = first - centre
    start = np.maximum(1 - shape - corner, 0)
    end = np.minimum(residual.shape[1:] - corner, psfs.shape[1:])
    strips = _psf_strips(shape, psfs.shape[1:], start, end, n_terms)
    if strips is None:
        # A broad component distribution would need too many strips.
        reached = psfs[(slice(None), *slices(start, end))]
        middle = corner + start + (end - start) // 2
        for order, psf in enumerate(reached):
            q = np.arange(max(0, order - n_terms + 1), min(order, n_terms - 1) + 1)
            components[(slice(None), *(places - first[:, None]))] = (
                inverse[:, q] @ moments[order - q]
            )
            subtract_response(
                residual,
                components,
                middle,
                psf[None],
                processing_function_threads,
                kernels=kernels,
            )
        return
    for lo, hi in strips:
        subtract(
            residual,
            components,
            psfs[(slice(None), *slices(lo, hi))],
            weights,
            corner + lo,
            processing_function_threads,
        )


def _psf_strips(shape, psf_shape, start, end, n_terms):
    """Fit the transforms into the space for four spectra of the complete convolution."""
    from astroviper.processing_functions import fft

    def spectrum(extent):
        rows, columns = (fft.next_fast_len(int(n)) for n in shape + extent - 1)
        return rows * (columns // 2 + 1)

    limit = 4 * spectrum(psf_shape)
    # Transforms of the moments and sums, one PSF and the space to
    # convert and pad that PSF. More cuts repeat too many transforms.
    count = 2 * n_terms + 3
    axis = int(np.argmax((end - start) / shape))
    for n in (1, 2, 3):
        extent = end - start
        extent[axis] = (extent[axis] + n - 1) // n
        if count * spectrum(extent) > limit:
            continue
        strips = []
        edges = np.linspace(start[axis], end[axis], n + 1, dtype=int)
        for step in range(n):
            lo, hi = start.copy(), end.copy()
            lo[axis], hi[axis] = edges[step : step + 2]
            if lo[axis] < hi[axis]:
                strips.append((lo, hi))
        return strips
    return None


def _subtract_term_psfs(residual, moments, first, psfs, inverse, threads):
    """Subtract all orders in the same pass over blocks of an image."""
    n_terms, n_l, n_m = residual.shape
    height, width = psfs.shape[1:]
    boxes = [
        (
            row,
            col,
            max(0, row),
            min(n_l, row + height),
            max(0, col),
            min(n_m, col + width),
        )
        for row, col in first.tolist()
    ]
    by_term = [[] for _ in residual]
    for order, psf in enumerate(psfs):
        q = np.arange(max(0, order - n_terms + 1), min(order, n_terms - 1) + 1)
        values = (inverse[:, q] @ moments[order - q]).astype(residual.dtype, copy=False)
        for changes, flux in zip(by_term, values, strict=True):
            changes.extend(
                (psf, value, *box)
                for value, box in zip(flux, boxes, strict=True)
                if value != 0
            )

    def subtract(block):
        term, start, stop = block
        image = residual[term]
        # A clipped PSF can span fewer columns than the image. Keep the
        # product contiguous for every overlap, including the last rows.
        response = np.empty(
            (stop - start) * min(width, n_m), np.result_type(psfs, residual)
        )
        for psf, value, row, col, lo, hi, left, right in by_term[term]:
            top, bottom = max(start, lo), min(stop, hi)
            if top < bottom and left < right:
                part = psf[top - row : bottom - row, left - col : right - col]
                image[top:bottom, left:right] -= np.multiply(
                    part, value, out=response[: part.size].reshape(part.shape)
                )

    # The full response of a few nearby sources may touch only the
    # first rows. Distribute terms as well as rows among the threads.
    size = max(1, _BLOCK_PIXELS // n_m)
    start = max(0, first[:, 0].min())
    end = min(n_l, first[:, 0].max() + height)
    blocks = [
        (term, row, min(row + size, end))
        for row in range(start, end, size)
        for term in range(n_terms)
        if by_term[term]
    ]
    if threads <= 1 or len(blocks) <= 2:
        for block in blocks:
            subtract(block)
    else:
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(subtract, blocks))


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
