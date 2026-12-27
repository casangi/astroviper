"""
Methods and utilities for computing statistics on image data, cubes and single
plane images.
"""

import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np

from astroviper.processing_functions.image_analysis.make_mask import (
    primary_beam_of_noise,
    primary_beam_support,
)


def get_image_masksum(image_xds, data_group_name):
    """
    Compute the per-plane sum of the mask in an image dataset.

    Parameters:
    -----------
    image_xds: xarray.Dataset
        The image dataset with dimensions (time, frequency, polarization, l, m).
    data_group_name: str
        Name of the entry in ``image_xds.attrs["data_groups"]`` whose
        ``"sky"`` key gives the data variable to size against and whose
        optional ``"mask"`` key gives the mask data variable.

    Returns:
    --------
    mask_sum: numpy.ndarray
        Sum of valid (unmasked) pixels per ``(time, frequency, polarization)``
        plane.
    """

    data_group = image_xds.attrs["data_groups"][data_group_name]
    sky_name = data_group["sky"]
    spatial_dims = image_xds[sky_name].dims[-2:]
    mask_name = data_group.get("mask", None)

    if mask_name is not None and mask_name in image_xds:
        # A sum that skips NaN copies a mask of numbers, so only a mask that
        # holds one takes it.
        mask = image_xds[mask_name]
        mask_sum = mask.sum(dim=spatial_dims, skipna=False).values
        if np.isnan(mask_sum).any():
            mask_sum = mask.sum(dim=spatial_dims).values
    else:
        # No mask present = all pixels valid, on every plane
        n_pixels = int(np.prod(image_xds[sky_name].shape[-2:]))
        plane_shape = image_xds[sky_name].shape[:-2]
        mask_sum = np.full(plane_shape, n_pixels, dtype=int)

    return mask_sum


def image_peak_residual(
    image_xds, data_group_name, per_plane_stats=False, use_mask=True, dv="SKY_RESIDUAL"
):
    """
    Compute the peak residual of an image, optionally per plane.

    Parameters:
    -----------
    image_xds: xarray.Dataset
        The image dataset with dimensions (time, frequency, polarization, l, m).
    data_group_name: str
        Name of the entry in ``image_xds.attrs["data_groups"]`` whose
        optional ``"mask"`` key gives the mask data variable, used when
        ``use_mask`` is True.
    per_plane_stats: bool
        If True, compute peak residual for each (time, frequency, polarization) plane.
        If False, compute peak residual for the entire image across all planes.
    use_mask: bool
        If True, consider only unmasked pixels in the computation.
    dv: str
        The data variable in the xarray.Dataset to compute the peak residual from.
        Default is 'SKY'.

    Returns:
    --------
    peak_residual: float
        The peak residual value of the image.
    """

    # Get location of the peak absolute value
    # Use that to index into the original image to get the signed value

    # Apply the mask if requested
    if use_mask:
        mask_name = image_xds.attrs["data_groups"][data_group_name].get("mask", None)
        if mask_name is not None and mask_name in image_xds:
            mask_xds = image_xds[mask_name]
            image_xds = image_xds.where(mask_xds)

    if per_plane_stats:
        # Compute peak residual for each (time, frequency, polarization) plane
        peak_residual = image_xds[dv].reduce(
            np.vectorize(
                lambda arr: arr[np.unravel_index(np.abs(arr).argmax(), arr.shape)]
            ),
            dim=["y", "x"],
        )
    else:
        # Compute peak residual for the entire image across all planes
        peak_res_idx = np.unravel_index(
            np.abs(image_xds[dv].values).argmax(), image_xds[dv].shape
        )
        peak_residual = image_xds[dv].values[peak_res_idx]

    return peak_residual


# Largest number of (spatial bin, flux bin) cells of the entropy histogram.
MAX_ENTROPY_CELLS = 1 << 24


def image_residual_entropy(
    image_xds,
    data_group_name,
    spatial_bins=7,
    flux_bins=10,
    max_snr=6.0,
    mask=None,
    primary_beam_limit=0.0,
    processing_function_threads=1,
):
    """
    Entropy of the residual image, per plane.

    The entropy of Homan, Roth and Pushkarev (2024, AJ 167, 11) measures how
    much a residual image looks like noise everywhere. The image is divided
    into ``spatial_bins x spatial_bins`` spatial bins and the pixel values, in
    units of the RMS of the plane, into flux bins ``1 / flux_bins`` wide. With
    ``q`` the fraction of the pixels of the plane that fall into one
    (spatial bin, flux bin) cell, the entropy is ``-sum(q * ln(q))`` over all
    cells that hold a pixel. It rises while CLEAN removes the emission and
    falls again once CLEAN starts to fit the noise inside the clean mask,
    which makes the residual there differ from its surroundings.

    The entropy is taken over the whole plane, as in the paper. If the noise
    of the image ends with its primary beam
    (:func:`~astroviper.processing_functions.image_analysis.make_mask.primary_beam_of_noise`),
    only the pixels with a primary beam of at least ``primary_beam_limit``
    count. The entropy is only worked out for planes whose peak residual is
    at most ``max_snr`` times their RMS: a stronger peak means the image is
    dominated by the pattern of the point spread function, where the entropy
    is not a measure of noise.

    Parameters
    ----------
    image_xds : xarray.Dataset
        The image dataset with dimensions (time, frequency, polarization, l, m).
    data_group_name : str
        Name of the entry in ``image_xds.attrs["data_groups"]`` whose ``"sky"``
        key gives the residual image and whose optional ``"mask"`` key gives
        the clean mask.
    spatial_bins : int, optional
        Number of spatial bins along each of the two image axes. Default 7.
    flux_bins : int, optional
        Number of flux bins per unit of RMS. Default 10.
    max_snr : float, optional
        Largest ratio of peak to RMS for which the entropy is worked out.
        Default 6.
    mask : numpy.ndarray, optional
        Clean mask of the shape of the residual, used instead of the mask of
        the data group (for example the mask the first model update will
        make, before it exists). Default: the mask of the data group.
    primary_beam_limit : float, optional
        Used only for an image whose noise ends with its primary beam.
        Default 0: all pixels that a beam reaches.
    processing_function_threads : int, optional
        Threads for the blocks of rows of a plane. The result does not depend on it.

    Returns
    -------
    entropy : numpy.ndarray
        Entropy per ``(time, frequency, polarization)`` plane. Not a number
        for a plane whose ratio of peak to RMS is above ``max_snr``, and for a
        plane without any finite pixel or with an RMS of zero.
    snr : numpy.ndarray
        Ratio of the peak of ``|residual|`` inside the clean mask (the whole
        plane if there is no mask) to the RMS of the whole plane, per plane.
        Not a number for a plane without any finite pixel or with an RMS of
        zero.

    Notes
    -----
    Pixels that are not finite are left out. Pixel values beyond
    ``2 * max_snr`` times the RMS, which can only lie outside the clean mask,
    are counted in the outermost flux bin, so that the number of flux bins
    stays small. The histogram never has more than ``MAX_ENTROPY_CELLS``
    cells: with a very large ``max_snr`` or very many bins the outermost flux
    bin moves inward. The histogram is filled in blocks of rows: no array of
    the size of the image is allocated.
    """
    n_threads = max(1, processing_function_threads)
    data_group = image_xds.attrs["data_groups"][data_group_name]
    residual = image_xds[data_group["sky"]].values
    if mask is None:
        mask_name = data_group.get("mask", None)
        if mask_name is not None and mask_name in image_xds:
            mask = image_xds[mask_name].values
    primary_beam = primary_beam_of_noise(image_xds, data_group_name)
    plane_shape = residual.shape[:-2]
    n_l, n_m = residual.shape[-2:]
    entropy = np.full(plane_shape, np.nan, dtype=float)
    snr = np.full(plane_shape, np.nan, dtype=float)

    l_bin = (np.arange(n_l) * spatial_bins) // n_l
    m_bin = (np.arange(n_m) * spatial_bins) // n_m
    # flux bins -edge ... edge - 1; values beyond go into the outermost bins
    edge = int(
        min(
            np.ceil(2.0 * max_snr * flux_bins),
            max(1, MAX_ENTROPY_CELLS // (2 * spatial_bins * spatial_bins)),
        )
    )
    n_flux = 2 * edge
    # Every thread fills a histogram of its own.
    n_cells = spatial_bins * spatial_bins * n_flux
    n_fillers = min(n_threads, max(1, MAX_ENTROPY_CELLS // (4 * n_cells)))
    # The sum of the squares has the rounding of these blocks.
    rows_per_block = max(1, (1 << 20) // n_m)
    blocks = [slice(row, row + rows_per_block) for row in range(0, n_l, rows_per_block)]
    n_rows = _rows_per_block(residual)
    small_blocks = [slice(row, row + n_rows) for row in range(0, n_l, n_rows)]

    def pixels_that_count(index, rows):
        counted = np.isfinite(residual[index][rows])
        if primary_beam is not None:
            counted &= primary_beam_support(
                primary_beam[index][rows], primary_beam_limit
            )
        return counted

    def values_and_peak(index, block):
        """The pixels of a block that count, in double precision, and the largest absolute
        one of them inside the mask, 0 without a pixel."""
        rows_of_block = range(n_l)[block]
        values, peak, n_values = np.empty(len(rows_of_block) * n_m), 0.0, 0
        for row in rows_of_block[::n_rows]:
            rows = slice(row, min(row + n_rows, rows_of_block.stop))
            counted = pixels_that_count(index, rows)
            found = residual[index][rows][counted]
            values[n_values : n_values + found.size] = found
            n_values += found.size
            if mask is not None:
                found = found[mask[index][rows][counted].astype(bool, copy=False)]
            if found.size:
                peak = max(peak, float(found.max()), -float(found.min()))
        return values[:n_values], peak

    def count_cells(index, bins_of_unit, rows):
        """How many pixels of some rows each cell has."""
        counted = pixels_that_count(index, rows)
        flux = np.floor(residual[index][rows][counted] * bins_of_unit).astype(np.int64)
        np.clip(flux, -edge, edge - 1, out=flux)
        cell = (l_bin[rows, None] * spatial_bins + m_bin[None, :])[counted]
        return np.bincount(cell * n_flux + flux + edge, minlength=n_cells)

    for index in np.ndindex(plane_shape):
        sum_squares = 0.0
        peak = 0.0
        n_finite = 0
        # OpenBLAS built with OpenMP returns wrong products when threads of one process
        # call it at once. So only this thread does.
        for values, peak_of_block in _in_turn(
            partial(values_and_peak, index), blocks, n_threads
        ):
            n_finite += values.size
            sum_squares += float(np.dot(values, values))
            peak = max(peak, peak_of_block)
        if n_finite == 0 or sum_squares <= 0.0:
            continue
        rms = np.sqrt(sum_squares / n_finite)
        snr[index] = peak / rms
        if snr[index] > max_snr:
            continue

        counts = np.zeros(n_cells, dtype=np.int64)
        for of_block in _in_turn(
            partial(count_cells, index, flux_bins / rms), small_blocks, n_fillers
        ):
            counts += of_block
        fraction = counts[counts > 0] / n_finite
        entropy[index] = float(-(fraction * np.log(fraction)).sum())

    return entropy, snr


def _in_turn(function, items, n_threads):
    """What a function returns for each item, one after the other. Threads work ahead, but
    not more than ``n_threads`` results are in memory at once."""
    if n_threads <= 1:
        yield from map(function, items)
        return
    with ThreadPoolExecutor(n_threads) as pool:
        ahead = deque()
        for item in items:
            if len(ahead) == n_threads:
                yield ahead.popleft().result()
            ahead.append(pool.submit(function, item))
        while ahead:
            yield ahead.popleft().result()


# ----------------------------------------------------------------------------
# Plane statistics without full size temporaries
# ----------------------------------------------------------------------------
#
# ``np.abs(plane)`` or ``np.where(mask, plane, nan)`` allocates a copy of the
# whole plane, and a cube wide ``np.abs(cube)`` a copy of the whole cube. Inside
# the imaging cycle such copies are made for every plane of every residual
# update and model update, so the helpers below scan the plane in blocks of
# rows and never hold more than one block of temporaries.

SCAN_BLOCK_ELEMENTS = 1 << 18  # about 2 MB of float64 per block


def _rows_per_block(plane):
    """Rows of ``plane`` that make a block of about ``SCAN_BLOCK_ELEMENTS``."""
    return max(1, SCAN_BLOCK_ELEMENTS // max(1, plane.shape[-1]))


def in_threads(function, items, processing_function_threads=1):
    """
    What a function returns for each of some items.

    Parameters
    ----------
    function : callable
        Takes one of ``items``.
    items : sequence
    processing_function_threads : int, optional
        Number of threads, at most one for each item. With one the calls come when the
        results are taken.

    Returns
    -------
    iterable
        In the order of ``items``.
    """
    n_threads = min(processing_function_threads, len(items))
    if n_threads <= 1:
        return map(function, items)
    with ThreadPoolExecutor(n_threads) as pool:
        return list(pool.map(function, items))


def _of_blocks(function, plane, processing_function_threads=1):
    """What ``function`` returns for each block of rows of a plane, which it gets as a slice,
    in the order of the rows."""
    n_rows = _rows_per_block(plane)
    blocks = [slice(row, row + n_rows) for row in range(0, plane.shape[0], n_rows)]
    return in_threads(function, blocks, processing_function_threads)


def threads_of_a_plane(cube, processing_function_threads):
    """The threads for the blocks of one plane while the others go to the other planes."""
    return max(1, processing_function_threads // max(1, math.prod(cube.shape[:-2])))


def for_planes(function, cube, processing_function_threads=1):
    """
    Call a function for every plane of a cube, several at a time in threads.

    Parameters
    ----------
    function : callable
        Takes the index of a plane, a tuple of int.
    cube : numpy.ndarray
        Array whose last two axes are the image plane.
    processing_function_threads : int, optional
        Number of threads. A number below 1 gives one thread.
    """
    planes = list(np.ndindex(cube.shape[:-2]))
    for _ in in_threads(function, planes, processing_function_threads):
        pass


def plane_peak_abs_signed(plane, mask=None, processing_function_threads=1):
    """
    Signed value of a plane at its largest absolute value, without a copy of
    the plane.

    Pixels that are not a number are ignored, as are pixels outside the mask.
    Among equal absolute values the first in row major order is taken, so the
    result is the same as ``plane[np.nanargmax(np.abs(plane))]`` (with the
    mask applied) but only a block of rows is ever copied.

    Parameters
    ----------
    plane : numpy.ndarray
        2-D image plane.
    mask : numpy.ndarray, optional
        Array of the same shape; only pixels where ``mask > 0.5`` count.
    processing_function_threads : int, optional

    Returns
    -------
    float
        Signed value at the absolute peak. NaN when no pixel counts.
    """

    def peak(rows):
        magnitude = np.abs(plane[rows])
        magnitude[np.isnan(magnitude)] = -1.0
        if mask is not None:
            magnitude[~(mask[rows] > 0.5)] = -1.0
        flat = int(np.argmax(magnitude))
        return float(magnitude.flat[flat]), float(plane[rows].flat[flat])

    best, signed = -1.0, float("nan")
    for value, with_sign in _of_blocks(peak, plane, processing_function_threads):
        if value > best:
            best, signed = value, with_sign
    return signed


def pixels_selected_by(selected):
    """
    How to ask for the selected pixels of a part of a plane.

    Parameters
    ----------
    selected : numpy.ndarray of bool or callable
        Array of the shape of the plane. Or a function which takes an index of the plane, for
        example a slice of rows, and returns this part of such an array: so a condition on
        other images needs no array of the size of the plane.

    Returns
    -------
    callable
        Such a function.
    """
    return selected if callable(selected) else selected.__getitem__


# About how many pixels tell where the middle value of a plane is (plane_median).
_MEDIAN_SAMPLES = 1 << 16


def plane_median(
    plane, selected=None, center=None, dtype=None, processing_function_threads=1
):
    """
    Median of a plane, or of the distances of its values from a number, without a copy of
    the plane.

    A regular sample of the plane gives two limits around the middle value. Blocks of rows
    count what is below them and keep what is between them, 2 % of the plane. If the sample
    was not like the plane, a second scan has wider limits.

    Parameters
    ----------
    plane : numpy.ndarray
        2-D image plane. Pixels that are not a number are ignored.
    selected : numpy.ndarray of bool or callable, optional
        Only these pixels count (:func:`pixels_selected_by`).
    center : float, optional
        The median of ``np.abs(plane - center)``.
    dtype : numpy.dtype or type, optional
        Precision of the distances and of the mean of the two middle values. Default: that
        of the plane.
    processing_function_threads : int, optional
        The result does not depend on it.

    Returns
    -------
    float
        ``numpy.median`` of the pixels that count, to the last bit, and a zero without a
        sign. NaN without any pixel.
    """
    dtype = plane.dtype if dtype is None else dtype

    def values_of(pixels):
        """The values of some pixels, and which of them count."""
        values = plane[pixels]
        if center is not None:
            values = np.abs(np.asarray(values, dtype=dtype) - center)
        counts = ~np.isnan(values)
        if selected is not None:
            counts &= pixels_selected_by(selected)(pixels)
        return values, counts

    if plane.size <= SCAN_BLOCK_ELEMENTS:
        values, counts = values_of(...)
        values = values[counts].astype(dtype, copy=False)
        return float(np.median(values)) + 0.0 if values.size else np.nan

    step = max(1, int(math.sqrt(plane.size / _MEDIAN_SAMPLES)))
    values, counts = values_of((slice(None, None, step),) * 2)
    sample = np.sort(values[counts])
    del values, counts
    low, high = -np.inf, np.inf
    # The middle of the plane is at most a few times this far from that of the sample.
    reach = int(3 * math.sqrt(sample.size)) + 1
    if sample.size > 2 * reach:
        middle = sample.size // 2
        low, high = sample[middle - reach], sample[middle + reach]

    def between_limits(rows):
        values, counts = values_of(rows)
        is_below = values < low
        is_below &= counts
        n_below, n = np.count_nonzero(is_below), np.count_nonzero(counts)
        counts &= ~is_below
        counts &= values <= high
        return n, n_below, values[counts]

    while True:
        n_of, n_below_of, between = zip(
            *_of_blocks(between_limits, plane, processing_function_threads),
            strict=True,
        )
        n, n_below = sum(n_of), sum(n_below_of)
        if not n:
            return np.nan
        between = np.concatenate(between)
        # Where the two middle values are, the same one of an odd number.
        first, last = (n - 1) // 2 - n_below, n // 2 - n_below
        if first >= 0 and last < between.size:
            break
        low, high = (-np.inf, high) if first < 0 else (low, np.inf)
    between.partition((first, last))
    middle = between[[first, last] if first != last else [first]]
    return float(np.mean(middle.astype(dtype, copy=False))) + 0.0


def plane_extrema(plane, mask=None, processing_function_threads=1):
    """
    Smallest and largest value of a plane, without a copy of the plane.

    Not a number propagates, as with ``plane.min()`` and ``plane.max()``.

    Parameters
    ----------
    plane : numpy.ndarray
        2-D image plane.
    mask : numpy.ndarray, optional
        Array of the same shape; only pixels where ``mask`` is nonzero count.
    processing_function_threads : int, optional

    Returns
    -------
    smallest, largest : float
        ``(inf, -inf)`` when no pixel counts.
    """

    def of_block(rows):
        values = plane[rows]
        if mask is not None:
            counts = mask[rows] != 0
            if not counts.all():
                values = values[counts]
        if not values.size:
            return np.inf, -np.inf
        return values.min(), values.max()

    # Half a block: the system gives memory for larger arrays page by page, each time anew.
    n_rows = max(1, _rows_per_block(plane) // 2)
    blocks = [slice(row, row + n_rows) for row in range(0, plane.shape[0], n_rows)]
    smallest, largest = np.float64(np.inf), np.float64(-np.inf)
    for low, high in in_threads(of_block, blocks, processing_function_threads):
        smallest, largest = np.minimum(smallest, low), np.maximum(largest, high)
    return float(smallest), float(largest)


def plane_abs_max(plane, mask=None, processing_function_threads=1):
    """
    Largest absolute value of a plane, without a copy of the plane.

    Not a number propagates, as with ``np.abs(plane).max()``. With a mask the
    result is ``np.where(mask, np.abs(plane), 0).max()``: a selected pixel that
    is not a number gives NaN, and a plane with no selected pixel gives 0.

    Parameters
    ----------
    plane : numpy.ndarray
        2-D image plane.
    mask : numpy.ndarray, optional
        Array of the same shape; only pixels where ``mask`` is nonzero count.
    processing_function_threads : int, optional

    Returns
    -------
    float
        ``np.abs(plane).max()``, or ``np.where(mask, np.abs(plane), 0).max()``
        with a mask, computed block by block.
    """
    smallest, largest = plane_extrema(plane, mask, processing_function_threads)
    if smallest > largest:  # no pixel counts
        return 0.0
    # Of a plane of zeros it is 0.0, not -0.0.
    return max(largest, -smallest) + 0.0


def plane_abs_sum(plane):
    """
    Sum of the absolute values of a plane, without a copy of the plane.

    Parameters
    ----------
    plane : numpy.ndarray
        2-D image plane.

    Returns
    -------
    float
        ``np.abs(plane).sum()``, accumulated in float64 block by block.
    """
    rows = _rows_per_block(plane)
    total = np.float64(0.0)
    for start in range(0, plane.shape[0], rows):
        total += np.abs(plane[start : start + rows]).sum(dtype=np.float64)
    return float(total)


def cube_plane_abs_max(cube, mask=None, processing_function_threads=1):
    """
    Largest absolute value of every plane of a cube, without a copy of the
    cube.

    Parameters
    ----------
    cube : numpy.ndarray
        Array whose last two axes are the image plane.
    mask : numpy.ndarray, optional
        Array of the same shape, as :func:`plane_abs_max` takes it.
    processing_function_threads : int, optional

    Returns
    -------
    numpy.ndarray
        :func:`plane_abs_max` of each plane as float64, for example
        ``np.abs(cube).max(axis=(-2, -1))``.
    """
    plane_shape = cube.shape[:-2]
    result = np.empty(plane_shape, dtype=np.float64)
    for index in np.ndindex(plane_shape):
        result[index] = plane_abs_max(
            cube[index],
            None if mask is None else mask[index],
            processing_function_threads,
        )
    return result


# The statistics of a residual plane (plane_residual_statistics): about zero
# for the RMS, about the mean for the skew and the excess kurtosis.
RESIDUAL_STATISTICS = (
    "rms_in_mask",
    "rms_outside_mask",
    "max_in_mask",
    "min_in_mask",
    "mad_rms_outside_mask",
    "skew_in_mask",
    "excess_kurtosis_in_mask",
)

# Pixels outside the mask the robust noise (mad_rms_outside_mask) is taken
# from, at most: a regular subsample of the plane.
MAD_SAMPLES = 1_000_000


def mad_step(n_pixels):
    """Every how many rows and columns the subsample of a plane has a pixel."""
    return max(1, math.ceil(math.sqrt(n_pixels / MAD_SAMPLES)))


def plane_residual_statistics(
    plane,
    mask=None,
    processing_function_threads=1,
    primary_beam=None,
    primary_beam_limit=0.0,
):
    """
    Statistics of a residual plane inside and outside a mask, without a copy
    of the plane.

    Pixels that are not a number are ignored. Without a mask every pixel is
    inside it and the statistics outside it are NaN, as are those of an empty
    region.

    Parameters
    ----------
    plane : numpy.ndarray
        2-D residual plane.
    mask : numpy.ndarray, optional
        Array of the same shape; the mask is where ``mask > 0.5``.
    processing_function_threads : int, optional
        The result does not depend on it.
    primary_beam : numpy.ndarray, optional
        Array of the same shape, for a plane whose noise ends with its
        primary beam: only the pixels with a primary beam of at least
        ``primary_beam_limit`` count, inside and outside the mask.
    primary_beam_limit : float, optional

    Returns
    -------
    dict
        Floats keyed by :data:`RESIDUAL_STATISTICS`: the RMS about zero inside
        and outside the mask, the largest and the smallest value inside it,
        the 1.4826 x median absolute deviation outside it (on a regular
        subsample of at most :data:`MAD_SAMPLES` pixels of the plane), and
        the skew and the excess kurtosis inside it.
    """

    def pixels_that_count(values, part):
        counted = np.isfinite(values)
        if primary_beam is not None:
            counted &= primary_beam_support(primary_beam[part], primary_beam_limit)
        return counted

    def of_block(rows):
        """The number of the pixels and the sum of their squares, outside and inside the mask,
        and inside it their sum, the largest and the smallest one."""
        block = np.asarray(plane[rows], dtype=np.float64)
        finite = pixels_that_count(block, rows)
        inside = finite if mask is None else finite & (mask[rows] > 0.5)
        found = []
        for selected in (finite & ~inside, inside):
            values = block[selected]
            # No np.dot here: OpenBLAS built with OpenMP returns wrong products when threads
            # of one process call it at once.
            found += values.size, float(np.square(values).sum())
        if not values.size:
            return *found, 0.0, -np.inf, np.inf
        return *found, float(values.sum()), float(values.max()), float(values.min())

    def central_sums(rows):
        """The sums for the second, third and fourth central moment inside the mask."""
        block = np.asarray(plane[rows], dtype=np.float64)
        inside = pixels_that_count(block, rows)
        if mask is not None:
            inside &= mask[rows] > 0.5
        d = block[inside] - mean
        d2 = d * d
        return d2.sum(), (d2 * d).sum(), (d2 * d2).sum()

    # The sums of the blocks are added in the order of the rows, whatever thread made them.
    totals, largest, smallest = np.zeros(5), -np.inf, np.inf
    for *sums, high, low in _of_blocks(of_block, plane, processing_function_threads):
        totals += sums
        largest, smallest = max(largest, high), min(smallest, low)
    n_outside, squares_outside, n, squares, total = totals.tolist()
    mean = total / n if n else np.nan
    central = np.zeros(3)  # second, third and fourth central moments x n
    if n:
        for sums in _of_blocks(central_sums, plane, processing_function_threads):
            central += sums
    m2, m3, m4 = central / n if n else (np.nan,) * 3
    step = mad_step(plane.size)
    sample = np.asarray(plane[::step, ::step], dtype=np.float64)
    outside = pixels_that_count(sample, np.s_[::step, ::step])
    outside &= False if mask is None else ~(mask[::step, ::step] > 0.5)
    sample = sample[outside]
    mad = (
        1.4826 * float(np.median(np.abs(sample - np.median(sample))))
        if sample.size
        else np.nan
    )

    return {
        "rms_in_mask": math.sqrt(squares / n) if n else np.nan,
        "rms_outside_mask": math.sqrt(squares_outside / n_outside)
        if n_outside
        else np.nan,
        "max_in_mask": largest if n else np.nan,
        "min_in_mask": smallest if n else np.nan,
        "mad_rms_outside_mask": mad,
        "skew_in_mask": float(m3 / m2**1.5) if n and m2 > 0 else np.nan,
        "excess_kurtosis_in_mask": float(m4 / m2**2 - 3.0) if n and m2 > 0 else np.nan,
    }


def cube_residual_statistics(
    cube,
    mask=None,
    processing_function_threads=1,
    primary_beam=None,
    primary_beam_limit=0.0,
):
    """
    :func:`plane_residual_statistics` of every plane of a cube.

    Parameters
    ----------
    cube : numpy.ndarray
        Array whose last two axes are the image plane.
    mask : numpy.ndarray, optional
        Array of the shape of ``cube``.
    processing_function_threads : int, optional
        The planes share them, and then the blocks of rows of each plane.
    primary_beam : numpy.ndarray, optional
        Array of the shape of ``cube``.
    primary_beam_limit : float, optional

    Returns
    -------
    dict
        Float64 arrays of shape ``cube.shape[:-2]`` keyed by
        :data:`RESIDUAL_STATISTICS`.
    """
    result = {name: np.empty(cube.shape[:-2]) for name in RESIDUAL_STATISTICS}
    of_each = threads_of_a_plane(cube, processing_function_threads)

    def of_plane(index):
        stats = plane_residual_statistics(
            cube[index],
            None if mask is None else mask[index],
            of_each,
            None if primary_beam is None else primary_beam[index],
            primary_beam_limit,
        )
        for name, value in stats.items():
            result[name][index] = value

    for_planes(of_plane, cube, processing_function_threads)
    return result


def residual_statistics_bytes(cube_shape, processing_function_threads=1):
    """
    Largest memory that :func:`cube_residual_statistics` takes.

    Parameters
    ----------
    cube_shape : sequence of int
        Shape of the cube; the last two axes are the image plane.
    processing_function_threads : int, optional
        As that function takes them.

    Returns
    -------
    int
        Bytes.
    """
    plane = cube_shape[-2:]
    step = mad_step(math.prod(plane))
    n_plane = math.prod(cube_shape[:-2])
    planes = min(max(1, processing_function_threads), n_plane)
    of_each = max(1, processing_function_threads // max(1, n_plane))
    # Of a plane four arrays of its subsample, or five of each block of its rows.
    of_plane = max(
        4 * math.prod(math.ceil(n / step) for n in plane),
        5 * min(math.prod(plane), of_each * SCAN_BLOCK_ELEMENTS),
    )
    return 8 * planes * of_plane


def cube_flux_by_sign(cube, processing_function_threads=1):
    """
    Sums of the positive and of the negative values of every plane of a cube,
    without a copy of the cube.

    Parameters
    ----------
    cube : numpy.ndarray
        Array whose last two axes are the image plane.
    processing_function_threads : int, optional
        Number of planes at a time.

    Returns
    -------
    positive, negative : numpy.ndarray
        Float64 arrays of shape ``cube.shape[:-2]``.
    """
    positive, negative = np.zeros(cube.shape[:-2]), np.zeros(cube.shape[:-2])

    def of_plane(index):
        plane = cube[index]
        rows = _rows_per_block(plane)
        for start in range(0, plane.shape[0], rows):
            block = np.asarray(plane[start : start + rows], dtype=np.float64)
            positive[index] += block[block > 0].sum()
            negative[index] += block[block < 0].sum()

    for_planes(of_plane, cube, processing_function_threads)
    return positive, negative
