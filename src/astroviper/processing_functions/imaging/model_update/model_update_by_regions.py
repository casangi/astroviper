"""Clean the planes of a mosaic region by region, each region with its own PSF."""

import functools

import numpy as np

from astroviper.processing_functions import fft
from astroviper.processing_functions.image_analysis.image_statistics import (
    plane_abs_max,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)
from astroviper.processing_functions.imaging.utils.cycle_control import (
    MODEL_UPDATE_ALGORITHM,
    MODEL_UPDATE_CONTINUE,
    MODEL_UPDATE_DIVERGENCE,
    MODEL_UPDATE_MAX_ITER_PER_CYCLE,
    MODEL_UPDATE_THRESHOLD_PER_CYCLE,
)
from astroviper.processing_functions.imaging.utils.imaging_dict import (
    COMPONENT_COUNT_FIELDS,
)

# A square can have this many iterations, however many squares there are.
_SMALLEST_N_ITER = 100
# For more components FFTs are faster than to subtract the PSF at each of them.
_LARGEST_N_DIRECT = 4


def model_update_by_regions(
    deconvolver,
    region_psf_xds,
    residual_cube,
    model_cube,
    mask_cube,
    max_iter_per_cycle_updated,
    threshold_per_cycle,
    deconvolve_params,
    processing_function_threads=1,
    *,
    n_planes_at_once: int | None = None,
    kernels: str | dict | None = None,
):
    """Run one model update of a mosaic, in place, with the PSFs of its regions.

    The planes follow each other. In a plane the square with the largest residual inside
    the mask is cleaned first, then the one with the largest residual that is left, until
    no square that was not cleaned yet has a residual above ``threshold_per_cycle``. Those
    that needed more than their part of the iterations then get another turn, until they are
    ready, too, or the iterations of the plane are spent.

    The deconvolver works on a window: the square and half of its size on each side. It
    cleans the whole window, because a source beside the square has side lobes in it. Only
    the components inside the square are kept. So a source at the border goes into its own
    pixels, and the model has it once. The response to the components that are kept is
    subtracted as far as the PSF of the region goes. Hogbom reads nothing outside the mask,
    so its window ends with the mask.

    A deconvolver that takes a PSF of the size of its image (``subtracts_double_size_psf``
    is false) gets a window with a border outside the mask, twice as wide as the window on
    each axis. Without it, a component away from the centre would keep its side lobes at the
    far side of the window, where they would be cleaned as sources.

    A window in which the deconvolver diverges is cleaned again, up to the iteration that
    left the smallest RMS of the residual inside the mask. The counts are those of this run.

    Parameters
    ----------
    deconvolver : str
        Name of a deconvolver of pixels.
    region_psf_xds : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions.make_region_point_spread_functions`,
        for the times and channels of the cube.
    residual_cube : numpy.ndarray, [time, frequency, polarization, l, m]
        Changed in place: the response to the components is subtracted.
    model_cube : numpy.ndarray, with the shape of ``residual_cube``
        Changed in place: the components are added.
    mask_cube : numpy.ndarray or None, with the shape of ``residual_cube``
        Clean mask; ``None`` for none.
    max_iter_per_cycle_updated : numpy.ndarray, [time, frequency, polarization]
        Iterations of each plane, for all of its squares together. Those for components that
        are not kept count, too. In each turn a square gets at most an equal part of those
        that are left for the squares above the threshold, but at least 100.
    threshold_per_cycle : numpy.ndarray, [time, frequency, polarization]
        Level down to which all squares of a plane are cleaned. If each had its own, a
        source in a square with a low level would be cleaned against the side lobes of
        those that another square leaves.
    deconvolve_params : dict
        The other controls of the deconvolver. ``asp_residual_component_positive_only`` can
        be a tuple with one value for each polarization.
    processing_function_threads : int, optional
    n_planes_at_once : int or None, optional
        Handed to the deconvolver, which gets one plane at a time here.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    dict
        ``iterations_performed``, ``stop_code``, ``diverged``, ``n_diverged_windows`` and
        the counts of components of the deconvolver, each ``[time, frequency,
        polarization]``, over all squares of a plane. The stop code is that for divergence
        if one window diverged; else that for the iterations if they are spent and a square
        is left above the threshold; else that of the squares, if they have the same, or that
        for a test of the deconvolver itself. It is 0 without iterations, and for a residual
        that is not a number: this ends the update of the plane.

    Notes
    -----
    A mosaic with one square is cleaned in one piece: this gives the same bits as the
    deconvolver itself with the PSF of the region.
    """

    has_double_size_psf = DECONVOLVERS[deconvolver].subtracts_double_size_psf

    def clean(
        params, residual, psf, model, mask, max_iter, threshold, with_history=False
    ):
        """The counts and the stop code, and with a history the RMS inside the mask before
        the first iteration and after each of them."""
        shape = (2 if has_double_size_psf else 1) * np.array(residual.shape)
        rms = []
        if with_history:
            rms.append(np.sqrt(np.mean(residual[mask > 0.99] ** 2, dtype=float)))
        results = DECONVOLVERS[deconvolver].deconvolve(
            residual_cube=residual[None, None, None],
            psf_cube=cut_psf(psf, shape, residual.dtype)[None, None, None],
            model_cube=model[None, None, None],
            deconvolve_params={
                **params,
                "max_iter_per_cycle_updated": max_iter,
                "threshold_per_cycle": threshold,
                "record_iteration_history": with_history,
            },
            processing_function_threads=processing_function_threads,
            mask_cube=None if mask is None else mask[None, None, None],
            n_planes_at_once=n_planes_at_once,
            kernels=kernels,
            input_checked=True,
        )
        counts = {
            name: np.asarray(results[name])[0, 0, 0]
            for name in ("iterations_performed", "stop_code", *COMPONENT_COUNT_FIELDS)
            if name in results
        }
        if with_history:
            rms.extend(results["iteration_residual_rms"][0][0][0])
        return counts, rms

    planes = residual_cube.shape[:3]
    results = {
        name: np.zeros(planes, np.int64)
        for name in ("iterations_performed", "stop_code", "n_diverged_windows")
    }
    squares = region_psf_xds.SQUARE_PIXELS.values
    positive_only = "asp_residual_component_positive_only"
    for plane in np.ndindex(planes):
        time, channel, polarization = plane
        params = dict(deconvolve_params)
        if isinstance(params.get(positive_only), tuple):
            params[positive_only] = params[positive_only][polarization]
        found = _clean_plane(
            functools.partial(clean, params),
            residual_cube[plane],
            region_psf_xds.POINT_SPREAD_FUNCTION.values[time, channel],
            model_cube[plane],
            None if mask_cube is None else mask_cube[plane],
            squares,
            region_psf_xds.REGION_OF_SQUARE.values[channel],
            int(max_iter_per_cycle_updated[plane]),
            float(threshold_per_cycle[plane]),
            not has_double_size_psf,
            processing_function_threads,
        )
        for name, value in found.items():
            results.setdefault(name, np.zeros(planes, np.int64))[plane] = value
    results["diverged"] = results["stop_code"] == MODEL_UPDATE_DIVERGENCE
    return results


def diverged_windows_message(deconvolver, n_diverged_windows):
    """What a model update tells of the windows of a mosaic in which it diverged.

    Parameters
    ----------
    deconvolver : str
    n_diverged_windows : numpy.ndarray of int, [time, frequency, polarization]
        At least one is above 0.

    Returns
    -------
    str
    """
    return (
        f"The deconvolver {deconvolver!r} diverged in windows of a mosaic: "
        + ", ".join(
            f"{n_diverged_windows[plane]} in the plane {plane}"
            for plane in map(tuple, np.argwhere(n_diverged_windows).tolist())
        )
        + " (time, channel, polarization)."
    )


def _limits_of_window(first, last, shape, with_border):
    """The first pixel of the window of a square (from ``first`` to before ``last``) and the
    one after its last, and the width of the border around it, each ``[..., 2]``."""
    beside = (last - first + 1) // 2
    start = np.maximum(first - beside, 0)
    stop = np.minimum(last + beside, shape)
    return start, stop, (stop - start) // 2 * with_border


def _clean_plane(
    clean,
    residual,
    region_psf,
    model,
    mask,
    squares,
    region_of_square,
    max_iter,
    threshold,
    with_border,
    processing_function_threads,
):
    """Clean the squares of a plane with ``clean``. Returns the sums of what it returns, and
    ``n_diverged_windows``."""
    total = {"iterations_performed": 0, "n_diverged_windows": 0}
    if max_iter <= 0:
        return {**total, "stop_code": MODEL_UPDATE_CONTINUE}
    if len(squares) == 1:
        psf = region_psf[region_of_square[0]]
        found, _ = clean(residual, psf, model, mask, max_iter, threshold)
        return {**total, **found, "stop_code": _stop_code(found)}
    first, last = squares[:, ::2], squares[:, 1::2]

    def largest_residual(square):
        pixels = _slices(first[square], last[square])
        return plane_abs_max(residual[pixels], None if mask is None else mask[pixels])

    # The largest residuals of the squares that wait for their turn, and -1 for the others.
    largest = np.array([largest_residual(square) for square in range(len(squares))])
    # The stop code of each square that was cleaned, from its last turn.
    codes = {}

    def let_unfinished_wait():
        """Those that are above the threshold, because their part of the iterations ended."""
        for square, code in codes.items():
            if code == MODEL_UPDATE_MAX_ITER_PER_CYCLE:
                residual_left = largest_residual(square)
                if residual_left > threshold:
                    largest[square] = residual_left
                else:
                    codes[square] = MODEL_UPDATE_THRESHOLD_PER_CYCLE

    while max_iter > total["iterations_performed"]:
        # The deconvolver itself decides on the first square, also below the threshold.
        if codes and not largest.max() > threshold:
            let_unfinished_wait()
            if not largest.max() > threshold:
                break
        # One that is not a number is the first. The deconvolver then does nothing.
        square = int(np.argmax(largest))
        n_left = max_iter - total["iterations_performed"]
        n_to_clean = max(1, np.count_nonzero(largest > threshold))
        n_iter = min(n_left, max(_SMALLEST_N_ITER, n_left // n_to_clean))
        psf = region_psf[region_of_square[square]]
        start, stop, border = _limits_of_window(
            first[square], last[square], residual.shape, with_border
        )
        if mask is not None and not with_border:
            start, stop = _box_of_mask(mask, start, stop)
        found, components = _clean_window(
            clean, residual, mask, (start, stop, border), psf, n_iter, threshold
        )
        # What the window has of the square.
        here, end = np.clip([first[square], last[square]], start, stop)
        components = components[_slices(here - start + border, end - start + border)]
        model[_slices(here, end)] += components
        _subtract_response(residual, components, here, psf, processing_function_threads)
        codes[square] = _stop_code(found)
        for name, value in found.items():
            if name != "stop_code":
                total[name] = total.get(name, 0) + int(value)
        largest[square] = -1.0
        if codes[square] == MODEL_UPDATE_CONTINUE:
            break
        reach = np.array(psf.shape) // 2
        for other in np.flatnonzero(largest >= 0.0):
            if np.all(first[other] < last[square] + reach) and np.all(
                last[other] > first[square] - reach
            ):
                largest[other] = largest_residual(other)

    let_unfinished_wait()
    of_squares = list(codes.values())
    total["n_diverged_windows"] = of_squares.count(MODEL_UPDATE_DIVERGENCE)
    if MODEL_UPDATE_CONTINUE in of_squares:
        total["stop_code"] = MODEL_UPDATE_CONTINUE
    elif MODEL_UPDATE_DIVERGENCE in of_squares:
        total["stop_code"] = MODEL_UPDATE_DIVERGENCE
    elif largest.max() > threshold:
        total["stop_code"] = MODEL_UPDATE_MAX_ITER_PER_CYCLE
    else:
        is_same = len(set(of_squares)) == 1
        total["stop_code"] = of_squares[0] if is_same else MODEL_UPDATE_ALGORITHM
    return total


def _box_of_mask(mask, start, stop):
    """The smallest part of a window that has all of its pixels in the mask: its first pixel
    and the one after its last. A window without such a pixel stays as it is."""
    is_inside = mask[_slices(start, stop)] != 0
    rows, columns = (np.flatnonzero(is_inside.any(axis=axis)) for axis in (1, 0))
    if not len(rows):
        return start, stop
    return start + [rows[0], columns[0]], start + [rows[-1] + 1, columns[-1] + 1]


def _stop_code(found):
    """The stop code of one run of the deconvolver. Asp has none for a limit of iterations
    that its first components spend."""
    code = int(found["stop_code"])
    if code in (MODEL_UPDATE_CONTINUE, MODEL_UPDATE_MAX_ITER_PER_CYCLE):
        did_nothing = found["iterations_performed"] == 0
        code = MODEL_UPDATE_CONTINUE if did_nothing else MODEL_UPDATE_MAX_ITER_PER_CYCLE
    return code


def _clean_window(clean, residual, mask, limits, psf, n_iter, threshold):
    """Clean the window with the ``limits`` that :func:`_window` takes, and leave the
    residual as it is. Returns the counts and the stop code, and the components with those
    in the border.

    Only a window that diverges is cleaned with a history of the iterations: the kernel for
    the graphics card records none.
    """

    def run(n_iter, with_history=False):
        part, part_mask = _window(residual, mask, *limits)
        components = np.zeros_like(part)
        found, rms = clean(
            part, psf, components, part_mask, n_iter, threshold, with_history
        )
        return found, components, rms

    found, components, _ = run(n_iter)
    if found["stop_code"] == MODEL_UPDATE_DIVERGENCE:
        del components
        rms = run(n_iter, with_history=True)[-1]
        found, components, _ = run(int(np.nanargmin(rms)))
        found["stop_code"] = MODEL_UPDATE_DIVERGENCE
    return found, components


def _window(residual, mask, start, stop, border):
    """The residual and the mask of the pixels from ``start`` up to ``stop``, with
    ``border`` more pixels on each side that are outside the mask.

    With a mask the border has the residual outside of it, where a deconvolver measures the
    noise. The rest of it is 0.
    """
    window, inside = _slices(start, stop), _slices(border, border + stop - start)
    if not np.any(border):
        part = residual[window].copy()
        return part, np.ones(part.shape, bool) if mask is None else mask[window].copy()
    shape = stop - start + 2 * border
    part = np.zeros(shape, residual.dtype)
    part_mask = np.zeros(shape, bool if mask is None else mask.dtype)
    if mask is not None:
        here = np.maximum(start - border, 0), np.minimum(stop + border, residual.shape)
        there = _slices(*(place - start + border for place in here))
        part[there] = np.where(mask[_slices(*here)], 0.0, residual[_slices(*here)])
    part[inside] = residual[window]
    part_mask[inside] = True if mask is None else mask[window]
    return part, part_mask


def _slices(first, last):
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
    cut[_slices(shape // 2 - before, shape // 2 + behind)] = psf[
        _slices(n_psf // 2 - before, n_psf // 2 + behind)
    ]
    return cut


def _subtract_response(residual, components, first, psf, processing_function_threads):
    """Subtract the PSF at each component. ``first`` is the pixel of ``residual`` with
    ``components[0, 0]``."""
    first_of_psf = first - np.array(psf.shape) // 2
    pixels = np.argwhere(components)
    if len(pixels) <= _LARGEST_N_DIRECT:
        for pixel in pixels:
            response = components[tuple(pixel)] * psf
            _subtract(residual, response, first_of_psf + pixel)
        return
    n_response = np.array(components.shape) + psf.shape - 1
    size = [fft.next_fast_len(int(n)) for n in n_response]
    threads = max(1, processing_function_threads)
    # A model update has no parameter for the FFT library.
    transform = fft.rfft2(
        components, s=size, processing_function_threads=threads, fft_backend="scipy"
    )
    transform *= fft.rfft2(
        psf.astype(residual.dtype, copy=False),
        s=size,
        processing_function_threads=threads,
        fft_backend="scipy",
    )
    response = fft.irfft2(
        transform, s=size, processing_function_threads=threads, fft_backend="scipy"
    )
    _subtract(residual, response[_slices((0, 0), n_response)], first_of_psf)


def _subtract(image, part, first):
    """Subtract ``part`` where it lies in ``image``. ``first`` is the pixel of ``image`` with
    ``part[0, 0]``."""
    here = np.maximum(first, 0)
    stop = np.minimum(first + part.shape, image.shape)
    image[_slices(here, stop)] -= part[_slices(here - first, stop - first)]
