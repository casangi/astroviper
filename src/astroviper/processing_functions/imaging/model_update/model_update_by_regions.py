"""Clean the planes of an image region by region, each region with its own PSF.

A plane of an image cube has one residual (:func:`model_update_by_regions`), and a Stokes
plane of a continuum image the residuals of its Taylor terms
(:func:`clean_terms_by_regions`). Both take their turns in the same order.
"""

import functools
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from astroviper.processing_functions.imaging.model_update.clean_orthonormal_terms import (
    clean_one_plane,
    clean_orthonormal_terms,
    with_component_counts,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)
from astroviper.processing_functions.imaging.model_update.model_update_levels import (
    largest_residual,
)
from astroviper.processing_functions.imaging.model_update.subtract_response import (
    cut_psf,
    slices,
    subtract_response,
    subtract_response_of_terms,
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
# Fewer pixels than these have their largest residual before other threads would start.
_SMALLEST_N_PIXEL_FOR_THREADS = 1 << 20
_POSITIVE_ONLY = "asp_residual_component_positive_only"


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
    planes = residual_cube.shape[:3]
    results = {
        name: np.zeros(planes, np.int64)
        for name in ("iterations_performed", "stop_code", "n_diverged_windows")
    }
    thresholds = np.broadcast_to(deconvolve_params.get("threshold", 0.0), planes)
    squares = region_psf_xds.SQUARE_PIXELS.values
    clean_square = functools.partial(
        _clean_square_of_pixels,
        deconvolver,
        n_planes_at_once=n_planes_at_once,
        kernels=kernels,
    )
    for plane in np.ndindex(planes):
        time, channel, polarization = plane
        # [region, 1, l_window, m_window]
        psfs = region_psf_xds.POINT_SPREAD_FUNCTION.values[time, channel][:, None]
        region_of_square = region_psf_xds.REGION_OF_SQUARE.values[channel]
        limits = (
            int(max_iter_per_cycle_updated[plane]),
            float(threshold_per_cycle[plane]),
        )
        model = model_cube[plane]
        mask = None if mask_cube is None else mask_cube[plane]
        params = _params_of_plane(deconvolve_params, polarization)
        params["threshold"] = float(thresholds[plane])

        def keep(places, components, model=model):
            model[places] += components[:, 0]

        if limits[0] <= 0:
            found = {"stop_code": MODEL_UPDATE_CONTINUE}
        elif len(squares) == 1:
            found = _run_on_pixels(
                deconvolver,
                residual_cube[plane],
                psfs[region_of_square[0], 0],
                model,
                mask,
                *limits,
                params,
                processing_function_threads,
                n_planes_at_once=n_planes_at_once,
                kernels=kernels,
            )
            found["stop_code"] = _stop_code(found)
        else:
            state = _Plane(
                residual_cube[plane][None],
                mask,
                *limits,
                params,
                keep,
                squares,
                processing_function_threads,
            )
            _clean_squares(
                [state],
                region_of_square,
                lambda region, psfs=psfs: (psfs[region], None),
                clean_square,
                processing_function_threads,
            )
            found = state.results()
        for name in (*results, *COMPONENT_COUNT_FIELDS):
            if name in found:
                of_planes = results.setdefault(name, np.zeros(planes, np.int64))
                of_planes[plane] = found[name]
    results["diverged"] = results["stop_code"] == MODEL_UPDATE_DIVERGENCE
    return results


def clean_terms_by_regions(
    deconvolver,
    regions_xds,
    read_region,
    residual,
    mask,
    max_iter_per_cycle_updated,
    threshold_per_cycle,
    deconvolve_params,
    processing_function_threads=1,
    *,
    n_planes_at_once: int | None = None,
    kernels: str | dict | None = None,
):
    """Clean the Taylor terms of a continuum image down to one level, in place, with the
    functions of its regions.

    The residual has the orthonormal terms of
    :mod:`~astroviper.processing_functions.imaging.normalization.taylor_normalization`, and
    a level is one of the size of all of them. The squares take their turns as in
    :func:`model_update_by_regions`, but in one order for all Stokes planes: the next square
    has the largest residual of all planes, each as a part of its level. All planes with a
    residual above their level there are cleaned then. So only the functions of one region are
    in memory. They are read once for all planes in each turn, and nothing is read for a square
    without such a plane. In the steps of a whole model update a region has 1.5 to 5 turns.

    At the place of a region the last Taylor terms can be missing
    (:mod:`~astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions`).
    Then only the others are cleaned in it.

    Parameters
    ----------
    deconvolver : str
        One for Taylor terms, or one of pixels if there is one term.
    regions_xds : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions.make_regions`.
    read_region : callable
        ``read_region(region)`` gives the functions and the factor of a region as
        :func:`~astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions.make_taylor_region_functions`
        makes them. They stay as they are.
    residual : numpy.ndarray, [taylor_term, polarization, l, m]
        Orthonormal terms. Changed in place: the response to the components is subtracted.
    mask : numpy.ndarray of bool, [polarization, l, m]
        The pixels where a component may be placed.
    max_iter_per_cycle_updated : numpy.ndarray, [polarization]
        Iterations of each plane, for all of its squares together, in the parts of
        :func:`model_update_by_regions`.
    threshold_per_cycle : numpy.ndarray, [polarization]
        Level down to which all squares of a plane are cleaned.
    deconvolve_params : dict
        The other controls of the deconvolver. ``asp_residual_component_positive_only`` can
        be a tuple with one value for each polarization.
    processing_function_threads : int, optional
        For all planes together.
    n_planes_at_once : int or None, optional
        The most planes that a deconvolver of pixels cleans at the same time; ``None`` for as
        many as threads. One for Taylor terms cleans them one after the other, each with all
        threads: so they share what it has prepared of the functions. The result does not
        depend on it.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    results : list of dict
        For each plane ``iterations_performed``, ``stop_code``, ``n_diverged_windows`` and
        the counts of components, as :func:`model_update_by_regions` gives them.
    components : list of list
        For each plane what each turn has added: the pixels ``[n]``, as ascending indices
        into the flat image, and what the components take out of the residual there, ``[n,
        taylor_term]`` orthonormal terms, float64.
    """
    n_terms, n_plane, _, n_column = residual.shape
    region_of_square = regions_xds.REGION_OF_SQUARE.values[0]
    if n_planes_at_once is None:
        n_planes_at_once = processing_function_threads
    if DECONVOLVERS[deconvolver].model_basis == "taylor_terms":
        n_planes_at_once = 1
        clean_square = functools.partial(
            _clean_square_of_terms,
            deconvolver,
            _PreparedFunctions(deconvolver, region_of_square),
            kernels=kernels,
        )
    else:  # One term is an image.
        clean_square = functools.partial(
            _clean_square_of_pixels, deconvolver, kernels=kernels
        )
    components = [[] for _ in range(n_plane)]

    def keep(plane, places, of_turn):
        rows, columns = places
        terms = np.zeros((len(rows), n_terms))
        terms[:, : of_turn.shape[1]] = of_turn
        components[plane].append((rows * n_column + columns, terms))

    thresholds = np.broadcast_to(
        deconvolve_params.get("threshold", 0.0), (1, 1, n_plane)
    )[0, 0]
    states = [
        _Plane(
            residual[:, plane],
            mask[plane],
            int(max_iter_per_cycle_updated[plane]),
            float(threshold_per_cycle[plane]),
            {
                **_params_of_plane(deconvolve_params, plane),
                "threshold": float(thresholds[plane]),
            },
            functools.partial(keep, plane),
            regions_xds.SQUARE_PIXELS.values,
            processing_function_threads,
        )
        for plane in range(n_plane)
    ]
    _clean_squares(
        [
            state
            for state in states
            if state.max_iter > 0 and state.is_above_threshold()
        ],
        region_of_square,
        read_region,
        clean_square,
        processing_function_threads,
        max(1, min(n_planes_at_once, n_plane)),
    )
    return [with_component_counts(state.results()) for state in states], components


def subtract_components_by_regions(
    regions_xds,
    read_region,
    residual,
    components,
    processing_function_threads=1,
    *,
    kernels: str | dict | None = None,
):
    """Subtract the response to some components from the Taylor terms of a continuum image,
    in place, each with the functions of its region.

    Parameters
    ----------
    regions_xds, read_region, residual
        See :func:`clean_terms_by_regions`.
    components : list of tuple
        For each plane the pixels ``[n]``, as indices into the flat image, each once, and what
        they take out of the residual there, ``[n, taylor_term]`` orthonormal terms. Changed
        in place: the terms that a region does not have become 0.
    processing_function_threads : int, optional
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    squares = regions_xds.SQUARE_PIXELS.values
    places = [np.array(np.divmod(where, residual.shape[-1])) for where, _ in components]
    for square, region in enumerate(regions_xds.REGION_OF_SQUARE.values[0].tolist()):
        first, last = squares[square, ::2, None], squares[square, 1::2, None]
        inside = [
            np.all((of_plane >= first) & (of_plane < last), axis=0)
            for of_plane in places
        ]
        if not np.any(np.concatenate(inside)):
            continue
        functions, factor = read_region(region)
        n_terms = len(factor)
        for plane, here in enumerate(inside):
            terms = components[plane][1]
            terms[here, n_terms:] = 0.0
            subtract_response_of_terms(
                residual[:n_terms, plane],
                places[plane][:, here],
                terms[here, :n_terms],
                functions,
                factor,
                processing_function_threads,
                kernels=kernels,
            )
        # Before the functions of the next region are read.
        del functions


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


def _params_of_plane(deconvolve_params, polarization):
    """The controls of the deconvolver for one polarization."""
    params = dict(deconvolve_params)
    if isinstance(params.get(_POSITIVE_ONLY), tuple):
        params[_POSITIVE_ONLY] = params[_POSITIVE_ONLY][polarization]
    return params


# --- the turns of the squares ---------------------------------------------------------------------


class _Plane:
    """One plane of a cube, or the Taylor terms of a Stokes plane, and how far its squares are
    cleaned."""

    def __init__(
        self,
        residual,
        mask,
        max_iter,
        threshold,
        params,
        keep,
        squares,
        processing_function_threads,
    ):
        # The terms [term, l, m] and the mask [l, m], or None.
        self.residual, self.mask = residual, mask
        self.max_iter, self.threshold = max_iter, threshold
        # The controls of the deconvolver, and what takes over the components of a turn:
        # keep(places, components), with the rows and columns of the pixels and [n, term].
        self.params, self.keep = params, keep
        self.first, self.last = squares[:, ::2], squares[:, 1::2]
        self.n_threads = processing_function_threads
        self.alone_in_turn = True
        self.total = {"iterations_performed": 0, "n_diverged_windows": 0}
        # The stop code of each square that was cleaned, from its last turn.
        self.codes = {}
        # The largest residuals of the squares that wait for their turn, and -1 for the
        # others.
        self.largest = np.array(self._largest_residuals(range(len(squares))))

    def _largest_residual(self, square):
        pixels = slices(self.first[square], self.last[square])
        return largest_residual(
            self.residual[(slice(None), *pixels)],
            None if self.mask is None else self.mask[pixels],
        )

    def _largest_residuals(self, squares):
        n_pixel = np.prod(self.last[squares] - self.first[squares], axis=1).sum()
        if n_pixel < _SMALLEST_N_PIXEL_FOR_THREADS or self.n_threads <= 1:
            return [self._largest_residual(square) for square in squares]
        with ThreadPoolExecutor(self.n_threads) as pool:
            return list(pool.map(self._largest_residual, squares))

    def is_above_threshold(self):
        """Whether a square waits with a residual above the threshold."""
        return self.largest.max() > self.threshold

    def is_ready(self):
        """Whether no square gets another turn."""
        if self.total["iterations_performed"] >= self.max_iter or (
            MODEL_UPDATE_CONTINUE in self.codes.values()
        ):
            return True
        # The deconvolver itself decides on the first square, also below the threshold.
        if not self.codes or self.is_above_threshold():
            return False
        self._let_unfinished_wait()
        return not self.is_above_threshold()

    def _let_unfinished_wait(self):
        """Those that are above the threshold, because their part of the iterations ended."""
        for square, code in self.codes.items():
            if code == MODEL_UPDATE_MAX_ITER_PER_CYCLE:
                residual_left = self._largest_residual(square)
                if residual_left > self.threshold:
                    self.largest[square] = residual_left
                else:
                    self.codes[square] = MODEL_UPDATE_THRESHOLD_PER_CYCLE

    def n_iter(self):
        """The iterations for the next turn."""
        n_left = self.max_iter - self.total["iterations_performed"]
        n_to_clean = max(1, np.count_nonzero(self.largest > self.threshold))
        return min(n_left, max(_SMALLEST_N_ITER, n_left // n_to_clean))

    def add(self, square, found, start, stop, psf_shape):
        """Count a turn of a square with the results ``found``. The response to its components,
        which are from the pixel ``start`` up to ``stop``, has changed the residual as far as
        a PSF with ``psf_shape`` goes."""
        self.codes[square] = _stop_code(found)
        for name in ("iterations_performed", *COMPONENT_COUNT_FIELDS):
            if name in found:
                self.total[name] = self.total.get(name, 0) + int(found[name])
        self.largest[square] = -1.0
        if self.codes[square] == MODEL_UPDATE_CONTINUE:
            return
        reach = np.array(psf_shape) // 2
        is_near = np.all(
            (self.first < stop + reach) & (self.last > start - reach), axis=1
        )
        others = np.flatnonzero(is_near & (self.largest >= 0.0))
        self.largest[others] = self._largest_residuals(others)

    def results(self):
        """The counts of all turns and the stop code of the plane."""
        self._let_unfinished_wait()
        of_squares = list(self.codes.values())
        n_diverged = of_squares.count(MODEL_UPDATE_DIVERGENCE)
        if self.max_iter <= 0 or MODEL_UPDATE_CONTINUE in of_squares:
            code = MODEL_UPDATE_CONTINUE
        elif not of_squares:
            is_number = np.isfinite(self.largest).all()
            code = (
                MODEL_UPDATE_THRESHOLD_PER_CYCLE if is_number else MODEL_UPDATE_CONTINUE
            )
        elif n_diverged:
            code = MODEL_UPDATE_DIVERGENCE
        elif self.is_above_threshold():
            code = MODEL_UPDATE_MAX_ITER_PER_CYCLE
        else:
            is_same = len(set(of_squares)) == 1
            code = of_squares[0] if is_same else MODEL_UPDATE_ALGORITHM
        return {**self.total, "n_diverged_windows": n_diverged, "stop_code": code}


def _clean_squares(
    planes,
    region_of_square,
    read_region,
    clean_square,
    processing_function_threads,
    n_planes_at_once=1,
):
    """Give the squares of some planes their turns, until none needs one.

    Parameters
    ----------
    planes : list of _Plane
        Changed in place.
    region_of_square : numpy.ndarray of int, [square]
    read_region : callable
        ``read_region(region)`` gives the functions ``[order, l_window, m_window]`` of a
        region and their factor.
    clean_square : callable
        ``clean_square(plane, square, response)`` gives a square of a plane its turn, with
        what ``read_region`` returned.
    processing_function_threads : int
        For all planes together.
    n_planes_at_once : int, optional
    """
    threshold = np.array([plane.threshold for plane in planes])
    # A plane by itself has the factor 1.
    to_one_level = np.divide(
        threshold.max(initial=0.0),
        threshold,
        out=np.ones_like(threshold),
        where=threshold > 0,
    )
    with ThreadPoolExecutor(n_planes_at_once) as pool:
        while True:
            waiting = [
                (plane, factor)
                for plane, factor in zip(planes, to_one_level, strict=True)
                if not plane.is_ready()
            ]
            if not waiting:
                return
            largest = np.array([plane.largest * factor for plane, factor in waiting])
            # One that is not a number is the first. The deconvolver then does nothing.
            leading, square = np.unravel_index(np.argmax(largest), largest.shape)
            in_turn = [
                plane
                for number, (plane, _) in enumerate(waiting)
                if number == leading or plane.largest[square] > plane.threshold
            ]
            response = read_region(int(region_of_square[square]))
            turn = functools.partial(
                clean_square, square=int(square), response=response
            )
            n_at_once = min(len(in_turn), n_planes_at_once)
            for plane in in_turn:
                plane.n_threads = max(1, processing_function_threads // n_at_once)
                plane.alone_in_turn = len(in_turn) == 1
            if n_at_once == 1:
                for plane in in_turn:
                    turn(plane)
            else:
                list(pool.map(turn, in_turn))
            # Before the functions of the next region are read.
            del response, turn


def _stop_code(found):
    """The stop code of one run of the deconvolver. Asp has none for a limit of iterations
    that its first components spend."""
    code = int(found["stop_code"])
    if code in (MODEL_UPDATE_CONTINUE, MODEL_UPDATE_MAX_ITER_PER_CYCLE):
        did_nothing = found["iterations_performed"] == 0
        code = MODEL_UPDATE_CONTINUE if did_nothing else MODEL_UPDATE_MAX_ITER_PER_CYCLE
    return code


# --- one turn -------------------------------------------------------------------------------------


def _limits_of_window(first, last, shape, with_border):
    """The first pixel of the window of a square (from ``first`` to before ``last``) and the
    one after its last, and the width of the border around it, each ``[..., 2]``."""
    beside = (last - first + 1) // 2
    start = np.maximum(first - beside, 0)
    stop = np.minimum(last + beside, shape)
    return start, stop, (stop - start) // 2 * with_border


def _box_of_mask(mask, start, stop):
    """The smallest part of a window that has all of its pixels in the mask: its first pixel
    and the one after its last. A window without such a pixel stays as it is."""
    is_inside = mask[slices(start, stop)] != 0
    rows, columns = (np.flatnonzero(is_inside.any(axis=axis)) for axis in (1, 0))
    if not len(rows):
        return start, stop
    return start + [rows[0], columns[0]], start + [rows[-1] + 1, columns[-1] + 1]


def _clean_square_of_pixels(
    deconvolver,
    plane,
    square,
    response,
    *,
    n_planes_at_once: int | None = None,
    kernels: str | dict | None = None,
):
    """The turn of a square of an image with a deconvolver of pixels. ``response`` has the PSF
    of its region.

    Parameters
    ----------
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    psf = response[0][0]
    with_border = not DECONVOLVERS[deconvolver].subtracts_double_size_psf
    first, last = plane.first[square], plane.last[square]
    start, stop, border = _limits_of_window(
        first, last, plane.residual.shape[1:], with_border
    )
    if plane.mask is not None and not with_border:
        start, stop = _box_of_mask(plane.mask, start, stop)
    found, components = _clean_window(
        deconvolver,
        plane,
        (start, stop, border),
        psf,
        n_planes_at_once=n_planes_at_once,
        kernels=kernels,
    )
    # What the window has of the square.
    here, end = np.clip([first, last], start, stop)
    components = components[slices(here - start + border, end - start + border)]
    places = np.nonzero(components)
    plane.keep(tuple(np.add(places, here[:, None])), components[places][:, None])
    subtract_response(
        plane.residual,
        components[None],
        here,
        psf[None],
        plane.n_threads,
        kernels=kernels,
    )
    plane.add(square, found, here, end, psf.shape)


class _PreparedFunctions:
    """The functions of a region, cut to a window, as the deconvolver has prepared them for
    the planes of a turn. Only those of the last window are in memory."""

    def __init__(self, deconvolver, region_of_square):
        self._deconvolver = DECONVOLVERS[deconvolver]
        self._region_of_square = region_of_square
        self._one_region = len(np.unique(region_of_square)) == 1
        self._window = self._prepared = None

    def of_window(self, square, functions, size, dtype, plane):
        """Those of the region of a square, which come as ``functions [order, l, m]``, for a
        window with ``size`` pixels along ``l`` and ``m``."""
        window = (int(self._region_of_square[square]), *size.tolist())
        share = self._one_region or not plane.alone_in_turn
        if not share:
            # Only the array is needed. The kernel can then limit the PSF
            # responses to the reach of the mask of this one plane.
            self._window = self._prepared = None
        elif window == self._window:
            return self._prepared
        psf = np.empty((len(functions), *size), dtype)
        for order, function in enumerate(functions):
            psf[order] = cut_psf(function, size)
        if not share:
            return psf
        self._prepared = self._deconvolver.prepare_psf(
            psf, plane.params, plane.n_threads, earlier=self._prepared
        )
        self._window = window
        return self._prepared


def _clean_square_of_terms(
    deconvolver,
    prepared_functions,
    plane,
    square,
    response,
    *,
    kernels: str | dict | None = None,
):
    """The turn of a square with a deconvolver for Taylor terms. ``response`` has the
    functions of its region, one for each order, and the factor.

    Parameters
    ----------
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    functions, factor = response
    n_terms = len(factor)
    residual = plane.residual[:n_terms]
    n_pixel = np.array(residual.shape[1:])
    first, last = plane.first[square], plane.last[square]
    start, stop, _ = _limits_of_window(first, last, n_pixel, False)
    start, stop = _box_of_mask(plane.mask, start, stop)

    # The window around the box of the mask: the residual as it is, and 0 beyond the image.
    size = DECONVOLVERS[deconvolver].window_size(stop - start, plane.params)
    psf = prepared_functions.of_window(square, functions, size, residual.dtype, plane)
    corner = start - (size - (stop - start)) // 2
    window = np.zeros((n_terms, *size), residual.dtype)
    here, end = np.maximum(corner, 0), np.minimum(corner + size, n_pixel)
    window[(slice(None), *slices(here - corner, end - corner))] = residual[
        (slice(None), *slices(here, end))
    ]
    mask = np.zeros(size, bool)
    mask[slices(start - corner, stop - corner)] = plane.mask[slices(start, stop)]
    found, pixels, terms = clean_orthonormal_terms(
        deconvolver,
        window,
        psf,
        factor,
        mask,
        plane.n_iter(),
        plane.threshold,
        plane.params,
        plane.n_threads,
        update_residual=False,
        kernels=kernels,
    )
    del window, mask

    # What the window has of the square.
    here, end = np.clip([first, last], here, end)
    places = np.array(np.divmod(pixels, size[1])) + corner[:, None]
    is_inside = np.all((places.T >= here) & (places.T < end), axis=1)
    places, terms = places[:, is_inside], terms[is_inside]
    plane.keep(tuple(places), terms)
    subtract_response_of_terms(
        residual, places, terms, functions, factor, plane.n_threads, kernels=kernels
    )
    plane.add(square, found, here, end, functions.shape[1:])


def _run_on_pixels(
    deconvolver,
    residual,
    psf,
    model,
    mask,
    max_iter,
    threshold,
    params,
    processing_function_threads,
    with_history=False,
    *,
    n_planes_at_once: int | None = None,
    kernels: str | dict | None = None,
):
    """:func:`~astroviper.processing_functions.imaging.model_update.clean_orthonormal_terms.clean_one_plane`
    with the part of the PSF of a region that the deconvolver needs for a window.

    Parameters
    ----------
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    n_window = 2 if DECONVOLVERS[deconvolver].subtracts_double_size_psf else 1
    return clean_one_plane(
        deconvolver,
        residual,
        cut_psf(psf, n_window * np.array(residual.shape), residual.dtype),
        model,
        mask,
        max_iter,
        threshold,
        {**params, "record_iteration_history": with_history},
        processing_function_threads,
        n_planes_at_once=n_planes_at_once,
        kernels=kernels,
    )


def _clean_window(
    deconvolver,
    plane,
    limits,
    psf,
    *,
    n_planes_at_once: int | None = None,
    kernels: str | dict | None = None,
):
    """Clean the window of a plane with the ``limits`` that :func:`_window` takes, and leave
    the residual as it is. Returns the counts and the stop code, and the components with those
    in the border.

    Only a window that diverges is cleaned with a history of the iterations: the kernel for
    the graphics card records none.

    Parameters
    ----------
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """

    def run(n_iter, with_history=False):
        """The results, the components, and the RMS inside the mask before the iterations."""
        part, mask = _window(plane.residual[0], plane.mask, *limits)
        rms = None
        if with_history:
            rms = np.sqrt(np.mean(part[mask > 0.99] ** 2, dtype=float))
        components = np.zeros_like(part)
        found = _run_on_pixels(
            deconvolver,
            part,
            psf,
            components,
            mask,
            n_iter,
            plane.threshold,
            plane.params,
            plane.n_threads,
            with_history,
            n_planes_at_once=n_planes_at_once,
            kernels=kernels,
        )
        return found, components, rms

    n_iter = plane.n_iter()
    found, components, _ = run(n_iter)
    if found["stop_code"] == MODEL_UPDATE_DIVERGENCE:
        del components
        found, _, rms_before = run(n_iter, with_history=True)
        n_best = np.nanargmin([rms_before, *found["iteration_residual_rms"]])
        found, components, _ = run(int(n_best))
        found["stop_code"] = MODEL_UPDATE_DIVERGENCE
    return found, components


def _window(residual, mask, start, stop, border):
    """The residual and the mask of the pixels from ``start`` up to ``stop``, with
    ``border`` more pixels on each side that are outside the mask.

    With a mask the border has the residual outside of it, where a deconvolver measures the
    noise. The rest of it is 0.
    """
    window, inside = slices(start, stop), slices(border, border + stop - start)
    if not np.any(border):
        part = residual[window].copy()
        return part, np.ones(part.shape, bool) if mask is None else mask[window].copy()
    shape = stop - start + 2 * border
    part = np.zeros(shape, residual.dtype)
    part_mask = np.zeros(shape, bool if mask is None else mask.dtype)
    if mask is not None:
        here = np.maximum(start - border, 0), np.minimum(stop + border, residual.shape)
        there = slices(*(place - start + border for place in here))
        part[there] = np.where(mask[slices(*here)], 0.0, residual[slices(*here)])
    part[inside] = residual[window]
    part_mask[inside] = True if mask is None else mask[window]
    return part, part_mask
