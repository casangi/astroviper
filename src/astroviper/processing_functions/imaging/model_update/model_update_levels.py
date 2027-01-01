"""The levels of a model update: which pixels it cleans first, and how deep.

With one level a model update cleans all pixels of the mask down to the same part of the
peak. With two levels it cleans the point sources that the sky model has already deeper than
the rest, and it looks for new sources in small steps:

- Sidelobes move the peak of a faint source by a pixel. A component there stays in the sky
  model, and the residual hardly shows it. So new places are safe only down to about half of
  the peak. One search from the peak down to this level finds several sources at once, and
  the sidelobes of those that it has cleaned halfway move the peak of the faintest one.
- More flux at a pixel that has a component does no harm, if the source is a point at the
  centre of this pixel. So a model update can take away most of what is left of a known
  source. If a pixel beside it has a component, too, both are cleaned, and the wrong one loses
  its flux. When only the larger one was cleaned the other one stayed, and the largest error
  in 60 crowded images became 1.7 times as large.
- In extended emission the pixels with a component are places like all others. If they alone
  are cleaned deeper, the sky model gets the flux of the pixels between them.
- A source between the centres of the pixels needs components at several of them. If they
  alone are cleaned deeper, they get more and more flux of both signs.
"""

import functools

import numpy as np

from astroviper.processing_functions.image_analysis.image_statistics import (
    SCAN_BLOCK_ELEMENTS,
    plane_abs_max,
)
from astroviper.processing_functions.imaging.utils.cycle_control import (
    MODEL_UPDATE_DIVERGENCE,
    MODEL_UPDATE_MAX_ITER_PER_CYCLE,
    MODEL_UPDATE_THRESHOLD_PER_CYCLE,
)
from astroviper.processing_functions.imaging.utils.imaging_dict import (
    COMPONENT_COUNT_FIELDS,
    ITERATION_HISTORY_FIELDS,
)

# One step of the search for new sources goes down to this part of the largest residual.
# Measured without noise in 104 fields with 20 sources of 1 Jy to 1 mJy at the centres of
# pixels: with one step down to half of the peak 39 of the restored images had errors of 1e-5
# to 8e-4 Jy, and with this value 26, of 1e-5 to 3e-4 Jy.
_SEARCH_STEP = 0.7
# The ring of pixels around a component, in widths of the clean beam: far enough for a point
# source to fall off, near enough to leave out its neighbours.
_RING = (0.3, 0.8)
# Smallest measure of a point source (point_source_pixels). A pixel on a line that is narrower
# than the beam, as a jet or the edge of a shell, has 0.57.
_SMALLEST_MEASURE = 0.7
# Largest distance of a point source from the centre of its pixel, |along l| + |along m| in
# pixels.
_LARGEST_OFFSET = 0.4


def pixels_to_widths(beam, cell):
    """What a step in the image is in widths of the clean beam.

    Parameters
    ----------
    beam, cell : array_like, [3] and [2]
        See :func:`make_ring`.

    Returns
    -------
    numpy.ndarray, [2, 2]
        Makes a step along the major and the minor axis, in units of these, from one along
        ``l`` and ``m`` in pixels.
    """
    major, minor, position_angle = beam
    # The position angle goes from m towards l.
    sine, cosine = np.sin(position_angle), np.cos(position_angle)
    return np.array([[sine, cosine], [cosine, -sine]]) * cell / [[major], [minor]]


def make_ring(beam, cell, distances=_RING, *, width=1.0):
    """What a point source looks like in the pixels around it.

    Parameters
    ----------
    beam : array_like, [3]
        ``[major, minor, pa]`` of the clean beam in radians: FWHM and position angle.
    cell : array_like, [2]
        Step of the coordinates ``l`` and ``m`` from one pixel to the next in radians, with
        its sign.
    distances : tuple of float, optional
        The inner and the outer edge of the ring, in widths of the clean beam.
    width : float or numpy.ndarray, [n_component], optional
        How many times as wide as the clean beam a point source is, at the pixel of each
        component if they differ. Default 1.

    Returns
    -------
    steps : numpy.ndarray of int, [n, 2]
        Pixels along ``l`` and ``m`` from a component to each pixel of the ring. The step at
        the end is the opposite of the first one, and so on. Without a clean beam, or with
        one that is narrower than 1.25 pixels in both directions, the ring is empty.
    mean_of_point_source : float or numpy.ndarray, [n_component]
        Mean of a point source with the peak 1 over the ring.
    offset_of_difference : numpy.ndarray, [2, 2] or [2, 2, n_component]
        Gives the distance of a point source with the flux 1 from a pixel, along ``l`` and
        ``m`` in pixels, from the differences between the pixel after and the one before it
        along ``l`` and ``m``.
    """
    major, minor = (float(value) for value in beam[:2])
    if not np.min([major, minor]) > 0:
        return np.zeros((0, 2), dtype=int), 0.0, np.zeros((2, 2))
    to_widths = pixels_to_widths(beam, cell)
    # Eight pixels over the width of the beam are enough: of a wider one take every second,
    # every third, and so on.
    stride = np.maximum(1, min(major, minor) / np.abs(cell) // 8).astype(int)
    n_l, n_m = np.ceil(distances[1] * max(major, minor) / np.abs(cell) / stride).astype(
        int
    )
    steps = stride * np.mgrid[-n_l : n_l + 1, -n_m : n_m + 1].reshape(2, -1).T
    distance = np.hypot(*(to_widths @ steps.T))
    is_in_ring = (distance > distances[0]) & (distance <= distances[1])
    square = np.square(width)
    of_point_source = 0.5 ** (4 * np.divide.outer(distance[is_in_ring] ** 2, square))
    # A point source is exp(-x @ curvature @ x / 2). Beside its peak its slope is the distance
    # times the curvature. The difference over two pixels is 2 exp(-curvature / 2) times the
    # slope.
    curvature = 8 * np.log(2) * to_widths.T @ to_widths
    offset_of_difference = np.multiply.outer(np.linalg.inv(curvature), square)
    offset_of_difference *= np.exp(np.divide.outer(np.diag(curvature), square) / 2) / 2
    mean_of_point_source = of_point_source.mean(axis=0) if len(of_point_source) else 0.0
    return steps[is_in_ring], mean_of_point_source, offset_of_difference


def point_source_pixels(residual, model, mask, threshold, ring):
    """The pixels with a component where the residual looks like a point source.

    The measure is how far the residual falls off around the pixel: ``(1 - <r> / r) /
    (1 - <b>)``, with the residual ``r`` at the pixel, its mean ``<r>`` over the ring and the
    mean ``<b>`` of a point source there. It is 1 for a point source, 0.64 for a source as
    wide as the clean beam, 0.57 for a line that is narrower than the beam, 0.3 for a source
    of twice its width and 0 for even emission. A slope does not change the mean over the
    ring, so a strong source beside the pixel hardly changes the measure. For the same reason
    a pixel of the ring that lies outside of the image is replaced by the opposite one.

    A source beside the centre of the pixel has almost the same measure, but it leaves a
    slope there. The slope and the flux of the source, which is the component and the
    residual together, tell how far it is away.

    In a continuum image a point source is not as wide as the clean beam where the antennas
    see it at the low frequencies only, or if it has a spectrum. With a band from 2 to 4 GHz
    the measure would be 0.65 where the primary beam is 0.1, and between 0.8 and 1.2 at the
    centre. With the width of each source it is 1 again.

    Parameters
    ----------
    residual : numpy.ndarray, [term, l, m]
        One image plane, or the Taylor terms of one. For several terms all products are sums
        over them.
    model : numpy.ndarray or tuple
        The flux of the components in the sky model, in the terms and units of ``residual``:
        an image with the shape of ``residual``, or the pixels that have one, as ascending
        indices into the flat plane, and their flux ``[term, n]``.
    mask : numpy.ndarray or None, [l, m]
        Clean mask; ``None`` for the whole plane.
    threshold : float
        Level down to which these pixels are to be cleaned.
    ring : tuple or callable
        From :func:`make_ring`, for all pixels. If point sources differ in their width: a
        callable that takes pixels, as indices into the flat plane, with the terms
        ``[term, n]`` of a source at each of them, and returns the ring for these sources.

    Returns
    -------
    numpy.ndarray of int, [n]
        Indices into the flat plane; none if no such pixel is above ``threshold``. If one is,
        those below it are there, too, because the sidelobes of its flux change them.
    """
    found, is_above = [np.zeros(0, dtype=np.intp)], False
    ring_of = ring if callable(ring) else lambda pixels, sources: ring
    n_step = len(ring_of(found[0], np.zeros((len(residual), 0)))[0])
    n_at_a_time = max(1, SCAN_BLOCK_ELEMENTS // max(1, n_step))
    for pixels, components in _components(model, mask) if n_step else ():
        for start in range(0, len(pixels), n_at_a_time):
            some = slice(start, start + n_at_a_time)
            here, squared = find_point_sources(
                residual, components[:, some], pixels[some], ring_of
            )
            is_above |= bool(np.any(squared > threshold**2))
            found.append(here)
    return np.concatenate(found) if is_above else found[0]


def _components(model, mask):
    """The pixels in the mask that have a component, as indices into the flat plane, and
    their flux ``[term, n]``; those of an image for some rows at a time."""
    if isinstance(model, tuple):
        pixels, components = model
        has_component = np.logical_or.reduce(components)
        if mask is not None:
            has_component &= mask[np.divmod(pixels, mask.shape[1])] != 0
        yield pixels[has_component], components[:, has_component]
        return
    n_term, n_l, n_m = model.shape
    n_row = max(1, SCAN_BLOCK_ELEMENTS // n_m)
    for first in range(0, n_l, n_row):
        rows = slice(first, first + n_row)
        has_component = np.logical_or.reduce(model[:, rows])
        if mask is not None:
            has_component &= mask[rows] != 0
        pixels = np.flatnonzero(has_component)
        components = model[:, rows].reshape(n_term, -1)[:, pixels]
        yield first * n_m + pixels, components


def smallest_fall(ring):
    """The least that the residual falls off from the pixel of a point source to its ring, as
    a part of the value at the pixel (:func:`point_source_pixels`).

    Parameters
    ----------
    ring : tuple
        From :func:`make_ring`.
    """
    return _SMALLEST_MEASURE * (1.0 - ring[1])


def look_for_point_sources(residual, components, pixels, ring):
    """Where the residual looks like a point source, and where this source lies.

    Parameters
    ----------
    residual, ring
        As for :func:`point_source_pixels`, which has the measure and the smallest value of
        a point source.
    components : numpy.ndarray
        The model at each pixel, shape (term, pixel).
    pixels : numpy.ndarray of int, [n]
        Indices into the flat plane.

    Returns
    -------
    pixels : numpy.ndarray of int, [n_found]
        Those of the ``pixels`` where the residual falls off like a point source.
    squared : numpy.ndarray, [n_found]
        The square of the residual there.
    offset : numpy.ndarray, [2, n_found]
        Distance of the source from the centre of the pixel along ``l`` and ``m``, in pixels.
        Infinite at a blank pixel. A component cancelled exactly by its
        residual has zero offset so the next step can remove it.
    """
    ring_of = ring if callable(ring) else lambda pixels, sources: ring
    n_term, n_l, n_m = residual.shape
    residual = residual.reshape(n_term, -1)

    value = residual[:, pixels].astype(float)
    of_sources = ring_of(pixels, value)
    steps = of_sources[0]
    squared = np.einsum("tn,tn->n", value, value)
    # The ring, [step, pixel]. A pixel whose opposite one lies outside of the image counts
    # twice.
    l, m = np.divmod(pixels, n_m)
    ring_l, ring_m = l + steps[:, :1], m + steps[:, 1:]
    is_inside = (ring_l >= 0) & (ring_l < n_l) & (ring_m >= 0) & (ring_m < n_m)
    weight = is_inside * (2.0 - is_inside[::-1])
    around = residual[:, np.where(is_inside, ring_l * n_m + ring_m, pixels)]
    around = np.einsum("tsn,sn->tn", around, weight) / np.maximum(weight.sum(axis=0), 1)
    fall = squared - np.einsum("tn,tn->n", value, around)
    is_point = fall >= smallest_fall(of_sources) * squared

    pixels, squared = pixels[is_point], squared[is_point]
    flux = value[:, is_point] + components[:, is_point]
    offset = _source_offsets(residual, (n_l, n_m), flux, pixels, ring)
    # A negative residual can cancel a spurious component exactly.
    # It then needs cleaning at that pixel, with no position to fit.
    cancelled = ~flux.any(axis=0) & components[:, is_point].any(axis=0)
    offset[:, cancelled] = 0
    return pixels, squared, offset


def _source_offsets(residual, shape, flux, pixels, ring):
    """Offsets of components from their pixels in the two image directions."""
    n_l, n_m = shape
    l, m = np.divmod(pixels, n_m)
    difference = np.zeros((2, *flux.shape))
    for axis, (place, size, step) in enumerate(((l, n_l, n_m), (m, n_m, 1))):
        # At the edge of the image nothing tells the slope across it.
        step = np.where((place > 0) & (place < size - 1), step, 0)
        difference[axis] = residual[:, pixels + step]
        difference[axis] -= residual[:, pixels - step]
    if callable(ring):
        _, _, offset_of_difference = ring(pixels, flux)
        moment = np.einsum(
            "ab...,b...->a...",
            offset_of_difference,
            np.einsum("atn,tn->an", difference, flux),
        )
    else:
        moment = np.einsum("ab,btn,tn->an", ring[2], difference, flux)
    flux_squared = np.einsum("tn,tn->n", flux, flux)
    offset = np.divide(
        moment, flux_squared, out=np.full_like(moment, np.inf), where=flux_squared > 0.0
    )
    return offset


def find_point_sources(residual, components, pixels, ring_of):
    """Those of some pixels where the residual looks like a point source at the centre of the
    pixel, by the measure and the distance of :func:`point_source_pixels`.

    Parameters
    ----------
    residual : numpy.ndarray, [term, l, m]
    components : numpy.ndarray, [term, n]
        The flux in the sky model at each of the pixels.
    pixels : numpy.ndarray of int, [n]
        Indices into the flat plane.
    ring_of : callable
        The ``ring`` of :func:`point_source_pixels`, as a callable.

    Returns
    -------
    pixels : numpy.ndarray of int
    squared : numpy.ndarray
        The square of the residual at each of them.
    """
    pixels, squared, offset = look_for_point_sources(
        residual, components, pixels, ring_of
    )
    near = np.abs(offset).sum(axis=0) <= _LARGEST_OFFSET
    return pixels[near], squared[near]


def is_at_centre(residual, flux, pixels, ring_of):
    """Whether sources are at the centre of their pixels, from the slope of the residual.

    Parameters
    ----------
    residual : numpy.ndarray, [term, l, m]
    flux : numpy.ndarray, [term, n]
        That of each source: its component and the residual at the pixel together.
    pixels, ring_of
        See :func:`find_point_sources`.

    Returns
    -------
    numpy.ndarray of bool, [n]
    """
    n_term, n_l, n_m = residual.shape
    offset = _source_offsets(
        residual.reshape(n_term, -1), (n_l, n_m), flux, pixels, ring_of
    )
    return np.abs(offset).sum(axis=0) <= _LARGEST_OFFSET


def model_update_levels(
    residual, model, mask, threshold_per_cycle, refinement_threshold_per_cycle, ring
):
    """The steps of the model update of one plane.

    The point sources that the sky model has come first. Then the search for new sources goes
    down in steps, and after each of them come the point sources that are known by then. The
    caller cleans what it is given before it asks for the next step, and stops if a search
    does nothing.

    A plane of an image cube has one term. The axis is there for the images whose terms have
    their components at the same pixels, as the Taylor terms of a continuum image.

    Parameters
    ----------
    residual : numpy.ndarray, [term, l, m]
        One image plane, or the Taylor terms of one. Read for each step anew.
    model : numpy.ndarray or callable
        The flux of the components in the sky model, as an image with the shape of
        ``residual`` that is read for each step anew, or a function without arguments that
        gives the pixels and the flux of :func:`point_source_pixels` for each step.
    mask : numpy.ndarray or None, [l, m]
        Clean mask; ``None`` for the whole plane.
    threshold_per_cycle : float
        Level of the last search.
    refinement_threshold_per_cycle : float
        Level of the known point sources.
    ring : tuple or callable
        See :func:`point_source_pixels`.

    Yields
    ------
    pixels : numpy.ndarray of int or None, [n]
        The pixels where this step may place a component, as indices into the flat plane.
        ``None`` for a search: all pixels of the mask.
    threshold : float
        The level down to which this step cleans.
    """
    if not np.isfinite(largest_residual(residual, mask)):
        # The deconvolvers do nothing in such a plane.
        return
    level = np.inf
    while True:
        pixels = point_source_pixels(
            residual,
            model() if callable(model) else model,
            mask,
            refinement_threshold_per_cycle,
            ring,
        )
        if len(pixels):
            yield pixels, refinement_threshold_per_cycle
        largest = largest_residual(residual, mask)
        if level <= threshold_per_cycle or not largest > threshold_per_cycle:
            return
        level = max(_SEARCH_STEP * min(level, largest), threshold_per_cycle)
        yield None, level


def largest_residual(residual, mask):
    """The largest residual in the mask.

    Parameters
    ----------
    residual : numpy.ndarray, [term, l, m]
        One image plane, or the Taylor terms of one.
    mask : numpy.ndarray or None, [l, m]

    Returns
    -------
    float
        The largest absolute value; of several terms the largest root of the sum of their
        squares. It is 0 for an empty mask, and not a number if a pixel in the mask is not.
    """
    if len(residual) == 1:
        return plane_abs_max(residual[0], mask)
    n_row = max(1, SCAN_BLOCK_ELEMENTS // residual.shape[2])
    largest = 0.0
    for first in range(0, residual.shape[1], n_row):
        rows = residual[:, first : first + n_row]
        size = np.sqrt(np.einsum("tlm,tlm->lm", rows, rows))
        if mask is not None:
            size[mask[first : first + n_row] == 0] = 0.0
        largest = np.maximum(largest, size.max())
    return float(largest)


def model_update_in_levels(
    clean,
    residual_cube,
    model_cube,
    mask_cube,
    max_iter_per_cycle_updated,
    threshold_per_cycle,
    refinement_threshold_per_cycle,
    ring_of_plane,
):
    """Run one model update in the steps of :func:`model_update_levels`.

    All planes take their steps together, so a deconvolver can clean several at the same
    time. A plane ends when it has no step left, when its iterations are spent, or when a
    search diverges or does nothing. If only a window of a plane diverges, its other windows
    go on with the next step. A step at the known point sources that diverges ends only
    itself: the deconvolver sees nothing but these few pixels there, and two components side
    by side are enough to raise their RMS. It gets at most half of the iterations that are
    left, so that some remain for the search.

    Parameters
    ----------
    clean : callable
        ``clean(mask_cube, max_iter_per_cycle_updated, threshold_per_cycle)`` runs the
        deconvolver once for all planes, in place, and returns its results. A plane with 0
        iterations stays as it is.
    residual_cube : numpy.ndarray, [time, frequency, polarization, term, l, m]
        Image planes, each with one term, or the Taylor terms of a continuum image. Changed
        in place by ``clean``.
    model_cube : numpy.ndarray or callable
        The sky model, changed by ``clean``: with the shape of ``residual_cube``, or a
        function ``(time, frequency, polarization)`` that gives the components of a plane as
        :func:`point_source_pixels` takes them.
    mask_cube : numpy.ndarray or None, [time, frequency, polarization, l, m]
        Clean mask; ``None`` for none.
    max_iter_per_cycle_updated : numpy.ndarray of int, [time, frequency, polarization]
        Iterations of each plane, for all of its steps together.
    threshold_per_cycle : numpy.ndarray, [time, frequency, polarization]
        Level down to which each plane looks for new sources.
    refinement_threshold_per_cycle : numpy.ndarray, [time, frequency, polarization]
        Level of the point sources that are known.
    ring_of_plane : callable
        ``ring_of_plane(time, frequency, polarization)`` gives the ``ring`` that
        :func:`point_source_pixels` takes.

    Returns
    -------
    dict
        ``iterations_performed``, ``stop_code``, ``diverged`` and those of the counts of
        components and of the iteration history that the deconvolver has. The counts are the
        sums over the steps and the history has them one after the other, but
        ``n_diverged_windows`` counts only those of the searches. The stop code is that for
        divergence if a search or a window in it diverged; else that for the iterations if
        they are spent; else that of the last search.
    """
    planes = residual_cube.shape[:3]
    n_left = np.array(max_iter_per_cycle_updated)
    steps = {}
    for plane in np.ndindex(planes):
        if n_left[plane] <= 0:
            steps[plane] = iter(())
            continue
        steps[plane] = model_update_levels(
            residual_cube[plane],
            functools.partial(model_cube, *plane)
            if callable(model_cube)
            else model_cube[plane],
            None if mask_cube is None else mask_cube[plane],
            float(threshold_per_cycle[plane]),
            float(refinement_threshold_per_cycle[plane]),
            ring_of_plane(*plane),
        )
    places = np.zeros((*planes, *residual_cube.shape[-2:]), dtype=bool)
    total = {}
    while steps:
        n_iter = np.zeros_like(n_left)
        level = np.array(threshold_per_cycle)
        is_search = np.zeros(planes, dtype=bool)
        for plane in list(steps):
            step = next(steps[plane], None)
            if step is None:
                del steps[plane]
                if total:
                    places[plane] = False
                    continue
                # The deconvolver itself tells why there is nothing to clean.
                step = None, threshold_per_cycle[plane]
            pixels, level[plane] = step
            is_search[plane] = pixels is None
            if pixels is None:
                n_iter[plane] = n_left[plane]
                places[plane] = True if mask_cube is None else mask_cube[plane]
            else:
                n_iter[plane] = (n_left[plane] + 1) // 2
                places[plane] = False
                places[plane].reshape(-1)[pixels] = True
        if total and not n_iter.any():
            break
        results = dict(clean(places, n_iter, level))
        n_done = np.asarray(results["iterations_performed"])
        n_left -= n_done.astype(n_left.dtype)
        # A step at the known point sources ends the model update only if it takes the last
        # iteration.
        stop_code = results["stop_code"] = np.array(results["stop_code"])
        stop_code[~is_search] = MODEL_UPDATE_THRESHOLD_PER_CYCLE
        stop_code[~is_search & (n_left <= 0)] = MODEL_UPDATE_MAX_ITER_PER_CYCLE
        n_windows = is_search * np.asarray(results.get("n_diverged_windows", 0))
        if "n_diverged_windows" in results:
            results["n_diverged_windows"] = n_windows
        _add_results(total, results, n_iter > 0)
        is_diverged = (stop_code == MODEL_UPDATE_DIVERGENCE) & (n_windows == 0)
        for plane in list(steps):
            if n_left[plane] <= 0 or (
                is_search[plane] and (n_done[plane] == 0 or is_diverged[plane])
            ):
                del steps[plane]
                places[plane] = False
    total["diverged"] = total["stop_code"] == MODEL_UPDATE_DIVERGENCE
    total["diverged"] |= np.asarray(total.get("n_diverged_windows", 0)) > 0
    total["stop_code"][total["diverged"]] = MODEL_UPDATE_DIVERGENCE
    return total


def _add_results(total, results, was_cleaned):
    """Add the results of one step to those of the steps before it, in place.
    ``was_cleaned`` are the planes that took part in it."""
    if not total:
        for name in ("stop_code", "iterations_performed", *COMPONENT_COUNT_FIELDS):
            if name in results:
                total[name] = np.array(results[name])
        for name in ITERATION_HISTORY_FIELDS:
            if name in results:
                total[name] = results[name]
    else:
        total["stop_code"][was_cleaned] = results["stop_code"][was_cleaned]
        for name in ("iterations_performed", *COMPONENT_COUNT_FIELDS):
            if name in results:
                total[name] = total.get(name, 0) + np.asarray(results[name])
        for name in ITERATION_HISTORY_FIELDS:
            if name in results:
                for time, channel, polarization in np.argwhere(was_cleaned):
                    of_channel = total[name][time][channel]
                    of_channel[polarization] = np.concatenate(
                        [
                            of_channel[polarization],
                            results[name][time][channel][polarization],
                        ]
                    )
