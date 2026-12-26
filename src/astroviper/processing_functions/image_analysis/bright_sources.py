"""The brightest sources of an image, their flux, and the part of a model that lies in
sources."""

import numpy as np

# The faintest source as a part of the brightest pixel: an image without noise shows its
# own errors below this.
_FAINTEST_SOURCE = 1e-4
# Two maxima are two sources if the brightness between them falls below this part of the
# fainter one.
_SADDLE = 0.5
# The steps to the neighbours of a pixel along l and m, each direction once.
_STEPS = ((0, 1), (1, -1), (1, 0), (1, 1))


def brightest_sources(
    brightness, noise, beam_width, n_sources=8, *, peak_times_noise=10.0, n_by_flux=3
):
    """Find the brightest sources of an image.

    The pixels above 5 times the noise are parted at their local maxima: each belongs to
    the maximum that is reached by going again and again to the brightest neighbour. The
    parts of two maxima are two sources if both maxima are above ``peak_times_noise`` times
    the noise and the brightness on the best way from one to the other falls below half of
    the fainter one; else they are one. So the wings of a bright source belong to it, not
    to a faint source beside it, a source with a smooth or a noisy surface is one, and two
    point sources that are more than about 1.4 beams apart are two. All sources above
    ``peak_times_noise`` times the noise count, however much brighter the brightest one is,
    down to 1e-4 of it.

    Parameters
    ----------
    brightness : array_like, [n_l, n_m]
        The image with the same noise at all places, as one that is not corrected for the
        primary beam. NaN counts as 0.
    noise : float
        In the unit of ``brightness``. 0 or NaN if it is not known.
    beam_width : float
        Full width at half maximum of the beam in pixels. The components of a model that
        are less than half of it apart are one source.
    n_sources : int, optional
        At most this many are chosen for their peak.
    peak_times_noise : float, optional
        Least brightness of the maximum of a source as a multiple of the noise.
    n_by_flux : int, optional
        So many sources with the most flux are chosen, too: an extended source can have a
        faint peak.

    Returns
    -------
    places : numpy.ndarray of int, [n, 2]
        The pixel ``(l, m)`` of the maximum of each source, from the brightest one on.
    sources : numpy.ndarray of int16, [n_l, n_m]
        1 to ``n`` in the pixels of a source, 0 outside of all sources.
    """
    bright = np.nan_to_num(np.asarray(brightness), posinf=0.0, neginf=0.0)
    noise = float(noise) if np.isfinite(noise) else 0.0
    largest = float(bright.max(initial=0.0))
    sources = np.zeros(bright.shape, dtype=np.int16)
    if largest <= 0.0:
        return np.empty((0, 2), dtype=int), sources

    faintest = max(peak_times_noise * noise, _FAINTEST_SOURCE * largest)
    edge = max(5.0 * noise, 0.5 * _FAINTEST_SOURCE * largest)
    pixels = np.flatnonzero(bright > edge)
    values = bright.ravel()[pixels]
    maxima, source = _join_maxima(values, _neighbours(pixels, bright.shape), faintest)

    places = np.stack(np.unravel_index(pixels[maxima], bright.shape), axis=1)
    flux = np.bincount(source, values, len(maxima))
    by_peak = np.unique(source)
    by_peak = by_peak[values[maxima[by_peak]] > faintest]
    by_peak = by_peak[np.argsort(-values[maxima[by_peak]], kind="stable")]
    window = max(1, int(np.ceil(0.5 * beam_width)))
    chosen = _far_from_each_other(places, by_peak, window, n_sources)
    by_flux = by_peak[np.argsort(-flux[by_peak], kind="stable")]
    most_flux = _far_from_each_other(places, by_flux, window, n_by_flux)
    chosen += _far_from_each_other(places, most_flux, window, n_by_flux, chosen)
    chosen = np.array(chosen, dtype=int)
    chosen = chosen[np.argsort(-values[maxima[chosen]], kind="stable")]
    number = np.zeros(len(maxima), dtype=np.int16)
    number[chosen] = np.arange(1, len(chosen) + 1)
    sources.ravel()[pixels] = number[source]
    return places[chosen], sources


def _far_from_each_other(places, order, window, n_most, others=()):
    """The first ``n_most`` numbers of the ``order`` whose ``places [n, 2]`` are more than
    ``window`` pixels away from those chosen before them and from those of the
    ``others``."""
    chosen, others = [], list(others)
    for index in order:
        if len(chosen) == n_most:
            break
        away = np.abs(places[others + chosen] - places[index]).max(axis=1, initial=0)
        if np.all(away > window):
            chosen.append(int(index))
    return chosen


def _neighbours(pixels, shape):
    """The pairs of neighbours among some pixels of an image.

    Parameters
    ----------
    pixels : numpy.ndarray of int, [n]
        Sorted, in the flat image.
    shape : (int, int)

    Returns
    -------
    list of (numpy.ndarray of int, numpy.ndarray of int)
        The places of the two pixels of each pair in ``pixels``, for each direction.
    """
    place = np.full(shape[0] * shape[1], -1, dtype=np.int32)
    place[pixels] = np.arange(len(pixels), dtype=np.int32)
    row, column = np.divmod(pixels, shape[1])
    pairs = []
    for along_l, along_m in _STEPS:
        inside = row + along_l < shape[0]
        inside &= (column + along_m >= 0) & (column + along_m < shape[1])
        first = np.flatnonzero(inside)
        second = place[pixels[first] + along_l * shape[1] + along_m]
        is_there = second >= 0
        pairs.append((first[is_there], second[is_there]))
    return pairs


def _join_maxima(values, pairs, faintest):
    """Part pixels at their local maxima and join the parts that are one source
    (:func:`brightest_sources`).

    Parameters
    ----------
    values : numpy.ndarray, [n]
        The brightness of the pixels.
    pairs : list of (numpy.ndarray of int, numpy.ndarray of int)
        Their neighbours (:func:`_neighbours`).
    faintest : float
        Least brightness of the maximum of a source of its own.

    Returns
    -------
    maxima : numpy.ndarray of int, [n_parts]
        The pixel of the maximum of each part.
    source : numpy.ndarray of int, [n]
        For each pixel the part whose maximum is that of its source.
    """
    # The brightest neighbour of each pixel, or the pixel itself.
    target, highest = np.arange(len(values), dtype=np.int32), values.copy()
    for one, other in pairs:
        for here, there in ((one, other), (other, one)):
            brightness = values[there]
            brighter = np.flatnonzero(brightness > highest[here])
            highest[here[brighter]] = brightness[brighter]
            target[here[brighter]] = there[brighter]
    is_maximum = target == np.arange(len(values))
    while True:
        further = target[target]
        if np.array_equal(further, target):
            break
        target = further
    maxima = np.flatnonzero(is_maximum)
    part = (np.cumsum(is_maximum, dtype=np.int32) - 1)[target]

    # The highest saddle between each pair of parts that touch each other.
    touching = []
    for one, other in pairs:
        first, second = part[one], part[other]
        touch = np.flatnonzero(first != second)
        first, second = first[touch], second[touch]
        between = np.minimum(values[one[touch]], values[other[touch]])
        touching.append((np.minimum(first, second), np.maximum(first, second), between))
    first, second, saddle = (
        np.concatenate(columns) for columns in zip(*touching, strict=True)
    )
    order = np.lexsort((-saddle, second, first))
    is_new = np.diff(first[order], prepend=-1) != 0
    is_new |= np.diff(second[order], prepend=-1) != 0
    order = order[is_new]
    order = order[np.argsort(-saddle[order], kind="stable")]
    joined = list(range(len(maxima)))
    peak = values[maxima].tolist()

    def source_of(index):
        while joined[index] != index:
            joined[index] = joined[joined[index]]
            index = joined[index]
        return index

    for one, other, between in zip(
        first[order].tolist(),
        second[order].tolist(),
        saddle[order].tolist(),
        strict=True,
    ):
        one, other = source_of(one), source_of(other)
        if one == other:
            continue
        if peak[one] < peak[other]:
            one, other = other, one
        if peak[other] <= faintest or between >= _SADDLE * peak[other]:
            joined[other] = one
    source = np.array([source_of(index) for index in joined], dtype=np.int64)
    return maxima, source[part]


def place_of_maximum(image, pixel):
    """The place of a maximum of an image between its pixels.

    It is that of the parabola in ``l`` and ``m`` through the logarithms of the brightest
    pixel and its neighbours: exact for a Gaussian, such as a point source with the
    restoring beam.

    Parameters
    ----------
    image : numpy.ndarray, [n_l, n_m]
    pixel : (int, int)
        The brightest pixel of the source.

    Returns
    -------
    numpy.ndarray, [2]
        In pixels along ``l`` and ``m``. NaN at the edge of the image, if one of the 9
        pixels is not above 0, and if the parabola has no maximum within one pixel.
    """
    unknown = np.full(2, np.nan)
    l_pixel, m_pixel = (int(index) for index in pixel)
    if min(l_pixel, m_pixel) < 1:
        return unknown
    part = image[l_pixel - 1 : l_pixel + 2, m_pixel - 1 : m_pixel + 2]
    part = np.asarray(part, dtype=np.float64)
    if part.shape != (3, 3) or not np.all(part > 0.0):
        return unknown
    part = np.log(part)
    slope = 0.5 * np.array([part[2, 1] - part[0, 1], part[1, 2] - part[1, 0]])
    across = 0.25 * (part[2, 2] - part[2, 0] - part[0, 2] + part[0, 0])
    along = np.array([part[2, 1] + part[0, 1], part[1, 2] + part[1, 0]])
    along -= 2.0 * part[1, 1]
    determinant = along[0] * along[1] - across**2
    if not (along[0] < 0.0 and determinant > 0.0):
        return unknown
    step = across * slope[::-1] - along[::-1] * slope
    step /= determinant
    if np.abs(step).max() > 1.0:
        return unknown
    return np.array([l_pixel, m_pixel]) + step


def pixels_near(chosen, distance):
    """The pixels of a plane that are at most ``distance`` pixels away from the ``chosen``
    ones, two planes of bool.

    Parameters
    ----------
    chosen : numpy.ndarray of bool, [n_l, n_m]
    distance : float
    """
    from scipy.ndimage import distance_transform_edt

    if not chosen.any():
        return np.zeros(chosen.shape, dtype=bool)
    return distance_transform_edt(~chosen) <= distance


def pixels_of_sources(sources, beam_width):
    """The pixels of each source and those at most one beam away from it, which hold its
    flux: the margin holds that of a faint source outside of the region in which it is
    brighter than the noise. The pixels of the other sources do not belong to them.

    Parameters
    ----------
    sources : numpy.ndarray of int, [n_l, n_m]
        As :func:`brightest_sources` returns it.
    beam_width : float
        Full width at half maximum of the beam in pixels.

    Returns
    -------
    list of tuple
        For each source the slices along ``l`` and ``m`` that hold it, and its pixels
        there, a plane of bool.
    """
    from scipy.ndimage import find_objects

    margin = int(np.ceil(beam_width))
    found = []
    for number, box in enumerate(find_objects(sources), start=1):
        box = tuple(
            slice(max(0, axis.start - margin), axis.stop + margin) for axis in box
        )
        numbers = sources[box]
        near = pixels_near(numbers == number, beam_width)
        found.append((box, near & ((numbers == 0) | (numbers == number))))
    return found


def flux_of_sources(planes, sources, beam_width):
    """The sums of images over the :func:`pixels_of_sources`.

    Parameters
    ----------
    planes : array_like, [..., n_l, n_m]
        NaN counts as 0.
    sources : numpy.ndarray of int, [n_l, n_m]
        As :func:`brightest_sources` returns it.
    beam_width : float
        Full width at half maximum of the beam in pixels.

    Returns
    -------
    sums : numpy.ndarray, [n_source, ...]
        In the unit of ``planes``: divide an image in Jy/beam by the pixels of a beam.
    n_pixels : numpy.ndarray of int, [n_source]
        The number of the pixels of each sum.
    """
    planes = np.asarray(planes)
    sums, n_pixels = [], []
    for box, near in pixels_of_sources(sources, beam_width):
        sums.append(
            np.nansum(planes[(..., *box)], axis=(-2, -1), where=near, dtype=np.float64)
        )
        n_pixels.append(np.count_nonzero(near))
    shape = (len(sums), *planes.shape[:-2])
    return np.reshape(sums, shape), np.array(n_pixels, dtype=int)


def model_flux_in_sources(
    model, restored, noise, beam_width, *, times_noise=5.0, level=None
):
    """The flux of a model, and the part of it that lies in sources of the restored image.

    A model that holds much flux outside of all sources has cleaned noise, or emission
    that is fainter than the noise of one beam.

    Parameters
    ----------
    model : xarray.DataArray
        ``(..., l, m)`` in Jy/pixel.
    restored : xarray.DataArray
        The restored image with the same dimensions, not corrected for the primary beam.
    noise : xarray.DataArray
        Its noise, with the dimensions other than ``l`` and ``m``.
    beam_width : float
        Full width at half maximum of the beam in pixels.
    times_noise : float, optional
        A source is where the absolute value of the restored image is above so many times
        the noise. A component of the model within one beam of it belongs to it.
    level : xarray.DataArray, optional
        ``(l, m)``, the primary beam. A model of the sky times the primary beam is divided
        by it for ``FLUX_IN_SOURCES``; a pixel without a level above 0 does not count there.

    Returns
    -------
    xarray.Dataset
        With the dimensions of ``noise``: ``FLUX``, the sum of the absolute values of the
        model, ``PART_IN_SOURCES``, the part of it in sources (NaN without a flux), and
        ``FLUX_IN_SOURCES``, the sum of the model in sources with its sign.
    """
    import xarray as xr
    from scipy.spatial import cKDTree

    level = 1.0 if level is None else level.where(level > 0).transpose("l", "m").values

    def plane(model, restored, noise):
        model = np.nan_to_num(model)
        size = np.abs(model)
        flux = size.sum(dtype=np.float64)
        if not flux > 0.0:
            return 0.0, np.nan, 0.0
        in_sources = np.abs(restored) > times_noise * noise
        # The distance of the few components outside, as that of pixels_near.
        places = np.argwhere((size > 0.0) & ~in_sources)
        if len(places) and in_sources.any():
            distance, _ = cKDTree(np.argwhere(in_sources)).query(
                places, distance_upper_bound=np.nextafter(beam_width, np.inf)
            )
            in_sources[tuple(places[np.isfinite(distance)].T)] = True
        part = size.sum(where=in_sources, dtype=np.float64) / flux
        on_sky = np.nansum(model / level, where=in_sources, dtype=np.float64)
        return flux, part, on_sky

    names = ("FLUX", "PART_IN_SOURCES", "FLUX_IN_SOURCES")
    found = xr.apply_ufunc(
        plane,
        model,
        restored,
        noise,
        input_core_dims=[["l", "m"], ["l", "m"], []],
        output_core_dims=[[]] * len(names),
        vectorize=True,
        join="override",
    )
    return xr.Dataset(dict(zip(names, found, strict=True)))
