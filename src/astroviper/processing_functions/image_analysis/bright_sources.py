"""The brightest sources of an image, their flux, and the part of a model that lies in
sources."""

import numpy as np

# The faintest pixel of a source as a part of its peak, and the faintest source as a part
# of the brightest pixel: an image without noise shows its own errors below this.
_EDGE_OF_PEAK = 0.01
_FAINTEST_SOURCE = 1e-4


def brightest_sources(
    brightness, noise, beam_width, n_sources=8, *, peak_times_noise=10.0
):
    """Find the brightest sources of an image.

    A source is the connected region about a local maximum that is brighter than 5 times
    the noise and than 1 % of this maximum, without the pixels of brighter sources. The
    fainter pixels above 5 times the noise from which the brightness rises to this region
    are its wings and belong to it, not to a fainter source beside it. A radio galaxy is
    one source, and two point sources that are more than about 3 beams apart are two. All
    sources above ``peak_times_noise`` times the noise count, however much brighter the
    brightest one is, down to 1e-4 of it.

    Parameters
    ----------
    brightness : array_like, [n_l, n_m]
        The image with the same noise at all places, as one that is not corrected for the
        primary beam. NaN counts as 0.
    noise : float
        In the unit of ``brightness``. 0 or NaN if it is not known.
    beam_width : float
        Full width at half maximum of the beam in pixels.
    n_sources : int, optional
        At most this many.
    peak_times_noise : float, optional
        Least brightness of the maximum of a source as a multiple of the noise.

    Returns
    -------
    places : numpy.ndarray of int, [n, 2]
        The pixel ``(l, m)`` of the maximum of each source, from the brightest one on.
    sources : numpy.ndarray of int16, [n_l, n_m]
        1 to ``n`` in the pixels of a source, 0 outside of all sources.
    """
    from scipy.ndimage import find_objects, label, maximum_filter

    bright = np.nan_to_num(np.asarray(brightness), posinf=0.0, neginf=0.0)
    noise = float(noise) if np.isfinite(noise) else 0.0
    largest = float(bright.max(initial=0.0))
    sources = np.zeros(bright.shape, dtype=np.int16)
    places = np.empty((0, 2), dtype=int)
    if largest <= 0.0:
        return places, sources

    edge = max(5.0 * noise, 0.5 * _FAINTEST_SOURCE * largest)
    faintest = max(peak_times_noise * noise, _FAINTEST_SOURCE * largest)
    window = 2 * max(1, int(np.ceil(0.5 * beam_width))) + 1
    is_maximum = bright > faintest
    is_maximum &= bright == maximum_filter(bright, window, mode="constant")
    found = np.argwhere(is_maximum)
    found = found[np.argsort(-bright[tuple(found.T)], kind="stable")]

    neighbours = np.ones((3, 3))
    regions, _ = label(bright > edge, neighbours)
    boxes, maxima = find_objects(regions), {}
    for place in found:
        if len(places) == n_sources:
            break
        if sources[tuple(place)]:
            continue
        region = regions[tuple(place)]
        box = boxes[region - 1]
        if region not in maxima:
            maxima[region] = _local_maxima(bright[box])
        is_free = (sources[box] == 0) & (regions[box] == region)
        inside = bright[box] > max(edge, _EDGE_OF_PEAK * bright[tuple(place)])
        parts, _ = label(inside & is_free, neighbours)
        source = parts == parts[tuple(place - [axis.start for axis in box])]
        source |= is_free & source.ravel()[maxima[region]]
        places = np.vstack([places, place])
        sources[box][source] = len(places)
    return places, sources


def _local_maxima(image):
    """For each pixel of an image the local maximum (its index in the flat image) that is
    reached by going again and again to the brightest of the 8 neighbours."""
    index = np.arange(image.size).reshape(image.shape)
    brightest, target = image.copy(), index.copy()
    for steps in np.argwhere(np.ones((3, 3))) - 1:
        here, there = (
            tuple(
                slice(max(0, sign * step), size + min(0, sign * step))
                for step, size in zip(steps, image.shape, strict=True)
            )
            for sign in (-1, 1)
        )
        is_brighter = image[there] > brightest[here]
        brightest[here][is_brighter] = image[there][is_brighter]
        target[here][is_brighter] = index[there][is_brighter]
    while True:
        further = target.ravel()[target]
        if np.array_equal(further, target):
            return target
        target = further


def flux_of_sources(planes, sources, beam_width):
    """The sums of images over sources and the pixels at most one beam away from them.

    The margin holds the flux of a faint source outside of the region in which it is
    brighter than the noise. The pixels of the other sources do not count.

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
    from scipy.ndimage import distance_transform_edt, find_objects

    planes = np.asarray(planes)
    margin = int(np.ceil(beam_width))
    sums, n_pixels = [], []
    for number, box in enumerate(find_objects(sources), start=1):
        box = tuple(
            slice(max(0, axis.start - margin), axis.stop + margin) for axis in box
        )
        numbers = sources[box]
        near = distance_transform_edt(numbers != number) <= beam_width
        near &= (numbers == 0) | (numbers == number)
        sums.append(
            np.nansum(planes[(..., *box)], axis=(-2, -1), where=near, dtype=np.float64)
        )
        n_pixels.append(np.count_nonzero(near))
    shape = (len(sums), *planes.shape[:-2])
    return np.reshape(sums, shape), np.array(n_pixels, dtype=int)


def model_flux_in_sources(model, restored, noise, beam_width, *, times_noise=5.0):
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

    Returns
    -------
    xarray.Dataset
        With the dimensions of ``noise``: ``FLUX``, the sum of the absolute values of the
        model, and ``PART_IN_SOURCES``, the part of it in sources (NaN without a flux).
    """
    import xarray as xr
    from scipy.ndimage import maximum_filter

    size = 2 * int(np.ceil(beam_width)) + 1

    def plane(model, restored, noise):
        flux = np.nansum(np.abs(model), dtype=np.float64)
        if not flux > 0.0:
            return 0.0, np.nan
        bright = np.abs(restored) > times_noise * noise
        near = maximum_filter(bright, size, mode="constant")
        return flux, np.nansum(np.abs(model), where=near, dtype=np.float64) / flux

    flux, part = xr.apply_ufunc(
        plane,
        model,
        restored,
        noise,
        input_core_dims=[["l", "m"], ["l", "m"], []],
        output_core_dims=[[], []],
        vectorize=True,
        join="override",
    )
    return xr.Dataset({"FLUX": flux, "PART_IN_SOURCES": part})
