"""Maps of the visibility axes onto the planes of a grid.

The gridders accumulate every visibility sample into the plane
``(time_map[i], frequency_map[j], polarization_map[k])`` of the grid, and predict
it from that plane. The frequency map of a channel grid comes from
:func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.get_frequency_map`.
"""

import numpy as np

from astroviper.utils.polarization_labels import polarization_index


def get_time_map(img_xds, ms_xds):
    """Map the times of a measurement set onto the time planes of an image.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset with one time plane, which holds every visibility time.
    ms_xds : xarray.Dataset
        Measurement set.

    Returns
    -------
    numpy.ndarray
        The int64 image time plane of every visibility time.

    Raises
    ------
    ValueError
        If the image has more than one time plane.
    """
    n_planes = img_xds.sizes["time"]
    if n_planes != 1:
        raise ValueError(
            f"the image must have one image time plane; received {n_planes}."
        )
    return np.zeros(ms_xds.sizes["time"], dtype=np.int64)


def get_polarization_map(img_xds, ms_xds):
    """Map the correlations of a measurement set onto the planes of an image.

    The grids of an image are in the correlation basis. Where its ``polarization``
    coordinate names Stokes parameters, the planes of a grid are the correlations in the
    order ``RR, RL, LR, LL`` or ``XX, XY, YX, YY``, as
    :func:`~astroviper.processing_functions.image_analysis.transform_polarization_basis.transform_polarization_basis`
    makes them.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset.
    ms_xds : xarray.Dataset
        Measurement set, with its correlations in any order.

    Returns
    -------
    numpy.ndarray
        The int64 image polarization plane of every correlation.

    Raises
    ------
    ValueError
        If the image does not have the correlations of the measurement set.
    """
    planes = img_xds.polarization.values.tolist()
    correlations = ms_xds.polarization.values.tolist()
    if len(planes) != len(correlations):
        raise ValueError(
            "the image polarization axis must match the measurement set: "
            f"{len(planes)} image polarizations for {len(correlations)} visibility "
            "polarizations."
        )
    if set(planes) != set(correlations) and set(planes) <= set("IQUV"):
        planes = [correlations[i] for i in np.argsort(polarization_index(correlations))]
    if set(planes) != set(correlations):
        raise ValueError(
            f"the image has the correlations {planes} and the measurement set "
            f"{correlations}."
        )
    return np.array([planes.index(label) for label in correlations], dtype=np.int64)


def checked_plane_map(axis, plane_map, n_samples, n_planes):
    """Check a map of the samples of one visibility axis onto the planes of a grid.

    The C++ kernels index the grid with the map unchecked.

    Parameters
    ----------
    axis : {"time", "frequency", "polarization"}
        The axis.
    plane_map : array-like of int
        Plane of the grid of every sample.
    n_samples : int
        Number of samples of the axis.
    n_planes : int
        Number of planes of the grid along the axis.

    Returns
    -------
    numpy.ndarray
        The map as a C-contiguous ``int64`` array.

    Raises
    ------
    ValueError
        If ``plane_map`` does not have an integer dtype (bool is not one) or
        does not give every sample a plane in ``[0, n_planes)``.
    """
    planes = np.asarray(plane_map)
    if not np.issubdtype(planes.dtype, np.integer):
        raise ValueError(
            f"{axis}_map must have an integer dtype; received {planes.dtype}."
        )
    if planes.shape != (n_samples,) or np.any((planes < 0) | (planes >= n_planes)):
        samples = {"time": "times", "frequency": "channels"}.get(axis, "correlations")
        raise ValueError(
            f"{axis}_map must give each of the {n_samples} visibility {samples} "
            f"a {axis} plane of the grid (0 to {n_planes - 1})."
        )
    return np.ascontiguousarray(planes, dtype=np.int64)


def checked_plane_maps(ms_xds, n_planes, time_map, frequency_map, polarization_map):
    """Check the maps of the three visibility axes with :func:`checked_plane_map`.

    Parameters
    ----------
    ms_xds : xarray.Dataset
        Measurement set.
    n_planes : sequence of int
        Number of time, frequency and polarization planes of the grid.
    time_map, frequency_map, polarization_map : array-like of int
        Plane of the grid of every visibility time, channel and correlation.

    Returns
    -------
    time_map, frequency_map, polarization_map : numpy.ndarray
        The maps as C-contiguous ``int64`` arrays.
    """
    maps = (time_map, frequency_map, polarization_map)
    return tuple(
        checked_plane_map(axis, plane_map, ms_xds.sizes[axis], n_axis_planes)
        for axis, plane_map, n_axis_planes in zip(
            ("time", "frequency", "polarization"), maps, n_planes, strict=True
        )
    )
