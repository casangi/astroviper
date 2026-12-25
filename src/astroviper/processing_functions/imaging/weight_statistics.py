"""Theoretical sensitivity and weight statistics of the imaging weights.

Everything here is computed from what the point spread function pass already
holds in memory (the natural weights ``WEIGHT``, the imaging weights
``WEIGHT_IMAGING``, ``FLAG`` and ``UVW``); no visibility is read.

Sensitivity definition. For a correlation ``c`` the dirty image at any pixel
is ``sum_k W_ck Re(V_ck e^(i phi_k)) / sum_k W_ck``, so its thermal noise is

``sigma_c = sqrt(sum_k W_ck**2 / w_ck) / sum_k W_ck``

over the valid cross-correlation samples ``k`` (unique visibilities, no
conjugate doubling), with ``w`` the natural weight ``WEIGHT = 1 / sigma_vis**2``
of one real or imaginary component and ``W`` the imaging weight. The noise of
the different correlations is independent, so a Stokes plane ``S`` formed with
the imager's instrument basis to Stokes matrix ``M`` (for example
``I = (XX + YY) / 2``) has ``sigma_S**2 = sum_c |M_Sc|**2 sigma_c**2``. The
natural sensitivity takes ``W = w`` on the same samples, which gives
``sigma_c = 1 / sqrt(sum_k w_ck)``. These are absolute noise levels in Jy/beam
only when the weights are absolute (a simulation with noise writes them so; a
simulation without noise writes ``WEIGHT = 1``).
"""

import numpy as np
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.utils.param_docs import shares_param_docs

# Samples (time x baseline x frequency x polarization) per block of whole
# integrations in calculate_weight_statistics_single_field; the copies and
# temporaries of a block take about 60 B per sample.
BLOCK_SAMPLES = 2**22

# Per (image channel, correlation) sums accumulated over the valid samples, in
# the order accumulate_correlation_weight_sums returns them.
CORRELATION_WEIGHT_SUM_NAMES = (
    "sum_weight_imaging",
    "sum_weight_imaging_squared",
    "sum_weight_imaging_squared_over_weight",
    "sum_weight",
    "n_valid",
)


def valid_sample_mask(weight, weight_imaging, flag):
    """Samples that enter the image: not flagged, a finite positive natural
    weight and a finite imaging weight (the imager never grids a ``NaN``
    imaging weight, for example the equalized weight of a parallel-hand pair
    with one flagged hand).

    Parameters
    ----------
    weight, weight_imaging : numpy.ndarray
        Natural and imaging weights, any (identical) shape.
    flag : numpy.ndarray of bool
        Flags, same shape.

    Returns
    -------
    numpy.ndarray of bool
        Same shape as the inputs.
    """
    with np.errstate(invalid="ignore"):
        return (
            ~np.asarray(flag, dtype=bool)
            & np.isfinite(weight)
            & (weight > 0)
            & np.isfinite(weight_imaging)
        )


def used_sample_mask(ms_xdt, ms_data_group_name):
    """Samples of a Measurement Set that a gridder takes: the valid ones
    (:func:`valid_sample_mask`) with an imaging weight above 0.

    Parameters
    ----------
    ms_xdt : xarray.DataTree
    ms_data_group_name : str
        Data group with the roles ``weight``, ``weight_imaging`` and ``flag``.

    Returns
    -------
    numpy.ndarray of bool
        ``[n_time, n_baseline, n_frequency, n_polarization]``.
    """
    data_group = ms_xdt.attrs["data_groups"][ms_data_group_name]
    weight, weight_imaging, flag = (
        ms_xdt[data_group[role]]
        .transpose("time", "baseline_id", "frequency", "polarization")
        .values
        for role in ("weight", "weight_imaging", "flag")
    )
    return valid_sample_mask(weight, weight_imaging, flag) & (weight_imaging > 0)


def accumulate_correlation_weight_sums(
    weight, weight_imaging, flag, image_channel_map, n_image_channels, sums
):
    """Add the per image channel and correlation weight sums of one measurement
    set, or of a block of its integrations, to ``sums``, in place.

    Parameters
    ----------
    weight : numpy.ndarray, shape (time, baseline_id, frequency, polarization)
        Natural weights ``w`` (one real or imaginary component), cross
        correlations only.
    weight_imaging : numpy.ndarray
        Imaging weights ``W``, same shape.
    flag : numpy.ndarray of bool
        Flags, same shape.
    image_channel_map : numpy.ndarray of int, shape (frequency,)
        Image channel of every visibility channel.
    n_image_channels : int
        Number of image channels.
    sums : dict
        Sums of earlier calls, changed in place: the sums of this call are added
        to them. An empty dict starts from zero. Its entries are
        ``{name: numpy.ndarray of shape (n_image_channels, polarization)}`` for
        the names in :data:`CORRELATION_WEIGHT_SUM_NAMES`, plus ``n_samples``
        and ``n_flagged`` of shape ``(n_image_channels,)``: every sample
        (time, baseline, visibility channel, correlation) and those excluded
        from the image (flagged, or a non-finite or non-positive natural
        weight).

    Returns
    -------
    None
    """
    weight = np.asarray(weight, dtype=np.float64)
    weight_imaging = np.asarray(weight_imaging, dtype=np.float64)
    n_pol = weight.shape[-1]
    if not sums:
        sums.update(
            {
                name: np.zeros((n_image_channels, n_pol))
                for name in CORRELATION_WEIGHT_SUM_NAMES
            }
        )
        sums["n_samples"] = np.zeros(n_image_channels)
        sums["n_flagged"] = np.zeros(n_image_channels)

    valid = valid_sample_mask(weight, weight_imaging, flag)
    w = np.where(valid, weight, 0.0)
    w_imaging = np.where(valid, weight_imaging, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        w_imaging_squared_over_w = np.where(valid, w_imaging**2 / weight, 0.0)
    # Reduce over time and baseline, then add every visibility channel onto
    # its image channel.
    per_visibility_channel = {
        "sum_weight_imaging": w_imaging.sum(axis=(0, 1)),
        "sum_weight_imaging_squared": (w_imaging**2).sum(axis=(0, 1)),
        "sum_weight_imaging_squared_over_weight": w_imaging_squared_over_w.sum(
            axis=(0, 1)
        ),
        "sum_weight": w.sum(axis=(0, 1)),
        "n_valid": valid.sum(axis=(0, 1)),
    }
    for name, value in per_visibility_channel.items():
        np.add.at(sums[name], image_channel_map, value)

    with np.errstate(invalid="ignore"):
        excluded = np.asarray(flag, dtype=bool) | ~np.isfinite(weight) | ~(weight > 0)
    np.add.at(
        sums["n_samples"],
        image_channel_map,
        np.full(weight.shape[2], weight.shape[0] * weight.shape[1] * n_pol),
    )
    np.add.at(sums["n_flagged"], image_channel_map, excluded.sum(axis=(0, 1, 3)))


def accumulate_uv_extent(
    uvw, frequency, valid, image_channel_map, n_image_channels, extent
):
    """Add the uv extent (in wavelengths) of the valid samples of one
    measurement set, or of a block of its integrations, to ``extent``, in
    place.

    Parameters
    ----------
    uvw : numpy.ndarray, shape (time, baseline_id, 3)
        Baseline coordinates in metres.
    frequency : numpy.ndarray, shape (frequency,)
        Visibility channel frequencies in Hz.
    valid : numpy.ndarray of bool, shape (time, baseline_id, frequency, polarization)
        Valid samples (:func:`valid_sample_mask`); a (time, baseline,
        visibility channel) sample counts when any correlation is valid.
    image_channel_map : numpy.ndarray of int, shape (frequency,)
        Image channel of every visibility channel.
    n_image_channels : int
        Number of image channels.
    extent : dict
        Extent of earlier calls, changed in place: the extent of this call is
        merged in. An empty dict starts empty. Its entries are
        ``uv_distance_max``, ``uv_distance_min`` and ``abs_w_max``, each of
        shape ``(n_image_channels,)``; ``-inf`` or ``inf`` for a channel
        without valid samples.

    Returns
    -------
    None
    """
    if not extent:
        extent.update(
            {
                "uv_distance_max": np.full(n_image_channels, -np.inf),
                "uv_distance_min": np.full(n_image_channels, np.inf),
                "abs_w_max": np.full(n_image_channels, -np.inf),
            }
        )
    uvw = np.asarray(uvw, dtype=np.float64)
    valid_any = np.asarray(valid).any(axis=-1)  # (time, baseline, frequency)
    uv_distance = np.hypot(uvw[..., 0], uvw[..., 1])[..., np.newaxis]
    abs_w = np.abs(uvw[..., 2])[..., np.newaxis]
    wavelengths_per_metre = np.asarray(frequency, dtype=np.float64) / SPEED_OF_LIGHT
    has_valid = valid_any.any(axis=(0, 1))
    uv_max = np.where(valid_any, uv_distance, -np.inf).max(axis=(0, 1))
    uv_min = np.where(valid_any, uv_distance, np.inf).min(axis=(0, 1))
    w_max = np.where(valid_any, abs_w, -np.inf).max(axis=(0, 1))
    channel = image_channel_map[has_valid]
    scale = wavelengths_per_metre[has_valid]
    np.maximum.at(extent["uv_distance_max"], channel, uv_max[has_valid] * scale)
    np.minimum.at(extent["uv_distance_min"], channel, uv_min[has_valid] * scale)
    np.maximum.at(extent["abs_w_max"], channel, w_max[has_valid] * scale)


def stokes_weight_statistics(sums, correlation_labels, stokes_labels):
    """Combine the per-correlation weight sums into per Stokes plane statistics.

    Parameters
    ----------
    sums : dict
        Output of :func:`accumulate_correlation_weight_sums`.
    correlation_labels : list of str
        Correlation of every column of the sums (for example ``["XX", "YY"]``).
    stokes_labels : list of str
        Stokes planes to return (for example ``["I", "Q"]``), each formed with
        the instrument basis to Stokes matrix of
        :func:`~astroviper.processing_functions.image_analysis.transform_polarization_basis.transform_polarization_basis`.

    Returns
    -------
    dict
        ``{name: numpy.ndarray of shape (n_image_channels, len(stokes_labels))}``:

        - ``sensitivity``: ``sqrt(sum_c |M_Sc|**2 sigma_c**2)`` with
          ``sigma_c = sqrt(sum W**2 / w) / sum W``.
        - ``sensitivity_natural``: the same with ``W = w``.
        - ``sum_of_weights``: ``sum W`` of the correlations forming the plane,
          the mean per correlation.
        - ``effective_number_of_visibilities``: ``(sum W)**2 / sum W**2`` per
          correlation, the mean over the correlations forming the plane.

        A plane with a correlation without valid samples has an infinite
        sensitivity.
    """
    from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
        select_transform_matrix,
    )

    matrix, in_labels, out_labels = select_transform_matrix(
        frozenset(correlation_labels), "stokes"
    )
    rows = [out_labels.index(stokes) for stokes in stokes_labels]
    columns = [in_labels.index(correlation) for correlation in correlation_labels]
    matrix_squared = np.abs(np.asarray(matrix)[np.ix_(rows, columns)]) ** 2
    forms_plane = matrix_squared > 0
    n_forming = forms_plane.sum(axis=1)

    sum_weight_imaging = sums["sum_weight_imaging"]
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = np.where(
            sum_weight_imaging > 0,
            sums["sum_weight_imaging_squared_over_weight"] / sum_weight_imaging**2,
            np.inf,
        )
        variance_natural = np.where(
            sums["sum_weight"] > 0, 1.0 / sums["sum_weight"], np.inf
        )
        effective_number = np.where(
            sum_weight_imaging > 0,
            sum_weight_imaging**2 / sums["sum_weight_imaging_squared"],
            0.0,
        )
    return {
        "sensitivity": _combine_variances(variance, matrix_squared),
        "sensitivity_natural": _combine_variances(variance_natural, matrix_squared),
        "sum_of_weights": sum_weight_imaging @ forms_plane.T / n_forming,
        "effective_number_of_visibilities": effective_number
        @ forms_plane.T
        / n_forming,
    }


def _combine_variances(variance, matrix_squared):
    """``sqrt(sum_c |M_Sc|**2 variance_c)`` per channel and Stokes plane, with
    correlations that do not form a plane left out (``inf * 0`` would be
    ``NaN``)."""
    contributions = np.where(
        matrix_squared[np.newaxis] > 0,
        variance[:, np.newaxis, :] * matrix_squared[np.newaxis],
        0.0,
    )
    return np.sqrt(contributions.sum(axis=-1))


def continuum_correlation_weight_sums(
    ps_xdt, processing_set_data_group_name="corrected"
):
    """Accumulate additive correlation-weight statistics over selected channels.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        One already loaded continuum imaging partition with its actual imaging
        weights. Only cross-correlations and valid samples enter the sums.
    processing_set_data_group_name : str, optional
        Data group supplying natural weights, imaging weights and flags.

    Returns
    -------
    xarray.Dataset
        Small per-correlation sums, additive across frequency partitions. They
        use the same validity and variance calculation as cube sensitivity.
        No image, visibility, or UVW values are read.
    """
    import xarray as xr

    labels = None
    sums = {}
    for ms in ps_xdt.values():
        group = ms.attrs["data_groups"][processing_set_data_group_name]
        current = [str(label) for label in ms.polarization.values]
        if labels is None:
            # Keep summaries compatible across partitions whose first MSes
            # store the same correlations in different orders.
            labels = sorted(current)
        order = [current.index(label) for label in labels]
        cross = ms.baseline_antenna1_name.values != ms.baseline_antenna2_name.values
        samples_per_time = int(cross.sum()) * ms.sizes["frequency"] * len(order)
        block = max(1, BLOCK_SAMPLES // max(samples_per_time, 1))
        for start in range(0, ms.sizes["time"], block):
            weight, imaging, flag = (
                _cross_correlation_values(
                    ms[group[role]].isel(time=slice(start, start + block)), cross, order
                )
                for role in ("weight", "weight_imaging", "flag")
            )
            accumulate_correlation_weight_sums(
                weight,
                imaging,
                flag,
                np.zeros(ms.sizes["frequency"], dtype=int),
                1,
                sums,
            )
    return xr.Dataset(
        {name: ("correlation", sums[name][0]) for name in CORRELATION_WEIGHT_SUM_NAMES},
        coords={"correlation": labels},
    )


def continuum_sensitivity(weight_sums, stokes_labels):
    """Convert globally reduced weight sums to Taylor-zero dirty-image noise.

    Parameters
    ----------
    weight_sums : xarray.Dataset
        Reduced output of continuum_correlation_weight_sums.
    stokes_labels : sequence of str
        Requested image polarizations.

    Returns
    -------
    numpy.ndarray
        Shape (1, npol), in Jy/beam when natural weights are absolute. For each
        correlation, variance is sum(W**2/w)/sum(W)**2; independent correlation
        variances are combined with the existing Stokes transform. Reducing the
        sums before taking this ratio preserves frequency-partition invariance.
    """
    sums = {
        name: weight_sums[name].values[None, :] for name in CORRELATION_WEIGHT_SUM_NAMES
    }
    return stokes_weight_statistics(
        sums, list(weight_sums.correlation.values), list(stokes_labels)
    )["sensitivity"]


def _cross_correlation_values(data_array, cross, order):
    """Values of a measurement-set variable on the cross-correlation baselines
    ``cross``, as (time, baseline_id, frequency, polarization) with the
    correlations in ``order``, or (time, baseline_id, ...) without a
    polarization axis."""
    if "polarization" in data_array.dims:
        data_array = data_array.transpose(
            "time", "baseline_id", "frequency", "polarization"
        )
        return data_array.values[:, cross][..., order]
    return data_array.transpose("time", "baseline_id", ...).values[:, cross]


def calculate_weight_statistics_single_field(
    ps_xdt, img_xds, processing_set_data_group_name="corrected"
):
    """Theoretical sensitivity and weight statistics per image channel and
    Stokes plane.

    Call it after the imaging weights are computed (the data group then holds
    ``weight_imaging``); see the module docstring for the definitions.
    Autocorrelations are left out (without modifying ``ps_xdt``), and every
    visibility channel counts for the image channel the gridders map it onto.
    The samples are copied and reduced in blocks of whole integrations of at
    most :data:`BLOCK_SAMPLES` samples (one integration if it has more), so
    the memory this adds to ``ps_xdt`` does not grow with the number of
    integrations.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement sets ``{ms_name: node}`` with the data group's ``weight``,
        ``weight_imaging``, ``flag`` and ``uvw`` roles.
    img_xds : xarray.Dataset
        Image whose ``frequency`` coordinate gives the image channels and
        whose ``polarization`` coordinate gives the Stokes planes to return.
    processing_set_data_group_name : str, optional
        Measurement-set data group to read the roles from.

    Returns
    -------
    xarray.Dataset
        Dims ``(frequency, polarization)``: ``SENSITIVITY`` and
        ``SENSITIVITY_NATURAL`` (Jy/beam for absolute weights),
        ``SUM_OF_WEIGHTS``, ``EFFECTIVE_NUMBER_OF_VISIBILITIES``; dims
        ``(frequency,)``: ``UV_DISTANCE_MAX``, ``UV_DISTANCE_MIN`` and
        ``ABS_W_MAX`` (wavelengths, ``NaN`` without valid samples) and
        ``FLAGGED_FRACTION``.
    """
    import xarray as xr

    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        get_frequency_map,
    )

    image_frequencies = img_xds.frequency.values
    n_image_channels = image_frequencies.size
    correlation_labels = None
    sums = {}
    extent = {}
    for ms_xdt in ps_xdt.values():
        data_group = ms_xdt.attrs["data_groups"][processing_set_data_group_name]
        cross = (
            ms_xdt["baseline_antenna1_name"].values
            != ms_xdt["baseline_antenna2_name"].values
        )
        labels = [str(label) for label in ms_xdt.polarization.values]
        if correlation_labels is None:
            correlation_labels = labels
        order = [labels.index(label) for label in correlation_labels]
        variables = [
            ms_xdt[data_group[role]]
            for role in ("weight", "weight_imaging", "flag", "uvw")
        ]
        image_channel_map = get_frequency_map(img_xds, ms_xdt)
        samples_per_time = int(cross.sum()) * ms_xdt.sizes["frequency"] * len(order)
        times_per_block = max(1, BLOCK_SAMPLES // max(samples_per_time, 1))
        for start in range(0, ms_xdt.sizes["time"], times_per_block):
            weight, weight_imaging, flag, uvw = (
                _cross_correlation_values(
                    variable.isel(time=slice(start, start + times_per_block)),
                    cross,
                    order,
                )
                for variable in variables
            )
            accumulate_correlation_weight_sums(
                weight, weight_imaging, flag, image_channel_map, n_image_channels, sums
            )
            accumulate_uv_extent(
                uvw,
                ms_xdt.frequency.values,
                valid_sample_mask(weight, weight_imaging, flag),
                image_channel_map,
                n_image_channels,
                extent,
            )

    stokes_labels = [str(label) for label in img_xds.polarization.values]
    statistics = stokes_weight_statistics(sums, correlation_labels, stokes_labels)
    for name, value in extent.items():
        extent[name] = np.where(np.isfinite(value), value, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        flagged_fraction = np.where(
            sums["n_samples"] > 0, sums["n_flagged"] / sums["n_samples"], np.nan
        )

    plane_dims = ("frequency", "polarization")
    return xr.Dataset(
        {
            "SENSITIVITY": (
                plane_dims,
                statistics["sensitivity"],
                {"units": "Jy/beam"},
            ),
            "SENSITIVITY_NATURAL": (
                plane_dims,
                statistics["sensitivity_natural"],
                {"units": "Jy/beam"},
            ),
            "SUM_OF_WEIGHTS": (plane_dims, statistics["sum_of_weights"]),
            "EFFECTIVE_NUMBER_OF_VISIBILITIES": (
                plane_dims,
                statistics["effective_number_of_visibilities"],
            ),
            "UV_DISTANCE_MAX": (
                ("frequency",),
                extent["uv_distance_max"],
                {"units": "wavelength"},
            ),
            "UV_DISTANCE_MIN": (
                ("frequency",),
                extent["uv_distance_min"],
                {"units": "wavelength"},
            ),
            "ABS_W_MAX": (
                ("frequency",),
                extent["abs_w_max"],
                {"units": "wavelength"},
            ),
            "FLAGGED_FRACTION": (("frequency",), flagged_fraction),
        },
        coords={"frequency": image_frequencies, "polarization": stokes_labels},
    )


@shares_param_docs
def mfs_channel_imaging_weight_sums(
    ps_xdt,
    img_xds,
    processing_set_data_group_name,
):
    """Sum the imaging weights that contribute to each MFS image channel.

    The MFS primary-beam polynomial must use the same spectral weights as the
    apparent-sky Taylor fit. Imaging weights already encode visibility flags as
    ``NaN``; summing their finite values therefore produces CASA's ``s_nu``
    (``weightlist``) directly from the samples used by the gridder. Processing
    children and visibility channels that map to the same image channel are
    accumulated into one value per correlation.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or mapping
        Prepared processing-set partition. Auto-correlations must already have
        been removed and every child must contain registered imaging weights.
    img_xds : xarray.Dataset
        MFS image whose frequency and correlation coordinates define the output.
    processing_set_data_group_name : str
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).

    Returns
    -------
    xarray.DataArray
        Imaging-weight sums with dimensions ``(frequency, polarization)``.

    Raises
    ------
    KeyError
        If a child lacks the data group ``processing_set_data_group_name`` or
        the variable of its ``weight_imaging`` role.
    ValueError
        If a child's imaging weights do not have the dimensions ``time``,
        ``frequency``, ``polarization`` and one baseline dimension, have a
        polarization that does not match exactly one image polarization or
        have an infinite value, or if a sum is not finite.
    """
    import xarray as xr

    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        get_frequency_map,
    )

    image_frequencies = np.asarray(img_xds.frequency.values, dtype=np.float64)
    image_polarizations = np.asarray(img_xds.polarization.values).astype(str)
    weight_sums = np.zeros(
        (image_frequencies.size, image_polarizations.size), dtype=np.float64
    )

    for ms_name, ms_xdt in ps_xdt.items():
        data_groups = ms_xdt.attrs.get("data_groups", {})
        if processing_set_data_group_name not in data_groups:
            raise KeyError(
                f"Data group {processing_set_data_group_name!r} is missing "
                f"from processing-set child {ms_name!r}."
            )
        data_group = data_groups[processing_set_data_group_name]
        weight_name = data_group.get("weight_imaging")
        if weight_name is None or weight_name not in ms_xdt:
            raise KeyError(
                f"Imaging weights are missing from processing-set child {ms_name!r}."
            )

        weight = ms_xdt[weight_name]
        required_dims = {"time", "frequency", "polarization"}
        if weight.ndim != 4 or not required_dims.issubset(weight.dims):
            raise ValueError(
                f"Imaging weights in child {ms_name!r} must have time, baseline, "
                "frequency, and polarization dimensions; received "
                f"{weight.dims}."
            )
        baseline_dims = [dim for dim in weight.dims if dim not in required_dims]
        if len(baseline_dims) != 1:
            raise ValueError(
                f"Imaging weights in child {ms_name!r} must have exactly one "
                f"baseline dimension; received {weight.dims}."
            )
        weight = weight.transpose("time", baseline_dims[0], "frequency", "polarization")

        child_polarizations = np.asarray(weight.polarization.values).astype(str)
        polarization_map = []
        for polarization in child_polarizations:
            matches = np.flatnonzero(image_polarizations == polarization)
            if matches.size != 1:
                raise ValueError(
                    f"Polarization {polarization!r} from processing-set child "
                    f"{ms_name!r} does not match exactly one image polarization."
                )
            polarization_map.append(int(matches[0]))

        frequency_map = get_frequency_map(img_xds, ms_xdt)
        values = np.asarray(weight.values)
        if np.any(np.isinf(values)):
            raise ValueError(
                f"Imaging weights in processing-set child {ms_name!r} contain "
                "infinite values."
            )
        per_visibility_channel = np.nansum(values, axis=(0, 1), dtype=np.float64)
        for child_pol, image_pol in enumerate(polarization_map):
            np.add.at(
                weight_sums[:, image_pol],
                frequency_map,
                per_visibility_channel[:, child_pol],
            )

    if not np.all(np.isfinite(weight_sums)):
        raise ValueError("MFS channel imaging-weight sums must be finite.")

    return xr.DataArray(
        weight_sums,
        dims=("frequency", "polarization"),
        coords={
            "frequency": img_xds.frequency,
            "polarization": img_xds.polarization,
        },
        name="MFS_CHANNEL_IMAGING_WEIGHT_SUM",
        attrs={
            "description": (
                "Post-flagging imaging-weight sum used by the MFS primary-beam "
                "Taylor fit."
            )
        },
    )
