"""Per-plane (``l``, ``m``) statistics of image cubes.

Every statistic is reduced over the two sky axes of each
``(time, frequency, polarization)`` plane and ignores NaN pixels, so the result
for a cube of shape ``(time, frequency, polarization, l, m)`` has shape
``(time, frequency, polarization)``.
Numerical calculations use the same NumPy backend as image statistics; masks
and one-plane-at-a-time execution remain specific to this wrapper.
"""

# Statistics computed for every plane over its valid (non-NaN) pixels, in the
# order ``_plane_statistics_1d`` returns them. ``peak`` is the signed value of
# the pixel with the largest absolute value (the CLEAN "peak residual"),
# ``rms`` is ``sqrt(mean(x**2))``, ``std`` the standard deviation about the
# mean, ``mad_sigma`` the median absolute deviation scaled to a Gaussian sigma
# (``1.4826 * MAD`` -- a noise estimate robust to sources) and ``n_pixels``
# the number of valid pixels that went into the statistics. ``median`` and
# ``mad_sigma`` are taken on the regular subsample of at most
# ``image_statistics.MAD_SAMPLES`` pixels that the stop test's MAD uses.
PLANE_STATISTIC_NAMES = (
    "mean",
    "median",
    "max",
    "min",
    "peak",
    "sum",
    "rms",
    "std",
    "mad_sigma",
    "n_pixels",
)

# Image-variable keys (as used by ``image_data_variables_keep`` /
# ``astroviper.utils.io.image_store``) whose statistics are collected by default, in the
# order they are reported. Only the ones present on the dataset are used.
DEFAULT_STATISTICS_VARIABLES = (
    "sky_residual",
    "sky_restored",
    # Written by correct_sky_by_primary_beam (restoration_output="primary_beam_corrected" or "both";
    # branch 265-port-sirius) -- resolved by upper-casing the key when the
    # io table of this branch does not list it yet.
    "sky_restored_primary_beam_corrected",
    "sky_model",
    "sky_dirty",
    "sky_deconvolved",
)


def _plane_statistics_1d(values, median_samples):
    """Return the :data:`PLANE_STATISTIC_NAMES` values of one plane's valid pixels.

    Parameters
    ----------
    values : numpy.ndarray
        1-D float64 array of the plane's non-NaN pixels (after any masking).
    median_samples : numpy.ndarray
        1-D float64 array of the pixels of ``values`` in the regular
        subsample; ``median`` and ``mad_sigma`` are taken on them, or on
        ``values`` when the subsample holds none.

    Returns
    -------
    list of float
        One value per entry of :data:`PLANE_STATISTIC_NAMES`; all NaN (and
        ``n_pixels = 0``) when ``values`` is empty.
    """
    from astroviper.processing_functions.image_analysis.statistics import (
        _array_statistics,
    )

    summary = _array_statistics.summarize_samples(values, assume_valid=True)
    result = _array_statistics.finalize_summary(
        summary,
        PLANE_STATISTIC_NAMES,
        samples=median_samples if median_samples.size else values,
    )
    return [float(result[name]) for name in PLANE_STATISTIC_NAMES]


def calculate_plane_statistics(
    img_xds,
    image_data_variables=DEFAULT_STATISTICS_VARIABLES,
    mask_name=None,
    primary_beam_limit=0.2,
):
    """Compute NaN-ignoring per-plane statistics of the image-domain variables.

    For every requested image variable present on ``img_xds`` each statistic in
    :data:`PLANE_STATISTIC_NAMES` is reduced over the ``(l, m)`` axes of every
    ``(time, frequency, polarization)`` plane, both over all pixels and --
    with the suffix ``_masked`` -- over the pixels where the mask variable is
    ``True`` (inside the clean/primary-beam mask). NaN pixels are ignored
    throughout. If the noise of the images ends with their primary beam
    (:func:`~astroviper.processing_functions.image_analysis.make_mask.primary_beam_of_noise`),
    all pixels are those with a primary beam of at least ``primary_beam_limit``.
    Each plane is processed on its own so no full-cube copy is made.
    The ``median`` and ``mad_sigma`` of a plane of ``n`` pixels are taken on
    every ``ceil(sqrt(n / MAD_SAMPLES))``-th pixel along ``l`` and ``m``
    (:data:`~astroviper.processing_functions.image_analysis.image_statistics.MAD_SAMPLES`,
    the subsample of the stop test's MAD), all pixels for ``n <= MAD_SAMPLES``.

    Parameters
    ----------
    img_xds : xarray.Dataset
        In-memory image dataset with dims ``(time, frequency, polarization, l,
        m)`` (all data variables must be materialised, not dask-backed).
    image_data_variables : iterable of str, optional
        Image-variable keys (``"sky_residual"``, ``"sky_restored"``, ...) as in
        :data:`astroviper.utils.io.image_store.imaging_data_variable_data_group_roles`;
        each is resolved to its uppercase data-variable name (``SKY_RESIDUAL``)
        and skipped silently when absent. Default
        :data:`DEFAULT_STATISTICS_VARIABLES`.
    mask_name : str, optional
        Name of the boolean mask data variable (same shape as the image
        variables, ``True`` = keep the pixel; the ``*_masked`` statistics are
        computed over the valid, not-masked-out area). ``None`` (default)
        resolves the ``"mask"`` role of the ``"residual"`` data group if
        registered; when that is absent (e.g. a ``max_iter=0`` run, which never
        makes a clean mask) the fallback mask ``PRIMARY_BEAM >=
        primary_beam_limit`` is used (via the ``"primary_beam"`` role, plain
        ``PRIMARY_BEAM`` otherwise). Only when neither a mask variable nor a
        primary beam is available is every ``*_masked`` statistic NaN (and
        ``n_pixels_masked`` 0). The mask actually applied is recorded in the
        ``mask_source`` attr.
    primary_beam_limit : float, optional
        Cutoff of the primary beam for the primary-beam
        fallback mask, and for images whose noise ends with their primary beam,
        matching the cycle control's ``primary_beam_limit``.
        Default 0.2. ``None`` disables both.

    Returns
    -------
    dict of str -> xarray.Dataset
        ``{image_variable_key: xarray.Dataset}``, one entry per variable found.
        Each dataset has dims ``(time, frequency, polarization)`` with the
        coordinates of ``img_xds``, one float64 data variable per statistic in
        :data:`PLANE_STATISTIC_NAMES` plus its ``_masked`` twin, and the attrs
        ``data_variable`` (the source name, e.g. ``"SKY_RESIDUAL"``),
        ``mask_present``, ``mask_source`` (the mask variable name, a
        ``"PRIMARY_BEAM >= 0.2"``-style description of the fallback, or
        ``None``) and ``pixels_source`` (such a description if not all pixels
        of the planes count, else ``None``).

    Examples
    --------
    >>> stats = calculate_plane_statistics(img_xds)
    >>> stats["sky_residual"]["peak_masked"].sel(polarization="I").values
    """
    import numpy as np
    import xarray as xr

    from astroviper.processing_functions.image_analysis.image_statistics import (
        MAD_SAMPLES,
    )
    from astroviper.processing_functions.image_analysis.make_mask import (
        primary_beam_of_noise,
        primary_beam_support,
    )
    from astroviper.utils.io.image_store import (
        imaging_data_variables_and_dims_double_precision,
    )

    plane_dims_order = ("time", "frequency", "polarization")
    if mask_name is None:
        mask_name = img_xds.attrs.get("data_groups", {}).get("residual", {}).get("mask")
    mask_present = mask_name is not None and mask_name in img_xds
    mask_values = None
    mask_source = None
    primary_beam = None
    primary_beam_name = (
        img_xds.attrs.get("data_groups", {})
        .get("residual", {})
        .get("primary_beam", "PRIMARY_BEAM")
    )
    beam_of_noise = None
    pixels_source = None
    if primary_beam_limit is not None:
        beam_of_noise = primary_beam_of_noise(img_xds, "residual")
    if beam_of_noise is not None:
        pixels_source = f"{primary_beam_name} >= {primary_beam_limit}"
    if mask_present:
        mask_values = img_xds[mask_name].values
        mask_source = mask_name
    else:
        # Fallback (e.g. a max_iter=0 run, where no MASK is ever made): the
        # pixels that the deconvolver's make_mask would take. Evaluated per
        # plane in the loop below, so no full boolean cube is allocated.
        if primary_beam_name in img_xds and primary_beam_limit is not None:
            primary_beam = (
                img_xds[primary_beam_name].transpose(*plane_dims_order, "l", "m").values
            )
            mask_present = True
            mask_source = f"{primary_beam_name} >= {primary_beam_limit}"

    plane_dims = plane_dims_order
    coords = {dim: img_xds.coords[dim] for dim in plane_dims}
    stat_names = list(PLANE_STATISTIC_NAMES) + [
        name + "_masked" for name in PLANE_STATISTIC_NAMES
    ]

    results = {}
    for key in image_data_variables:
        variable_name = imaging_data_variables_and_dims_double_precision.get(
            key, {}
        ).get("name", key.upper())
        if variable_name not in img_xds:
            continue
        data = img_xds[variable_name].transpose(*plane_dims, "l", "m").values
        n_time, n_freq, n_pol = data.shape[:3]
        out = np.full((len(stat_names), n_time, n_freq, n_pol), np.nan)
        step = max(
            1, int(np.ceil(np.sqrt(data.shape[-2] * data.shape[-1] / MAD_SAMPLES)))
        )

        for t in range(n_time):
            for f in range(n_freq):
                for p in range(n_pol):
                    plane = data[t, f, p]
                    valid = ~np.isnan(plane)
                    if beam_of_noise is not None:
                        valid &= primary_beam_support(
                            beam_of_noise[t, f, p], primary_beam_limit
                        )
                    sample = plane[::step, ::step]
                    sample_valid = valid[::step, ::step]
                    # Flatten to float64 once; a single-precision image stays
                    # single on the dataset, only this plane's copy is promoted.
                    all_values = plane[valid].astype(np.float64, copy=False)
                    out[: len(PLANE_STATISTIC_NAMES), t, f, p] = _plane_statistics_1d(
                        all_values, sample[sample_valid].astype(np.float64, copy=False)
                    )
                    if mask_present:
                        mask_plane = (
                            mask_values[t, f, p]
                            if mask_values is not None
                            else primary_beam_support(
                                primary_beam[t, f, p], primary_beam_limit
                            )
                        )
                        masked_values = plane[valid & mask_plane].astype(
                            np.float64, copy=False
                        )
                        sample_masked = sample_valid & mask_plane[::step, ::step]
                        out[len(PLANE_STATISTIC_NAMES) :, t, f, p] = (
                            _plane_statistics_1d(
                                masked_values,
                                sample[sample_masked].astype(np.float64, copy=False),
                            )
                        )
        if not mask_present:
            out[
                len(PLANE_STATISTIC_NAMES) + PLANE_STATISTIC_NAMES.index("n_pixels")
            ] = 0.0

        results[key] = xr.Dataset(
            {name: (plane_dims, out[i]) for i, name in enumerate(stat_names)},
            coords=coords,
            attrs={
                "data_variable": variable_name,
                "mask_present": mask_present,
                "mask_source": mask_source,
                "pixels_source": pixels_source,
            },
        )
    return results


def concatenate_plane_statistics(statistics_list):
    """Merge per-chunk plane statistics along ``frequency`` (the reduce step).

    Parameters
    ----------
    statistics_list : list of dict
        Outputs of :func:`calculate_plane_statistics` (or of this function) for
        disjoint frequency chunks; empty dicts (failed chunks) are skipped.

    Returns
    -------
    dict of str -> xarray.Dataset
        Per image variable the datasets concatenated along ``frequency`` and
        sorted by it, so the result has dims ``(time, frequency, polarization)``
        in global frequency order. Empty when every input is empty.
    """
    import xarray as xr

    per_variable = {}
    for statistics in statistics_list:
        for key, ds in (statistics or {}).items():
            per_variable.setdefault(key, []).append(ds)
    return {
        key: xr.concat(parts, dim="frequency").sortby("frequency")
        if len(parts) > 1
        else parts[0]
        for key, parts in per_variable.items()
    }


def plane_statistics_to_dataframe(statistics):
    """Flatten plane statistics to a long-format :class:`pandas.DataFrame`.

    Parameters
    ----------
    statistics : dict of str -> xarray.Dataset
        Output of :func:`calculate_plane_statistics` /
        :func:`concatenate_plane_statistics`.

    Returns
    -------
    pandas.DataFrame
        Columns ``image_variable``, ``statistic``, ``time``, ``frequency``,
        ``polarization``, ``value`` -- one row per (variable, statistic, plane).
        Suitable for feather/parquet (which cannot hold N-D arrays).
    """
    import pandas as pd

    frames = []
    for key, ds in statistics.items():
        long = ds.to_dataframe().reset_index()
        long = long.melt(
            id_vars=["time", "frequency", "polarization"],
            var_name="statistic",
            value_name="value",
        )
        long.insert(0, "image_variable", key)
        frames.append(
            long[
                [
                    "image_variable",
                    "statistic",
                    "time",
                    "frequency",
                    "polarization",
                    "value",
                ]
            ]
        )
    if not frames:
        return pd.DataFrame(
            columns=[
                "image_variable",
                "statistic",
                "time",
                "frequency",
                "polarization",
                "value",
            ]
        )
    return pd.concat(frames, ignore_index=True)


def plane_statistics_from_dataframe(frame):
    """Rebuild plane statistics from their long-format table.

    The inverse of :func:`plane_statistics_to_dataframe`: rows of a
    statistic of :data:`PLANE_STATISTIC_NAMES`, of its ``_masked`` twin or of
    ``entropy`` become data variables; any other row (a non-index coordinate
    such as ``velocity``, which :func:`plane_statistics_to_dataframe` writes
    as a statistic) becomes a coordinate along ``frequency`` again.

    Parameters
    ----------
    frame : pandas.DataFrame
        Columns ``image_variable``, ``statistic``, ``time``, ``frequency``,
        ``polarization`` and ``value``, as written by
        :func:`plane_statistics_to_dataframe`.

    Returns
    -------
    dict of str -> xarray.Dataset
        ``{image_variable_key: xarray.Dataset}`` in the order of first
        appearance. Each dataset has dims ``(time, frequency, polarization)``
        with the coordinate values in the order of first appearance and one
        float64 variable per statistic (NaN for a plane without a row), in
        the order of first appearance too. The attrs ``data_variable``,
        ``mask_present`` and ``mask_source`` are not in the table and not
        set. Empty for an empty frame.

    Raises
    ------
    ValueError
        If the rows of a name that is not a statistic differ within a
        frequency (over the variables, times and polarizations), so that
        they are no coordinate along ``frequency``.
    """
    import numpy as np
    import pandas as pd
    import xarray as xr

    plane_dims = ("time", "frequency", "polarization")
    statistic_names = {
        *PLANE_STATISTIC_NAMES,
        *(name + "_masked" for name in PLANE_STATISTIC_NAMES),
        "entropy",
    }
    coordinate_rows = frame[~frame["statistic"].isin(statistic_names)]
    for name, rows in coordinate_rows.groupby("statistic", sort=False):
        spread = rows.groupby("frequency", sort=False)["value"].nunique(dropna=False)
        if (spread > 1).any():
            raise ValueError(
                f"plane_statistics_from_dataframe: the rows of {name!r} are no "
                "statistic and differ within a frequency, so they are no "
                "coordinate along frequency"
            )

    results = {}
    for key, rows in frame.groupby("image_variable", sort=False):
        coords = {dim: np.asarray(pd.unique(rows[dim])) for dim in plane_dims}
        shape = tuple(len(coords[dim]) for dim in plane_dims)
        positions = {
            dim: pd.Index(coords[dim]).get_indexer(rows[dim]) for dim in plane_dims
        }
        values = rows["value"].to_numpy(dtype=np.float64)
        statistics = xr.Dataset(coords={dim: (dim, coords[dim]) for dim in plane_dims})
        groups = rows.groupby("statistic", sort=False).indices
        for name in pd.unique(rows["statistic"]):
            selected = groups[name]
            if name in statistic_names:
                cube = np.full(shape, np.nan)
                cube[tuple(positions[dim][selected] for dim in plane_dims)] = values[
                    selected
                ]
                statistics[name] = (plane_dims, cube)
            else:
                along_frequency = np.full(shape[1], np.nan)
                along_frequency[positions["frequency"][selected]] = values[selected]
                statistics = statistics.assign_coords(
                    {name: ("frequency", along_frequency)}
                )
        results[key] = statistics
    return results
