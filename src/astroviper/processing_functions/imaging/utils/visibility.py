"""Shared visibility-side helpers for the imaging processing functions."""


def drop_auto_correlations(ms_xdt):
    """Drop the auto-correlation baselines from a measurement set.

    The kept samples of each variable are copied once, into a C-contiguous array
    of the same dtype. A measurement set without auto-correlations is not
    touched, as the residual update calls this function in every imaging cycle.

    Parameters
    ----------
    ms_xdt : xarray.DataTree
        Measurement set. Changed in place: its dataset is replaced by one without
        the auto-correlations.
    """
    import numpy as np
    import xarray as xr

    cross = (
        ms_xdt["baseline_antenna1_name"].values
        != ms_xdt["baseline_antenna2_name"].values
    )
    if cross.all():
        return  # already dropped, or no auto-correlations
    kept = np.flatnonzero(cross)
    dataset = ms_xdt.dataset
    selected = dataset.drop_vars(dataset.data_vars).isel(baseline_id=kept)
    for name, variable in dataset.data_vars.items():
        if "baseline_id" in variable.dims:
            # C-contiguous, which indexing along an inner axis does not give
            axis = variable.get_axis_num("baseline_id")
            values = np.take(variable.values, kept, axis=axis)
            variable = xr.Variable(variable.dims, values, variable.attrs)
        selected[name] = variable
    ms_xdt.dataset = selected


def leave_out_unusable_samples(ms_xdt, ms_data_group_in_name, uv_grid):
    """Take the weight from the samples that an imager with beam models cannot use.

    Its images and the matrices of its weights are sums over the same samples. A sample
    without a positive and finite weight, a finite visibility or a finite ``uvw`` counts as
    flagged, in all correlations: the gridders look at the visibility, at ``uvw`` and at the
    imaging weight, which comes from the parallel hands alone, and the weight matrix looks at
    the weights. So does a sample beyond the uv grid: the point spread function does not have
    it. And one of an antenna without a direction: its beam is not known.

    Parameters
    ----------
    ms_xdt : xarray.DataTree
        Measurement set with the ``observation_geometry_xds`` of
        :func:`~astroviper.processing_functions.coordinates.observation_geometry.add_observation_geometry`.
        Changed in place: the role ``weight`` of the data group is NaN for such a sample. If
        the data group has the role ``weight_imaging`` already, this is NaN for all
        correlations of the sample, as if it were calculated afterwards.
    ms_data_group_in_name : str
        Data group that is imaged.
    uv_grid : dict or None
        From :func:`~astroviper.processing_functions.imaging.utils.uv_grid_coverage.uv_grid_of_image`.

    Raises
    ------
    KeyError
        If the Measurement Set has no ``observation_geometry_xds``.
    """
    import numpy as np
    import xarray as xr

    from astroviper.processing_functions.coordinates.observation_geometry import (
        baselines_with_direction,
    )
    from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
        samples_on_uv_grid,
    )

    data_group = ms_xdt.attrs["data_groups"][ms_data_group_in_name]
    visibility, weight, uvw = (
        ms_xdt[data_group[role]] for role in ("correlated_data", "weight", "uvw")
    )
    sample = ("time", "baseline_id")
    is_used = (
        (weight > 0)
        & np.isfinite(weight)
        & np.isfinite(visibility)
        & np.isfinite(uvw).all("uvw_label")
        & xr.DataArray(baselines_with_direction(ms_xdt), dims=sample)
    )
    if uv_grid is not None:
        on_grid = samples_on_uv_grid(
            uvw.transpose(*sample, "uvw_label").values,
            ms_xdt.frequency.values,
            **uv_grid,
        )
        is_used = is_used & xr.DataArray(on_grid, dims=(*sample, "frequency"))
    if is_used.all():
        return
    ms_xdt[data_group["weight"]] = weight.where(is_used)
    weight_imaging = data_group.get("weight_imaging")
    if weight_imaging in ms_xdt:
        ms_xdt[weight_imaging] = ms_xdt[weight_imaging].where(
            is_used.all("polarization")
        )
