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
