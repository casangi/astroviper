from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
    remove_data_group_xds,
)
from astroviper.utils.param_docs import shares_param_docs


def calculate_residual_visibilities(
    ps_xdt,
    ms_data_group_out_residual="cycle_residual",
    ms_data_group_in_model="cycle_model",
    ms_data_group_in_observed="base",
    keep_model=True,
):
    """Form residual visibilities (observed minus model) for every measurement set.

    For each measurement set, subtracts the model visibilities from the observed
    visibilities and registers the result as ``VISIBILITY_CYCLE_RESIDUAL`` under
    ``ms_data_group_out_residual``. Observed data do not have the names that an imaging
    cycle gives to its visibilities, so their own groups ``model`` and ``residual`` stay
    as they are and can be imaged.

    This helper consumes two measurement-set input groups (the observed
    visibilities and the model visibilities) and writes one output group, so it
    uses the appended-role naming convention rather than a single
    ``ms_data_group_in_name`` / ``ms_data_group_out_name`` pair.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Processing set; residual visibilities are written into each measurement
        set in place.
    ms_data_group_out_residual : str, optional
        Output data group for the residual visibilities.  Default ``"cycle_residual"``.
    ms_data_group_in_model : str, optional
        Input data group holding the model visibilities.  Default ``"cycle_model"``.
    ms_data_group_in_observed : str, optional
        Input data group holding the observed visibilities.  Default ``"base"``.
    keep_model : bool, optional
        ``False``: the model visibilities and their data group leave the measurement sets.
        The residual visibilities take their memory if they have the same type.
    """

    import numpy as np
    import xarray as xr

    for ms_name, ms_xdt in ps_xdt.items():
        ms_data_group_model = ms_xdt.attrs["data_groups"][ms_data_group_in_model]

        ms_data_group_observed, ms_data_group_residual = create_data_groups_in_and_out(
            ms_xdt,
            data_group_in_name=ms_data_group_in_observed,
            data_group_out_name=ms_data_group_out_residual,
            data_group_out_modified={
                "correlated_data": "VISIBILITY_CYCLE_RESIDUAL",
            },
            overwrite=True,
        )

        residual_name = ms_data_group_residual["correlated_data"]
        observed = ms_xdt[ms_data_group_observed["correlated_data"]]
        model = ms_xdt[ms_data_group_model["correlated_data"]]
        existing = ms_xdt.dataset.get(residual_name) if keep_model else model
        if (
            existing is not None
            and existing.dtype == np.result_type(observed.dtype, model.dtype)
            and existing.dims == observed.dims == model.dims
            and existing.shape == observed.shape
        ):
            # No new array. That of the last residual update would stay in memory next to it.
            values = np.subtract(observed.values, model.values, out=existing.values)
            ms_xdt[residual_name] = xr.DataArray(values, dims=observed.dims)
        else:
            ms_xdt[residual_name] = observed - model
        if not keep_model:
            del model, existing
            drop_visibilities({ms_name: ms_xdt}, ms_data_group_in_model)

        modify_data_groups_xds(
            ms_xdt,
            data_group_out_name=ms_data_group_out_residual,
            data_group_out=ms_data_group_residual,
            description="Calculated residual visibilities by subtracting model visibilities from observed visibilities.",
        )


def drop_visibilities(ps_xdt, ms_data_group_name):
    """Take the visibilities of a data group out of the measurement sets, and the data group.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Processing set. Its measurement sets are changed in place, without those that have
        no such data group. The other variables of the group stay.
    ms_data_group_name : str
        A data group that no other one shares its ``correlated_data`` with.
    """
    for ms_xdt in ps_xdt.values():
        data_group = remove_data_group_xds(ms_xdt, ms_data_group_name)
        if data_group is not None:
            ms_xdt.dataset = ms_xdt.dataset.drop_vars(data_group["correlated_data"])


@shares_param_docs
def residual_visibilities_to_grid(ps_xdt, ps_data_group_name, visibility_memory_mode):
    """Form the residual visibilities of a later continuum cycle in recompute mode.

    With ``visibility_memory_mode="recompute"`` the residual visibilities are
    formed in the ``"cycle_residual"`` data group; the cached modes grid the model
    visibilities.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Processing set holding the observed visibilities and the predicted
        ones in the ``"cycle_model"`` data group.
    ps_data_group_name : str
        Data group of the observed visibilities.
    visibility_memory_mode : str
        Continuum residual-update storage policy for observed visibility grids.
        ``"in_memory"`` retains the first-cycle grid in driver memory, while
        ``"in_place"`` stores it temporarily in the image Zarr store. Later
        cycles grid only the predicted-model contribution and subtract it from
        the cached observed grid. ``"recompute"`` instead reloads the original
        observed visibilities and grids their visibility-domain residual every
        cycle. MFS caches the globally reduced Taylor UV grid; MVC caches each
        map task's exclusively owned frequency-resolved UV planes.

    Returns
    -------
    ps_data_group_name : str
        Data group to grid: ``"cycle_residual"`` or ``"cycle_model"``.
    T_residual_vis : float
        Seconds spent forming the residual visibilities (0.0 in the cached modes).
    """
    import time

    T_residual_vis = 0.0
    if visibility_memory_mode == "recompute":
        residual_vis_start = time.time()
        calculate_residual_visibilities(
            ps_xdt, ms_data_group_in_observed=ps_data_group_name
        )

        T_residual_vis += time.time() - residual_vis_start
        ps_data_group_name = "cycle_residual"
    else:
        ps_data_group_name = "cycle_model"
    return ps_data_group_name, T_residual_vis
