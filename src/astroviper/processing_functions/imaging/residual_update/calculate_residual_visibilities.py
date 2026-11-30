from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)


def calculate_residual_visibilities(
    ps_xdt,
    ms_data_group_out_residual="residual",
    ms_data_group_in_model="model",
    ms_data_group_in_observed="base",
):
    """Form residual visibilities (observed minus model) for every measurement set.

    For each measurement set, subtracts the model visibilities from the observed
    visibilities and registers the result as ``VISIBILITY_RESIDUAL`` under
    ``ms_data_group_out_residual``.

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
        Output data group for the residual visibilities.  Default ``"residual"``.
    ms_data_group_in_model : str, optional
        Input data group holding the model visibilities.  Default ``"model"``.
    ms_data_group_in_observed : str, optional
        Input data group holding the observed visibilities.  Default ``"base"``.
    """

    import numpy as np

    for ms_xdt in ps_xdt.values():
        ms_data_group_model = ms_xdt.attrs["data_groups"][ms_data_group_in_model]

        ms_data_group_observed, ms_data_group_residual = create_data_groups_in_and_out(
            ms_xdt,
            data_group_in_name=ms_data_group_in_observed,
            data_group_out_name=ms_data_group_out_residual,
            data_group_out_modified={
                "correlated_data": "VISIBILITY_RESIDUAL",
            },
            overwrite=True,
        )

        residual_name = ms_data_group_residual["correlated_data"]
        observed = ms_xdt[ms_data_group_observed["correlated_data"]]
        model = ms_xdt[ms_data_group_model["correlated_data"]]
        existing = ms_xdt.ds.get(residual_name)
        if (
            existing is not None
            and existing.dtype == np.result_type(observed.dtype, model.dtype)
            and existing.shape == observed.shape
        ):
            # Later cycles: subtract into the existing residual buffer instead
            # of allocating a fresh full-size visibility array every cycle
            # (which also left the old one transiently co-resident).
            np.subtract(observed.values, model.values, out=existing.values)
        else:
            ms_xdt[residual_name] = observed - model

        modify_data_groups_xds(
            ms_xdt,
            data_group_out_name=ms_data_group_out_residual,
            data_group_out=ms_data_group_residual,
            description="Calculated residual visibilities by subtracting model visibilities from observed visibilities.",
        )
