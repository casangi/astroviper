def form_residual_grid_from_cache(
    observed_grid_xds,
    model_grid_xds,
    image_data_group_in_observed="residual",
    image_data_group_in_model="residual",
    grid_kind="continuum",
):
    """Form a residual UV grid from cached observed and model grids.

    The inputs may be globally reduced MFS Taylor grids or task-local,
    frequency-resolved MVC grids. Their visibility grids are subtracted, while
    the observed-data normalization is retained
    unchanged because it represents the sum of imaging weights rather than a
    visibility contribution. The model-grid normalization is intentionally
    ignored: the gridder skips exactly zero model samples, so that auxiliary
    sum need not equal the observed-data sum even though the model numerator is
    correct.

    Parameters
    ----------
    observed_grid_xds : xarray.Dataset
        Cached observed-data UV grid.
    model_grid_xds : xarray.Dataset
        Predicted-model UV grid for the current cycle.
    image_data_group_in_observed : str, optional
        Observed-grid data group registering ``visibility`` and
        ``visibility_normalization``.
    image_data_group_in_model : str, optional
        Model-grid data group registering ``visibility`` and
        ``visibility_normalization``.
    grid_kind : str, optional
        Human-readable grid type used in diagnostics and metadata.

    Returns
    -------
    xarray.Dataset
        A copy of ``model_grid_xds`` whose visibility grid is
        ``observed - model`` and whose normalization is the cached observed
        normalization.
    """
    import copy

    import numpy as np
    import xarray as xr

    def _registered_arrays(dataset, label, data_group_name):
        if not isinstance(dataset, xr.Dataset):
            raise TypeError(
                f"{label} must be an xarray.Dataset; received {type(dataset).__name__}."
            )
        data_groups = dataset.attrs.get("data_groups", {})
        if data_group_name not in data_groups:
            raise KeyError(
                f"{label} does not contain image data group {data_group_name!r}."
            )
        data_group = data_groups[data_group_name]
        variable_names = {
            role: data_group.get(role)
            for role in ("visibility", "visibility_normalization")
        }
        missing_roles = [role for role, name in variable_names.items() if name is None]
        if missing_roles:
            raise KeyError(
                f"{label} data group {data_group_name!r} does not register "
                f"roles {missing_roles}."
            )
        missing_variables = [
            name for name in variable_names.values() if name not in dataset
        ]
        if missing_variables:
            raise KeyError(f"{label} is missing variables {missing_variables}.")
        return variable_names

    observed_names = _registered_arrays(
        observed_grid_xds,
        "observed_grid_xds",
        image_data_group_in_observed,
    )
    model_names = _registered_arrays(
        model_grid_xds,
        "model_grid_xds",
        image_data_group_in_model,
    )

    observed_grid = observed_grid_xds[observed_names["visibility"]]
    model_grid = model_grid_xds[model_names["visibility"]]
    observed_normalization = observed_grid_xds[
        observed_names["visibility_normalization"]
    ]

    try:
        observed_grid, model_grid = xr.align(
            observed_grid,
            model_grid,
            join="exact",
            copy=False,
        )
    except ValueError as exc:
        raise ValueError(
            f"Cached observed and predicted-model {grid_kind} grids have "
            "incompatible "
            "coordinates."
        ) from exc

    if observed_grid.dims != model_grid.dims or observed_grid.shape != model_grid.shape:
        raise ValueError(
            f"Cached observed and predicted-model {grid_kind} visibility grids "
            "must have "
            "identical dimensions and shapes."
        )

    residual_xds = model_grid_xds.copy(deep=False)
    residual_xds.attrs = copy.deepcopy(model_grid_xds.attrs)
    residual_values = np.subtract(
        observed_grid.values,
        model_grid.values,
    )
    residual_xds[model_names["visibility"]] = xr.DataArray(
        residual_values,
        dims=model_grid.dims,
        coords=model_grid.coords,
        attrs={
            **model_grid.attrs,
            "description": (
                f"{grid_kind.upper()} residual UV grid formed from cached observed-data "
                "and reduced predicted-model grids."
            ),
        },
    )
    residual_xds[model_names["visibility_normalization"]] = observed_normalization.copy(
        deep=True
    )
    residual_xds.attrs["visibility_grid_source"] = "cached_observed_minus_model"
    return residual_xds


def form_mfs_residual_grid_from_cache(
    observed_grid_xds,
    model_grid_xds,
    image_data_group_in_observed="residual",
    image_data_group_in_model="residual",
):
    """Form an MFS Taylor residual grid using the generic cache operation.

    Parameters
    ----------
    observed_grid_xds : xarray.Dataset
        Cached observed-data Taylor UV grid.
    model_grid_xds : xarray.Dataset
        Predicted-model Taylor UV grid for the current cycle.
    image_data_group_in_observed : str, optional
        Observed-grid data group registering the visibility arrays.
    image_data_group_in_model : str, optional
        Model-grid data group registering the visibility arrays.

    Returns
    -------
    xarray.Dataset
        Residual Taylor UV grid formed as observed minus model.
    """
    return form_residual_grid_from_cache(
        observed_grid_xds,
        model_grid_xds,
        image_data_group_in_observed=image_data_group_in_observed,
        image_data_group_in_model=image_data_group_in_model,
        grid_kind="MFS",
    )
