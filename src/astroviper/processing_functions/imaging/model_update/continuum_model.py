"""The accumulated model of a continuum image."""


def accumulate_continuum_model(
    model_increment_xds,
    previous_model_xds=None,
    model_state_variables=("SKY_MODEL",),
    input_checked=False,
):
    """Create the accumulated continuum model for the next residual update.

    The model update adds its components to the model in place, so the image
    it returns holds the model, which is the model state. Cycle
    acceleration replaces the step of the model update by its own step, which
    is added to the previous model: positional array addition, after
    validating dimensions and shapes.

    Parameters
    ----------
    model_increment_xds : xarray.Dataset
        Image dataset returned by the current model-update cycle, or with
        ``previous_model_xds`` the step to add to that model. It must contain
        ``SKY_MODEL``. Without ``previous_model_xds`` it must also contain
        the other ``model_state_variables`` (with MVC's, the singleton
        effective ``PRIMARY_BEAM``).
    previous_model_xds : xarray.Dataset, optional
        Accumulated model returned by the preceding append node. If omitted,
        the model of ``model_increment_xds`` is the model state.
    model_state_variables : tuple of str, default ``("SKY_MODEL",)``
        The variables of the model state, taken from ``model_increment_xds``
        without ``previous_model_xds``: the ``model_state_variables`` of the
        imager. MVC's retain the effective primary beam with the accumulated
        Taylor model.

    input_checked : bool, optional
        Whether an upper layer has validated this unchanged configuration.
        Direct calls default to False.

    Returns
    -------
    xarray.Dataset
        Model state containing ``SKY_MODEL`` and the other
        ``model_state_variables``. It shares its arrays with the input, but
        for the sum with ``previous_model_xds``, and is not changed after: the
        next model update adds its components to a copy of the model.

    Raises
    ------
    TypeError
        If either supplied model object is not an xarray dataset.
    KeyError
        If a required model or model-state variable is absent.
    ValueError
        If the increment layout differs from the previous accumulated model.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    import xarray as xr

    if not isinstance(model_increment_xds, xr.Dataset):
        raise TypeError(
            "model_increment_xds must be an xarray.Dataset; received "
            f"{type(model_increment_xds).__name__}."
        )

    if "SKY_MODEL" not in model_increment_xds:
        raise KeyError("model_increment_xds does not contain 'SKY_MODEL'.")

    if previous_model_xds is None:
        model_variable_names = list(model_state_variables)

        missing = [
            name for name in model_variable_names if name not in model_increment_xds
        ]
        if missing:
            raise KeyError(
                "The initial continuum model state is missing required "
                f"variables: {missing}."
            )

        return model_increment_xds[model_variable_names].copy(deep=False)

    if not isinstance(previous_model_xds, xr.Dataset):
        raise TypeError(
            "previous_model_xds must be an xarray.Dataset; received "
            f"{type(previous_model_xds).__name__}."
        )
    if "SKY_MODEL" not in previous_model_xds:
        raise KeyError("previous_model_xds does not contain 'SKY_MODEL'.")

    model_increment = model_increment_xds["SKY_MODEL"]
    previous_model = previous_model_xds["SKY_MODEL"]

    if model_increment.dims != previous_model.dims:
        raise ValueError(
            "The continuum model increment dimensions do not match the "
            "accumulated model: "
            f"{model_increment.dims} != {previous_model.dims}."
        )
    if model_increment.shape != previous_model.shape:
        raise ValueError(
            "The continuum model increment shape does not match the "
            "accumulated model: "
            f"{model_increment.shape} != {previous_model.shape}."
        )

    return previous_model_xds.assign(
        SKY_MODEL=previous_model.copy(
            data=previous_model.values + model_increment.values
        )
    )


def install_continuum_model(img_xds, model_xds):
    """Install the accumulated model in a continuum image.

    This final-state operation is shared by the restoration node and the
    driver's no-restoration fast path. The image shares the array of the model
    state.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image. Changed in place: receives ``SKY_MODEL`` and the
        ``model`` data group.
    model_xds : xarray.Dataset
        Model state of :func:`accumulate_continuum_model`.
    """
    from astroviper.utils.data_group_tools import modify_data_groups_xds

    if "SKY_MODEL" not in model_xds:
        raise KeyError("model_xds does not contain 'SKY_MODEL'.")

    if "SKY_MODEL" in img_xds:
        del img_xds["SKY_MODEL"]
    img_xds["SKY_MODEL"] = model_xds["SKY_MODEL"].copy(deep=False)
    modify_data_groups_xds(
        img_xds,
        data_group_out_name="model",
        data_group_out={"sky": "SKY_MODEL"},
        description="Accumulated continuum model installed in the final image.",
    )
