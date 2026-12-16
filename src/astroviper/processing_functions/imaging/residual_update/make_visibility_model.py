def make_visibility_model_single_field(
    ps_xdt,
    img_xds,
    gcf_xds,
    ms_data_group_in_name="base",
    ms_data_group_out_name="model",
    ms_data_group_out_modified=None,
    image_data_group_in_name="model",
    processing_function_threads=1,
    fft_padding=1.2,
    gridder="anti_alias",
    *,
    kernels: str | dict | None = None,
):
    """Degrid the model image into model visibilities for every measurement set.

    Wraps
    :func:`~astroviper.processing_functions.imaging.residual_update.make_visibility_grid.get_visibility_grid_single_field`
    over each measurement set in the processing set, writing the degridded model
    visibilities (``VISIBILITY_MODEL``) into the ``model`` data group.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Processing set; model visibilities are written into each measurement set
        in place.
    img_xds : xarray.Dataset
        Image dataset holding the model uv-grid to degrid from (the model of
        the ``degrid_role`` of the gridder: the model image for
        ``"direct_fourier_transform"``).
    gcf_xds : xarray.Dataset
        The ``gcf_xds`` of the gridding kernel, from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
        or from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
        for a bare table of CASA's prolate spheroidal kernel of support 7.
    ms_data_group_in_name : str, optional
        Measurement-set data group being imaged (the caller's
        ``processing_set_data_group_name``).  The degridder reads its ``uvw``
        and the shape of its ``correlated_data``, and the output group inherits
        its remaining roles (``flag``, ``weight``, ...).  Must exist in every
        measurement set.  Default ``"base"``.
    ms_data_group_out_name : str, optional
        Measurement-set data group for the model visibilities.  Default
        ``"model"``.
    ms_data_group_out_modified : dict, optional
        Data-variable override for the output group.  Default
        ``{"correlated_data": "VISIBILITY_MODEL"}``.
    image_data_group_in_name : str, optional
        Image data group holding the model uv-grid.  Default ``"model"``.
    processing_function_threads : int, optional
        Threads handed to the degridder kernel.  Default ``1``.
    fft_padding : float, optional
        Padding factor used during degridding.  Default ``1.2``.
    gridder : str, optional
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default) or ``"direct_fourier_transform"``,
        which uses neither ``gcf_xds`` nor ``fft_padding``.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    from astroviper.processing_functions.imaging.residual_update.make_visibility_grid import (
        get_visibility_grid_single_field,
    )
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        get_frequency_map,
    )

    if ms_data_group_out_modified is None:
        ms_data_group_out_modified = {
            "correlated_data": "VISIBILITY_MODEL",
        }
    for ms_xdt in ps_xdt.values():
        get_visibility_grid_single_field(
            ms_xdt,
            gcf_xds,
            img_xds,
            ms_data_group_in_name=ms_data_group_in_name,
            ms_data_group_out_name=ms_data_group_out_name,
            ms_data_group_out_modified=ms_data_group_out_modified,
            image_data_group_in_name=image_data_group_in_name,
            overwrite=True,
            fft_padding=fft_padding,
            processing_function_threads=processing_function_threads,
            gridder=gridder,
            frequency_map=get_frequency_map(img_xds, ms_xdt),
            kernels=kernels,
        )


def make_visibility_model_continuum_single_field(
    ps_xdt,
    model_xds,
    gcf_xds,
    n_taylor_terms,
    reference_frequency,
    ms_data_group_in_name="base",
    ms_data_group_out_name="model",
    ms_data_group_out_modified=None,
    image_data_group_in_name="model",
    processing_function_threads=1,
    fft_padding=1.2,
    input_checked=False,
    gridder="anti_alias",
    *,
    kernels: str | dict | None = None,
):
    """Predict channel-dependent model visibilities from a Fourier Taylor model.

    The continuum imaging cycle maintains the sky model as Fourier-transformed Taylor
    coefficients rather than frequency images. This function reconstructs the model
    visibility at the actual observing frequencies of one processing-set
    partition. Each Taylor grid is degridded once and its channel-dependent
    Taylor contribution is accumulated in visibility space.

    For each frequency channel ν, the model visibility grid is reconstructed as

        M(u,v,ν) =
            Σ_t M_t(u,v)
                ((ν-ν_ref)/ν_ref)^t,

    where ``M_t`` denotes the Fourier-domain Taylor coefficient and ``ν_ref`` is
    the common continuum reference frequency.

    This avoids materializing a channel-sized UV-grid cube. The shared standard
    degridding primitive samples each Taylor plane for every visibility channel,
    after which the corresponding spectral weights are applied to its output.

    This reconstruction is repeated independently for every visibility partition,
    whereas the Fourier Taylor model itself is prepared only once after each global
    model-update update.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Processing-set partition receiving the predicted model visibilities.
    model_xds : xarray.Dataset
        Globally prepared Fourier-domain Taylor model. The selected image data
        group must register a visibility variable containing the Taylor
        coefficients (the role is the ``degrid_role`` of the gridder:
        ``"sky"``, the Taylor model images in the correlation basis, for
        ``"direct_fourier_transform"``).
    gcf_xds : xarray.Dataset
        The ``gcf_xds`` of the gridding kernel, from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
        or from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
        for a bare table of CASA's prolate spheroidal kernel of support 7.
    n_taylor_terms : int
        Number of Taylor terms to reconstruct.
    reference_frequency : float
        Common MT-MFS reference frequency in Hz.
    ms_data_group_in_name : str, optional
        Processing-set data group being imaged (the caller's
        ``processing_set_data_group_name``). The degridder reads its ``uvw``
        and the shape of its ``correlated_data`` (or of its ``weight_imaging``
        when the observed visibilities are not loaded), and the output group
        inherits its remaining roles.
    ms_data_group_out_name : str, optional
        Processing-set data group receiving the predicted model visibilities.
    ms_data_group_out_modified : dict, optional
        Mapping describing the output visibility variable. Defaults to
        ``{"correlated_data": "VISIBILITY_MODEL"}``.
    image_data_group_in_name : str, optional
        Image data group containing the Fourier Taylor model.
    processing_function_threads : int, optional
        Number of threads supplied to the standard degridder.
    fft_padding : float, optional
        FFT padding factor used to interpret the continuum UV-grid geometry.

    input_checked : bool, optional
        Whether an upper layer has validated this unchanged configuration.
        Direct calls default to False.
    gridder : str, optional
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default) or ``"direct_fourier_transform"``,
        which uses neither ``gcf_xds`` nor ``fft_padding``.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If ``model_xds`` and a measurement set of ``ps_xdt`` have different
        numbers of polarizations.

    Notes
    -----
    For each processing-set partition this continuum implementation degrids each
    stored Fourier Taylor coefficient through the shared standard primitive. It
    combines the results in visibility space and does not route model prediction
    through the cube processing API.

    The Fourier-domain Taylor model is prepared only once after each global
    continuum model update. Consequently, this function performs only the spectral
    reconstruction and degridding required for the current visibility partition.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    import numpy as np

    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )

    # ------------------------------------------------------------
    # Load grids from memory and perform sanity checks
    # ------------------------------------------------------------

    if ms_data_group_out_modified is None:
        ms_data_group_out_modified = {
            "correlated_data": "VISIBILITY_MODEL",
        }
    output_visibility_name = ms_data_group_out_modified["correlated_data"]

    n_taylor_terms = int(n_taylor_terms)
    reference_frequency = float(reference_frequency)

    data_groups = model_xds.attrs.get("data_groups", {})

    if image_data_group_in_name not in data_groups:
        raise KeyError(
            f"Image data group {image_data_group_in_name!r} is not present "
            "in model_xds.attrs['data_groups']."
        )

    model_data_group = data_groups[image_data_group_in_name]
    model_visibility_name = model_data_group.get(GRIDDERS[gridder].degrid_role)

    if GRIDDERS[gridder].degrid_role == "sky":
        # The checks of the model images that a gridder degrids from.
        if model_visibility_name is None or model_visibility_name not in model_xds:
            raise KeyError(
                f"Image data group {image_data_group_in_name!r} does not name a sky "
                "variable of model_xds."
            )
        model = model_xds[model_visibility_name]
        if (
            "taylor_term" not in model.dims
            or model.sizes["taylor_term"] < n_taylor_terms
        ):
            raise ValueError(
                f"The model {model_visibility_name!r} must have at least "
                f"{n_taylor_terms} Taylor terms; it has dimensions "
                f"{dict(model.sizes)}."
            )

    if model_visibility_name is None:
        raise KeyError(
            f"Image data group {image_data_group_in_name!r} does not define "
            "a 'visibility' variable."
        )

    if model_visibility_name not in model_xds:
        raise KeyError(
            f"Model visibility-grid variable {model_visibility_name!r} is "
            "not present in model_xds."
        )

    model_taylor_grid = model_xds[model_visibility_name]

    if "taylor_term" not in model_taylor_grid.dims:
        raise ValueError(
            f"Model visibility-grid variable {model_visibility_name!r} must "
            "contain a 'taylor_term' dimension."
        )

    available_nterms = model_taylor_grid.sizes["taylor_term"]

    if available_nterms < n_taylor_terms:
        raise ValueError(
            f"The model contains {available_nterms} Taylor terms, but "
            f"n_taylor_terms={n_taylor_terms} was requested."
        )

    # Ignore any extra Taylor terms that may be present.
    model_taylor_grid = model_taylor_grid.isel(taylor_term=slice(0, n_taylor_terms))
    model_grid_dtype = np.dtype(model_taylor_grid.dtype)
    if GRIDDERS[gridder].degrid_role == "sky":
        # Model images are degridded in their own precision and may be stored
        # in any dimension order.
        model_taylor_grid = model_taylor_grid.transpose(
            "time", "taylor_term", "polarization", "l", "m"
        )
        native_grid_dtype = model_grid_dtype
    elif not np.issubdtype(model_grid_dtype, np.complexfloating):
        raise TypeError(
            "The Fourier Taylor model must use complex64 or complex128; "
            f"received {model_grid_dtype}."
        )
    elif model_grid_dtype.itemsize == np.dtype(np.complex64).itemsize:
        native_grid_dtype = np.complex64
    elif model_grid_dtype.itemsize == np.dtype(np.complex128).itemsize:
        native_grid_dtype = np.complex128
    else:
        raise TypeError(
            "The Fourier Taylor model must use complex64 or complex128; "
            f"received {model_grid_dtype}."
        )

    # ------------------------------------------------------------
    # Wrapper around cube implementation, may need refactoring into a native continuum implementation later
    # ------------------------------------------------------------

    for _, ms_xdt in ps_xdt.items():
        if "frequency" in ms_xdt.coords:
            frequency = ms_xdt.coords["frequency"]
        elif "frequency" in ms_xdt:
            frequency = ms_xdt["frequency"]
        else:
            raise KeyError(
                "The measurement-set dataset does not contain a 'frequency' coordinate."
            )

        if frequency.ndim != 1:
            raise ValueError(
                "The measurement-set frequency coordinate must be "
                f"one-dimensional; received dimensions {frequency.dims}."
            )

        frequency_dimension = frequency.dims[0]

        # Use the canonical name expected by the cube degridder.
        if frequency_dimension != "frequency":
            frequency = frequency.rename({frequency_dimension: "frequency"})

        frequency_values = np.asarray(
            frequency.values,
            dtype=np.float64,
        )

        if not np.all(np.isfinite(frequency_values)):
            raise ValueError(
                "The measurement-set frequency coordinate contains non-finite values."
            )

        spectral_coordinate = (
            frequency_values - reference_frequency
        ) / reference_frequency
        frequency_map = np.zeros(frequency_values.size, dtype=np.int64)
        accumulated_model = None

        for taylor_term in range(n_taylor_terms):
            taylor_grid = model_taylor_grid.isel(
                taylor_term=taylor_term,
                drop=True,
            )
            preferred_dimension_order = [
                dimension
                for dimension in ("time", "polarization", "u", "v")
                if dimension in taylor_grid.dims
            ]
            remaining_dimensions = [
                dimension
                for dimension in taylor_grid.dims
                if dimension not in preferred_dimension_order
            ]
            taylor_grid = taylor_grid.transpose(
                *preferred_dimension_order,
                *remaining_dimensions,
            )

            # A single Taylor plane supplies every channel; the spectral
            # dependence is applied afterward in the much smaller visibility
            # domain instead of constructing a channel-sized UV-grid cube.
            single_plane_grid = np.ascontiguousarray(
                np.expand_dims(taylor_grid.values, axis=1),
                dtype=native_grid_dtype,
            )
            GRIDDERS[gridder].degrid(
                ms_xdt,
                model_xds,
                gcf_xds,
                single_plane_grid,
                frequency_map,
                ms_data_group_in_name=ms_data_group_in_name,
                ms_data_group_out_name=ms_data_group_out_name,
                ms_data_group_out_modified=ms_data_group_out_modified,
                overwrite=True,
                fft_padding=fft_padding,
                processing_function_threads=processing_function_threads,
                description=(
                    "Continuum Taylor model sampled with the standard degridder."
                ),
                kernels=kernels,
            )

            predicted_model = ms_xdt[output_visibility_name].values
            if accumulated_model is None:
                # The zeroth Taylor weight is one for every channel.
                accumulated_model = predicted_model.copy()
                continue

            weight_shape = [1] * predicted_model.ndim
            weight_shape[ms_xdt[output_visibility_name].get_axis_num("frequency")] = (
                frequency_values.size
            )
            np.multiply(
                predicted_model,
                (spectral_coordinate**taylor_term).reshape(weight_shape),
                out=predicted_model,
            )
            accumulated_model += predicted_model

        ms_xdt[output_visibility_name].data[...] = accumulated_model

    return
