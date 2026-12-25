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
    fft_backend: str = "scipy",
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
        the ``degrid_role`` of the gridder: the model image for all but
        ``"anti_alias"``).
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
        ``"anti_alias"`` (the default), ``"w_projection"``,
        ``"direct_fourier_transform"``, which uses neither ``gcf_xds`` nor
        ``fft_padding``, or, with the products of ``make_wide_field_products``,
        ``"aw_projection"`` or ``"a_projection"``.
    fft_backend : str, optional
        FFT library (see :mod:`astroviper.processing_functions.fft`) of a gridder
        that makes its FFTs in ``degrid``.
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
            fft_backend=fft_backend,
            kernels=kernels,
        )


def predict_model_visibilities_single_field(
    ps_xdt,
    img_xds,
    image_params,
    gcf_xds,
    ms_data_group_in_name,
    image_data_group_in_name,
    instrument_polarization_basis,
    processing_function_threads,
    fft_backend,
    fft_padding,
    complex_dtype,
    gridder,
    *,
    kernels: str | dict | None = None,
):
    """Predict the visibilities of the sky model of an image in the Stokes basis.

    Makes the array of the model that the gridder degrids, in the correlation
    basis, turns the image dataset to that basis and degrids the array
    (:func:`make_visibility_model_single_field`) into the ``model`` data group
    of every measurement set.

    The model is taken out of the dataset before that turn and returned as it
    is: the round trip to the correlations and back rounds with Q, U or V in it.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Processing set; ``VISIBILITY_MODEL`` is written into each measurement
        set in place.
    img_xds : xarray.Dataset
        Image dataset in the Stokes basis holding the model, modified in place.
        Changed in place: it is turned to the correlation basis and the model
        is taken out of it (and returned).
    image_params : dict
        Image geometry and output coordinates, for the gridder's ``image_to_uv``.
    gcf_xds : xarray.Dataset or None
        The ``gcf_xds`` of the gridding kernel; ``None`` for a gridder without one.
    ms_data_group_in_name : str
        Measurement-set data group being imaged.
    image_data_group_in_name : str
        Image data group whose ``"sky"`` is the model.
    instrument_polarization_basis : str
        Correlation basis of the visibilities: ``"linear"`` or ``"circular"``.
    processing_function_threads : int
        Threads handed to the FFT and the degridder.
    fft_backend : str
        FFT library (see :mod:`astroviper.processing_functions.fft`).
    fft_padding : float or None
        Padding factor of the uv grid; ``None`` for a gridder without one.
    complex_dtype : numpy.dtype
        Complex precision of the uv grid of the model.
    gridder : str
        Registry name of the gridder.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    model : xarray.DataArray
        The model in the Stokes basis, under the name it had in ``img_xds``.
    T_fft_degrid, T_transform_pol, T_degrid : float
        Seconds of the gridder's ``image_to_uv``, of the basis changes and of
        the degridding.
    """
    import time

    from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
        transform_polarization_basis,
    )
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )

    # The model is predicted from a dataset of its own, whose model image the
    # gridder turns into the array it degrids, in the correlation basis. The
    # other images of img_xds change to that basis for the gridding that follows.
    data_group = img_xds.attrs["data_groups"][image_data_group_in_name]
    model_name = data_group["sky"]
    model = img_xds[model_name]
    model_xds = img_xds[[model_name]]
    model_xds.attrs = {
        **img_xds.attrs,
        "data_groups": {image_data_group_in_name: dict(data_group)},
    }
    del img_xds[model_name]

    start = time.time()
    GRIDDERS[gridder].image_to_uv(
        model_xds,
        image_params=image_params,
        plane_dim="frequency",
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_in_name,
        image_data_group_out_modified={
            "visibility": "VISIBILITY_MODEL",
        },
        overwrite=True,
        image_data_variables_keep=None,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        data_variables_to_process=None,
        complex_dtype=complex_dtype,
        gcf_xds=gcf_xds,
        new_polarization_basis=instrument_polarization_basis,
        kernels=kernels,
    )
    T_fft_degrid = time.time() - start

    start = time.time()
    transform_polarization_basis(
        img_xds,
        new_polarization_basis=instrument_polarization_basis,
        overwrite=True,
        processing_function_threads=processing_function_threads,
    )
    T_transform_pol = time.time() - start

    start = time.time()
    make_visibility_model_single_field(
        ps_xdt,
        model_xds,
        gcf_xds,
        ms_data_group_in_name=ms_data_group_in_name,
        ms_data_group_out_name="model",
        ms_data_group_out_modified={
            "correlated_data": "VISIBILITY_MODEL",
        },
        image_data_group_in_name=image_data_group_in_name,
        processing_function_threads=processing_function_threads,
        fft_padding=fft_padding,
        gridder=gridder,
        fft_backend=fft_backend,
        kernels=kernels,
    )
    T_degrid = time.time() - start
    return model, T_fft_degrid, T_transform_pol, T_degrid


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
    fft_backend: str = "scipy",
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
        ``"w_projection"`` and ``"direct_fourier_transform"``).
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
        ``"anti_alias"`` (the default), ``"w_projection"`` or
        ``"direct_fourier_transform"``, which uses neither ``gcf_xds`` nor
        ``fft_padding``.
    fft_backend : str, optional
        FFT library (see :mod:`astroviper.processing_functions.fft`) of a gridder
        that makes its FFTs in ``degrid``.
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
    from astroviper.processing_functions.imaging.utils.plane_mapping import (
        get_polarization_map,
        get_time_map,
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

    degrid_role = GRIDDERS[gridder].degrid_role
    model_name = data_groups[image_data_group_in_name].get(degrid_role)
    if model_name not in model_xds:
        raise KeyError(
            f"Image data group {image_data_group_in_name!r} names no {degrid_role!r} "
            "variable of model_xds."
        )
    model = model_xds[model_name]
    if "taylor_term" not in model.dims or model.sizes["taylor_term"] < n_taylor_terms:
        raise ValueError(
            f"The model {model_name!r} must have at least {n_taylor_terms} Taylor "
            f"terms; it has dimensions {dict(model.sizes)}."
        )
    model = model.transpose(
        "time", "taylor_term", "polarization", *GRIDDERS[gridder].degrid_dims
    )

    def predict(ms_xdt, taylor_term):
        """Predict one Taylor term into the model visibilities of ``ms_xdt``."""
        GRIDDERS[gridder].degrid(
            ms_xdt,
            model_xds,
            gcf_xds,
            model.isel(taylor_term=slice(taylor_term, taylor_term + 1)).values,
            get_time_map(model_xds, ms_xdt),
            # Every channel is predicted from the one plane of the term.
            np.zeros(ms_xdt.sizes["frequency"], dtype=np.int64),
            get_polarization_map(model_xds, ms_xdt),
            ms_data_group_in_name=ms_data_group_in_name,
            ms_data_group_out_name=ms_data_group_out_name,
            ms_data_group_out_modified=ms_data_group_out_modified,
            overwrite=True,
            fft_padding=fft_padding,
            processing_function_threads=processing_function_threads,
            description="Continuum Taylor model sampled with the standard degridder.",
            fft_backend=fft_backend,
            kernels=kernels,
        )

    for ms_xdt in ps_xdt.values():
        frequency = np.asarray(ms_xdt["frequency"].values, dtype=np.float64)
        if frequency.ndim != 1 or not np.all(np.isfinite(frequency)):
            raise ValueError(
                "The measurement-set frequency coordinate must be one-dimensional "
                "and finite."
            )
        predict(ms_xdt, 0)
        if n_taylor_terms == 1:
            continue
        # The gridder writes each term into the same array.
        visibility = ms_xdt[output_visibility_name].values
        accumulated = visibility.copy()
        offset = (frequency - reference_frequency) / reference_frequency
        for taylor_term in range(1, n_taylor_terms):
            predict(ms_xdt, taylor_term)
            visibility *= (offset**taylor_term)[:, None]
            accumulated += visibility
        visibility[...] = accumulated
