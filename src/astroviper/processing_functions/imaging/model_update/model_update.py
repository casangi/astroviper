from astroviper.utils.param_docs import shares_param_docs


@shares_param_docs
def model_update_cube_single_field(
    img_xds,
    deconvolver,
    deconvolve_params,
    model_exists,
    processing_function_threads=1,
    image_data_group_in_name="residual",
    image_data_group_out_name="model",
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """Run one model update: build a mask and deconvolve.

    Ensures a primary-beam mask exists on the input data group, then runs the
    configured deconvolver (Hogbom or Asp CLEAN) which updates the sky model in
    place and returns per-plane convergence statistics.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset holding the residual image (input data group) and the sky
        model (output data group).  Modified in place.
    deconvolver : str
        Deconvolution algorithm for the model update. One of ``"hogbom"`` (C++, threaded across planes), ``"hogbom_many_threads"``
        (C++, threaded across *and* within planes -- faster when there are
        few planes, e.g. single-channel imaging) or ``"asp"``.
    deconvolve_params : dict
        Per-cycle deconvolution / iteration control parameters passed straight
        to the deconvolver: ``gain``, the absolute ``threshold`` (floor) and
        the per-plane ``max_iter_per_cycle_updated`` and ``threshold_per_cycle``
        arrays computed by cycle control.  ``max_iter_divergence`` (default
        1, ``-1`` disables its two limits) is the divergence test of the
        deconvolvers: a plane stops its model update when the RMS of its
        residual inside the mask has been above ``(1 + gain / 10)`` times the
        lowest RMS reached for that many iterations in a row or, for Hogbom,
        at once when the peak exceeds ``(1 + gain)`` times the peak at the
        start of the model update (Asp has no peak limit and allows
        ``(1 + gain)`` times the lowest RMS). An infinite peak always stops
        it.  ``record_iteration_history`` (default ``False``) records every
        component, with the peak residual before it, the residual RMS and the
        model flux after it (see
        :func:`~astroviper.processing_functions.imaging.model_update.deconvolve.hogbom_clean`).
        ``exact_psf_subtraction`` (default ``False``; Hogbom only) subtracts
        with ``subtraction_psf_cube``, the PSF of twice the image size (see
        :func:`~astroviper.processing_functions.imaging.model_update.deconvolve.deconvolve`).
        The
        separate ``primary_beam_limit`` builds the primary-beam mask (a
        chunk-independent quantity, so the mask does not depend on how the cube
        was split across tasks); it is distinct from the deconvolver
        ``threshold``.
    model_exists : bool
        ``False`` on the first model update (no model yet), ``True`` afterwards.
        Currently informational.
    processing_function_threads : int, optional
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels. A distributed application resolves ``0`` (auto) once, before
        its checks, to the CPUs per Dask worker thread of the host with the
        fewest, at least 1 (1 where these are not known, as under MPI), and
        warns when a host's worker threads times the count exceed its CPUs
        (see
        :func:`~astroviper.utils.data_partitioning.resolve_processing_function_threads`).
        Node tasks and processing functions do not resolve ``0``; those that
        check the count refuse it. Given a count below 1, a C++ kernel and the
        PSF fit run one thread, and the Python FFTs pass the count to scipy.fft
        and pyfftw, whose scipy interfaces refuse ``0`` and read a negative
        ``n`` (down to ``-os.cpu_count()``) as ``os.cpu_count() + 1 + n``.
        numpy.fft takes no count: under ``"numpy"`` the Python FFTs run one
        thread.
    image_data_group_in_name : str, optional
        Key in the image's ``data_groups`` whose ``"sky"`` (and, optionally,
        ``"mask"``) roles name the input data variables.  Datasets without
        data groups fall back to the conventional ``"SKY"`` variable.
    image_data_group_out_name : str, optional
        Data group that the updated sky model is registered under.  Default
        ``"model"``.

    kernels : str, dict or None, optional
        Implementations of the compute kernels: the DFT prediction (``dft``),
        the DFT imaging (``dft_image``), the Hogbom and Asp model updates
        (``hogbom``, ``asp``), the uv <-> lm FFTs (``fft``), the gridder
        (``grid``) and the imaging-weight gridder (``weights``). It does not
        choose the gridding convolution kernel (the table that ``grid``
        convolves with). ``None`` (default) calls the reference kernels, as
        without this parameter. A string selects implementations: an optional
        leading ``<impl>`` for every kernel that has it, then ``<kernel>=<impl>``
        tokens, such as ``"fast"`` or ``"fast,hogbom=gpu"``; kernels not named
        stay ``"ref"``. ``fast`` and ``gpu`` give the reference's results
        bit for bit except ``dft=fast``, ``dft=gpu``, ``fft=gpu``,
        ``dft_image=fast`` and ``dft_image=gpu``, which agree to rounding, and
        ``grid=fast`` and ``grid=gpu``, which give ``grid=ref1``'s bits on the
        calls they take; a call they decline (a float32 ``weight`` or a strided
        ``vis_data``, for example: see :mod:`astroviper._kernels.fast.grid`) runs
        the reference as given, on ``processing_function_threads`` threads.
        ``grid=ref1`` is the reference gridder at one thread, whose grids do
        not change from run to run. A dict holds the string under ``"selection"``
        with the options ``"gpu_min_size"`` (a dict ``{kernel: size}``: for each
        kernel, the size, in its unit, below which a ``gpu`` call of it runs on
        the CPU), ``"gpu_memory_limit"`` (bytes, or a percentage such as
        ``"50%"``, of the device memory; a ``gpu`` call that does not fit in it or
        in the free device memory runs on the CPU) and ``"trace"`` (a directory
        for one JSON line per kernel call); see :mod:`astroviper._kernels`.
    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.

    Returns
    -------
    imaging_dict : dict
        Per-plane deconvolution statistics for this cycle. Every plane
        carries the reason the deconvolver ended its model update as the
        model update stop code (iteration control: ``MODEL_UPDATE_*`` of
        :mod:`~astroviper.processing_functions.imaging.utils.cycle_control`).
        With ``record_iteration_history`` every plane also carries its
        iteration history (``ITERATION_HISTORY_FIELDS``).
    return_df : pandas.DataFrame
        One-row timing frame with the ``T_make_mask`` and ``T_deconvolve``
        columns.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_model_update,
        )

        check_model_update(locals(), mode=CUBE_SINGLE_FIELD)

    import time

    import pandas as pd

    from astroviper.processing_functions.image_analysis.make_mask import make_mask
    from astroviper.processing_functions.imaging.config_check._common import (
        CUBE_SINGLE_FIELD,
    )
    from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
        check_model_products,
    )
    from astroviper.processing_functions.imaging.model_update.deconvolve import (
        deconvolve,
        validate_deconvolve_params,
    )

    product_diagnostics = check_model_products(
        img_xds,
        {"deconvolver": deconvolver, "deconvolve_params": deconvolve_params},
        mode=CUBE_SINGLE_FIELD,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
    )
    img_xds.attrs.setdefault("input_validation", {})["model_products"] = (
        product_diagnostics
    )

    # Apply deconvolve-parameter defaults (e.g. ``primary_beam_limit``) up front
    # so both the mask step below and the deconvolver see a complete dict.
    deconvolve_params = validate_deconvolve_params(
        deconvolve_params, input_checked=True
    )

    # Add a primary-beam mask to the input data group if one is not present yet.
    T_make_mask = 0.0
    mask_name = img_xds.attrs["data_groups"][image_data_group_in_name].get("mask", None)
    if mask_name is None:
        start = time.time()
        make_mask(
            img_xds,
            primary_beam_limit=deconvolve_params["primary_beam_limit"],
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_in_name,
            combine_mask=False,
            overwrite=False,
        )
        T_make_mask = time.time() - start

    start = time.time()
    imaging_dict = deconvolve(
        img_xds=img_xds,
        algorithm=deconvolver,
        deconvolve_params=deconvolve_params,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        processing_function_threads=processing_function_threads,
        input_checked=True,
        kernels=kernels,
    )
    T_deconvolve = time.time() - start

    return_df = pd.DataFrame(
        {"T_make_mask": [T_make_mask], "T_deconvolve": [T_deconvolve]}
    )

    return imaging_dict, return_df


@shares_param_docs
def model_update_mtmfs_single_field(
    img_xds,
    deconvolver,
    deconvolve_params,
    is_first_cycle=True,
    processing_function_threads=1,
    image_data_group_in_name="residual",
    image_data_group_out_name="model",
    write_back_deconvolver_residual=False,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
    product_config=None,
    hessian_cache=None,
):
    """Perform one continuum model update.

    Dispatch the continuum model update to native MT-MFS or to the cube
    deconvolvers (Högbom or Asp). Native MT-MFS receives each complete Taylor
    stack directly as ``(n_taylor_terms, l, m)``. Högbom and Asp temporarily
    project Taylor term zero onto a single-frequency cube representation.

    The procedure is

    continuum image dataset
        │
        ├── select residual Taylor term 0
        ├── select PSF Taylor order 0
        ├── select model Taylor term 0
        │
        ▼
    construct temporary one-channel cube dataset
    (time, frequency=1, polarization, l, m)
        │
        ▼
    call existing cube model-update implementation
        │
        ├── construct the deconvolution mask (if required)
        ├── determine CLEAN components
        ├── update the temporary cube model
        └── return deconvolution statistics
        │
        ▼
    copy the updated model back into
    SKY_MODEL[taylor_term=0]

    Only the zeroth Taylor coefficient is modified during the model update.
    Higher-order model terms remain unchanged; subsequent residual updates
    recalculate the residual Taylor terms.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Globally reduced continuum image dataset. The residual and model images
        are expected to use the ``taylor_term`` dimension, while the point-spread
        function uses ``psf_taylor_order``. The components are added to its
        ``SKY_MODEL`` in place, as in the cube, or to zeros when it has none.

    deconvolver : str
        Deconvolution algorithm for the model update. ``"hogbom"`` (C++,
        threaded across planes) requires one Taylor term. Use ``"mtmfs"``
        for two to four terms. ``"asp"``
        (C++, adaptive scale pixel) cleans Taylor term zero only and needs
        ``image_params["n_taylor_terms"] = 1``. In MVC its significance test
        (``asp_scale_significance``) needs a ``clean_mask`` or an automatic mask
        that leaves more pixels of the primary-beam support outside it than the
        image has outside that support: Asp takes the noise from the median
        absolute deviation of the pixels outside its mask, and MVC sets the
        residual to 0 outside the support. Without either that noise is 0, or
        after the residual-shaped components that of their sidelobes there (a
        warning is logged). ``"mtmfs"`` (C++, multi-term multi-frequency
        synthesis) cleans the Taylor terms together and needs
        ``image_params["n_taylor_terms"]`` from 2 to 4. Other values are
        refused before anything is written, without substituting another algorithm
        or Taylor order.

    deconvolve_params : dict
        Model-update control parameters. These typically include entries such as
        ``max_iter``, ``max_iter_per_cycle_updated``, ``threshold_per_cycle``,
        ``gain``, ``scales``, ``small_scale_bias``, and ``mask_threshold``.
        The per-cycle limits and thresholds accept scalars or per-plane arrays,
        using the same keys as the cube deconvolver. Without them the limit is
        ``min(max_iter_per_cycle, max_iter)`` (a negative
        ``max_iter_per_cycle`` means no cap) and ``threshold_per_cycle`` is
        ``threshold``, as in the cube deconvolver. ``max_iter_divergence``
        (default 1, ``-1`` turns the test off) sets the divergence test of
        the model update, made on the Taylor-zero residual. With
        ``"mtmfs"`` a plane stops when its RMS has been above ``(1 + gain)``
        times the lowest RMS of the model update for that many iterations
        in a row (the limit of Asp), or at once when its peak exceeds
        ``(1 + gain)`` times the peak at the start of the model update;
        ``"hogbom"`` and ``"asp"`` take the limits of their cube kernels
        (Hogbom: RMS ``1 + gain / 10``, peak ``1 + gain``; Asp: RMS
        ``1 + gain``, no peak limit). ``gain`` (``0 < gain <= 1``) and
        ``max_iter_divergence`` are checked as in the cube deconvolver.
        Every deconvolver places its component centres on pixels where the
        primary beam is at least ``primary_beam_limit`` (default 0) times its
        peak and not 0 (Asp components reach past them, Gaussians with
        ``asp_min_mask_coverage`` of their flux on them). When a clean mask is
        present, its intersection with that PB support is used; the stop
        test measures the same pixels. With ``"asp"`` the keys of
        :func:`~astroviper.processing_functions.imaging.model_update.deconvolve.asp_clean`
        (``asp_largest_scale``, ``asp_residual_components``,
        ``asp_scale_significance`` and the others) reach the Asp kernel
        unchanged.

    is_first_cycle : bool, optional
        Indicates whether this is the first model update.

    processing_function_threads : int, optional
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels. A distributed application resolves ``0`` (auto) once, before
        its checks, to the CPUs per Dask worker thread of the host with the
        fewest, at least 1 (1 where these are not known, as under MPI), and
        warns when a host's worker threads times the count exceed its CPUs
        (see
        :func:`~astroviper.utils.data_partitioning.resolve_processing_function_threads`).
        Node tasks and processing functions do not resolve ``0``; those that
        check the count refuse it. Given a count below 1, a C++ kernel and the
        PSF fit run one thread, and the Python FFTs pass the count to scipy.fft
        and pyfftw, whose scipy interfaces refuse ``0`` and read a negative
        ``n`` (down to ``-os.cpu_count()``) as ``os.cpu_count() + 1 + n``.
        numpy.fft takes no count: under ``"numpy"`` the Python FFTs run one
        thread.

    image_data_group_in_name : str, optional
        Key in the image's ``data_groups`` whose ``"sky"`` (and, optionally,
        ``"mask"``) roles name the input data variables.  Datasets without
        data groups fall back to the conventional ``"SKY"`` variable.

    image_data_group_out_name : str, optional
        Name of the output model data group.

    write_back_deconvolver_residual : bool, optional
        If ``True``, Högbom and Asp copy their updated residual back into
        Taylor term zero of the residual, the only term they update. Where
        they work on a view of that term, they have updated it in place
        already, and the copy changes nothing. Native MT-MFS always updates
        the residual in place.

    kernels : str, dict or None, optional
        Implementations of the compute kernels: the DFT prediction (``dft``),
        the DFT imaging (``dft_image``), the Hogbom and Asp model updates
        (``hogbom``, ``asp``), the uv <-> lm FFTs (``fft``), the gridder
        (``grid``) and the imaging-weight gridder (``weights``). It does not
        choose the gridding convolution kernel (the table that ``grid``
        convolves with). ``None`` (default) calls the reference kernels, as
        without this parameter. A string selects implementations: an optional
        leading ``<impl>`` for every kernel that has it, then ``<kernel>=<impl>``
        tokens, such as ``"fast"`` or ``"fast,hogbom=gpu"``; kernels not named
        stay ``"ref"``. ``fast`` and ``gpu`` give the reference's results
        bit for bit except ``dft=fast``, ``dft=gpu``, ``fft=gpu``,
        ``dft_image=fast`` and ``dft_image=gpu``, which agree to rounding, and
        ``grid=fast`` and ``grid=gpu``, which give ``grid=ref1``'s bits on the
        calls they take; a call they decline (a float32 ``weight`` or a strided
        ``vis_data``, for example: see :mod:`astroviper._kernels.fast.grid`) runs
        the reference as given, on ``processing_function_threads`` threads.
        ``grid=ref1`` is the reference gridder at one thread, whose grids do
        not change from run to run. A dict holds the string under ``"selection"``
        with the options ``"gpu_min_size"`` (a dict ``{kernel: size}``: for each
        kernel, the size, in its unit, below which a ``gpu`` call of it runs on
        the CPU), ``"gpu_memory_limit"`` (bytes, or a percentage such as
        ``"50%"``, of the device memory; a ``gpu`` call that does not fit in it or
        in the free device memory runs on the CPU) and ``"trace"`` (a directory
        for one JSON line per kernel call); see :mod:`astroviper._kernels`.
    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.

    product_config : mapping or None, optional
        Full validated workflow configuration for runtime product/basis checks.
        The supplied deconvolver and current deconvolution controls take precedence.
    hessian_cache : mutable mapping or None, optional
        Workflow-owned mutable cache for content-verified PSF/Hessian diagnostics.
        Reuse requires matching PSF contents, coordinates, precision, Taylor basis,
        geometry, scales, scale bias, cell sampling and FFT library (fft_backend).
        Changing-product checks always run. None disables reuse; input_checked does
        not control this cache.

    Returns
    -------
    deconvolve_dict : dict
        Per-plane deconvolution statistics returned by the selected backend.

    return_df : pandas.DataFrame
        Timing information for the continuum model update.

    Notes
    -----
    Native MT-MFS updates the selected residual Taylor stacks in ``img_xds``
    in place. Their spatial planes are contiguous while the binding explicitly
    honors the Taylor-term stride introduced by the polarization axis, so no
    residual copy or reshape is made.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_model_update,
        )

        check_model_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    import copy
    import time

    import numpy as np
    import pandas as pd
    import xarray as xr

    from astroviper.processing_functions.imaging.config_check._common import (
        CONTINUUM_SINGLE_FIELD,
    )
    from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
        check_model_products,
    )
    from astroviper.processing_functions.imaging.model_update.continuum_clean_mask import (
        continuum_clean_support,
    )
    from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
        DECONVOLVERS,
    )
    from astroviper.processing_functions.imaging.utils.taylor_planes import (
        continuum_frequency_coord,
        continuum_plane_to_frequency,
    )
    from astroviper.utils.data_group_tools import (
        create_data_groups_in_and_out,
        modify_data_groups_xds,
    )

    max_sidelobe_name = "MAX_SIDELOBE_POINT_SPREAD_FUNCTION"

    if max_sidelobe_name not in img_xds:
        raise KeyError(
            f"{max_sidelobe_name} is required before running the "
            "continuum model update. It must be created by "
            "point_spread_function_gaussian_fit_continuum() during "
            "the first append node and restored from static_xds during "
            "later append nodes."
        )

    product_diagnostics = check_model_products(
        img_xds,
        {
            **({} if product_config is None else product_config),
            "deconvolver": deconvolver,
            "cycle_control_params": deconvolve_params,
        },
        mode=CONTINUUM_SINGLE_FIELD,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        hessian_cache=hessian_cache,
    )
    img_xds.attrs.setdefault("input_validation", {})["model_products"] = (
        product_diagnostics
    )

    residual_data_group = img_xds.attrs["data_groups"][image_data_group_in_name]
    residual_name = residual_data_group.get("sky", "SKY_RESIDUAL")
    psf_name = residual_data_group.get("point_spread_function", "POINT_SPREAD_FUNCTION")
    residual = img_xds[residual_name]

    # make a cube-compatible copy of the per-plane controls
    cube_deconvolve_params = copy.deepcopy(deconvolve_params)

    for parameter_name in (
        "max_iter_per_cycle_updated",
        "threshold_per_cycle",
    ):
        parameter_value = cube_deconvolve_params.get(parameter_name)

        if parameter_value is None or np.ndim(parameter_value) == 0:
            continue

        parameter_array = np.asarray(parameter_value)

        # Limits already have validated (time, 1, polarization) shape. Only
        # prepare contiguous storage for the cube/native backend adapters.
        cube_deconvolve_params[parameter_name] = np.ascontiguousarray(
            parameter_array[:, 0:1, :]
        )

    start = time.time()

    data_groups = img_xds.attrs.setdefault(
        "data_groups",
        {},
    )

    residual_data_group = data_groups.setdefault(
        image_data_group_in_name,
        {},
    )

    residual_data_group["max_sidelobe_point_spread_function"] = max_sidelobe_name

    if DECONVOLVERS[deconvolver].model_basis == "taylor_terms":
        return DECONVOLVERS[deconvolver].deconvolve(
            img_xds,
            cube_deconvolve_params,
            residual_name,
            psf_name,
            max_sidelobe_name,
            image_data_group_in_name,
            image_data_group_out_name,
            processing_function_threads,
            input_checked=True,
            kernels=kernels,
        )

    # Högbom and Asp share this path; only the labels below name the backend.
    backend_label = DECONVOLVERS[deconvolver].label

    # ------------------------------------------------------------------
    # Build a temporary cube-like image dataset.
    #
    # The existing Högbom and Asp backends expect
    #
    #     time x frequency x polarization x l x m
    #
    # whereas the continuum products use Taylor dimensions.
    # ------------------------------------------------------------------

    frequency_coord = continuum_frequency_coord(img_xds)

    hogbom_xds = xr.Dataset(attrs=copy.deepcopy(img_xds.attrs))

    # Preserve coordinates that do not depend on a Taylor-order dimension.
    for coord_name, coord in img_xds.coords.items():
        if (
            "taylor_term" not in coord.dims
            and "psf_taylor_order" not in coord.dims
            and coord_name != "frequency"
        ):
            hogbom_xds = hogbom_xds.assign_coords({coord_name: coord.copy(deep=False)})

    hogbom_xds = hogbom_xds.assign_coords(frequency=("frequency", frequency_coord))

    # Copy Taylor-dependent variables into the temporary cube layout.
    max_sidelobe_name = "MAX_SIDELOBE_POINT_SPREAD_FUNCTION"

    for variable_name, data_array in img_xds.data_vars.items():
        if variable_name == max_sidelobe_name:
            if data_array.dims == ("time", "polarization"):
                hogbom_xds[variable_name] = xr.DataArray(
                    data_array.values[:, np.newaxis, :],
                    dims=(
                        "time",
                        "frequency",
                        "polarization",
                    ),
                    coords={
                        "time": data_array.coords["time"],
                        "frequency": frequency_coord,
                        "polarization": data_array.coords["polarization"],
                    },
                    attrs=data_array.attrs.copy(),
                )

            elif "psf_taylor_order" in data_array.dims:
                hogbom_xds[variable_name] = continuum_plane_to_frequency(
                    img_xds, data_array, "psf_taylor_order"
                )

            elif "frequency" in data_array.dims:
                hogbom_xds[variable_name] = data_array.isel(
                    frequency=slice(0, 1)
                ).assign_coords(frequency=frequency_coord)

            else:
                raise ValueError(
                    f"{variable_name} has unsupported dimensions {data_array.dims}."
                )

        elif "taylor_term" in data_array.dims:
            hogbom_xds[variable_name] = continuum_plane_to_frequency(
                img_xds, data_array, "taylor_term"
            )

        elif "psf_taylor_order" in data_array.dims:
            hogbom_xds[variable_name] = continuum_plane_to_frequency(
                img_xds, data_array, "psf_taylor_order"
            )

        elif "frequency" in data_array.dims:
            # Primary beam and similar products may retain a frequency
            # dimension. Högbom only needs one plane here.
            if data_array.sizes["frequency"] == 1:
                hogbom_xds[variable_name] = data_array.assign_coords(
                    frequency=frequency_coord
                )
            else:
                hogbom_xds[variable_name] = data_array.isel(
                    frequency=0, drop=False
                ).assign_coords(frequency=frequency_coord)

        else:
            hogbom_xds[variable_name] = data_array.copy(deep=False)

    # The components are added to Taylor term zero of the model in place, as
    # in the cube, or to zeros when there is no model; it is copied back below.
    if "SKY_MODEL" not in hogbom_xds:
        hogbom_xds["SKY_MODEL"] = xr.zeros_like(hogbom_xds["SKY_RESIDUAL"])

    # Clean the support of the stop test, as the C-contiguous bool mask
    # Högbom's C++ binding requires.
    support = continuum_clean_support(
        img_xds,
        image_data_group_in_name,
        residual.isel(taylor_term=0, drop=True),
        cube_deconvolve_params,
    )
    if support is not None:
        hogbom_data_group = hogbom_xds.attrs["data_groups"][image_data_group_in_name]
        hogbom_mask_name = hogbom_data_group.setdefault("mask", "MASK")
        hogbom_xds[hogbom_mask_name] = (
            ("time", "frequency", "polarization", "l", "m"),
            support[:, np.newaxis],
        )

    # Register the temporary model through the data-group interface expected by
    # deconvolve() and starting_statistics().
    _, hogbom_model_group = create_data_groups_in_and_out(
        hogbom_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified={"sky": "SKY_MODEL"},
        overwrite=True,
    )
    modify_data_groups_xds(
        hogbom_xds,
        data_group_out_name=image_data_group_out_name,
        data_group_out=hogbom_model_group,
        description=f"Temporary single-plane {backend_label} continuum model.",
    )
    model_name = hogbom_model_group["sky"]

    T_make_hogbom_view = time.time() - start

    # Högbom and Asp operate on real arrays and support both image precisions.
    # Match the residual precision throughout and avoid copying arrays already
    # in the required real dtype.
    float_dtype = hogbom_xds[residual_name].real.dtype
    hogbom_xds[residual_name] = hogbom_xds[residual_name].real.astype(
        float_dtype, copy=False
    )
    psf = hogbom_xds[psf_name].real
    hogbom_xds[psf_name] = psf.copy(
        data=np.ascontiguousarray(psf.values, dtype=float_dtype)
    )
    hogbom_xds[model_name] = hogbom_xds[model_name].real.astype(float_dtype, copy=False)

    # ------------------------------------------------------------------
    # Run the existing single-frequency cube model-update backend
    # (Högbom or Asp).
    # ------------------------------------------------------------------
    start = time.time()

    deconvolve_dict, hogbom_return_df = model_update_cube_single_field(
        hogbom_xds,
        deconvolver,
        cube_deconvolve_params,
        model_exists=not is_first_cycle,
        processing_function_threads=processing_function_threads,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        input_checked=True,
        kernels=kernels,
    )

    T_hogbom = time.time() - start

    # ------------------------------------------------------------------
    # Copy the cube model back into Taylor term zero.
    # ------------------------------------------------------------------
    start = time.time()

    if "SKY_MODEL" not in hogbom_xds:
        raise RuntimeError(
            f"The {backend_label} model-update backend did not produce SKY_MODEL."
        )

    model_zero = hogbom_xds["SKY_MODEL"].isel(
        frequency=0,
        drop=True,
    )

    if "SKY_MODEL" not in img_xds:
        # Create all model Taylor terms, initialized to zero.
        img_xds["SKY_MODEL"] = xr.zeros_like(residual)

    # Use positional assignment because the Taylor coordinate need not
    # literally contain the value zero.
    img_xds["SKY_MODEL"].data[:, 0, ...] = model_zero.data
    if write_back_deconvolver_residual:
        img_xds[residual_name].data[:, 0, ...] = (
            hogbom_xds[residual_name].isel(frequency=0, drop=True).data
        )

    _, continuum_model_group = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified={"sky": "SKY_MODEL"},
        overwrite=True,
    )
    modify_data_groups_xds(
        img_xds,
        data_group_out_name=image_data_group_out_name,
        data_group_out=continuum_model_group,
        description=f"Continuum model updated by {backend_label} CLEAN.",
    )

    T_copy_model = time.time() - start

    return_df = pd.DataFrame(
        {
            "T_make_hogbom_view": [T_make_hogbom_view],
            "T_hogbom": [T_hogbom],
            "T_copy_model": [T_copy_model],
            "T_model_update_cycle": [T_make_hogbom_view + T_hogbom + T_copy_model],
        }
    )

    if hogbom_return_df is not None:
        hogbom_return_df = hogbom_return_df.reset_index(drop=True)
        return_df = pd.concat(
            [return_df, hogbom_return_df],
            axis=1,
        )

    return deconvolve_dict, return_df
