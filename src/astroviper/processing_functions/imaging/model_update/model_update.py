from astroviper.utils.data_group_tools import set_data_group_roles_xds
from astroviper.utils.param_docs import shares_param_docs


@shares_param_docs
def model_update_cube_single_field(
    img_xds,
    deconvolver,
    deconvolve_params,
    processing_function_threads=1,
    image_data_group_in_name="residual",
    image_data_group_out_name="model",
    *,
    n_planes_at_once: int | None = None,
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
        few planes, e.g. single-channel imaging) or ``"asp"``. The regions of a
        mosaic (``psf_region_size``) are cleaned one plane after the other, where
        ``"hogbom"`` has one thread only.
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

    n_planes_at_once : int or None, optional
        The most image planes (one for each time, frequency and polarization)
        that a model update cleans at the same time, at least 1. ``None``
        (default) cleans as many as ``processing_function_threads``. The images
        do not depend on it. With ``asp`` every plane that is being cleaned has
        work arrays of its own, so fewer planes at once need less memory; the
        threads that are left go to the FFTs of these planes. With ``asp=gpu`` in
        ``kernels`` it is also the largest number of planes on the device.
        ``hogbom`` has no such arrays, and fewer planes at once only take longer.
        ``hogbom_many_threads`` cleans all planes together, and a mosaic with the
        PSFs of its regions (``psf_region_size``) one after the other; they do not
        use it. Nor does ``mtmfs``, which cleans the Stokes planes one after the
        other. In a continuum image with regions and one Taylor term these are the
        Stokes planes that are cleaned at the same time in one region.
    kernels : str, dict or None, optional
        Implementations of the compute kernels: the DFT prediction (``dft``),
        the DFT imaging (``dft_image``), the Hogbom and Asp model updates
        (``hogbom``, ``asp``), the uv <-> lm FFTs, and in the model update of
        a mosaic the subtraction of many components by FFTs (``fft``), the
        gridder (``grid``), the gridder with the beams of the antennas (``aw``), the
        gridders with w layers as a whole (``aw_image``, ``w_image``), the
        imaging-weight gridder (``weights``) and the visibilities
        of point sources with the beam of each antenna (``vis``). It does not
        choose the gridding convolution kernel (the table that ``grid``
        convolves with). ``None`` (default) calls the reference kernels, as
        without this parameter. A string selects implementations: an optional
        leading ``<impl>`` for every kernel that has it, then ``<kernel>=<impl>``
        tokens, such as ``"fast"`` or ``"fast,hogbom=gpu"``; kernels not named
        stay ``"ref"``. ``fast`` and ``gpu`` give the reference's results
        bit for bit except ``dft=fast``, ``dft=gpu``, ``fft=gpu``, ``aw=fast``,
        ``aw_image=gpu``, ``w_image=gpu``,
        ``dft_image=fast``, ``dft_image=gpu``, ``vis=fast`` and ``vis=gpu``,
        which agree to rounding, and ``grid=fast`` and ``grid=gpu``, which give
        ``grid=ref1``'s bits on the calls they take; a call they decline (a
        float32 ``weight`` or a strided ``vis_data``, for example: see
        :mod:`astroviper._kernels.fast.grid`) runs the reference as given, on
        ``processing_function_threads`` threads. ``vis=gpu`` calculates in single
        precision only: where double precision is needed, as in the simulator, it
        runs ``vis=fast``.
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
        columns, and with ``T_fit_point_sources`` for a list of point sources
        (``max_point_sources``).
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
    from astroviper.processing_functions.imaging.config_check.common import (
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
        deconvolver=deconvolver,
        deconvolve_params=deconvolve_params,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        processing_function_threads=processing_function_threads,
        n_planes_at_once=n_planes_at_once,
        kernels=kernels,
        input_checked=True,
    )
    T_deconvolve = time.time() - start

    times = {"T_make_mask": [T_make_mask], "T_deconvolve": [T_deconvolve]}
    of_plane = next(iter(imaging_dict.values()), {})
    if "t_fit_point_sources" in of_plane:
        T_fit_point_sources = of_plane["t_fit_point_sources"][-1]
        times["T_fit_point_sources"] = [T_fit_point_sources]
        times["T_deconvolve"] = [T_deconvolve - T_fit_point_sources]
    return_df = pd.DataFrame(times)

    return imaging_dict, return_df


@shares_param_docs
def model_update_continuum_single_field(
    img_xds,
    deconvolver,
    deconvolve_params,
    processing_function_threads=1,
    image_data_group_in_name="residual",
    image_data_group_out_name="model",
    *,
    n_planes_at_once: int | None = None,
    kernels: str | dict | None = None,
    input_checked: bool = False,
    product_config=None,
    hessian_cache=None,
):
    """Update the Taylor model of a continuum image from its residual.

    A deconvolver of the Taylor terms (MT-MFS) cleans the complete Taylor
    stacks. With one Taylor term a deconvolver of image planes (Hogbom, Asp)
    cleans that term, given as a view with one frequency plane.

    Parameters
    Parameters
    ----------
    img_xds : xarray.Dataset
        Globally reduced continuum image dataset. The residual and model images
        are expected to use the ``taylor_term`` dimension, while the point-spread
        function uses ``psf_taylor_order``.
        Changed in place: the components are added to its ``SKY_MODEL``, or to
        zeros when it has none, and are subtracted from its residual.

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
        primary beam is at least ``primary_beam_limit`` (default 0) and not 0
        (Asp components reach past them, Gaussians with
        ``asp_min_mask_coverage`` of their flux on them). When a clean mask is
        present, its intersection with that PB support is used; the stop
        test measures the same pixels. With ``"asp"`` the keys of
        :func:`~astroviper.processing_functions.imaging.model_update.deconvolve.asp_clean`
        (``asp_largest_scale``, ``asp_residual_components``,
        ``asp_scale_significance`` and the others) reach the Asp kernel
        unchanged.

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

    n_planes_at_once : int or None, optional
        The most image planes (one for each time, frequency and polarization)
        that a model update cleans at the same time, at least 1. ``None``
        (default) cleans as many as ``processing_function_threads``. The images
        do not depend on it. With ``asp`` every plane that is being cleaned has
        work arrays of its own, so fewer planes at once need less memory; the
        threads that are left go to the FFTs of these planes. With ``asp=gpu`` in
        ``kernels`` it is also the largest number of planes on the device.
        ``hogbom`` has no such arrays, and fewer planes at once only take longer.
        ``hogbom_many_threads`` cleans all planes together, and a mosaic with the
        PSFs of its regions (``psf_region_size``) one after the other; they do not
        use it. Nor does ``mtmfs``, which cleans the Stokes planes one after the
        other. In a continuum image with regions and one Taylor term these are the
        Stokes planes that are cleaned at the same time in one region.
    kernels : str, dict or None, optional
        Implementations of the compute kernels: the DFT prediction (``dft``),
        the DFT imaging (``dft_image``), the Hogbom and Asp model updates
        (``hogbom``, ``asp``), the uv <-> lm FFTs, and in the model update of
        a mosaic the subtraction of many components by FFTs (``fft``), the
        gridder (``grid``), the gridder with the beams of the antennas (``aw``), the
        gridders with w layers as a whole (``aw_image``, ``w_image``), the
        imaging-weight gridder (``weights``) and the visibilities
        of point sources with the beam of each antenna (``vis``). It does not
        choose the gridding convolution kernel (the table that ``grid``
        convolves with). ``None`` (default) calls the reference kernels, as
        without this parameter. A string selects implementations: an optional
        leading ``<impl>`` for every kernel that has it, then ``<kernel>=<impl>``
        tokens, such as ``"fast"`` or ``"fast,hogbom=gpu"``; kernels not named
        stay ``"ref"``. ``fast`` and ``gpu`` give the reference's results
        bit for bit except ``dft=fast``, ``dft=gpu``, ``fft=gpu``, ``aw=fast``,
        ``aw_image=gpu``, ``w_image=gpu``,
        ``dft_image=fast``, ``dft_image=gpu``, ``vis=fast`` and ``vis=gpu``,
        which agree to rounding, and ``grid=fast`` and ``grid=gpu``, which give
        ``grid=ref1``'s bits on the calls they take; a call they decline (a
        float32 ``weight`` or a strided ``vis_data``, for example: see
        :mod:`astroviper._kernels.fast.grid`) runs the reference as given, on
        ``processing_function_threads`` threads. ``vis=gpu`` calculates in single
        precision only: where double precision is needed, as in the simulator, it
        runs ``vis=fast``.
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
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_model_update,
        )

        check_model_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    import time

    import pandas as pd
    import xarray as xr

    from astroviper.processing_functions.imaging.config_check.common import (
        CONTINUUM_SINGLE_FIELD,
    )
    from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
        check_model_products,
    )
    from astroviper.processing_functions.imaging.model_update.continuum_clean_mask import (
        continuum_clean_support,
    )
    from astroviper.processing_functions.imaging.model_update.deconvolve import (
        deconvolve,
    )
    from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
        DECONVOLVERS,
    )
    from astroviper.processing_functions.imaging.utils.taylor_planes import (
        plane_zero_cube,
    )
    from astroviper.utils.data_group_tools import (
        create_data_groups_in_and_out,
        modify_data_groups_xds,
    )

    max_sidelobe_name = "MAX_SIDELOBE_POINT_SPREAD_FUNCTION"
    if max_sidelobe_name not in img_xds:
        raise KeyError(
            f"The model update needs {max_sidelobe_name}, which "
            "point_spread_function_gaussian_fit_continuum() makes."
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

    set_data_group_roles_xds(
        img_xds,
        image_data_group_in_name,
        {"max_sidelobe_point_spread_function": max_sidelobe_name},
    )
    data_group_in = img_xds.attrs["data_groups"][image_data_group_in_name]
    residual_name = data_group_in["sky"]

    if DECONVOLVERS[deconvolver].model_basis == "taylor_terms":
        return DECONVOLVERS[deconvolver].deconvolve(
            img_xds,
            {**deconvolve_params, "scales": product_diagnostics["effective_scales"]},
            residual_name,
            data_group_in["point_spread_function"],
            max_sidelobe_name,
            image_data_group_in_name,
            image_data_group_out_name,
            processing_function_threads,
            n_planes_at_once=n_planes_at_once,
            kernels=kernels,
            input_checked=True,
        )

    # One Taylor term is one image plane, which the deconvolvers of the image
    # cubes clean. The cube holds views, so they change the residual and the
    # model of img_xds.
    start = time.time()
    data_group_in, data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified={"sky": "SKY_MODEL"},
        overwrite=True,
    )
    if "SKY_MODEL" not in img_xds:
        img_xds["SKY_MODEL"] = xr.zeros_like(img_xds[residual_name])
    modify_data_groups_xds(
        img_xds,
        data_group_out_name=image_data_group_out_name,
        data_group_out=data_group_out,
        description=(
            f"Continuum model updated by {DECONVOLVERS[deconvolver].label} CLEAN."
        ),
    )
    cube_xds = plane_zero_cube(
        img_xds,
        {
            image_data_group_in_name: (
                "sky",
                "point_spread_function",
                "max_sidelobe_point_spread_function",
            ),
            image_data_group_out_name: ("sky",),
        },
    )
    support = continuum_clean_support(
        img_xds, image_data_group_in_name, deconvolve_params
    )
    if support is not None:
        cube_xds["MASK"] = (cube_xds[residual_name].dims, support[:, None])
        cube_xds.attrs["data_groups"][image_data_group_in_name]["mask"] = "MASK"

    start_deconvolve = time.time()
    deconvolve_dict = deconvolve(
        cube_xds,
        deconvolver=deconvolver,
        deconvolve_params=deconvolve_params,
        processing_function_threads=processing_function_threads,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        n_planes_at_once=n_planes_at_once,
        kernels=kernels,
        input_checked=True,
    )
    end = time.time()
    return deconvolve_dict, pd.DataFrame(
        {
            "T_deconvolve": [end - start_deconvolve],
            "T_model_update_cycle": [end - start],
        }
    )
