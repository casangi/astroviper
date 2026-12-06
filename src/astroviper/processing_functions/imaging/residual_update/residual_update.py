import time

from astroviper.utils.param_docs import shares_param_docs


# from memory_profiler import profile
# @profile(precision=1)
@shares_param_docs
def residual_update_cube_single_field(
    ps_xdt,
    img_xds,
    image_params,
    model_exists,
    processing_set_data_group_name="corrected",
    instrument_polarization_basis="linear",
    single_precision_image=True,
    processing_function_threads=1,
    fft_backend="pyfftw",
    image_data_variables_keep=None,
    image_data_group_in_name="model",
    image_data_group_out_name="residual",
    last_residual_update=False,
    gridding_kernel_params=None,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
    gridder="anti_alias",
):
    """Run one residual update.

    Degrids the current sky model, forms the residual visibilities, grids them
    and inverse-transforms the grid to a residual image.  The once-per-chunk
    setup (imaging weights, PSF, primary beam and PSF fit) is done beforehand in
    :func:`~astroviper.processing_functions.imaging.imaging_setup.imaging_setup.imaging_setup_single_field`,
    so this function only performs the per-cycle work.

    With ``gridder="direct_fourier_transform"`` the model visibilities and
    the residual image are the exact direct Fourier transforms, w term
    included, of the model and of the residual visibilities over the unpadded
    image (no kernel, padding, FFT or correction; see
    :mod:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform`
    for the convention); everything else is unchanged.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Visibility data for this chunk.  Model and residual visibilities are
        written into it in place on every non-first cycle.
    img_xds : xarray.Dataset
        Image dataset holding the sky model (input) and residual image (output).
        Modified in place; the model is left as it is.
    image_params : dict
        Image geometry and output coordinates: ``image_size``, ``cell_size``,
        ``phase_direction``, ``time_coords``, ``polarization_coords`` and the
        ``fft_padding`` gridding/FFT padding factor. ``polarization_coords`` is
        ``["I", "Q"]`` (linear feeds) or ``["I", "V"]`` (circular feeds) to image
        the two parallel hands, or ``["I", "Q", "U", "V"]`` to image all four
        correlations (see ``instrument_polarization_basis``). The labels must be a
        nonempty one-dimensional vector. An xarray DataArray must have exactly
        the dimension ``polarization``; other dimension names are rejected.
        ``time_coords`` accepts XRADIO image-factory time formats: numeric MJD
        (UTC) days, numeric strings, ISO time strings, datetime64 values, Python
        datetime objects, or Astropy Time, as scalars or one-dimensional sequences.
        Times must be finite and nonempty; validation preserves the supplied values.
        Distributed single-field imagers require exactly one image time plane and
        an explicit ``fft_padding``. Designed kernels, including the default,
        require padding at least 1.05; CASA's fixed kernel permits 1.0.
    model_exists : bool
        ``False`` for the first residual update (the dirty image: there is no
        sky model to degrid yet); ``True`` once a model update has run, in
        which case the current model is degridded and subtracted first.
    processing_set_data_group_name : str, optional
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
    instrument_polarization_basis : str, optional
        Correlation (instrument) polarization basis the gridding is performed in:
        ``"linear"`` or ``"circular"``. The residual update grids and degrids the
        correlations of this basis and the model update deconvolves in the
        Stokes basis, in which the image is written. The Stokes planes requested
        in ``image_params["polarization_coords"]`` fix the correlations that are
        loaded and gridded: the two parallel hands give ``I, Q`` (linear) or
        ``I, V`` (circular), all four correlations give ``I, Q, U, V``. A sample
        is used only if none of its loaded correlations is flagged.
    single_precision_image : bool, optional
        If ``True`` the image-domain arrays (gridded uv grids and sky/PSF/model
        images) are single precision (``complex64`` / ``float32``) and the model
        update runs in single precision; the visibilities always stay double
        precision. If ``False`` the image-domain arrays are double precision.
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
    fft_backend : str, optional
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    image_data_variables_keep : list of str, optional
        Logical image-variable keys to retain on disk (e.g. ``"sky_residual"``,
        ``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``).
        The distributed cube writer does not publish UV grids; standalone
        processing functions may retain their working grids in memory.
    image_data_group_in_name : str, optional
        Key in the image's ``data_groups`` whose ``"sky"`` (and, optionally,
        ``"mask"``) roles name the input data variables.  Datasets without
        data groups fall back to the conventional ``"SKY"`` variable.
    image_data_group_out_name : str, optional
        Image data group that the residual image is written into.  Default
        ``"residual"``.
    last_residual_update : bool, optional
        Unused placeholder retained for call-site compatibility.
    gridding_kernel_params : dict, optional
        The gridding convolution kernel the gridder and degridder use:
        ``type`` (``"prolate_spheroidal_casa"``, Schwab's rational
        approximation of the ``m = 6``, ``alpha = 1`` function with its
        analytic correction, the kernel CASA uses; ``"prolate_spheroidal"``,
        the generalised prolate spheroidal function of Schwab 1984 with its
        bandwidth and weight exponent chosen for the image region the
        ``fft_padding`` keeps; ``"exponential_semicircle"``, the modified
        exponential of a semicircle of Barnett et al. 2019 and Arras et al.
        2021 shaped for that region; or
        ``"least_misfit"``, the table that minimises the map error over that
        region for the lookup used, after Ye et al. 2020), ``support`` (the
        odd number of grid points the kernel spans along one axis; 7 for the
        ``prolate_spheroidal_casa`` kernel, any odd number from 3 for the others),
        ``oversampling`` (samples of the kernel table per uv cell) and
        ``interpolation`` (how the gridders read the table at a stencil
        point: ``"nearest"`` takes the nearest sample, so the lookup error,
        and with it the floor the imaging cycle converges to, falls as 1 over
        the oversampling; ``"linear"`` interpolates the two neighbouring
        samples and the error falls as 1 over its square). Missing keys take
        the defaults ``{"type": "least_misfit", "support": 9,
        "oversampling": 300, "interpolation": "linear"}``, the kernel RADPS
        Memo 13a selects for kernel errors of at most 0.1 sigma at a dynamic
        range of 1e4 (its table for ``fft_padding`` 1.2 ships with the
        package, other paddings solve it at run time); ``None`` is all
        defaults. With the type ``"prolate_spheroidal_casa"`` missing keys
        take CASA's values instead, so that type alone is CASA's kernel and
        sampling, ``{"type": "prolate_spheroidal_casa", "support": 7,
        "oversampling": 100, "interpolation": "nearest"}``, with Schwab's
        analytic correction. A ``prolate_spheroidal``,
        ``exponential_semicircle`` or ``least_misfit`` kernel whose image
        plane correction falls below 1e-6 of its centre value at the edge of
        the image kept (a support too large for the ``fft_padding``, e.g. 17
        at 1.05) is refused. The kernel of the
        former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,
        not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``
        uses no kernel: ``gridding_kernel_params`` must then be ``None``.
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
    gridder : str, optional
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default), convolutional gridding with the
        anti-aliasing kernel of ``gridding_kernel_params`` (by default the
        ``least_misfit`` kernel of support 9, oversampling 300 and linear
        lookup), or ``"direct_fourier_transform"``, which replaces the gridding
        and the FFTs by the exact direct Fourier transform over the unpadded
        image, w term included: with the phase
        ``2 pi (u l + v m + w (n - 1))`` and ``n = sqrt(1 - l**2 - m**2)``, the
        model visibilities are ``sum M exp(+i phase) / n`` over the model pixels
        and the image is ``n sum W V exp(-i phase) / sum W`` over the samples,
        the measurement equation of ``simulate_processing_set``. It uses no
        kernel and no ``fft_padding``. Its cost is proportional to the samples
        times the image pixels (30 to 40 s per residual update of 451,500
        samples, four correlations and 160 x 160 pixels on one core), so give
        it several ``processing_function_threads``; its results do not depend
        on their number. Its ``VISIBILITY_NORMALIZATION`` and
        ``UV_SAMPLING_NORMALIZATION`` hold the sum of the imaging weights, the
        anti-alias gridder's that sum times the kernel's stencil sums.

    Returns
    -------
    img_xds : xarray.Dataset
        Image dataset with the updated residual image (Stokes basis).
    return_df : pandas.DataFrame
        One-row timing frame for this cycle (``T_gcf``, ``T_degrid``,
        ``T_residual_vis``, ``T_grid``, ``T_fft_norm``, ``T_transform_pol`` and
        the fine-grained gridding timings). With the direct Fourier transform
        ``T_degrid`` and ``T_grid`` time the two transforms, ``T_fft_grid``
        the normalization of the image and ``T_fft_degrid`` the gridder's
        ``image_to_uv``, which transforms nothing.
    """

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CUBE_SINGLE_FIELD)

    import numpy as np
    import toolviper.utils.logger as logger

    from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
        transform_polarization_basis,
    )
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        make_gridding_kernel,
    )
    from astroviper.processing_functions.imaging.residual_update.calculate_residual_visibilities import (
        calculate_residual_visibilities,
    )
    from astroviper.processing_functions.imaging.residual_update.make_visibility_model import (
        make_visibility_model_single_field,
    )

    if image_data_variables_keep is None:
        image_data_variables_keep = []

    if single_precision_image:
        complex_dtype = np.complex64
    else:
        complex_dtype = np.complex128

    ps_data_group_name = processing_set_data_group_name

    T_start_gcf = time.time()
    if "anti_alias" in GRIDDERS[gridder].gcf_terms:
        fft_padding = image_params["fft_padding"]
        gcf_xds = make_gridding_kernel(gridding_kernel_params, fft_padding)
    else:
        fft_padding = None
        gcf_xds = None
    T_gcf = time.time() - T_start_gcf

    T_transform_pol = 0.0
    T_fft_degrid = 0.0
    T_fft_grid = 0.0
    T_degrid = 0.0
    T_residual_vis = 0.0

    # Degrid the current model and form the residual visibilities.
    if model_exists:
        residual_data_group = img_xds.attrs["data_groups"][image_data_group_out_name]
        # Delete the SKY_RESIDUAL so the gridded residual image is rebuilt below.
        img_xds.xr_img.delete_data_variables(variables=[residual_data_group["sky"]])

        # The model stays in the Stokes basis, out of the dataset's round trip
        # to the correlation basis and back, which rounds with Q, U or V in
        # it, and is put back below. Its uv grid is made from its Stokes
        # planes, combined into the correlations as they are padded, before
        # the dataset turns to that basis (which relabels the grid).
        start = time.time()
        img_xds = GRIDDERS[gridder].image_to_uv(
            img_xds,
            image_params=image_params,
            plane_dim="frequency",
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_in_name,
            image_data_group_out_modified={
                "visibility": "VISIBILITY_MODEL",
            },
            overwrite=True,
            image_data_variables_keep=["sky"],
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            data_variables_to_process=None,
            complex_dtype=complex_dtype,
            gcf_xds=gcf_xds,
            new_polarization_basis=instrument_polarization_basis,
            kernels=kernels,
        )
        T_fft_degrid += time.time() - start
        model_name = img_xds.attrs["data_groups"][image_data_group_in_name]["sky"]
        model = img_xds[model_name]
        del img_xds[model_name]

        # The dataset in the correlation (instrument) basis of the gridding.
        start = time.time()
        img_xds = transform_polarization_basis(
            img_xds,
            new_polarization_basis=instrument_polarization_basis,
            overwrite=True,
        )
        T_transform_pol += time.time() - start

        if GRIDDERS[gridder].degrid_role == "sky":
            # A gridder that degrids from the model image reads a copy of the
            # model in the correlation basis.
            start = time.time()
            img_xds[model_name] = transform_polarization_basis(
                model.to_dataset().copy(deep=True),
                new_polarization_basis=instrument_polarization_basis,
                overwrite=True,
            )[model_name]
            T_transform_pol += time.time() - start

        start = time.time()
        make_visibility_model_single_field(
            ps_xdt,
            img_xds,
            gcf_xds,
            ms_data_group_in_name=ps_data_group_name,
            ms_data_group_out_name="model",
            ms_data_group_out_modified={
                "correlated_data": "VISIBILITY_MODEL",
            },
            image_data_group_in_name=image_data_group_in_name,
            processing_function_threads=processing_function_threads,
            fft_padding=fft_padding,
            gridder=gridder,
            kernels=kernels,
        )
        T_degrid += time.time() - start

        if GRIDDERS[gridder].degrid_role == "sky":
            del img_xds[model_name]
        else:
            # The model uv grid is fully consumed by the degridder above and is
            # rebuilt from the sky model by fft_norm_img_xds next cycle, so free
            # its ~2.9 GB (13 500² x 2 pol complex64) now. Otherwise it sits
            # resident through the gridding phase below, coexisting with the
            # equally sized VISIBILITY grid -- at 14 workers per node that
            # doubled grid residency was part of the 2026-08-16 multi-cycle OOM.
            model_uv_grid_name = img_xds.attrs["data_groups"][image_data_group_in_name][
                GRIDDERS[gridder].degrid_role
            ]
            img_xds.xr_img.delete_data_variables(variables=[model_uv_grid_name])

        start = time.time()
        calculate_residual_visibilities(
            ps_xdt,
            ms_data_group_out_residual="residual",
            ms_data_group_in_model="model",
            ms_data_group_in_observed=ps_data_group_name,
        )
        T_residual_vis += time.time() - start

        # After the first cycle the residual data group becomes the input group.
        ps_data_group_name = "residual"
    else:
        # First (dirty image) cycle: the image dataset arrives from
        # imaging_setup_single_field in the Stokes basis. Flip it to the
        # correlation (instrument) basis so the gridded residual image is created
        # in the same basis as the visibility grid, before the transform back to
        # Stokes below.
        start = time.time()
        img_xds = transform_polarization_basis(
            img_xds,
            new_polarization_basis=instrument_polarization_basis,
            overwrite=True,
        )
        T_transform_pol += time.time() - start

    # Grid the (residual) visibilities into the undeconvolved image grid. The
    # PSF / UV-sampling grid is built once in imaging_setup_single_field, so only
    # the visibility grid is made here.
    from astroviper.processing_functions.imaging.residual_update.make_undeconvolved_image import (
        make_undeconvolved_image_single_field,
    )

    T_start_grid = time.time()
    img_xds, make_undeconvolved_image_return_df = make_undeconvolved_image_single_field(
        ps_xdt,
        img_xds,
        image_params,
        gcf_xds,
        False,
        ms_data_group_in_name=ps_data_group_name,
        image_data_group_out_name=image_data_group_out_name,
        processing_function_threads=processing_function_threads,
        complex_dtype=complex_dtype,
        gridder=gridder,
        kernels=kernels,
    )
    T_grid = time.time() - T_start_grid

    start = time.time()
    img_xds = GRIDDERS[gridder].uv_to_image(
        img_xds,
        image_params=image_params,
        image_data_group_in_name=image_data_group_out_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_group_out_modified={
            "sky": "SKY_RESIDUAL",
        },
        overwrite=True,
        image_data_variables_keep=image_data_variables_keep,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        complex_dtype=complex_dtype,
        gcf_xds=gcf_xds,
        kernels=kernels,
    )
    T_fft_grid += time.time() - start

    from toolviper.utils.memory_management import get_rss_gb

    logger.debug("Memory usage after residual update " + str(get_rss_gb()) + " GB")
    start = time.time()
    img_xds = transform_polarization_basis(
        img_xds, new_polarization_basis="stokes", overwrite=True
    )
    if model_exists:
        img_xds[model_name] = model
    T_transform_pol += time.time() - start
    logger.debug(
        "Memory usage after transform polarization " + str(get_rss_gb()) + " GB"
    )

    import pandas as pd

    # Per-cycle timing for each processing function.  T_uv_sampling_grid inside
    # make_undeconvolved_image_return_df is zero here (the UV-sampling grid is
    # built once in imaging_setup_single_field); T_degrid/T_residual_vis are zero
    # on the first (dirty image) cycle.
    return_df = pd.DataFrame(
        {
            "T_gcf": [T_gcf],
            "T_degrid": [T_degrid],
            "T_fft_degrid": [T_fft_degrid],
            "T_residual_vis": [T_residual_vis],
            "T_grid": [T_grid],
            "T_fft_grid": [T_fft_grid],
            "T_transform_pol": [T_transform_pol],
        }
    )
    # Add the fine-grained gridding timings (T_vis_mask, T_uv_sampling_grid,
    # T_vis_grid) from make_undeconvolved_image_single_field.
    return_df = pd.concat([return_df, make_undeconvolved_image_return_df], axis=1)

    return img_xds, return_df


@shares_param_docs
def residual_update_grid_continuum_single_field(
    ps_xdt,
    img_xds,
    model_uv_xds,
    image_params,
    is_first_cycle,
    continuum_mode="mfs",
    model_xds=None,
    primary_beam_xds=None,
    processing_set_data_group_name="corrected",
    instrument_polarization_basis="linear",
    single_precision_image=True,
    processing_function_threads=1,
    fft_backend="pyfftw",
    image_data_variables_keep=None,
    visibility_memory_mode="recompute",
    observed_visibility_grid_xds=None,
    image_data_group_in_name="model",
    image_data_group_out_name="residual",
    last_residual_update=False,
    gridding_kernel_params=None,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
    gridder="anti_alias",
):
    """Grid residual products for one continuum visibility partition.

    Use prepared imaging weights. The first cycle grids observed data; later
    cycles predict the model and grid residuals, or model contributions for
    subtraction from cached observed grids. MFS produces Taylor UV planes;
    MVC produces frequency-resolved UV planes. FFT and normalization occur
    in the calling workflow.

    With ``gridder="direct_fourier_transform"`` (MFS with
    ``visibility_memory_mode="recompute"`` only) the model visibilities are
    predicted from the correlation-basis Taylor model images that
    ``model_uv_xds`` then holds, and the residual Taylor terms are imaged, by
    the exact direct Fourier transforms over the unpadded image
    (:mod:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform`):
    the products are the unnormalised Taylor images, which the calling
    workflow normalises instead of transforming them.

    Parameters
    ----------
    continuum_mode : {"mfs", "mvc"}
        Top-level workflow selection; do not place it inside ``image_params``.
        ``"mfs"`` grids Taylor-weighted
        visibilities directly. Its ``SKY_MODEL`` Taylor coefficients describe
        the apparent sky, ``A_nu * I_nu``; consequently ``tt1 / tt0`` contains
        both the intrinsic source spectral index and the primary-beam spectral
        index. Wideband primary-beam correction fits the beam in the same Taylor
        basis and divides the apparent-sky polynomial by the beam polynomial
        before restoration, removing that contribution from corrected spectral
        products.
        ``"mvc"`` forms
        channel images and common-beam Taylor equations, and predicts
        ``M_nu * A_nu / Abar``. Its ``SKY_MODEL`` coefficients therefore describe
        the intrinsic spectrum under the common-beam convention, so
        ``tt1 / tt0`` excludes the primary-beam spectral index. These conventions
        match CASA's standard-gridder MT-MFS and MVC behavior. MVC images the two
        parallel hands only; ``["I", "Q", "U", "V"]`` is refused.
    model_xds : xarray.Dataset, optional
        Accumulated image-domain Taylor model used for MVC prediction.
    primary_beam_xds : xarray.Dataset, optional
        Cached primary beam for this MVC partition.
    observed_visibility_grid_xds : xarray.Dataset, optional
        Task-local cached observed visibility grid used by later residual-update
        cycles. The distributed application supplies this only for in-memory MVC
        caching; other modes and first cycles leave it unset.
    ps_xdt : xarray.DataTree or mapping
        Processing-set partition containing the observed (or residual)
        visibilities together with previously prepared imaging weights.
    img_xds : xarray.Dataset
        Continuum image dataset containing the partition-local static products.
    model_uv_xds : xarray.Dataset
        Globally prepared Fourier-domain Taylor model (with the direct Fourier
        transform, the Taylor model images in the correlation basis). This is
        only used after the first imaging cycle.
    image_params : dict
        Image geometry and output coordinates: ``image_size``, ``cell_size``,
        ``phase_direction``, ``time_coords``, ``polarization_coords`` and the
        ``fft_padding`` gridding/FFT padding factor. ``polarization_coords`` is
        ``["I", "Q"]`` (linear feeds) or ``["I", "V"]`` (circular feeds) to image
        the two parallel hands, or ``["I", "Q", "U", "V"]`` to image all four
        correlations (see ``instrument_polarization_basis``). The labels must be a
        nonempty one-dimensional vector. An xarray DataArray must have exactly
        the dimension ``polarization``; other dimension names are rejected.
        ``time_coords`` accepts XRADIO image-factory time formats: numeric MJD
        (UTC) days, numeric strings, ISO time strings, datetime64 values, Python
        datetime objects, or Astropy Time, as scalars or one-dimensional sequences.
        Times must be finite and nonempty; validation preserves the supplied values.
        Distributed single-field imagers require exactly one image time plane and
        an explicit ``fft_padding``. Designed kernels, including the default,
        require padding at least 1.05; CASA's fixed kernel permits 1.0.
        Continuum imaging also requires ``frequency_coords``,
        ``n_taylor_terms`` (CASA ``nterms``), and ``reference_frequency`` in Hz.
        ``spectral_reference``
        sets the spectral frame (default ``"lsrk"``). ``primary_beam_model``
        selects ``auto``, ``airy`` or ``casa_airy``; ``list_dish_diameters`` and
        ``list_blockage_diameters`` are arrays in metres,
        ``primary_beam_max_radius_1ghz`` is a radius in radians at 1 GHz, and
        ``primary_beam_ipower`` is the exponent applied to the voltage pattern
        (default 2, the power beam). These primary-beam keys override the inferred
        beam prescription.
    is_first_cycle : bool
        True for the first imaging cycle, in which no model prediction is required.
    processing_set_data_group_name : str, optional
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
    instrument_polarization_basis : str, optional
        Correlation (instrument) polarization basis the gridding is performed in:
        ``"linear"`` or ``"circular"``. The residual update grids and degrids the
        correlations of this basis and the model update deconvolves in the
        Stokes basis, in which the image is written. The Stokes planes requested
        in ``image_params["polarization_coords"]`` fix the correlations that are
        loaded and gridded: the two parallel hands give ``I, Q`` (linear) or
        ``I, V`` (circular), all four correlations give ``I, Q, U, V``. A sample
        is used only if none of its loaded correlations is flagged.
    single_precision_image : bool, optional
        If ``True`` the image-domain arrays (gridded uv grids and sky/PSF/model
        images) are single precision (``complex64`` / ``float32``) and the model
        update runs in single precision; the visibilities always stay double
        precision. If ``False`` the image-domain arrays are double precision.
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
    fft_backend : str, optional
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    image_data_variables_keep : list of str, optional
        Logical image-variable keys to retain on disk (e.g. ``"sky_residual"``,
        ``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``).
        The distributed cube writer does not publish UV grids; standalone
        processing functions may retain their working grids in memory.
    visibility_memory_mode : {"in_memory", "in_place", "recompute"}, optional
        Continuum residual-update storage policy for observed visibility grids.
        ``"in_memory"`` retains the first-cycle grid in driver memory, while
        ``"in_place"`` stores it temporarily in the image Zarr store. Later
        cycles grid only the predicted-model contribution and subtract it from
        the cached observed grid. ``"recompute"`` instead reloads the original
        observed visibilities and grids their visibility-domain residual every
        cycle. MFS caches the globally reduced Taylor UV grid; MVC caches each
        map task's exclusively owned frequency-resolved UV planes.
    image_data_group_in_name : str, optional
        Key in the image's ``data_groups`` whose ``"sky"`` (and, optionally,
        ``"mask"``) roles name the input data variables.  Datasets without
        data groups fall back to the conventional ``"SKY"`` variable.
    image_data_group_out_name : str, optional
        Image data group receiving the residual Taylor products.
    last_residual_update : bool, optional
        Indicates whether this is the final residual calculation after the last
        model update.
    gridding_kernel_params : dict, optional
        The gridding convolution kernel the gridder and degridder use:
        ``type`` (``"prolate_spheroidal_casa"``, Schwab's rational
        approximation of the ``m = 6``, ``alpha = 1`` function with its
        analytic correction, the kernel CASA uses; ``"prolate_spheroidal"``,
        the generalised prolate spheroidal function of Schwab 1984 with its
        bandwidth and weight exponent chosen for the image region the
        ``fft_padding`` keeps; ``"exponential_semicircle"``, the modified
        exponential of a semicircle of Barnett et al. 2019 and Arras et al.
        2021 shaped for that region; or
        ``"least_misfit"``, the table that minimises the map error over that
        region for the lookup used, after Ye et al. 2020), ``support`` (the
        odd number of grid points the kernel spans along one axis; 7 for the
        ``prolate_spheroidal_casa`` kernel, any odd number from 3 for the others),
        ``oversampling`` (samples of the kernel table per uv cell) and
        ``interpolation`` (how the gridders read the table at a stencil
        point: ``"nearest"`` takes the nearest sample, so the lookup error,
        and with it the floor the imaging cycle converges to, falls as 1 over
        the oversampling; ``"linear"`` interpolates the two neighbouring
        samples and the error falls as 1 over its square). Missing keys take
        the defaults ``{"type": "least_misfit", "support": 9,
        "oversampling": 300, "interpolation": "linear"}``, the kernel RADPS
        Memo 13a selects for kernel errors of at most 0.1 sigma at a dynamic
        range of 1e4 (its table for ``fft_padding`` 1.2 ships with the
        package, other paddings solve it at run time); ``None`` is all
        defaults. With the type ``"prolate_spheroidal_casa"`` missing keys
        take CASA's values instead, so that type alone is CASA's kernel and
        sampling, ``{"type": "prolate_spheroidal_casa", "support": 7,
        "oversampling": 100, "interpolation": "nearest"}``, with Schwab's
        analytic correction. A ``prolate_spheroidal``,
        ``exponential_semicircle`` or ``least_misfit`` kernel whose image
        plane correction falls below 1e-6 of its centre value at the edge of
        the image kept (a support too large for the ``fft_padding``, e.g. 17
        at 1.05) is refused. The kernel of the
        former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,
        not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``
        uses no kernel: ``gridding_kernel_params`` must then be ``None``.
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
    gridder : str, optional
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default), convolutional gridding with the
        anti-aliasing kernel of ``gridding_kernel_params`` (by default the
        ``least_misfit`` kernel of support 9, oversampling 300 and linear
        lookup), or ``"direct_fourier_transform"``, which replaces the gridding
        and the FFTs by the exact direct Fourier transform over the unpadded
        image, w term included: with the phase
        ``2 pi (u l + v m + w (n - 1))`` and ``n = sqrt(1 - l**2 - m**2)``, the
        model visibilities are ``sum M exp(+i phase) / n`` over the model pixels
        and the image is ``n sum W V exp(-i phase) / sum W`` over the samples,
        the measurement equation of ``simulate_processing_set``. It uses no
        kernel and no ``fft_padding``. Its cost is proportional to the samples
        times the image pixels (30 to 40 s per residual update of 451,500
        samples, four correlations and 160 x 160 pixels on one core), so give
        it several ``processing_function_threads``; its results do not depend
        on their number. Its ``VISIBILITY_NORMALIZATION`` and
        ``UV_SAMPLING_NORMALIZATION`` hold the sum of the imaging weights, the
        anti-alias gridder's that sum times the kernel's stencil sums.

    Returns
    -------
    img_xds : xarray.Dataset
        Partition-local continuum image dataset containing the residual Taylor
        products.
    return_df : pandas.DataFrame
        Timing summary for the residual-update stage.

    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_driver_workflow,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)
        check_driver_workflow(locals(), mode=CONTINUUM_SINGLE_FIELD)

    import time

    import numpy as np
    import pandas as pd

    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        make_gridding_kernel,
    )
    from astroviper.processing_functions.imaging.image_continuum_single_field import (
        prepare_model_uv_mvc_single_field,
    )
    from astroviper.processing_functions.imaging.residual_update.calculate_residual_visibilities import (
        calculate_residual_visibilities,
    )
    from astroviper.processing_functions.imaging.residual_update.make_visibility_model import (
        make_visibility_model_continuum_single_field,
        make_visibility_model_single_field,
    )

    if image_data_variables_keep is None:
        image_data_variables_keep = []

    n_taylor_terms = int(image_params["n_taylor_terms"])
    reference_frequency = float(image_params["reference_frequency"])

    complex_dtype = np.complex64 if single_precision_image else np.complex128

    ps_data_group_name = processing_set_data_group_name

    start = time.time()
    if "anti_alias" in GRIDDERS[gridder].gcf_terms:
        fft_padding = image_params["fft_padding"]
        gcf_xds = make_gridding_kernel(gridding_kernel_params, fft_padding)
    else:
        fft_padding = None
        gcf_xds = None
    T_gcf = time.time() - start

    T_degrid = 0.0
    T_residual_vis = 0.0

    # ------------------------------------------------------------
    # Later imaging cycles:
    # predict the current model and form residual visibilities.
    # ------------------------------------------------------------
    if not is_first_cycle:
        if continuum_mode == "mfs":
            # delete an old residual if present
            residual_data_group = img_xds.attrs.get("data_groups", {}).get(
                image_data_group_out_name,
                {},
            )

            residual_sky_name = residual_data_group.get("sky")

            if residual_sky_name is not None and residual_sky_name in img_xds:
                img_xds.xr_img.delete_data_variables(variables=[residual_sky_name])

            degrid_start = time.time()

            make_visibility_model_continuum_single_field(
                ps_xdt,
                model_uv_xds,
                gcf_xds,
                n_taylor_terms=n_taylor_terms,
                reference_frequency=reference_frequency,
                ms_data_group_in_name=ps_data_group_name,
                ms_data_group_out_name="model",
                ms_data_group_out_modified={
                    "correlated_data": "VISIBILITY_MODEL",
                },
                image_data_group_in_name=image_data_group_in_name,
                processing_function_threads=processing_function_threads,
                fft_padding=fft_padding,
                input_checked=True,
                gridder=gridder,
                kernels=kernels,
            )

            T_degrid += time.time() - degrid_start

            if visibility_memory_mode == "recompute":
                residual_vis_start = time.time()

                calculate_residual_visibilities(
                    ps_xdt,
                    ms_data_group_out_residual="residual",
                    ms_data_group_in_model="model",
                    ms_data_group_in_observed=ps_data_group_name,
                )

                T_residual_vis += time.time() - residual_vis_start
                ps_data_group_name = "residual"
            else:
                # The globally reduced observed-data grid is retained by the
                # append node. Grid only the predicted model contribution here;
                # the append node forms observed minus model after reduction.
                ps_data_group_name = "model"

        else:
            if model_xds is None:
                raise ValueError(
                    "MVC requires the accumulated image-domain Taylor model."
                )

            if primary_beam_xds is None:
                raise ValueError(
                    "MVC requires the task-local frequency-dependent primary beam."
                )

            frequency_values = np.asarray(
                img_xds.coords["frequency"].values,
                dtype=np.float64,
            )

            degrid_start = time.time()
            local_model_uv_xds = prepare_model_uv_mvc_single_field(
                model_xds,
                primary_beam_xds,
                frequency_values,
                image_params,
                instrument_polarization_basis=(instrument_polarization_basis),
                single_precision_image=(single_precision_image),
                processing_function_threads=(processing_function_threads),
                fft_backend=fft_backend,
                image_data_group_in_name=image_data_group_in_name,
                image_data_group_out_name=image_data_group_in_name,
                gridding_kernel_params=gridding_kernel_params,
                input_checked=True,
                kernels=kernels,
            )

            make_visibility_model_single_field(
                ps_xdt,
                local_model_uv_xds,
                gcf_xds,
                ms_data_group_in_name=ps_data_group_name,
                ms_data_group_out_name="model",
                ms_data_group_out_modified={
                    "correlated_data": "VISIBILITY_MODEL",
                },
                image_data_group_in_name=(image_data_group_in_name),
                processing_function_threads=(processing_function_threads),
                fft_padding=image_params["fft_padding"],
                kernels=kernels,
            )
            # MVC prepares its channel-dependent UV model locally immediately
            # before degridding, so report both prediction steps together.
            T_degrid += time.time() - degrid_start

            if visibility_memory_mode == "recompute":
                residual_vis_start = time.time()
                calculate_residual_visibilities(
                    ps_xdt,
                    ms_data_group_out_residual="residual",
                    ms_data_group_in_model="model",
                    ms_data_group_in_observed=ps_data_group_name,
                )

                T_residual_vis += time.time() - residual_vis_start
                ps_data_group_name = "residual"
            else:
                ps_data_group_name = "model"

    # ------------------------------------------------------------
    # Grid residual
    # ------------------------------------------------------------

    start = time.time()

    if continuum_mode == "mfs":
        from astroviper.processing_functions.imaging.residual_update.make_undeconvolved_image import (
            make_undeconvolved_image_continuum_single_field,
        )

        (
            img_xds,
            make_undeconvolved_image_return_df,
        ) = make_undeconvolved_image_continuum_single_field(
            ps_xdt,
            img_xds,
            image_params,
            gcf_xds,
            n_taylor_terms=n_taylor_terms,
            reference_frequency=reference_frequency,
            ms_data_group_in_name=ps_data_group_name,
            image_data_group_out_name=image_data_group_out_name,
            processing_function_threads=processing_function_threads,
            complex_dtype=complex_dtype,
            input_checked=True,
            gridder=gridder,
            kernels=kernels,
        )

    elif continuum_mode == "mvc":
        from astroviper.processing_functions.imaging.make_undeconvolved_image_continuum_mvc import (
            make_undeconvolved_image_mvc_single_field,
        )

        (
            img_xds,
            make_undeconvolved_image_return_df,
        ) = make_undeconvolved_image_mvc_single_field(
            ps_xdt,
            img_xds,
            image_params,
            gcf_xds,
            ms_data_group_in_name=ps_data_group_name,
            image_data_group_out_name=image_data_group_out_name,
            processing_function_threads=processing_function_threads,
            complex_dtype=complex_dtype,
            input_checked=True,
            kernels=kernels,
        )

        if not is_first_cycle and visibility_memory_mode != "recompute":
            if observed_visibility_grid_xds is None:
                raise ValueError(
                    "Cached-grid MVC cycles require a task-local observed "
                    "visibility grid."
                )
            from astroviper.processing_functions.imaging.residual_update.make_residual_visibility_grid import (
                form_residual_grid_from_cache,
            )

            img_xds = form_residual_grid_from_cache(
                observed_visibility_grid_xds,
                img_xds,
                image_data_group_in_observed=image_data_group_out_name,
                image_data_group_in_model=image_data_group_out_name,
                grid_kind="MVC",
            )
            img_xds.attrs["continuum_mode"] = "mvc"

    T_grid = time.time() - start

    return_df = pd.DataFrame(
        {
            "T_gcf": [T_gcf],
            "T_degrid": [T_degrid],
            "T_residual_vis": [T_residual_vis],
            "T_grid": [T_grid],
            "n_taylor_terms": [n_taylor_terms],
            "is_first_cycle": [bool(is_first_cycle)],
            "last_residual_update": [bool(last_residual_update)],
        }
    )

    return_df = pd.concat(
        [return_df, make_undeconvolved_image_return_df],
        axis=1,
    )

    return img_xds, return_df
