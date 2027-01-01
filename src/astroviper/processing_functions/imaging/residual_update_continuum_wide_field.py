"""The two stages of a map task of continuum imaging with the beam of each antenna.

A task takes one image channel, a group of data channels, after the other: first all of them in
the setup and then, in a graph of its own for each imaging cycle, in the residual update. Both
add to sums over the image channels, which the caller keeps and which can be added over the
tasks. The caller makes what the residual updates need from the sums of the setup of all tasks
(:func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`).
"""

from astroviper.utils.param_docs import shares_param_docs


@shares_param_docs
def continuum_wide_field_setup(
    ps_xdt,
    img_xds,
    image_params,
    imaging_weights_params,
    beam_models,
    beam_params=None,
    imager="continuum_mvc_wide_field",
    taylor_setup_sums_xds=None,
    cycle_control_params=None,
    processing_set_data_group_name="corrected",
    single_precision_image=True,
    processing_function_threads=1,
    fft_backend="scipy",
    gridding_kernel_params=None,
    clean_mask=None,
    task_id=0,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
    gridder="anti_alias",
    restoring_beam=None,
    log_warnings=True,
):
    """Make what the residual updates need from the weights and the beams of one image channel.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with all data of the image channel in memory, with
        ``antenna_xds`` and with ``observation_geometry_xds`` (from
        :func:`~astroviper.processing_functions.coordinates.observation_geometry.add_observation_geometry`).
        Changed in place: the imaging weights are added, and samples that cannot be used
        lose their weight. Nothing is predicted here, so that data with what
        :func:`~astroviper.processing_functions.visibility_prediction.data_effects.add_data_effects`
        adds are refused: call it before the residual updates, and then
        :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_antenna_responses`
        for the data with it.
    img_xds : xarray.Dataset
        Empty image of the correlations with one time and the frequency of the image
        channel. Changed in place: the attributes that describe the image are added.
    image_params : dict
        Image geometry and output coordinates: ``image_size`` (pixels), ``cell_size``
        and ``phase_direction`` (rad), ``frequency_coords``, the centres of the image
        channels (Hz), ``time_coords``, ``polarization_coords`` and the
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
        ``direction_reference``, the frame of ``phase_direction`` and of the image, is
        ``"fk5"`` (default) or ``"icrs"``. With ``beam_models`` the applications
        ``image_cube_single_field`` and ``image_continuum_single_field`` take that of the
        phase centre of the data by default, and their node tasks need it.
        Distributed single-field imagers require exactly one image time plane and
        an explicit ``fft_padding``. Designed kernels, including the default,
        require padding at least 1.05; CASA's fixed kernel permits 1.0.
        Continuum imaging also requires
        ``n_taylor_terms`` (CASA ``nterms``) and ``reference_frequency`` in Hz.
        ``spectral_reference``
        sets the spectral frame (default ``"lsrk"``). ``taylor_variable`` is the
        variable ``x`` of the Taylor terms: ``"frequency"`` (default), ``nu /
        reference_frequency - 1``, or, only for the imager with beam models of the
        antennas, ``"log_frequency"``, ``ln(nu / reference_frequency)``. That imager
        refuses the keys that follow, of a round beam. ``primary_beam_model``
        selects ``airy`` (default) or ``casa_airy``; ``list_dish_diameters`` and
        ``list_blockage_diameters`` are arrays in metres,
        ``primary_beam_max_radius_1ghz`` is a radius in radians at 1 GHz, and
        ``primary_beam_ipower`` is the exponent applied to the voltage pattern
        (default 2, the power beam). A diameter that is left out is that of the
        antennas of the data
        (:func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_diameters`).
        ``frequency_coords`` are all image channels of the continuum image, not only
        that of ``img_xds``: the groups of data channels of
        :func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.make_frequency_groups`.
    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
        ``weighting_scope`` is ``"local"`` (default) for a density per
        frequency channel or ``"global"`` for one density across all selected
        channels in distributed continuum imaging. Natural weighting is
        independent of this scope.
    beam_models : list of dict or xarray.Dataset
        Beams of the antennas
        (:mod:`~astroviper.processing_functions.antenna_beams.beam_models`): analytic
        dicts, and beam polynomials and aperture (Zernike) models as open datasets. As in
        a cube, each antenna has its own beam with its own pointing and parallactic angle,
        every pixel of the sky model is a point source, and its visibilities are the exact
        sum, here with the beams and the flux of each channel of the data. If there are many
        pixels, a degridder predicts the faint ones (``visibility_prediction_params``).
        ``PRIMARY_BEAM`` is the effective primary beam of the whole band, one for all
        Stokes planes and Taylor terms
        (:mod:`~astroviper.processing_functions.imaging.normalization.taylor_normalization`).
        In a mosaic it is that of all pointings, and each time of the data has its own phase
        centre
        (:class:`~astroviper.processing_functions.imaging.imager_continuum_mvc_mosaic.ImagerContinuumMvcMosaic`).
    beam_params : dict, optional
        Evaluation of ``beam_models``: ``mueller_selection``, the row-major indices
        of the elements of the 4x4 Mueller matrix of a baseline to apply, the others
        being zero (default all 16; it needs 0, 5, 10 and 15, or 0 and 15 for an
        image from two correlations); ``frequency_interpolation``, how an aperture
        model is taken between its frequencies: ``"linear"`` (default) or
        ``"nearest"``; and ``beyond_valid_radius``, the beam of an aperture model
        beyond its valid radius: ``"extrapolate"`` (default), the far field of the
        fitted aperture field, with sidelobes at the right places, but not measured
        there (the attribute ``measurement_equation`` of the image tells how far it
        was used), or ``"zero"``, the default of ``simulate_processing_set``. Analytic
        models and beam polynomials always end at their own radius.
        Where a beam model ends inside the image above about 2 per cent of its power,
        the spectrum of a source is not reliable.
    imager : str, optional
        Registry name of an imager with beam models (a key of
        :data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`)
        whose methods run the stage: ``"continuum_mvc_wide_field"`` (default), or
        ``"continuum_mvc_mosaic"`` for several pointings in one image, which needs a
        gridder that applies a beam.
    taylor_setup_sums_xds : xarray.Dataset, optional
        For an imager with beam models: the sums of the setup over other image channels
        of the same task, as the setup returns them
        (:mod:`~astroviper.processing_functions.imaging.imaging_setup.taylor_setup_sums`).
        Changed in place: the image channel of the call is added. ``None`` (default):
        new sums are made.
    cycle_control_params : dict, optional
        ``primary_beam_limit`` and ``polarization_threshold_fraction``, for the checks
        and the record. Missing keys get the defaults of images with beam models.
    processing_set_data_group_name : str, optional
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
    single_precision_image : bool, optional
        If ``True`` the image-domain arrays (gridded uv grids and sky/PSF/model
        images) are single precision (``complex64`` / ``float32``) and the model
        update runs in single precision. If ``False`` they are double precision.
        The visibilities that a gridder predicts always have double precision.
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
        at 1.05) is refused. ``"w_projection"`` divides by the corrections of
        three axes and refuses narrower kernels, e.g. a support of 13 at 1.05.
        The kernel of the
        former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,
        not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``
        uses no kernel: ``gridding_kernel_params`` must then be ``None``.
        For ``"aw_projection"`` and ``"a_projection"`` this is the kernel of the point
        spread function only. They have other keys for the images of the sky.
        ``mueller_selection`` is the beam that they give to the data: ``None``
        (default) for one round beam for all antennas and correlations, or a list of
        elements of the Mueller matrix, 0 to 15, for the Jones matrices of the beam
        models. The round beam is the right choice for most images: the weight matrix
        and the prediction of the sky model have the Jones matrices in any case, so
        the sky is the same. With Jones matrices in the gridder an image of the VLASS
        takes 5 to 7 times as long, and their table needs up to 0.07 GB for each
        channel and pair of beam models. Where the image reaches the end of beams that
        turn on the sky, they need a ``min_psf_fraction`` of 0.33 or more (the default
        with beam models is 0.5). Dishes of two sizes need them if a
        ``primary_beam_limit`` below 0.05 lets in sources near the first null of the
        large dishes: with the round beam the cycles stop there, with a few 1e-3 of the
        brightest source left. All 16 elements always work. A part of them needs
        circular receptors, the elements 0, 5, 10 and 15 (0 and 15 for two
        correlations), and with an element ``(ab, cd)`` also ``(ba, dc)``.
        ``n_w_layers``, for ``"aw_projection"`` only, is the number of w layers. It
        changes the time and the memory, not the result, and ``None`` (default)
        chooses it from the data.
    clean_mask : numpy.ndarray, optional
        The mask of the user, for the check of the ``w`` term: the farthest pixel that
        the sky model can use. ``None`` (default): there is none.
    task_id : int, optional
        Identifier of the parallel chunk being processed.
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
    gridder : str, optional
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default) only while ``|w| (1 - n)``, the phase
        error in turns, is small over the image (``w`` in wavelengths,
        ``n = sqrt(1 - l**2 - m**2)``), ``"w_projection"`` otherwise, and
        ``"direct_fourier_transform"`` as the exact reference for small images.
        ``"anti_alias"`` is convolutional gridding with the anti-aliasing kernel
        of ``gridding_kernel_params`` (by default the ``least_misfit`` kernel of
        support 9, oversampling 300 and linear lookup), without a w term.
        ``"w_projection"`` convolves with that kernel along ``w`` too, onto
        layers of constant ``w``, and agrees with ``"direct_fourier_transform"``
        to the error of the kernel: about 1e-5 of a source with the default
        kernel, 5e-7 with an ``exponential_semicircle`` of support 13 and
        oversampling 10000 (both at ``fft_padding`` 1.2), but 1e-2 with CASA's
        kernel, also at the phase centre. Every sample is gridded onto as many
        layers as the support of the kernel. There is one FFT of the padded image
        for each layer, image plane and measurement set, so a continuum image of
        16 spectral windows takes 16 times the FFTs of one. The layers are about
        ``max(fft_padding, 1.2) (w_max - w_min) max(1 - n)`` plus the support of
        the kernel. ``"direct_fourier_transform"`` replaces the gridding and the FFTs
        by the exact direct Fourier transform over the unpadded image: with the
        phase ``2 pi (u l + v m + w (n - 1))``, the model visibilities are
        ``sum M exp(+i phase) / n`` over the model pixels and the image is
        ``n sum W V exp(-i phase) / sum W`` over the samples, so that a source of
        flux density ``S`` has the value ``n S``. It uses no kernel and no
        ``fft_padding``. Its cost is proportional to the samples times the image
        pixels (30 to 40 s per residual update of 451,500 samples, four
        correlations and 160 x 160 pixels on one core), so give it several
        ``processing_function_threads``; its results do not depend on their
        number. Its ``VISIBILITY_NORMALIZATION`` and ``UV_SAMPLING_NORMALIZATION``
        hold the sum of the imaging weights, those of the other gridders that sum
        times the kernel's stencil sums.
        Two more gridders need ``beam_models``. ``"aw_projection"`` gives each
        visibility the beam of its two antennas while it grids it, with the ``w``
        term, and ``"a_projection"`` does it without the ``w`` term, for short
        baselines. They image the data of many pointings together: the beam is the
        weight of a pointing in the image, and the weight matrix takes it out again.
        With their default, a round beam, the image ends at the first minimum of the
        beams. A strong source beyond it cannot be cleaned, and its pattern stays in
        the image: give it in ``sky_components``, or image a single field with
        ``"w_projection"`` and a low ``primary_beam_limit``. Their normalization is
        the sum of the imaging weights.
    restoring_beam : list of float or None, optional
        For an imager with beam models: the ``restoring_beam`` of the images, of which
        the setup reads only whether there is one. Then it also makes all
        ``2 n_taylor_terms - 1`` orders of the point spread function for an image with
        regions (``psf_region_size``), as the restoration needs them. ``None``
        (default): the clean beam is the fit to the PSF.
    log_warnings : bool, optional
        Whether an image with ``beam_models`` logs its warnings on the data and on the
        images. Default ``True``. ``False`` is for a caller with a part of the
        channels: it gets their record, from which the warnings of the whole run
        come
        (:mod:`~astroviper.processing_functions.imaging.utils.wide_field_record`).

    Returns
    -------
    timing_df : pandas.DataFrame
        One-row timing frame.
    setup_products : dict
        ``"antenna_responses"``, which :func:`residual_update_continuum_wide_field` takes
        for the same data; ``"taylor_setup_sums_xds"``
        (:mod:`~astroviper.processing_functions.imaging.imaging_setup.taylor_setup_sums`);
        and ``"region_weights"``, of which the weights of all image channels together make
        the functions of the regions
        (:mod:`~astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions`),
        or ``None`` without ``psf_region_size``. For a gridder with a beam also ``"gcf_xds"``,
        its tables for the image channel
        (:func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_gridder_tables`).

    Raises
    ------
    KeyError, TypeError, ValueError
        For parameters or data that do not fit. If ``img_xds`` does not have one frequency
        or an image channel is too wide, before anything is changed.
    """
    from astroviper.processing_functions.imaging.config_check.common import (
        continuum_imaging_mode,
    )

    mode = continuum_imaging_mode(imager)
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            check_model_update,
            check_residual_update,
        )

        check_residual_update(locals(), mode=mode)
        check_model_update(
            {
                "imager": imager,
                "image_params": image_params,
                "cycle_control_params": cycle_control_params or {},
            },
            mode=mode,
        )

    import pandas as pd
    import toolviper.utils.logger as logger

    from astroviper.processing_functions.imaging.config_check.wide_field import (
        check_image_channel_width,
        check_wide_field_data,
    )
    from astroviper.processing_functions.imaging.imager_registry import IMAGERS
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        complete_cycle_control_params,
    )

    if img_xds.sizes["frequency"] != 1:
        raise ValueError(
            "The setup takes one image channel for each call, got the frequencies "
            f"{img_xds.frequency.values} Hz."
        )
    check_image_channel_width(ps_xdt, img_xds)
    cycle_control_params = complete_cycle_control_params(
        cycle_control_params or {}, wide_field=True, has_point_sources=False
    )
    measurement_equation = check_wide_field_data(
        ps_xdt,
        img_xds,
        {**locals(), "visibility_prediction_params": {"predict": "dft"}},
        log_warnings=log_warnings,
        mode=mode,
    )
    # A residual update chooses how it predicts.
    del measurement_equation["prediction"]
    img_xds.attrs["measurement_equation"] = measurement_equation
    logger.debug(f"Setup of the image channel {img_xds.frequency.item()} Hz.")
    timing_df, setup_products = IMAGERS[imager].imaging_setup(
        ps_xdt,
        img_xds,
        image_params,
        imaging_weights_params,
        processing_set_data_group_name=processing_set_data_group_name,
        single_precision_image=single_precision_image,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        gridding_kernel_params=gridding_kernel_params,
        kernels=kernels,
        input_checked=True,
        gridder=gridder,
        beam_models=beam_models,
        beam_params=beam_params,
        taylor_setup_sums_xds=taylor_setup_sums_xds,
        psf_region_size=cycle_control_params.get("psf_region_size"),
        restoring_beam=restoring_beam,
    )
    return pd.concat(
        [pd.DataFrame({"task_id": [task_id]}), timing_df], axis=1
    ), setup_products


@shares_param_docs
def residual_update_continuum_wide_field(
    ps_xdt,
    img_xds,
    taylor_sums_xds,
    image_params,
    setup_products,
    sky_xds=None,
    imager="continuum_mvc_wide_field",
    processing_set_data_group_name="corrected",
    single_precision_image=True,
    processing_function_threads=1,
    fft_backend="scipy",
    gridding_kernel_params=None,
    task_id=0,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
    gridder="anti_alias",
    visibility_prediction_params=None,
):
    """Add the residual image of a block of data channels to the sums over the band.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with ``antenna_xds``, ``observation_geometry_xds``,
        the data in memory and the imaging weights of the setup, for some or all data of an
        image channel. Changed in place: with ``sky_xds`` the visibilities of the model and of
        the residual are added, and samples that cannot be used lose their weight.
    img_xds : xarray.Dataset
        Empty image of the correlations with one time and the frequency of the image
        channel. Changed in place: it holds the image of this block afterwards.
    taylor_sums_xds : xarray.Dataset
        For an imager with beam models: the sums of a residual update over image
        channels, from
        :func:`~astroviper.processing_functions.imaging.residual_update.taylor_sky_sums.make_taylor_sums`.
        Changed in place: the image channels of the call are added.
    image_params : dict
        Image geometry and output coordinates: ``image_size`` (pixels), ``cell_size``
        and ``phase_direction`` (rad), ``frequency_coords``, the centres of the image
        channels (Hz), ``time_coords``, ``polarization_coords`` and the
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
        ``direction_reference``, the frame of ``phase_direction`` and of the image, is
        ``"fk5"`` (default) or ``"icrs"``. With ``beam_models`` the applications
        ``image_cube_single_field`` and ``image_continuum_single_field`` take that of the
        phase centre of the data by default, and their node tasks need it.
        Distributed single-field imagers require exactly one image time plane and
        an explicit ``fft_padding``. Designed kernels, including the default,
        require padding at least 1.05; CASA's fixed kernel permits 1.0.
        Continuum imaging also requires
        ``n_taylor_terms`` (CASA ``nterms``) and ``reference_frequency`` in Hz.
        ``spectral_reference``
        sets the spectral frame (default ``"lsrk"``). ``taylor_variable`` is the
        variable ``x`` of the Taylor terms: ``"frequency"`` (default), ``nu /
        reference_frequency - 1``, or, only for the imager with beam models of the
        antennas, ``"log_frequency"``, ``ln(nu / reference_frequency)``. That imager
        refuses the keys that follow, of a round beam. ``primary_beam_model``
        selects ``airy`` (default) or ``casa_airy``; ``list_dish_diameters`` and
        ``list_blockage_diameters`` are arrays in metres,
        ``primary_beam_max_radius_1ghz`` is a radius in radians at 1 GHz, and
        ``primary_beam_ipower`` is the exponent applied to the voltage pattern
        (default 2, the power beam). A diameter that is left out is that of the
        antennas of the data
        (:func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_diameters`).
        ``frequency_coords`` are all image channels of the continuum image, not only
        that of ``img_xds``: the groups of data channels of
        :func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.make_frequency_groups`.
    setup_products : dict
        For an imager with beam models: what stays the same in all imaging cycles.
        ``"antenna_responses"``, which only the residual update reads, has the beams of
        the antennas for the data of the call. It is in the second return value of the
        setup of the same data, or, for a part of their channels, from
        :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_antenna_responses`.
        ``"gcf_xds"``, also for the residual update, has the tables of a gridder with a beam. It is
        in the second return value of the setup of all data of the image channel. A part of these
        data needs the same tables, and its Measurement Sets need
        :func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_tangent_plane_geometry`.
        In a mosaic they need, before it,
        :func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_mosaic_data_group`
        for the integrations that ``LARGEST_POINTING_DISTANCE`` of the tables tells
        (:func:`~astroviper.processing_functions.imaging.config_check.mosaic.find_times_that_reach_image`).
        ``"taylor_normalization_xds"`` is for the whole band. It is from
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`,
        which makes it of the sums of all setups.
        ``"regions_xds"`` and ``"read_region"``, which only the model update reads, are for an
        image with regions (``psf_region_size``): the regions, from
        :func:`~astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions.make_regions`,
        and a function ``read_region(region)`` that returns what
        :func:`~astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions.make_taylor_region_functions`
        makes for a region. The model update asks for one region after the other, for some of
        them more than once. Without these two entries the whole image has the point spread
        functions of its centre.
    sky_xds : xarray.Dataset, optional
        For an imager with beam models: the sky model, as its model update returns it.
        It is a list of the pixels with a component: ``SKY`` ``(pixel, taylor_term,
        polarization)`` has the Taylor terms of the sky without the primary beam, in
        Jy, with Q and U relative to the axis ``m`` of the image, and ``L_INDEX`` and
        ``M_INDEX`` ``(pixel)`` have the numbers of the pixel. ``None``: there is no
        model yet. The other imagers have their model in an image.
    imager : str, optional
        Registry name of an imager with beam models (a key of
        :data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`)
        whose methods run the stage: ``"continuum_mvc_wide_field"`` (default), or
        ``"continuum_mvc_mosaic"`` for several pointings in one image, which needs a
        gridder that applies a beam.
    processing_set_data_group_name : str, optional
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
    single_precision_image : bool, optional
        If ``True`` the image-domain arrays (gridded uv grids and sky/PSF/model
        images) are single precision (``complex64`` / ``float32``) and the model
        update runs in single precision. If ``False`` they are double precision.
        The visibilities that a gridder predicts always have double precision.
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
        at 1.05) is refused. ``"w_projection"`` divides by the corrections of
        three axes and refuses narrower kernels, e.g. a support of 13 at 1.05.
        The kernel of the
        former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,
        not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``
        uses no kernel: ``gridding_kernel_params`` must then be ``None``.
        For ``"aw_projection"`` and ``"a_projection"`` this is the kernel of the point
        spread function only. They have other keys for the images of the sky.
        ``mueller_selection`` is the beam that they give to the data: ``None``
        (default) for one round beam for all antennas and correlations, or a list of
        elements of the Mueller matrix, 0 to 15, for the Jones matrices of the beam
        models. The round beam is the right choice for most images: the weight matrix
        and the prediction of the sky model have the Jones matrices in any case, so
        the sky is the same. With Jones matrices in the gridder an image of the VLASS
        takes 5 to 7 times as long, and their table needs up to 0.07 GB for each
        channel and pair of beam models. Where the image reaches the end of beams that
        turn on the sky, they need a ``min_psf_fraction`` of 0.33 or more (the default
        with beam models is 0.5). Dishes of two sizes need them if a
        ``primary_beam_limit`` below 0.05 lets in sources near the first null of the
        large dishes: with the round beam the cycles stop there, with a few 1e-3 of the
        brightest source left. All 16 elements always work. A part of them needs
        circular receptors, the elements 0, 5, 10 and 15 (0 and 15 for two
        correlations), and with an element ``(ab, cd)`` also ``(ba, dc)``.
        ``n_w_layers``, for ``"aw_projection"`` only, is the number of w layers. It
        changes the time and the memory, not the result, and ``None`` (default)
        chooses it from the data.
    task_id : int, optional
        Identifier of the parallel chunk being processed.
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
    gridder : str, optional
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default) only while ``|w| (1 - n)``, the phase
        error in turns, is small over the image (``w`` in wavelengths,
        ``n = sqrt(1 - l**2 - m**2)``), ``"w_projection"`` otherwise, and
        ``"direct_fourier_transform"`` as the exact reference for small images.
        ``"anti_alias"`` is convolutional gridding with the anti-aliasing kernel
        of ``gridding_kernel_params`` (by default the ``least_misfit`` kernel of
        support 9, oversampling 300 and linear lookup), without a w term.
        ``"w_projection"`` convolves with that kernel along ``w`` too, onto
        layers of constant ``w``, and agrees with ``"direct_fourier_transform"``
        to the error of the kernel: about 1e-5 of a source with the default
        kernel, 5e-7 with an ``exponential_semicircle`` of support 13 and
        oversampling 10000 (both at ``fft_padding`` 1.2), but 1e-2 with CASA's
        kernel, also at the phase centre. Every sample is gridded onto as many
        layers as the support of the kernel. There is one FFT of the padded image
        for each layer, image plane and measurement set, so a continuum image of
        16 spectral windows takes 16 times the FFTs of one. The layers are about
        ``max(fft_padding, 1.2) (w_max - w_min) max(1 - n)`` plus the support of
        the kernel. ``"direct_fourier_transform"`` replaces the gridding and the FFTs
        by the exact direct Fourier transform over the unpadded image: with the
        phase ``2 pi (u l + v m + w (n - 1))``, the model visibilities are
        ``sum M exp(+i phase) / n`` over the model pixels and the image is
        ``n sum W V exp(-i phase) / sum W`` over the samples, so that a source of
        flux density ``S`` has the value ``n S``. It uses no kernel and no
        ``fft_padding``. Its cost is proportional to the samples times the image
        pixels (30 to 40 s per residual update of 451,500 samples, four
        correlations and 160 x 160 pixels on one core), so give it several
        ``processing_function_threads``; its results do not depend on their
        number. Its ``VISIBILITY_NORMALIZATION`` and ``UV_SAMPLING_NORMALIZATION``
        hold the sum of the imaging weights, those of the other gridders that sum
        times the kernel's stencil sums.
        Two more gridders need ``beam_models``. ``"aw_projection"`` gives each
        visibility the beam of its two antennas while it grids it, with the ``w``
        term, and ``"a_projection"`` does it without the ``w`` term, for short
        baselines. They image the data of many pointings together: the beam is the
        weight of a pointing in the image, and the weight matrix takes it out again.
        With their default, a round beam, the image ends at the first minimum of the
        beams. A strong source beyond it cannot be cleaned, and its pattern stays in
        the image: give it in ``sky_components``, or image a single field with
        ``"w_projection"`` and a low ``primary_beam_limit``. Their normalization is
        the sum of the imaging weights.
    visibility_prediction_params : dict, optional
        How the visibilities of the sky model are predicted with ``beam_models``;
        ``None`` without them. ``None`` or a dict with some of these keys:

        - ``predict``: ``"dft"``, the exact sum over all pixels of the sky model that
          are not zero, or ``"gridded"``, this sum over the ``n_dft_pixels`` pixels
          with the largest absolute value in any Stokes parameter or channel, and a
          degridder for the others. The degridder is that of
          ``gridder="aw_projection"`` with the Jones matrices of the beam models, for
          every ``gridder``. ``None`` (default): ``"gridded"`` where there can be a
          table of the beams, else ``"dft"``. There is none for a beam model that
          depends on the elevation, for a ``mueller_selection`` without all 16
          elements for linear receptors, or with an element ``(ab, cd)`` but not
          ``(ba, dc)``, and if the tables at one frequency need more than 2 GiB: for
          many beam models, or for a beam that ends with an edge, as beam polynomials
          do, with a small tolerance.
        - ``n_dft_pixels``: with fewer pixels the degridder is not used. ``None``
          (default): 1000000, or fewer if these pixels times the visibilities of a
          channel of the data are more than 3.1e11. For one channel of the VLASS
          (303000 visibilities, an image of 7200 x 7200 pixels, 4 threads) the sum with
          its fast kernel takes about as long for 1000000 pixels as the degridder. With
          the reference kernel this is so for 60000 pixels, and in a smaller image for
          fewer, too. 0: no sum. The attribute ``measurement_equation`` of the image
          has the number.
        - ``convolution_function_tolerance`` (default 1e-4, 3e-5 to 1e-2): the error
          of the degridder, rms, in units of the visibilities of its pixels. It sets
          the steps, the support and the radius of the tables of the beams, and their
          number: with the default nearly each channel of the data has its own.

        One table for one beam model takes 0.44 GiB at a tolerance of 1e-4 and 0.02
        GiB at 1e-3 for the VLASS. Each prediction makes them again, for one channel
        of the image after the other, and has at most 2 GiB of them in the memory at a
        time, unless one alone has more.

        Of the ``data_effects`` the degridder has the aberration only. The pixels that go
        through it do not get the mean over a channel or its smoothing, nor the mean over an
        integration. A larger ``n_dft_pixels`` keeps these effects. In a continuum image with
        these effects the sum gets the pixels for which the degridder would make the largest
        error, and far from the phase centres these can be faint.

        The degridder takes the mean of the pointings and of the parallactic angles of
        two antennas. If they differ, its error is larger than the tolerance: for the
        VLASS 7e-4 (2e-3 in RL and LR) with 20 arcsec between the pointings (rms), and
        more for antennas with different beams. Each prediction measures the error
        with a part of the data. There is a warning if it is more than 10 times the
        tolerance in units of the visibilities of all pixels. The record of the
        deconvolution has the error in units of the visibilities of the faint pixels
        as ``gridded_prediction_error`` (NaN: not measured), and as
        ``gridded_model_flux`` the flux that went through the degridder.

        In a continuum image each channel of the data has the flux densities that the
        Taylor terms give there. The pixels with the exact sum are those with the largest
        value of the sky model times ``PRIMARY_BEAM`` in the band, and the same ones for all
        channels. There are tables at some frequencies only, and a channel between two of
        them takes both, with the weights of a linear interpolation. The tables are as near
        to each other as the ``convolution_function_tolerance`` needs, for the VLA in the
        band S about 50 MHz. The two of a channel have at most 2 GiB together. If this is
        not possible at the frequency of one image channel, all pixels have the exact sum in
        the whole run, and there is one warning before it.

    Returns
    -------
    pandas.DataFrame
        One-row timing frame.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            check_residual_update,
        )
        from astroviper.processing_functions.imaging.config_check.common import (
            continuum_imaging_mode,
        )

        check_residual_update(locals(), mode=continuum_imaging_mode(imager))

    import time

    import pandas as pd

    from astroviper.processing_functions.imaging.imager_registry import IMAGERS
    from astroviper.processing_functions.imaging.residual_update.predict_taylor_sky import (
        largest_gridded_prediction,
    )
    from astroviper.processing_functions.imaging.utils import accumulate_timing

    # The accessor of xradio, which adds the data group, requires this type.
    img_xds.attrs["type"] = "image_dataset"
    if "residual" not in img_xds.attrs.setdefault("data_groups", {}):
        img_xds.xr_img.add_data_group(
            new_data_group_name="residual",
            new_data_group={"description": "Continuum residual products."},
        )
    is_first_cycle = sky_xds is None
    timing = {"T_residual_update": 0.0, "task_id": task_id}
    start = time.time()
    residual_return_df = IMAGERS[imager].residual_update(
        ps_xdt,
        img_xds,
        None,
        image_params,
        is_first_cycle,
        processing_set_data_group_name=processing_set_data_group_name,
        single_precision_image=single_precision_image,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        gridding_kernel_params=gridding_kernel_params,
        kernels=kernels,
        input_checked=True,
        gridder=gridder,
        sky_xds=sky_xds,
        setup_products=setup_products,
        visibility_prediction_params=visibility_prediction_params,
    )
    timing["T_residual_update"] = time.time() - start
    prediction = largest_gridded_prediction(
        products.get("gridded_prediction")
        for products in (taylor_sums_xds.attrs, setup_products)
    )
    if prediction is not None:
        taylor_sums_xds.attrs["gridded_prediction"] = prediction
    accumulate_timing(timing, residual_return_df)
    timing["T_local_ifft"] = IMAGERS[imager].prepare_combine(
        img_xds,
        image_params,
        primary_beam_xds=None,
        single_precision_image=single_precision_image,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        visibility_memory_mode="recompute",
        is_first_cycle=is_first_cycle,
        primary_beam_limit=None,
        imager_params=None,
        gridding_kernel_params=gridding_kernel_params,
        gridder=gridder,
        kernels=kernels,
        taylor_sums_xds=taylor_sums_xds,
        setup_products=setup_products,
    )
    timing["n_channels"] = img_xds.sizes["frequency"]
    timing["n_taylor_terms"] = taylor_sums_xds.sizes["taylor_term"]
    return pd.DataFrame({name: [value] for name, value in timing.items()})
