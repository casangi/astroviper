from astroviper.node_tasks.imaging.task_input import (
    load_task_visibilities,
    make_task_image,
)
from astroviper.utils.param_docs import shares_param_docs

# Image variables the node task writes when the distributed application gives
# an image store (keys of the io registry, ``astroviper.utils.io.image_store``).
POINT_SPREAD_FUNCTION_IMAGE_VARIABLES = [
    "point_spread_function",
    "beam_fit_params_point_spread_function",
]


@shares_param_docs
def point_spread_function_cube_single_field(
    image_params,
    imaging_weights_params,
    task_coords,
    data_selection,
    input_data_store,
    image_store=None,
    processing_set_data_group_name="corrected",
    instrument_polarization_basis="linear",
    single_precision_image=True,
    processing_function_threads=1,
    fft_backend="scipy",
    psf_fitting_method="astroviper",
    gridding_kernel_params=None,
    primary_beam_params=None,
    load_correlated_data=True,
    io_engine="chunk",
    data_group=None,
    output_image_format="zarr",
    task_id=0,
    input_data=None,
    *,
    kernels: str | dict | None = None,
    input_checked=False,
    gridder="anti_alias",
):
    """Make the point spread function of one frequency chunk of a single-field
    cube, with its beam fit and the weight statistics of every channel.

    Thin node task: loads this chunk's weights, flags and uvw (``VISIBILITY``
    is never read when ``load_correlated_data`` is false), then, **once
    per frequency channel**, runs the cube imager's setup,
    :meth:`~astroviper.processing_functions.imaging.imager_cube_single_field.ImagerCubeSingleField.imaging_setup`,
    with ``cycle_control_params`` ``None`` (imaging weights, point spread
    function, primary beam, Stokes basis and Gaussian beam fit, exactly as the
    imager's setup, without the PSF of twice the image size) followed by
    :func:`~astroviper.processing_functions.imaging.weight_statistics.calculate_weight_statistics_single_field`
    on the same weights. Each call receives the visibility channels that map
    onto that image channel, as in
    :func:`~astroviper.node_tasks.imaging.image_cube_single_field.image_cube_single_field`.

    Parameters
    ----------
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
    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
        ``weighting_scope`` is ``"local"`` (default) for a density per
        frequency channel or ``"global"`` for one density across all selected
        channels in distributed continuum imaging. Natural weighting is
        independent of this scope.
    task_coords : dict
        Per-chunk coordinate mapping; ``task_coords[<parallel dim>]`` supplies
        this chunk's parallel coordinate values (``"data"``) and its
        ``"slice"`` into the full output array (for cube imaging the
        parallel dim is ``frequency``).
    data_selection : dict
        ``{ms_name: isel dict}`` selecting this task's visibilities.
    input_data_store : str
        Path of the processing set.
    image_store : str, optional
        Path/URL of the on-disk Zarr image cube.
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
    psf_fitting_method : str, optional
        Beam-fit algorithm for the PSF: ``"astroviper"`` (default) or
        ``"casa"``, the C++ port of CASA's ``StokesImageUtil::FitGaussianPSF``
        (the fit behind ``tclean``'s restoring beam).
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
    primary_beam_params : dict, optional
        The primary beam of the imager, the power pattern that gives the clean
        mask and the primary beam correction. ``None`` is the textbook obscured
        Airy disk of the antennas of the data, without a cut: their dish and
        blockage diameters are looked up with
        :func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_diameters`.
        ``effective_dish_diameter`` and ``blockage_diameter`` (metres) replace
        these diameters, and ``max_rad_1GHz`` (radians at 1 GHz, scaled as
        1 / frequency) is a cut, beyond which the beam is zero.
        ``telescope`` selects a beam by name and not from the antennas:
        ``"alma"``, ``"aca"``, ``"ngvla"`` or ``"vla_nvss"``, the Airy disk of
        :func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_model`,
        of which the diameters and the cut can be replaced;
        or ``"vla"``, the EVLA beam polynomial of CASA's ``PBMath1DEVLA``,
        with the coefficients CASA picks for each channel (of its two 10052 MHz
        rows, the first), at the exact radius and zero beyond 58 arcmin at
        1 GHz, past the 5 percent power level its polynomials were fitted to; it
        refuses the diameters.
        ``beam_model``, alone, is an analytic dict
        or a beam-polynomial dataset as ``simulate_processing_set`` takes it in
        ``beam_models`` (``"vla"`` is
        ``read_beam_polynomial_coefficients("EVLA_")``). The beam is the square
        of the voltage pattern the simulator applies for the model, computed by
        the same function
        (:func:`~astroviper.processing_functions.antenna_beams.symmetric_beams.symmetric_beam_response`);
        an Airy disk (``func="airy"``) the imager interpolates from a radial
        table, within 1e-9 of it.
        The CASA variants, to compare with the ``.pb`` of ``tclean``, are such
        models: ``airy_disk_model(telescope, func="casa_airy")`` and
        ``read_beam_polynomial_coefficients("EVLA_", n_sample=10000)``.
        Aperture (Zernike) models are not supported: they are not azimuthally
        symmetric and turn on the sky with the parallactic angle. Cube imaging
        takes them as ``beam_models``.
    load_correlated_data : bool, optional
        If false, the data group's correlated data are not read. Default
        ``True``.
    io_engine : {"chunk", "xradio"}, optional
        I/O engine of the node tasks. ``"chunk"`` reads and writes Zarr chunk
        blobs (and FITS data blocks) directly by byte offset
        (:mod:`astroviper.utils.io.chunk_io`); ``"xradio"`` reads with XRADIO's
        loaders and xarray and writes with zarr-python. A Measurement Set v2
        and CASA or FITS images are read through XRADIO by both. Default
        ``"chunk"``.
    data_group : dict, optional
        Role->variable mapping of ``processing_set_data_group_name``; read from
        the processing set when ``None`` and needed.
    output_image_format : {"zarr", "fits"}, optional
        Format of ``image_store``. Default ``"zarr"``.
    task_id : int, optional
        Identifier of the parallel chunk being processed.
    input_data : dict, optional
        Pre-loaded ``{ms_name: node}`` visibilities; when given, nothing is
        loaded.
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

    Returns
    -------
    dict
        * ``"timing_node_tasks"`` : one-row :class:`pandas.DataFrame` with the
          ``T_*`` columns of the setup summed over the chunk's channels, plus
          ``task_id``, ``n_channels``, ``T_load``, ``T_make_empty_image``,
          ``T_weight_statistics``, ``T_write`` and the total
          ``T_point_spread_function_task``.
        * ``"point_spread_function_properties"`` : :class:`xarray.Dataset` over
          the chunk's ``frequency`` and the Stokes ``polarization`` with
          ``BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION``,
          ``MAX_SIDELOBE_POINT_SPREAD_FUNCTION`` and the variables of
          :func:`~astroviper.processing_functions.imaging.weight_statistics.calculate_weight_statistics_single_field`.
    """
    if not input_checked:
        # The node checks its workflow and I/O settings; the imaging settings
        # are checked by the imager's imaging_setup, which it hands
        # input_checked.
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_driver_workflow,
        )

        check_driver_workflow(locals(), mode=CUBE_SINGLE_FIELD)

    import time

    import pandas as pd
    import toolviper.utils.logger as logger
    import xarray as xr

    from astroviper.node_tasks.imaging.image_cube_single_field import (
        _ImageChunkAccumulator,
        chunk_task_coords,
        select_image_channel,
        select_processing_set_channel,
        visibility_to_image_frequency_maps,
        whole_processing_set_channel,
    )
    from astroviper.processing_functions.imaging.config_check import CUBE_SINGLE_FIELD
    from astroviper.processing_functions.imaging.imager_registry import (
        IMAGERS,
        imager_name,
    )
    from astroviper.processing_functions.imaging.weight_statistics import (
        calculate_weight_statistics_single_field,
    )
    from astroviper.utils.data_tree import clear_cached_accessors, release_data_tree

    task_start = time.time()

    # The image is in the correlation (instrument) basis the gridder works in; the
    # setup transforms it to the Stokes planes requested.
    start = time.time()
    img_xds = make_task_image(image_params, task_coords, instrument_polarization_basis)
    T_make_empty_image = time.time() - start

    start = time.time()
    ps_xdt = load_task_visibilities(
        img_xds,
        input_data,
        io_engine,
        input_data_store,
        data_selection,
        task_coords,
        processing_set_data_group_name,
        instrument_polarization_basis,
        data_group,
        load_correlated_data=load_correlated_data,
        processing_function_threads=processing_function_threads,
    )
    T_load = time.time() - start

    n_chan = img_xds.sizes["frequency"]
    frequency_maps = visibility_to_image_frequency_maps(ps_xdt, img_xds)
    psf_channels = _ImageChunkAccumulator(
        img_xds, 0, n_chan, processing_function_threads
    )
    statistics_channels = []
    timing_frames = []
    T_weight_statistics = 0.0
    imager = IMAGERS[imager_name(CUBE_SINGLE_FIELD)]
    for chan_index in range(n_chan):
        ps_chan = select_processing_set_channel(ps_xdt, frequency_maps, chan_index)
        use_whole_chunk = ps_chan is None
        if use_whole_chunk:
            logger.debug(
                f"Image channel {chan_index} of task {task_id} has no visibility "
                "channels; making its point spread function from the full chunk."
            )
            ps_chan = whole_processing_set_channel(ps_xdt)
        img_chan = select_image_channel(img_xds, chan_index)
        if use_whole_chunk:
            # Match cube imaging's existing empty-channel fallback: it grids
            # the whole chunk, including channels owned by other image planes.
            img_chan.frequency.attrs = dict(img_chan.frequency.attrs)
            img_chan.frequency.attrs.pop("frequency_boundaries", None)

        timing_chan, _ = imager.imaging_setup(
            ps_chan,
            img_chan,
            image_params,
            imaging_weights_params,
            cycle_control_params=None,
            processing_set_data_group_name=processing_set_data_group_name,
            single_precision_image=single_precision_image,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            image_data_variables_keep=["point_spread_function"],
            psf_fitting_method=psf_fitting_method,
            gridding_kernel_params=gridding_kernel_params,
            primary_beam_params=primary_beam_params,
            kernels=kernels,
            input_checked=input_checked or chan_index > 0,
            gridder=gridder,
        )
        timing_frames.append(timing_chan)

        # The imaging weights are still in memory: take their statistics on
        # the channel's Stokes planes.
        start = time.time()
        statistics_channels.append(
            calculate_weight_statistics_single_field(
                ps_chan, img_chan, processing_set_data_group_name
            )
        )
        T_weight_statistics += time.time() - start

        # The beam fit labels its parameters with the beam_params_label
        # coordinate but gives the variable the dimension beam_params; use the
        # labelled dimension, as in the image store. The image is kept only to
        # be written.
        psf_chan = img_chan[
            (["POINT_SPREAD_FUNCTION"] if image_store is not None else [])
            + [
                "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
                "MAX_SIDELOBE_POINT_SPREAD_FUNCTION",
            ]
        ]
        if "beam_params" in psf_chan.dims:
            psf_chan = psf_chan.rename({"beam_params": "beam_params_label"})
        psf_channels.insert(
            psf_chan.assign_coords(
                beam_params_label=img_chan["beam_params_label"].values
            ),
            chan_index,
        )
        psf_chan = None
        clear_cached_accessors(img_chan)
        for ms_chan in ps_chan.values():
            clear_cached_accessors(ms_chan)
        ms_chan = None
        img_chan = None
        ps_chan = None

    release_data_tree(ps_xdt)
    ps_xdt = None
    clear_cached_accessors(img_xds)
    img_xds = None

    psf_xds = psf_channels.assemble()
    psf_channels = None
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        without_frequency_mapping_metadata,
    )

    psf_xds = without_frequency_mapping_metadata(psf_xds)

    start = time.time()
    if image_store is not None:
        from astroviper.utils.io.image_store import write_result_chunk

        write_result_chunk(
            io_engine,
            image_store,
            POINT_SPREAD_FUNCTION_IMAGE_VARIABLES,
            chunk_task_coords(task_coords, data_selection, 0, n_chan),
            psf_xds,
            output_image_format=output_image_format,
        )
    T_write = time.time() - start

    # The images have a single time plane; the properties are per channel and
    # Stokes plane.
    properties = xr.merge(
        [
            psf_xds[
                [
                    "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
                    "MAX_SIDELOBE_POINT_SPREAD_FUNCTION",
                ]
            ]
            .isel(time=0, drop=True)
            .reset_coords(drop=True),
            xr.concat(statistics_channels, dim="frequency"),
        ],
        join="exact",
        compat="override",
        combine_attrs="drop_conflicts",
    )

    timing = pd.concat(timing_frames, ignore_index=True).sum(numeric_only=True)
    timing_df = pd.DataFrame({key: [value] for key, value in timing.items()})
    timing_df["task_id"] = task_id
    timing_df["n_channels"] = n_chan
    timing_df["T_make_empty_image"] = T_make_empty_image
    timing_df["T_load"] = T_load
    timing_df["T_weight_statistics"] = T_weight_statistics
    timing_df["T_write"] = T_write
    timing_df["T_point_spread_function_task"] = time.time() - task_start

    return {
        "timing_node_tasks": timing_df,
        "point_spread_function_properties": properties,
    }
