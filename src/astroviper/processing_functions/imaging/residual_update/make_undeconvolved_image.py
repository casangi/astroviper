"""Gridding of the (residual) visibilities into the undeconvolved image grid."""

from astroviper.utils.param_docs import shares_param_docs


@shares_param_docs
def make_undeconvolved_image_single_field(
    ps_xdt,
    img_xds,
    image_params,
    gcf_xds,
    ms_data_group_in_name="corrected",
    image_data_group_out_name="residual",
    processing_function_threads=1,
    complex_dtype=None,
    gridder="anti_alias",
    *,
    to_stokes=False,
    stokes_weights=None,
    fft_backend: str = "scipy",
    kernels: str | dict | None = None,
):
    """Grid the (residual) visibilities of every measurement set onto the uv grid.

    Drops auto-correlations and grids the visibilities (``VISIBILITY`` /
    ``VISIBILITY_NORMALIZATION``), after deleting a uv grid that ``img_xds``
    already holds.  Together with the inverse FFT
    (:func:`~astroviper.processing_functions.imaging.normalization.normalize_image.ifft_norm_img_xds`)
    this produces the undeconvolved (dirty/residual) image.  A gridder that
    accumulates into the image itself (all but ``"anti_alias"``) makes the
    ``SKY_RESIDUAL`` and its ``VISIBILITY_NORMALIZATION`` instead, after deleting
    an existing residual image, and its ``uv_to_image`` divides the one by the
    other.  In the single-field imager the UV-sampling grid that becomes the PSF
    is built once, separately, by
    :func:`~astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function.make_point_spread_function_single_field`.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Processing set; auto-correlations are dropped in place before gridding.
    img_xds : xarray.Dataset
        Image dataset that the uv grid is written into.
        Changed in place: the visibility uv grid is added.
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
    gcf_xds : xarray.Dataset
        The ``gcf_xds`` of the gridding kernel, from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
        or from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
        for a bare table of CASA's prolate spheroidal kernel of support 7.
    ms_data_group_in_name : str, optional
        Measurement-set data group to grid from.  Default ``"corrected"``.
    image_data_group_out_name : str, optional
        Image data group the uv grid is written under.  Default ``"residual"``.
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
    complex_dtype : numpy.dtype, optional
        Complex precision of the gridded visibility grid (``complex64`` for a
        single-precision image, ``complex128`` otherwise).  Defaults to
        ``numpy.complex128``.
    gridder : str, optional
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default), ``"w_projection"`` or
        ``"direct_fourier_transform"``, which uses neither ``gcf_xds`` nor
        ``image_params["fft_padding"]``. With the products of
        ``make_wide_field_products`` also ``"aw_projection"`` and
        ``"a_projection"``.
    to_stokes : bool, optional
        Whether the image gets Stokes planes, each correlation divided by its sum of
        weights. Only for a gridder with layers in w, all four correlations, and
        Measurement Sets with the same ones. The labels of ``img_xds`` do not change, and
        ``uv_to_image`` of the gridder must not follow. Default: ``False``.
    stokes_weights : numpy.ndarray, optional
        Multipliers of the correlations for ``to_stokes``, after division by the
        gridder normalization, shape ``(time, frequency, polarization)``. For sums
        of Taylor terms each multiplier is the sum of imaging weights.
    fft_backend : str, optional
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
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

    Returns
    -------
    return_df : pandas.DataFrame
        One-row timing frame with ``T_vis_mask`` and ``T_vis_grid``.
    """
    import numpy as np
    import pandas as pd

    from astroviper.processing_functions.imaging.residual_update.make_visibility_grid import (
        add_grid_single_field,
        delete_accumulated_grid,
        grid_processing_set,
    )
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        get_frequency_map,
    )

    if complex_dtype is None:
        complex_dtype = np.complex128
    delete_accumulated_grid(
        img_xds, gridder, image_data_group_out_name, uv_sampling=False
    )

    def add_grid(ps_xdt):
        add_grid_single_field(
            ps_xdt,
            gcf_xds,
            img_xds,
            ms_data_group_in_name=ms_data_group_in_name,
            image_data_group_in_name=image_data_group_out_name,
            image_data_group_out_name=image_data_group_out_name,
            image_data_group_out_modified=None,
            overwrite=True,
            frequency_map={
                name: get_frequency_map(img_xds, ms_xdt)
                for name, ms_xdt in ps_xdt.items()
            },
            n_frequency_planes=img_xds.sizes["frequency"],
            fft_padding=image_params.get("fft_padding"),
            processing_function_threads=processing_function_threads,
            complex_dtype=complex_dtype,
            gridder=gridder,
            uv_sampling=False,
            to_stokes=to_stokes,
            stokes_weights=stokes_weights,
            fft_backend=fft_backend,
            kernels=kernels,
        )

    T_vis_mask, T_vis_grid = grid_processing_set(ps_xdt, add_grid)
    return pd.DataFrame({"T_vis_mask": [T_vis_mask], "T_vis_grid": [T_vis_grid]})


@shares_param_docs
def make_undeconvolved_image_continuum_single_field(
    ps_xdt,
    img_xds,
    image_params,
    gcf_xds,
    n_taylor_terms=None,
    reference_frequency=None,
    ms_data_group_in_name="corrected",
    image_data_group_out_name="residual",
    processing_function_threads=1,
    complex_dtype=None,
    *,
    fft_backend: str = "scipy",
    kernels: str | dict | None = None,
    input_checked: bool = False,
    gridder: str = "anti_alias",
):
    """Grid residual visibilities into MT-MFS residual Taylor uv grids.

    For Taylor order ``t``, the gridder accumulates visibility contributions
    weighted by

    ``((frequency - reference_frequency) / reference_frequency)**t``.

    The resulting variables are expected to have dimensions

    ``VISIBILITY(time, taylor_term, polarization, u, v)``

    and

    ``VISIBILITY_NORMALIZATION(time, taylor_term, polarization)``.

    A gridder that accumulates into the image itself (``"w_projection"``,
    ``"direct_fourier_transform"``) makes ``SKY_RESIDUAL(time, taylor_term,
    polarization, l, m)`` in place of ``VISIBILITY``, after deleting an
    existing residual image.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or mapping
        Processing Set partition containing visibilities and imaging weights.
    img_xds : xarray.Dataset
        Continuum image dataset updated with residual Taylor UV grids.
        Changed in place: the residual Taylor uv grids are accumulated in it.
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
    gcf_xds : xarray.Dataset
        The ``gcf_xds`` of the gridding kernel, from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
        or from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
        for a bare table of CASA's prolate spheroidal kernel of support 7.
    n_taylor_terms : int or None, optional
        Number of residual Taylor orders; defaults to ``image_params``.
    reference_frequency : float or None, optional
        Taylor reference frequency in Hz; defaults to ``image_params``.
    ms_data_group_in_name : str, optional
        Measurement Set data group registering residual visibilities and weights.
    image_data_group_out_name : str, optional
        Output image data-group name.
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
    complex_dtype : numpy.dtype or None, optional
        Complex dtype of the residual UV grids.

    fft_backend : str, optional
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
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
        ``"anti_alias"`` (the default), ``"w_projection"`` or
        ``"direct_fourier_transform"``, which uses neither ``gcf_xds`` nor
        ``image_params["fft_padding"]``.

    Returns
    -------
    return_df : pandas.DataFrame
        One-row timing dataframe for filtering and visibility gridding.
    """

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    import numpy as np
    import pandas as pd

    from astroviper.processing_functions.imaging.residual_update.make_visibility_grid import (
        add_taylor_grid_single_field,
        delete_accumulated_grid,
        grid_processing_set,
    )

    if complex_dtype is None:
        complex_dtype = np.complex128
    if n_taylor_terms is None:
        n_taylor_terms = image_params["n_taylor_terms"]
    if reference_frequency is None:
        reference_frequency = image_params["reference_frequency"]
    delete_accumulated_grid(
        img_xds, gridder, image_data_group_out_name, uv_sampling=False
    )

    def add_grid(ps_xdt):
        add_taylor_grid_single_field(
            ps_xdt,
            gcf_xds,
            img_xds,
            plane_dim="taylor_term",
            n_planes=int(n_taylor_terms),
            reference_frequency=float(reference_frequency),
            ms_data_group_in_name=ms_data_group_in_name,
            image_data_group_in_name=image_data_group_out_name,
            image_data_group_out_name=image_data_group_out_name,
            image_data_group_out_modified=None,
            overwrite=True,
            fft_padding=image_params.get("fft_padding"),
            processing_function_threads=processing_function_threads,
            complex_dtype=complex_dtype,
            gridder=gridder,
            uv_sampling=False,
            fft_backend=fft_backend,
            kernels=kernels,
        )

    T_vis_mask, T_vis_grid = grid_processing_set(ps_xdt, add_grid)
    return pd.DataFrame({"T_vis_mask": [T_vis_mask], "T_vis_grid": [T_vis_grid]})
