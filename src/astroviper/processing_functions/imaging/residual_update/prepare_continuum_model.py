"""The model from which a continuum map task predicts its visibilities."""

import copy

import numpy as np
import xarray as xr

from astroviper.processing_functions.imaging.utils.taylor_planes import (
    taylor_variable,
)
from astroviper.utils.param_docs import shares_param_docs


def apply_mvc_primary_beam_convention(
    model_cube,
    primary_beam_cube,
    effective_primary_beam,
):
    """Map a common-beam MVC model cube to the channel-beam convention.

    This applies ``M'_nu = M_nu * A_nu / Abar`` and sets pixels with a
    non-finite or non-positive effective primary beam to zero.

    Parameters
    ----------
    model_cube : xarray.DataArray
        Frequency-resolved MVC sky model in the common effective-beam
        convention. Changed in place to the channel-primary-beam convention.
    primary_beam_cube : xarray.DataArray
        Channel-dependent primary-beam power pattern ``A_nu``.
    effective_primary_beam : xarray.DataArray
        Imaging-weighted common primary beam ``Abar``.
    """

    required_cube_dims = ("time", "frequency", "polarization", "l", "m")
    required_beam_dims = ("time", "polarization", "l", "m")

    if model_cube.dims != required_cube_dims:
        raise ValueError(
            f"model_cube has dimensions {model_cube.dims}; expected "
            f"{required_cube_dims}."
        )
    if primary_beam_cube.dims != required_cube_dims:
        raise ValueError(
            "primary_beam_cube has dimensions "
            f"{primary_beam_cube.dims}; expected {required_cube_dims}."
        )
    if effective_primary_beam.dims != required_beam_dims:
        raise ValueError(
            "effective_primary_beam has dimensions "
            f"{effective_primary_beam.dims}; expected {required_beam_dims}."
        )

    if model_cube.shape != primary_beam_cube.shape:
        raise ValueError(
            "MVC model and channel primary beam have incompatible shapes: "
            f"{model_cube.shape} and {primary_beam_cube.shape}."
        )
    expected_effective_shape = (
        model_cube.sizes["time"],
        model_cube.sizes["polarization"],
        model_cube.sizes["l"],
        model_cube.sizes["m"],
    )
    if effective_primary_beam.shape != expected_effective_shape:
        raise ValueError(
            "MVC model and effective primary beam have incompatible shapes: "
            f"{model_cube.shape} and {effective_primary_beam.shape}."
        )

    # The Taylor model is in Stokes coordinates while the cached scalar PB is
    # still labelled with the instrumental correlations.  The airy-disk PB is
    # identical plane-by-plane, so validate every physical coordinate except
    # the polarization labels and apply it positionally.
    for coordinate in ("time", "frequency", "l", "m"):
        if not np.array_equal(
            model_cube.coords[coordinate].values,
            primary_beam_cube.coords[coordinate].values,
        ):
            raise ValueError(
                f"MVC model and channel primary beam {coordinate} coordinates "
                "are not aligned."
            )
    for coordinate in ("time", "l", "m"):
        if not np.array_equal(
            model_cube.coords[coordinate].values,
            effective_primary_beam.coords[coordinate].values,
        ):
            raise ValueError(
                f"MVC model and effective primary beam {coordinate} coordinates "
                "are not aligned."
            )

    effective_pb = effective_primary_beam.values
    valid_effective_pb = np.isfinite(effective_pb) & (effective_pb > 0.0)
    for channel in range(model_cube.sizes["frequency"]):
        plane = model_cube.values[:, channel]
        plane *= primary_beam_cube.values[:, channel]
        np.divide(plane, effective_pb, out=plane, where=valid_effective_pb)
        plane[~valid_effective_pb] = 0.0
    model_cube.attrs["primary_beam_convention"] = "channel_pb_over_effective_pb"


def _taylor_model_cube(model_taylor, x_frequency):
    """The model of each channel, ``sum(model_t * x_frequency**t)``, in float64.

    The channels are evaluated one at a time into the cube, so that the products
    of all terms and channels are never held together.

    Parameters
    ----------
    model_taylor : xarray.DataArray
        Taylor terms of the model.
    x_frequency : numpy.ndarray
        ``(frequency - reference) / reference`` of each channel.

    Returns
    -------
    numpy.ndarray
        The model, ``(time, frequency, polarization, l, m)``.
    """
    terms = model_taylor.transpose(
        "time", "taylor_term", "polarization", "l", "m"
    ).values
    powers = x_frequency[:, None] ** np.arange(terms.shape[1])
    cube = np.zeros((terms.shape[0], x_frequency.size, *terms.shape[2:]))
    product = np.empty_like(cube[:, 0])
    for channel, channel_powers in enumerate(powers):
        for order, power in enumerate(channel_powers):
            np.multiply(terms[:, order], power, out=product)
            cube[:, channel] += product
    return cube


@shares_param_docs
def prepare_model_uv_mvc_single_field(
    model_xds,
    primary_beam_xds,
    frequency_values,
    image_params,
    instrument_polarization_basis="linear",
    single_precision_image=True,
    processing_function_threads=1,
    fft_backend="scipy",
    image_data_group_in_name="model",
    image_data_group_out_name="model",
    gridding_kernel_params=None,
    gridder="anti_alias",
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """Construct a local MVC model UV cube in the channel-PB convention.

    The Taylor model uses the common effective primary-beam convention.  Before
    prediction this function evaluates the Taylor polynomial at each channel and
    applies ``A_nu / Abar``, matching CASA's MVC imaging-cycle convention.

    Parameters
    ----------
    model_xds : xarray.Dataset
        Taylor-coefficient sky model and effective primary beam.
    primary_beam_xds : xarray.Dataset
        Channel-dependent primary-beam cube for this frequency partition.
    frequency_values : array-like
        Channel frequencies in Hz at which to evaluate the Taylor model.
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
    instrument_polarization_basis : {"linear", "circular"}, optional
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
    image_data_group_in_name : str, optional
        Key in the image's ``data_groups`` whose ``"sky"`` (and, optionally,
        ``"mask"``) roles name the input data variables.  Datasets without
        data groups fall back to the conventional ``"SKY"`` variable.
    image_data_group_out_name : str, optional
        Output data-group name for the channelized model grid.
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
    xarray.Dataset
        Frequency-resolved apparent model and its Fourier-domain grid.
    """

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.utils.data_group_tools import modify_data_groups_xds

    frequency_values = np.asarray(
        frequency_values,
        dtype=np.float64,
    )

    reference_frequency = float(image_params["reference_frequency"])
    n_taylor_terms = int(image_params["n_taylor_terms"])

    model_name = model_xds.attrs["data_groups"][image_data_group_in_name]["sky"]

    model_taylor = model_xds[model_name].isel(taylor_term=slice(0, n_taylor_terms))

    x = taylor_variable(frequency_values, reference_frequency)

    model_cube = xr.DataArray(
        _taylor_model_cube(model_taylor, x),
        dims=("time", "frequency", "polarization", "l", "m"),
        coords={
            "frequency": frequency_values,
            **{
                name: model_taylor.coords[name]
                for name in ("time", "polarization", "l", "m")
            },
        },
    )

    pb_name = primary_beam_xds.attrs.get(
        "primary_beam_name",
        "PRIMARY_BEAM",
    )
    primary_beam = primary_beam_xds[pb_name]

    if primary_beam.sizes["frequency"] != len(frequency_values):
        raise ValueError(
            "The cached MVC PB cube does not match the local model frequency axis."
        )

    primary_beam = primary_beam.transpose(
        "time",
        "frequency",
        "polarization",
        "l",
        "m",
    )

    if model_cube.shape != primary_beam.shape:
        raise ValueError(
            "The reconstructed MVC model cube and cached primary "
            "beam have incompatible shapes: "
            f"model={model_cube.shape}, PB={primary_beam.shape}."
        )

    if "PRIMARY_BEAM" not in model_xds:
        raise KeyError(
            "MVC model prediction requires the effective PRIMARY_BEAM carried "
            "with the Taylor model."
        )

    effective_primary_beam = model_xds["PRIMARY_BEAM"]
    if "frequency" not in effective_primary_beam.dims:
        raise ValueError("MVC effective PRIMARY_BEAM must contain frequency.")
    if effective_primary_beam.sizes["frequency"] != 1:
        raise ValueError("MVC effective PRIMARY_BEAM must have one frequency plane.")

    effective_primary_beam = effective_primary_beam.isel(
        frequency=0,
        drop=True,
    ).transpose("time", "polarization", "l", "m")

    apply_mvc_primary_beam_convention(
        model_cube,
        primary_beam,
        effective_primary_beam,
    )

    mvc_xds = model_xds.drop_vars(
        list(model_xds.data_vars),
        errors="ignore",
    ).copy(deep=False)
    # Xarray's shallow dataset operations also share the nested attrs mapping.
    # Isolate it before registering the temporary MVC sky and visibility roles.
    mvc_xds.attrs = copy.deepcopy(model_xds.attrs)

    if "taylor_term" in mvc_xds.dims:
        mvc_xds = mvc_xds.drop_dims(
            "taylor_term",
            errors="ignore",
        )

    mvc_xds = mvc_xds.assign_coords(frequency=frequency_values)

    mvc_xds["SKY_MODEL_MVC"] = model_cube

    modify_data_groups_xds(
        mvc_xds,
        data_group_out_name=image_data_group_out_name,
        data_group_out={
            "sky": "SKY_MODEL_MVC",
        },
        description=(
            "MVC model converted from the common effective-beam convention "
            "to the channel-dependent primary-beam convention."
        ),
    )

    complex_dtype = np.complex64 if single_precision_image else np.complex128

    GRIDDERS[gridder].image_to_uv(
        mvc_xds,
        image_params=image_params,
        plane_dim="frequency",
        image_data_group_in_name=image_data_group_out_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_group_out_modified={
            "visibility": "VISIBILITY_MODEL",
        },
        overwrite=True,
        image_data_variables_keep=None,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        data_variables_to_process=None,
        complex_dtype=complex_dtype,
        gcf_xds=GRIDDERS[gridder].make_gcf_xds(
            gridding_kernel_params, image_params.get("fft_padding")
        ),
        new_polarization_basis=instrument_polarization_basis,
        kernels=kernels,
    )

    # Reconstructed channel models must retain the original mapping boundaries.
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        calculate_frequency_boundaries,
        select_frequency_boundaries,
    )

    boundaries = primary_beam_xds.frequency.attrs.get("frequency_boundaries")
    if boundaries is None:
        boundaries = calculate_frequency_boundaries(
            image_params.get("frequency_coords", frequency_values)
        )
    mvc_xds.frequency.attrs["frequency_boundaries"] = select_frequency_boundaries(
        boundaries, frequency_values
    )

    return mvc_xds


@shares_param_docs
def prepare_model_uv_continuum_single_field(
    model_xds,
    image_params,
    instrument_polarization_basis="linear",
    single_precision_image=True,
    processing_function_threads=1,
    fft_backend="scipy",
    image_data_group_in_name="model",
    image_data_group_out_name="model",
    gridding_kernel_params=None,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
    gridder="anti_alias",
):
    """Prepare the Fourier-domain continuum model for the next imaging cycle.

    This function is called once after each continuum model update. It converts the
    updated image-domain continuum model from the Stokes basis into the
    instrumental correlation basis and Fourier-transforms every Taylor term to
    produce the corresponding model visibility grids.

    The resulting Fourier-domain model is shared by all frequency-chunk map
    workers during the subsequent imaging cycle. Each worker reconstructs the model
    visibilities at its local frequencies and degrids them directly, avoiding
    repeated polarization transformations and FFTs on every worker.

    Parameters
    ----------
    model_xds : xarray.Dataset
        Image-domain continuum model dataset. The data group selected by
        ``image_data_group_in_name`` must contain a ``sky`` variable with a
        ``taylor_term`` dimension.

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

    instrument_polarization_basis : {"linear", "circular"}, optional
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

    image_data_group_in_name : str, optional
        Key in the image's ``data_groups`` whose ``"sky"`` (and, optionally,
        ``"mask"``) roles name the input data variables.  Datasets without
        data groups fall back to the conventional ``"SKY"`` variable.
    image_data_group_out_name : str, optional
        Data group receiving the Fourier-domain model visibility grids (with
        a gridder that predicts from images, naming the Taylor model images).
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
    model_uv_xds : xarray.Dataset
        Continuum model dataset in the instrumental correlation basis containing
        the Fourier-domain Taylor coefficients (``VISIBILITY_MODEL``), indexed by
        ``taylor_term``. With a gridder that predicts from images
        (``"w_projection"``, ``"direct_fourier_transform"``) it holds the Taylor
        model images themselves (the ``sky`` variable, without an FFT).

    Notes
    -----
    This function performs the expensive polarization transformation and Fourier
    transform only once per imaging cycle. The resulting Fourier-domain model is
    reused by every distributed map task, substantially reducing the computational
    cost of continuum degridding.
    """

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
        transform_polarization_basis,
    )
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )

    if not isinstance(model_xds, xr.Dataset):
        raise TypeError(
            f"model_xds must be an xarray.Dataset; received {type(model_xds).__name__}."
        )

    n_taylor_terms = int(image_params.get("n_taylor_terms", 0))

    data_groups = model_xds.attrs.get("data_groups", {})

    if image_data_group_in_name not in data_groups:
        raise KeyError(
            f"Model data group {image_data_group_in_name!r} is not present in "
            "model_xds.attrs['data_groups']."
        )

    model_data_group = data_groups[image_data_group_in_name]
    model_sky_name = model_data_group.get("sky")

    if model_sky_name is None:
        raise KeyError(
            f"Model data group {image_data_group_in_name!r} does not define "
            "a 'sky' variable."
        )

    if model_sky_name not in model_xds:
        raise KeyError(
            f"Model sky variable {model_sky_name!r} is not present in model_xds."
        )

    model_sky = model_xds[model_sky_name]

    if "taylor_term" not in model_sky.dims:
        raise ValueError(
            f"Model sky variable {model_sky_name!r} must contain a "
            "'taylor_term' dimension."
        )

    if model_sky.sizes["taylor_term"] != n_taylor_terms:
        raise ValueError(
            "The number of model Taylor terms does not match "
            "image_params['n_taylor_terms']: "
            f"{model_sky.sizes['taylor_term']} != {n_taylor_terms}."
        )

    complex_dtype = np.complex64 if single_precision_image else np.complex128

    # The accumulated model must remain in Stokes basis for the next model
    # update and for final restoration.
    model_uv_xds = transform_polarization_basis(
        model_xds,
        new_polarization_basis=instrument_polarization_basis,
        overwrite=False,
    )

    # A gridder that predicts from images leaves the Taylor model images as
    # they are: no FFT, padding or kernel correction.
    GRIDDERS[gridder].image_to_uv(
        model_uv_xds,
        image_params=image_params,
        plane_dim="taylor_term",
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_group_out_modified={
            "visibility": "VISIBILITY_MODEL",
        },
        overwrite=True,
        # The accumulated image-domain model is returned separately. Keeping
        # it here would double the large state copied to each map task.
        image_data_variables_keep=[],
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        data_variables_to_process=None,
        complex_dtype=complex_dtype,
        gcf_xds=GRIDDERS[gridder].make_gcf_xds(
            gridding_kernel_params, image_params.get("fft_padding")
        ),
        new_polarization_basis=None,
        kernels=kernels,
    )

    output_data_groups = model_uv_xds.attrs.get("data_groups", {})

    if image_data_group_out_name not in output_data_groups:
        raise RuntimeError(
            "The model FFT removed or failed to create data group "
            f"{image_data_group_out_name!r}."
        )

    output_model_group = output_data_groups[image_data_group_out_name]
    model_visibility_name = output_model_group.get(GRIDDERS[gridder].degrid_role)

    if model_visibility_name is None:
        raise RuntimeError("image_to_uv did not register a model visibility variable.")

    if model_visibility_name not in model_uv_xds:
        raise RuntimeError(
            "image_to_uv registered model visibility "
            f"{model_visibility_name!r}, but that variable is absent."
        )

    model_visibility = model_uv_xds[model_visibility_name]

    if "taylor_term" not in model_visibility.dims:
        raise RuntimeError(
            f"Model visibility variable {model_visibility_name!r} must "
            "contain a 'taylor_term' dimension."
        )

    if model_visibility.sizes["taylor_term"] != n_taylor_terms:
        raise RuntimeError(
            "The Fourier-domain model has the wrong number of Taylor terms: "
            f"{model_visibility.sizes['taylor_term']} != {n_taylor_terms}."
        )

    model_visibility.attrs.update(
        {
            "description": (
                "Global continuum Taylor model in the correlation basis, as the "
                f"gridder {gridder!r} degrids it."
            ),
            "n_taylor_terms": n_taylor_terms,
            "instrument_polarization_basis": (instrument_polarization_basis),
        }
    )

    return model_uv_xds
