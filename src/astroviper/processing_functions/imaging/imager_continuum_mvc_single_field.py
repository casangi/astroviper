"""MVC continuum single-field imaging: model prediction, Taylor normal
equations, primary-beam fit and frequency-resolved gridding."""

import copy
import time

import numpy as np
import pandas as pd
import xarray as xr

from astroviper.processing_functions.imaging.imager_continuum_base import (
    ImagerContinuum,
)
from astroviper.utils.continuum_cache import (
    MVC_LOCAL_BEAM_ADDITIVE_VARIABLES,
    MVC_LOCAL_BEAM_STATIC_VARIABLES,
    MVC_OBSERVED_NORMALIZATION_CACHE,
    MVC_OBSERVED_VISIBILITY_CACHE,
)
from astroviper.utils.param_docs import shares_param_docs

###############################################################################
# Model prediction
###############################################################################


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
        convention.
    primary_beam_cube : xarray.DataArray
        Channel-dependent primary-beam power pattern ``A_nu``.
    effective_primary_beam : xarray.DataArray
        Imaging-weighted common primary beam ``Abar``.

    Returns
    -------
    xarray.DataArray
        Model cube transformed to the channel-primary-beam convention.
    """
    import numpy as np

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

    effective_pb_data = np.asarray(effective_primary_beam.data)[:, None, ...]
    valid_effective_pb = np.isfinite(effective_pb_data) & (effective_pb_data > 0.0)
    numerator = np.asarray(model_cube.data) * np.asarray(primary_beam_cube.data)
    corrected = np.zeros_like(numerator)
    np.divide(
        numerator,
        effective_pb_data,
        out=corrected,
        where=valid_effective_pb,
    )
    result = model_cube.copy(data=corrected)
    result.attrs = model_cube.attrs.copy()
    result.attrs["primary_beam_convention"] = "channel_pb_over_effective_pb"
    return result


@shares_param_docs
def prepare_model_uv_mvc_single_field(
    model_xds,
    primary_beam_xds,
    frequency_values,
    image_params,
    instrument_polarization_basis="linear",
    single_precision_image=True,
    processing_function_threads=1,
    fft_backend="pyfftw",
    image_data_group_in_name="model",
    image_data_group_out_name="model",
    gridding_kernel_params=None,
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

    import copy

    import numpy as np
    import xarray as xr

    from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
        transform_polarization_basis,
    )
    from astroviper.processing_functions.imaging.gridders.anti_alias.gridder_anti_alias import (
        GridderAntiAlias,
    )
    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        make_gridding_kernel,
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

    x = (frequency_values - reference_frequency) / reference_frequency

    basis = xr.DataArray(
        x[:, None] ** np.arange(n_taylor_terms)[None, :],
        dims=("frequency", "taylor_term"),
        coords={
            "frequency": frequency_values,
            "taylor_term": model_taylor.coords["taylor_term"],
        },
    )

    # Result:
    # (time, frequency, polarization, l, m)
    # Reconstruct the frequency-dependent image cube from the
    # image-domain Taylor model.
    model_cube = (model_taylor * basis).sum(dim="taylor_term")

    # Xarray appends the new frequency dimension after the existing
    # model dimensions. Restore the canonical image-cube ordering.
    model_cube = model_cube.transpose(
        "time",
        "frequency",
        "polarization",
        "l",
        "m",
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

    model_cube = apply_mvc_primary_beam_convention(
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

    mvc_xds["SKY_MODEL_MVC"] = xr.DataArray(
        model_cube.data,
        dims=(
            "time",
            "frequency",
            "polarization",
            "l",
            "m",
        ),
        coords={
            "time": model_cube.coords["time"],
            "frequency": frequency_values,
            "polarization": model_cube.coords["polarization"],
            "l": model_cube.coords["l"],
            "m": model_cube.coords["m"],
        },
    )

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

    mvc_xds = transform_polarization_basis(
        mvc_xds,
        new_polarization_basis=(instrument_polarization_basis),
        overwrite=True,
    )

    complex_dtype = np.complex64 if single_precision_image else np.complex128

    mvc_xds = GridderAntiAlias.image_to_uv(
        mvc_xds,
        image_params=image_params,
        plane_dim="frequency",
        image_data_group_in_name=image_data_group_out_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_group_out_modified={
            "visibility": "VISIBILITY_MODEL",
        },
        overwrite=True,
        image_data_variables_keep=["sky"],
        processing_function_threads=(processing_function_threads),
        fft_backend=fft_backend,
        data_variables_to_process=None,
        complex_dtype=complex_dtype,
        gcf_xds=make_gridding_kernel(
            gridding_kernel_params, image_params["fft_padding"]
        ),
        new_polarization_basis=None,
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


###############################################################################
# MVC Taylor contributions and normalization
###############################################################################


def make_mvc_taylor_normal_equation_contributions(
    residual_cube,
    psf_cube,
    primary_beam_cube,
    residual_normalization,
    psf_normalization,
    *,
    n_taylor_terms,
    reference_frequency,
    primary_beam_limit=0.2,
    mvc_model_update_approximation="local_beam_moments",
    include_local_beam_static=True,
    input_checked: bool = False,
):
    """Form additive MVC Taylor products for one map-task frequency chunk.

    The returned dataset has no frequency dimension and can therefore be
    combined by element-wise addition in the distributed reduce stage. The
    ``"channel_psf"`` approximation retains the frequency-dependent channel
    PSFs while approximating the channel-to-common-beam ratio as one. The
    ``"local_beam_moments"`` approximation instead retains local
    frequency-dependent squared-primary-beam moments and uses beam-free Taylor
    PSFs. Only globally coupled normalization and, for the local-beam-moment
    path, application of its spatial preconditioner remain for the append node.

    Parameters
    ----------
    residual_cube : xarray.DataArray
        Channel residual images with dimensions
        ``(time, frequency, polarization, l, m)``.
    psf_cube : xarray.DataArray or None
        Channel PSF images with the same dimensions as ``residual_cube``. Use
        ``None`` after the first imaging cycle.
    primary_beam_cube : xarray.DataArray
        Frequency-dependent primary beam with the same dimensions.
    residual_normalization : xarray.DataArray
        Per-channel residual sum of imaging weights with dimensions
        ``(time, frequency, polarization)``.
    psf_normalization : xarray.DataArray or None
        Per-channel PSF sum of imaging weights with dimensions
        ``(time, frequency, polarization)``. Required with ``psf_cube``.
    n_taylor_terms : int
        Number of sky-model Taylor coefficients.
    reference_frequency : float
        Taylor reference frequency in Hz.
    primary_beam_limit : float, default 0.2
        Primary-beam cutoff. For ``"channel_psf"``, channel beams at or below
        it do not contribute to residual, PSF, or effective-beam numerators.
        ``"local_beam_moments"`` retains every finite channel in its residual
        and Gram moments but uses the cutoff to determine local Taylor support.
        Final products are zero where the effective beam is at or below the
        cutoff.
    mvc_model_update_approximation : {"channel_psf", "local_beam_moments"}, default "local_beam_moments"
        MVC approximation used to construct the Taylor residuals and PSFs.
        ``"channel_psf"`` retains channel-dependent PSFs while approximating
        :math:`A_\\nu/A \\simeq 1`. ``"local_beam_moments"`` retains local
        frequency-dependent primary-beam moments through :math:`G` while
        approximating the channel PSFs by a common beam-free Taylor response.
    include_local_beam_static : bool, default True
        If true, calculate the squared-beam moments, beam-free spectral moments,
        and valid-channel count used by ``"local_beam_moments"``. These depend
        only on the fixed weights, frequencies, and primary beam, so distributed
        imaging enables them only in the first imaging cycle and caches the
        globally reduced results for later cycles.

    input_checked : bool, optional
        Skip shared configuration checks after validation by an upper layer.
        Existing data/product checks always run.

    Returns
    -------
    xarray.Dataset
        Additive residual Taylor numerators and residual-weight sum. The
        local-beam-moment path additionally contains squared-beam and beam-free
        spectral moments. When a PSF cube is supplied, also contains Taylor PSF
        numerators, the PSF weight sum, and the PSF-weighted primary-beam sum.

    Notes
    -----
    With ``x_nu = (nu - nu0) / nu0``, channel beams ``A_nu`` and common beam
    ``Abar = sum(w_nu * A_nu) / sum(w_nu)``, this implements

    ``R'_nu = Abar * R_nu / A_nu``,

    ``b_t = sum(w_nu * x_nu**t * A_nu * R'_nu) / (sum(w_nu) * Abar)``,

    and

    ``B_k = sum(w_nu * x_nu**k * A_nu * B_nu) / (sum(w_nu) * Abar)``.

    The first expression reduces exactly to the weighted residual moment
    ``sum(w_nu * x_nu**t * R_nu) / sum(w_nu)`` on channel-PB support. The
    ``"channel_psf"`` path evaluates this reduced expression directly.

    The ``"local_beam_moments"`` path accumulates
    ``u_t = sum(w_nu * x_nu**t * A_nu * R_nu)``
    and ``G_tq = sum(w_nu * x_nu**(t+q) * A_nu**2)``. Finalization returns
    ``Abar * C @ inv(G) @ u``, where
    ``C_tq = sum(w_nu * x_nu**(t+q)) / sum(w_nu)``, together with the beam-free
    Taylor PSFs ``sum(w_nu * x_nu**k * B_nu) / sum(w_nu)``.

    This factorization assumes that the primary beam is broad compared with
    the important PSF structure, so that
    ``B_nu * (A_nu * f) ~= A_nu * (B_nu * f)``, and that the normalized PSF
    response dominating the model update varies slowly with frequency.
    These assumptions are most appropriate for compact emission, including
    compact sources away from the pointing centre, because the local matrix
    ``G`` retains the frequency-dependent beam moments at each pixel. They are
    less reliable for diffuse emission, distant PSF sidelobes, strongly
    frequency-dependent PSFs, or poorly conditioned beam-weighted spectral
    coverage near the primary-beam cutoff.
    """

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_model_update,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)
        check_model_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    import numpy as np
    import xarray as xr

    required_cube_dims = ("time", "frequency", "polarization", "l", "m")
    required_normalization_dims = ("time", "frequency", "polarization")

    cubes = {
        "residual_cube": residual_cube,
        "primary_beam_cube": primary_beam_cube,
    }
    if psf_cube is not None:
        cubes["psf_cube"] = psf_cube
    for name, cube in cubes.items():
        if cube.dims != required_cube_dims:
            raise ValueError(
                f"{name} has dimensions {cube.dims}; expected {required_cube_dims}."
            )

    normalizations = {"residual_normalization": residual_normalization}
    if psf_cube is not None:
        normalizations["psf_normalization"] = psf_normalization
    for name, normalization in normalizations.items():
        if normalization.dims != required_normalization_dims:
            raise ValueError(
                f"{name} has dimensions {normalization.dims}; expected "
                f"{required_normalization_dims}."
            )

    try:
        xr.align(residual_cube, primary_beam_cube, join="exact", copy=False)
        xr.align(
            residual_normalization,
            residual_cube,
            join="exact",
            copy=False,
            exclude={"l", "m"},
        )
        if psf_cube is not None:
            xr.align(residual_cube, psf_cube, join="exact", copy=False)
            xr.align(
                psf_normalization,
                residual_cube,
                join="exact",
                copy=False,
                exclude={"l", "m"},
            )
    except ValueError as exc:
        raise ValueError(
            "MVC cubes and normalizations are not coordinate-aligned."
        ) from exc

    n_taylor_terms = int(n_taylor_terms)
    reference_frequency = float(reference_frequency)
    primary_beam_limit = float(primary_beam_limit)

    frequency = np.asarray(residual_cube.frequency.values, dtype=np.float64)
    if frequency.size == 0:
        raise ValueError("An MVC map contribution requires at least one channel.")

    x_frequency = xr.DataArray(
        (frequency - reference_frequency) / reference_frequency,
        dims=("frequency",),
        coords={"frequency": residual_cube.frequency},
    )

    # Accumulate weights in float64 for numerical stability, then return image
    # products at the precision requested by the input cube.
    output_dtype = (
        np.float32
        if all(
            np.dtype(cube.dtype).itemsize <= np.dtype(np.float32).itemsize
            for cube in cubes.values()
        )
        else np.float64
    )

    def _clean_weights(normalization):
        return xr.where(
            np.isfinite(normalization) & (normalization > 0.0),
            normalization.astype(np.float64),
            0.0,
        )

    residual_weight = _clean_weights(residual_normalization)
    residual_weight_sum = residual_weight.sum(dim="frequency")

    valid_channel_pb = np.isfinite(primary_beam_cube) & (
        primary_beam_cube > primary_beam_limit
    )
    # CASA clips each channel PB before forming the effective PB and the
    # residual/PSF Taylor numerators. Keep every channel weight in the scalar
    # denominator, including weights from clipped channels.
    finite_primary_beam = xr.where(valid_channel_pb, primary_beam_cube, 0.0)

    if mvc_model_update_approximation == "local_beam_moments":
        # Form the exact-gradient numerator u from A_nu R_nu.
        channel_primary_beam = xr.where(
            np.isfinite(primary_beam_cube), primary_beam_cube, 0.0
        )
        residual_for_taylor_sum = channel_primary_beam * residual_cube
    else:
        # Approximate A_nu / A as one while retaining the channel-dependent PSF.
        residual_for_taylor_sum = xr.where(
            valid_channel_pb,
            residual_cube,
            0.0,
        )

    residual_terms = []
    for order in range(n_taylor_terms):
        numerator = (
            residual_weight * x_frequency**order * residual_for_taylor_sum
        ).sum(dim="frequency")
        residual_terms.append(numerator)

    residual_numerator = xr.concat(
        residual_terms,
        dim=xr.IndexVariable("taylor_term", np.arange(n_taylor_terms, dtype=np.int64)),
    ).transpose("time", "taylor_term", "polarization", "l", "m")
    residual_numerator.attrs = {
        "description": (
            "Additive local-beam-moment MVC Taylor residual numerators."
            if mvc_model_update_approximation == "local_beam_moments"
            else "Additive channel-PSF MVC Taylor residual numerators."
        ),
        "continuum_mode": "mvc",
        "reference_frequency": reference_frequency,
        "n_taylor_terms": n_taylor_terms,
        "primary_beam_limit": primary_beam_limit,
        "primary_beam_convention": "casa_mvc_common_beam",
        "mvc_model_update_approximation": mvc_model_update_approximation,
    }

    contributions = xr.Dataset(
        {
            "MVC_RESIDUAL_TAYLOR_NUMERATOR": residual_numerator,
            "MVC_RESIDUAL_WEIGHT_SUM": residual_weight_sum,
        },
        attrs={
            "continuum_mode": "mvc",
            "n_taylor_terms": n_taylor_terms,
            "reference_frequency": reference_frequency,
            "primary_beam_limit": primary_beam_limit,
            "primary_beam_convention": "casa_mvc_common_beam",
            "mvc_model_update_approximation": mvc_model_update_approximation,
            "mvc_output_dtype": np.dtype(output_dtype).name,
        },
    )

    n_psf_taylor_terms = 2 * n_taylor_terms - 1
    if (
        mvc_model_update_approximation == "local_beam_moments"
        and include_local_beam_static
    ):
        psf_taylor_order = xr.IndexVariable(
            "psf_taylor_order", np.arange(n_psf_taylor_terms, dtype=np.int64)
        )
        contributions["MVC_RESIDUAL_BEAM_SQUARED_TAYLOR_SUM"] = xr.concat(
            [
                (residual_weight * x_frequency**order * channel_primary_beam**2).sum(
                    dim="frequency"
                )
                for order in range(n_psf_taylor_terms)
            ],
            dim=psf_taylor_order,
        ).transpose("time", "psf_taylor_order", "polarization", "l", "m")
        contributions["MVC_RESIDUAL_WEIGHT_TAYLOR_SUM"] = xr.concat(
            [
                (residual_weight * x_frequency**order).sum(dim="frequency")
                for order in range(n_psf_taylor_terms)
            ],
            dim=psf_taylor_order,
        ).transpose("time", "psf_taylor_order", "polarization")
        contributions["MVC_RESIDUAL_BEAM_CHANNEL_COUNT"] = (
            (valid_channel_pb & (residual_weight > 0.0))
            .sum(dim="frequency")
            .transpose("time", "polarization", "l", "m")
        )

    if psf_cube is not None:
        psf_weight = _clean_weights(psf_normalization)
        psf_weight_sum = psf_weight.sum(dim="frequency")

        finite_psf = xr.where(np.isfinite(psf_cube), psf_cube, 0.0)
        if mvc_model_update_approximation == "local_beam_moments":
            psf_terms = [
                (psf_weight * x_frequency**order * finite_psf).sum(dim="frequency")
                for order in range(n_psf_taylor_terms)
            ]
        else:
            psf_terms = [
                (
                    psf_weight * x_frequency**order * finite_primary_beam * finite_psf
                ).sum(dim="frequency")
                for order in range(n_psf_taylor_terms)
            ]
        psf_numerator = xr.concat(
            psf_terms,
            dim=xr.IndexVariable(
                "psf_taylor_order",
                np.arange(n_psf_taylor_terms, dtype=np.int64),
            ),
        ).transpose("time", "psf_taylor_order", "polarization", "l", "m")
        psf_numerator.attrs = {
            "description": (
                "Additive beam-free local-beam-moment MVC Taylor PSF numerators."
                if mvc_model_update_approximation == "local_beam_moments"
                else "Additive channel-PSF MVC Taylor PSF numerators."
            ),
            "continuum_mode": "mvc",
            "reference_frequency": reference_frequency,
            "n_taylor_terms": n_taylor_terms,
            "n_psf_taylor_terms": n_psf_taylor_terms,
            "primary_beam_limit": primary_beam_limit,
            "primary_beam_convention": "casa_mvc_common_beam",
            "mvc_model_update_approximation": mvc_model_update_approximation,
        }
        contributions["MVC_PSF_TAYLOR_NUMERATOR"] = psf_numerator
        contributions["MVC_PSF_WEIGHT_SUM"] = psf_weight_sum
        contributions["MVC_PRIMARY_BEAM_WEIGHTED_SUM"] = (
            (finite_primary_beam * psf_weight)
            .sum(dim="frequency")
            .transpose("time", "polarization", "l", "m")
        )
        contributions["MVC_PRIMARY_BEAM_TAYLOR_NUMERATOR"] = xr.concat(
            [
                (
                    psf_weight
                    * x_frequency**order
                    * xr.where(np.isfinite(primary_beam_cube), primary_beam_cube, 0.0)
                ).sum(dim="frequency")
                for order in range(n_taylor_terms)
            ],
            dim=xr.IndexVariable(
                "taylor_term",
                np.arange(n_taylor_terms, dtype=np.int64),
            ),
        ).transpose("time", "taylor_term", "polarization", "l", "m")
        contributions["MVC_PRIMARY_BEAM_FIT_WEIGHT_MOMENTS"] = xr.concat(
            [
                (psf_weight * x_frequency**order).sum(dim="frequency")
                for order in range(n_psf_taylor_terms)
            ],
            dim=xr.IndexVariable(
                "psf_taylor_order",
                np.arange(n_psf_taylor_terms, dtype=np.int64),
            ),
        ).transpose("time", "psf_taylor_order", "polarization")

    return contributions


def finalize_mvc_taylor_normal_equations(
    contributions,
    *,
    effective_primary_beam=None,
):
    """Normalize globally reduced MVC map contributions in the append node.

    For ``mvc_model_update_approximation="channel_psf"``, divide the reduced
    Taylor residual moments by the total residual weight and normalize the
    primary-beam-weighted channel PSFs by ``sum(w_nu) * Abar``. This implements
    the approximation ``A_nu / Abar ~= 1`` in the residual while retaining the
    channel-dependent PSFs.

    For ``"local_beam_moments"``, the map stage supplies the exact-gradient
    numerator

    ``u_t = sum(w_nu * x_nu**t * A_nu * R_nu)``,

    the pixel-local squared-beam matrix

    ``G_tq = sum(w_nu * x_nu**(t+q) * A_nu**2)``,

    and the beam-free spectral matrix

    ``C_tq = sum(w_nu * x_nu**(t+q)) / sum(w_nu)``.

    This function constructs the preconditioned right-hand side
    ``Abar * C @ inv(G) @ u`` and pairs it with the beam-free Taylor PSF
    matrix. The factorization assumes that the primary beam is broad compared
    with the important PSF structure and that the dominant normalized PSF
    response varies slowly with frequency. Pixels with insufficient channel
    support retain only a scalar Taylor-zero solution; pixels outside the
    effective-primary-beam support are set to zero.

    Parameters
    ----------
    contributions : xarray.Dataset
        Globally accumulated MVC residual, PSF, beam, and weight sums.
        Channel support may be supplied as additive integer counts or as the
        Boolean ``MVC_RESIDUAL_BEAM_SUPPORTED`` cache formed after global
        reduction for this fixed Taylor order.
    effective_primary_beam : xarray.DataArray or None, optional
        Previously calculated common primary beam. When omitted, calculate it
        from the supplied PSF-weighted beam sums.

    Returns
    -------
    residual_taylor : xarray.DataArray
        Normalized MVC Taylor residual planes.
    psf_taylor : xarray.DataArray or None
        Normalized Taylor PSF/Hessian planes when PSF contributions are present.
    effective_primary_beam : xarray.DataArray
        Imaging-weighted common primary beam.
    """
    import numpy as np
    import xarray as xr

    residual_sum = contributions["MVC_RESIDUAL_WEIGHT_SUM"]
    if bool((residual_sum <= 0.0).any()):
        raise ValueError(
            "MVC residual normalization has an empty image plane: "
            f"values={np.asarray(residual_sum.values)!r}."
        )

    if effective_primary_beam is None:
        psf_sum = contributions["MVC_PSF_WEIGHT_SUM"]
        if bool((psf_sum <= 0.0).any()):
            raise ValueError("MVC PSF normalization has an empty image plane.")
        effective_primary_beam = (
            contributions["MVC_PRIMARY_BEAM_WEIGHTED_SUM"] / psf_sum
        ).transpose("time", "polarization", "l", "m")

    primary_beam_limit = float(contributions.attrs.get("primary_beam_limit", 0.2))
    valid_effective_pb = np.isfinite(effective_primary_beam) & (
        effective_primary_beam > primary_beam_limit
    )

    mvc_model_update_approximation = contributions.attrs.get(
        "mvc_model_update_approximation", "local_beam_moments"
    )
    if mvc_model_update_approximation == "local_beam_moments":
        # Apply the spatially varying preconditioner Abar C G^-1 to the
        # exact-gradient numerator u. Pixels with too few supported channels
        # retain only the scalar Taylor-zero solution.
        pixel_dims = ("time", "polarization", "l", "m")
        numerator = contributions["MVC_RESIDUAL_TAYLOR_NUMERATOR"].transpose(
            *pixel_dims, "taylor_term"
        )
        n_taylor_terms = numerator.sizes["taylor_term"]
        hankel = np.add.outer(np.arange(n_taylor_terms), np.arange(n_taylor_terms))
        beam_squared = (
            contributions["MVC_RESIDUAL_BEAM_SQUARED_TAYLOR_SUM"]
            .transpose(*pixel_dims, "psf_taylor_order")
            .values
        )
        supported = valid_effective_pb.transpose(*pixel_dims).values
        if "MVC_RESIDUAL_BEAM_SUPPORTED" in contributions:
            channel_support = contributions["MVC_RESIDUAL_BEAM_SUPPORTED"]
            if channel_support.dtype != np.bool_:
                raise TypeError("Cached MVC channel support must be Boolean.")
            if (
                channel_support.attrs.get("n_taylor_terms", n_taylor_terms)
                != n_taylor_terms
            ):
                raise ValueError(
                    "Cached MVC channel support uses a different Taylor order."
                )
        else:
            # Raw map/reduce contributions still carry additive integer counts.
            # Only the global append may replace them with this fixed-order mask.
            channel_support = (
                contributions["MVC_RESIDUAL_BEAM_CHANNEL_COUNT"] >= n_taylor_terms
            )
        determined = supported & channel_support.transpose(*pixel_dims).values
        gram = beam_squared[..., hankel]
        gram[~determined] = np.eye(n_taylor_terms)
        coefficients = np.linalg.solve(
            gram,
            np.where(determined[..., None], numerator.values, 0.0)[..., None],
        )[..., 0]
        flat = supported & ~determined & (beam_squared[..., 0] > 0.0)
        coefficients[flat, 0] = numerator.values[flat, 0] / beam_squared[flat, 0]
        spectral_moments = (
            (contributions["MVC_RESIDUAL_WEIGHT_TAYLOR_SUM"] / residual_sum)
            .transpose("time", "polarization", "psf_taylor_order")
            .values[..., hankel]
        )
        residual_taylor = xr.where(
            valid_effective_pb,
            effective_primary_beam
            * contributions["MVC_RESIDUAL_TAYLOR_NUMERATOR"].copy(
                data=np.einsum("tpij,tplmj->tiplm", spectral_moments, coefficients)
            ),
            0.0,
        )
        psf_taylor = None
        if "MVC_PSF_TAYLOR_NUMERATOR" in contributions:
            psf_taylor = (
                contributions["MVC_PSF_TAYLOR_NUMERATOR"]
                / contributions["MVC_PSF_WEIGHT_SUM"]
            )
    else:
        # CASA's R'_nu = Abar * R_nu / A_nu correction cancels the A_nu and
        # Abar factors introduced by its subsequent cube-to-Taylor residual sum.
        residual_taylor = xr.where(
            valid_effective_pb,
            contributions["MVC_RESIDUAL_TAYLOR_NUMERATOR"] / residual_sum,
            0.0,
        )

        psf_taylor = None
        if "MVC_PSF_TAYLOR_NUMERATOR" in contributions:
            psf_sum = contributions["MVC_PSF_WEIGHT_SUM"]
            psf_taylor = xr.where(
                valid_effective_pb,
                contributions["MVC_PSF_TAYLOR_NUMERATOR"]
                / (psf_sum * effective_primary_beam),
                0.0,
            )

    output_dtype = np.dtype(contributions.attrs.get("mvc_output_dtype", "float64"))
    residual_taylor = residual_taylor.astype(output_dtype, copy=False)
    effective_primary_beam = effective_primary_beam.astype(output_dtype, copy=False)
    if psf_taylor is not None:
        psf_taylor = psf_taylor.astype(output_dtype, copy=False)

    residual_taylor.attrs = {
        "description": "MVC Taylor residual normal-equation right-hand sides.",
        "continuum_mode": "mvc",
        "reference_frequency": contributions.attrs.get("reference_frequency"),
        "n_taylor_terms": contributions.attrs.get("n_taylor_terms"),
        "primary_beam_limit": primary_beam_limit,
        "mvc_model_update_approximation": contributions.attrs.get(
            "mvc_model_update_approximation", "local_beam_moments"
        ),
    }
    effective_primary_beam.attrs = {
        "description": "Imaging-weighted effective primary beam for MVC.",
        "continuum_mode": "mvc",
        "primary_beam_limit": primary_beam_limit,
        "mvc_model_update_approximation": contributions.attrs.get(
            "mvc_model_update_approximation", "local_beam_moments"
        ),
    }
    if psf_taylor is not None:
        psf_taylor.attrs = {
            "description": "MVC Taylor PSF/Hessian planes formed in map tasks.",
            "type": "point_spread_function",
            "continuum_mode": "mvc",
            "reference_frequency": contributions.attrs.get("reference_frequency"),
            "n_taylor_terms": contributions.attrs.get("n_taylor_terms"),
            "n_psf_taylor_terms": psf_taylor.sizes["psf_taylor_order"],
            "primary_beam_limit": primary_beam_limit,
            "mvc_model_update_approximation": contributions.attrs.get(
                "mvc_model_update_approximation", "local_beam_moments"
            ),
        }

    return residual_taylor, psf_taylor, effective_primary_beam


def _convert_mvc_cubes_to_taylor_normal_equations(
    residual_cube,
    psf_cube,
    primary_beam_cube,
    residual_normalization,
    psf_normalization,
    *,
    n_taylor_terms,
    reference_frequency,
    primary_beam_limit=0.2,
    mvc_model_update_approximation="local_beam_moments",
):
    """Convert complete MVC channel cubes into Taylor normal equations for tests.

    This private test oracle composes the map-contribution and append
    finalization helpers. Distributed imaging calls those two stages separately
    so channel cubes never enter the reduce stage.

    Parameters
    ----------
    residual_cube : xarray.DataArray
        Frequency-resolved residual image cube.
    psf_cube : xarray.DataArray
        Frequency-resolved PSF image cube.
    primary_beam_cube : xarray.DataArray
        Frequency-resolved primary-beam cube.
    residual_normalization : xarray.DataArray
        Per-channel residual normalization weights.
    psf_normalization : xarray.DataArray
        Per-channel PSF normalization weights.
    n_taylor_terms : int
        Number of sky-model Taylor coefficients.
    reference_frequency : float
        Taylor-expansion reference frequency in Hz.
    primary_beam_limit : float, optional
        Minimum common primary-beam response used by the Taylor solution.
    mvc_model_update_approximation : {"channel_psf", "local_beam_moments"}, optional
        MVC approximation used to construct the Taylor residuals and PSFs.

    Returns
    -------
    residual_taylor : xarray.DataArray
        Normalized MVC Taylor residual planes.
    psf_taylor : xarray.DataArray or None
        Normalized Taylor PSF/Hessian planes.
    effective_primary_beam : xarray.DataArray
        Imaging-weighted common primary beam.
    """
    if residual_cube.sizes.get("frequency", 0) < int(n_taylor_terms):
        raise ValueError(
            f"MVC requires at least n_taylor_terms={int(n_taylor_terms)} channels; received "
            f"{residual_cube.sizes.get('frequency', 0)}."
        )
    contributions = make_mvc_taylor_normal_equation_contributions(
        residual_cube,
        psf_cube,
        primary_beam_cube,
        residual_normalization,
        psf_normalization,
        n_taylor_terms=n_taylor_terms,
        reference_frequency=reference_frequency,
        primary_beam_limit=primary_beam_limit,
        mvc_model_update_approximation=mvc_model_update_approximation,
    )
    return finalize_mvc_taylor_normal_equations(contributions)


###############################################################################
# Primary-beam Taylor fitting
###############################################################################


def fit_mvc_primary_beam_taylor(contributions):
    """Fit the frequency-dependent MVC primary beam in the Taylor basis.

    Map tasks supply additive weighted PB projections and spectral weight
    moments.  Solving their globally reduced normal equations produces the PB
    polynomial without carrying a channel-sized image cube through reduce.
    This product is diagnostic only: MVC has already incorporated the channel
    PB in its common-beam normal equations, so it must not be applied again to
    the restored Taylor coefficients.

    Parameters
    ----------
    contributions : xarray.Dataset
        Globally reduced first-cycle MVC contributions.

    Returns
    -------
    xarray.DataArray
        ``PRIMARY_BEAM_TAYLOR`` with dimensions
        ``(time, taylor_term, polarization, l, m)``. Pixels whose fitted
        zeroth-order PB is not above the configured PB limit are NaN.
    """
    from astroviper.processing_functions.imaging.imager_continuum_base import (
        fit_primary_beam_taylor,
    )

    primary_beam_limit = float(contributions.attrs.get("primary_beam_limit", 0.2))
    result = fit_primary_beam_taylor(
        contributions,
        numerator_name="MVC_PRIMARY_BEAM_TAYLOR_NUMERATOR",
        moments_name="MVC_PRIMARY_BEAM_FIT_WEIGHT_MOMENTS",
        continuum_mode="mvc",
        primary_beam_limit=primary_beam_limit,
        usage="diagnostic_only_already_incorporated_by_mvc",
    )
    output_dtype = contributions.attrs.get("mvc_output_dtype")
    if output_dtype is not None:
        result = result.astype(output_dtype, copy=False)
    return result


###############################################################################
# Frequency-resolved gridding and residual images
###############################################################################


def add_visibility_grid_mvc_single_field(
    ms_xds: xr.Dataset,
    gcf_xds: xr.Dataset,
    img_xds: xr.Dataset,
    ms_data_group_in_name: str = "base",
    image_data_group_in_name: str = "residual",
    image_data_group_out_name: str = "residual",
    image_data_group_out_modified: dict | None = None,
    overwrite: bool = True,
    fft_padding: float = 1.2,
    processing_function_threads: int = 1,
    complex_dtype=None,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
) -> None:
    """Grid visibilities into a frequency-resolved MVC UV cube.

    MVC retains the frequency axis through gridding and image formation.
    Therefore, unlike direct MT-MFS gridding, this function applies no Taylor
    weights and does not collapse input channels onto Taylor UV planes. Channels use the shared cube nearest-channel mapping, including
    many-to-one assignments.

    The generated arrays have dimensions

    ``VISIBILITY(time, frequency, polarization, u, v)``

    and

    ``VISIBILITY_NORMALIZATION(time, frequency, polarization)``.

    Repeated calls accumulate contributions from multiple measurement sets into
    the existing output arrays. Each measurement-set child is mapped onto the output frequency axis.

    Parameters
    ----------
    ms_xds : xarray.Dataset
        Measurement-set dataset containing correlated visibility data, UVW
        coordinates, imaging weights, and a one-dimensional frequency
        coordinate.

    gcf_xds : xarray.Dataset
        The ``gcf_xds`` of the gridding kernel, from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
        or from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
        for a bare table of CASA's prolate spheroidal kernel of support 7;
        its table, support and oversampling go to the C++
        ``anti_alias_grid`` kernel.

    img_xds : xarray.Dataset
        Image dataset receiving the frequency-resolved MVC UV grids. Its
        ``frequency`` coordinate defines the output planes.

    ms_data_group_in_name : str, optional
        Measurement-set data group containing the logical roles
        ``"correlated_data"``, ``"uvw"``, and ``"weight_imaging"``.

    image_data_group_in_name : str, optional
        Existing image data group used as the input group.

    image_data_group_out_name : str, optional
        Image data group under which the MVC UV-grid products are registered.

    image_data_group_out_modified : dict, optional
        Output role-to-variable mapping. By default, the function writes
        ``VISIBILITY`` and ``VISIBILITY_NORMALIZATION``.

    overwrite : bool, optional
        Passed to the image data-group helper.

    fft_padding : float, optional
        FFT padding factor used to determine the UV-grid size.

    processing_function_threads : int, optional
        Number of threads supplied to the C++ gridder.

    complex_dtype : numpy dtype, optional
        Complex dtype used for the visibility grid. Defaults to
        ``numpy.complex128``.

    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    input_checked : bool, optional
        Skip shared configuration checks after validation by an upper layer.
        Existing data/product checks always run.

    Returns
    -------
    None
        The function modifies ``img_xds`` in place.

    Notes
    -----
    This function only performs the frequency-resolved gridding stage of MVC.
    The global workflow must subsequently

    1. inverse FFT each map task's frequency planes;
    2. apply channel-dependent PB correction and form Taylor contributions;
    3. reduce those contributions and normalize the global Taylor products.

    """

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(
            {
                **locals(),
                "continuum_mode": "mvc",
                "image_params": {"time_coords": img_xds.time.values}
                if "time" in img_xds.coords
                else {},
            },
            mode=CONTINUUM_SINGLE_FIELD,
        )

    from astroviper.processing_functions.imaging.gridders.anti_alias.gridder_anti_alias import (
        GridderAntiAlias,
    )
    from astroviper.processing_functions.imaging.residual_update.make_visibility_grid import (
        add_grid_single_field,
    )
    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        get_frequency_map,
    )
    from astroviper.utils.data_group_tools import create_data_groups_in_and_out

    if image_data_group_out_modified is None:
        image_data_group_out_modified = dict(GridderAntiAlias.grid_roles)

    # ------------------------------------------------------------------
    # Resolve input and output data groups.
    # ------------------------------------------------------------------
    data_groups = ms_xds.attrs.get("data_groups", {})

    if ms_data_group_in_name not in data_groups:
        raise KeyError(
            f"Measurement-set data group {ms_data_group_in_name!r} is missing."
        )

    ms_data_group_in = data_groups[ms_data_group_in_name]

    required_roles = (
        "correlated_data",
        "uvw",
        "weight_imaging",
    )

    missing_roles = [role for role in required_roles if role not in ms_data_group_in]

    if missing_roles:
        raise KeyError(
            f"Measurement-set data group "
            f"{ms_data_group_in_name!r} is missing roles "
            f"{missing_roles}."
        )

    for role in required_roles:
        variable_name = ms_data_group_in[role]

        if variable_name not in ms_xds:
            raise KeyError(
                f"Measurement-set data group role {role!r} "
                f"registers variable {variable_name!r}, but that "
                "variable is absent."
            )

    output_mapping = copy.deepcopy(image_data_group_out_modified)

    _, image_data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified=output_mapping,
        overwrite=overwrite,
    )

    visibility_name = image_data_group_out["visibility"]
    normalization_name = image_data_group_out["visibility_normalization"]

    # ------------------------------------------------------------------
    # Validate visibility-domain arrays.
    # ------------------------------------------------------------------
    visibility_data = ms_xds[ms_data_group_in["correlated_data"]]
    weight_imaging = ms_xds[ms_data_group_in["weight_imaging"]]

    if weight_imaging.ndim != 4:
        raise ValueError(
            "The imaging-weight array must have dimensions "
            "(time, baseline, frequency, polarization); "
            f"received shape {weight_imaging.shape}."
        )

    if visibility_data.shape != weight_imaging.shape:
        raise ValueError(
            "The correlated-data and imaging-weight arrays must "
            "have identical shapes; received "
            f"{visibility_data.shape} and "
            f"{weight_imaging.shape}."
        )

    n_chan = weight_imaging.shape[2]
    n_pol = weight_imaging.shape[3]

    if "frequency" not in ms_xds.coords:
        raise KeyError(
            "The measurement-set dataset does not contain a frequency coordinate."
        )

    frequency_coord = np.asarray(
        ms_xds.coords["frequency"].values,
        dtype=np.float64,
    )

    if frequency_coord.ndim != 1:
        raise ValueError(
            "The measurement-set frequency coordinate must be "
            "one-dimensional; received shape "
            f"{frequency_coord.shape}."
        )

    if frequency_coord.size != n_chan:
        raise ValueError(
            "The measurement-set frequency coordinate length "
            "does not match the visibility channel axis: "
            f"{frequency_coord.size} != {n_chan}."
        )

    if not np.all(np.isfinite(frequency_coord)):
        raise ValueError(
            "The measurement-set frequency coordinate contains non-finite values."
        )

    if "frequency" not in img_xds.coords:
        raise KeyError("The MVC image dataset must contain a frequency coordinate.")

    image_frequency_coord = np.asarray(
        img_xds.coords["frequency"].values,
        dtype=np.float64,
    )

    if image_frequency_coord.ndim != 1:
        raise ValueError(
            "The image frequency coordinate must be "
            "one-dimensional; received shape "
            f"{image_frequency_coord.shape}."
        )

    # Refuses unmappable channels before the axis checks.
    frequency_map = get_frequency_map(img_xds, ms_xds)
    n_image_chan = image_frequency_coord.size

    if "polarization" not in img_xds.coords:
        raise KeyError("The MVC image dataset must contain a polarization coordinate.")

    if img_xds.sizes["polarization"] != n_pol:
        raise ValueError(
            "The image and visibility polarization axes have "
            "different lengths: "
            f"{img_xds.sizes['polarization']} != {n_pol}."
        )

    if "time" not in img_xds.coords:
        raise KeyError("The MVC image dataset must contain a time coordinate.")

    # ------------------------------------------------------------------
    # Image time plane.
    # ------------------------------------------------------------------
    n_image_time = 1

    if img_xds.sizes["time"] != n_image_time:
        raise ValueError(
            "The current single-field MVC gridder expects exactly "
            "one image time plane; received "
            f"{img_xds.sizes['time']}."
        )

    # ------------------------------------------------------------------
    # Determine UV-grid geometry.
    # ------------------------------------------------------------------
    n_uv = padded_grid_size(
        [
            img_xds.sizes["l"],
            img_xds.sizes["m"],
        ],
        fft_padding,
    )

    expected_grid_shape = (
        n_image_time,
        n_image_chan,
        n_pol,
        n_uv[0],
        n_uv[1],
    )

    expected_normalization_shape = (
        n_image_time,
        n_image_chan,
        n_pol,
    )

    # ------------------------------------------------------------------
    # Validate existing output arrays.
    # ------------------------------------------------------------------
    if visibility_name in img_xds:
        if normalization_name not in img_xds:
            raise KeyError(
                f"{visibility_name!r} exists, but corresponding "
                f"normalization variable "
                f"{normalization_name!r} is missing."
            )

        if img_xds[visibility_name].shape != expected_grid_shape:
            raise ValueError(
                f"Existing {visibility_name!r} has shape "
                f"{img_xds[visibility_name].shape}; expected "
                f"{expected_grid_shape}."
            )

        if img_xds[normalization_name].shape != expected_normalization_shape:
            raise ValueError(
                f"Existing {normalization_name!r} has shape "
                f"{img_xds[normalization_name].shape}; expected "
                f"{expected_normalization_shape}."
            )

        if img_xds[visibility_name].dims != (
            "time",
            "frequency",
            "polarization",
            "u",
            "v",
        ):
            raise ValueError(
                f"Existing {visibility_name!r} has dimensions "
                f"{img_xds[visibility_name].dims}; expected "
                "(time, frequency, polarization, u, v)."
            )

        if img_xds[normalization_name].dims != (
            "time",
            "frequency",
            "polarization",
        ):
            raise ValueError(
                f"Existing {normalization_name!r} has dimensions "
                f"{img_xds[normalization_name].dims}; expected "
                "(time, frequency, polarization)."
            )

    # ------------------------------------------------------------------
    # Grid directly into the output frequency cube.
    # ------------------------------------------------------------------
    # Keep coordinate metadata (especially the unpartitioned frequency
    # axis) when the first child allocates outputs for later children.
    visibility_coords = {
        "time": img_xds.coords["time"],
        "frequency": img_xds.coords["frequency"],
        "polarization": img_xds.coords["polarization"],
    }

    if "u" in img_xds.coords:
        visibility_coords["u"] = img_xds.coords["u"]

    if "v" in img_xds.coords:
        visibility_coords["v"] = img_xds.coords["v"]

    add_grid_single_field(
        ms_xds,
        gcf_xds,
        img_xds,
        ms_data_group_in_name=ms_data_group_in_name,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_group_out_modified=image_data_group_out_modified,
        overwrite=overwrite,
        frequency_map=frequency_map,
        n_frequency_planes=n_image_chan,
        fft_padding=fft_padding,
        processing_function_threads=processing_function_threads,
        complex_dtype=complex_dtype,
        gridder="anti_alias",
        uv_sampling=False,
        description=(
            "Added frequency-resolved MVC visibility grids "
            "with add_visibility_grid_mvc_single_field."
        ),
        coords=visibility_coords,
        kernels=kernels,
    )

    # ------------------------------------------------------------------
    # Record output semantics.
    # ------------------------------------------------------------------
    img_xds[visibility_name].attrs.update(
        {
            "description": ("Frequency-resolved MVC visibility UV grids."),
            "continuum_mode": "mvc",
            "channel_mapping": "nearest",
            "n_frequency_planes": n_image_chan,
        }
    )

    img_xds[normalization_name].attrs.update(
        {
            "description": ("Per-frequency MVC visibility-grid normalization sums."),
            "continuum_mode": "mvc",
            "channel_mapping": "nearest",
            "n_frequency_planes": n_image_chan,
        }
    )


@shares_param_docs
def make_undeconvolved_image_mvc_single_field(
    ps_xdt,
    img_xds,
    image_params,
    gcf_xds,
    ms_data_group_in_name="corrected",
    image_data_group_out_name="residual",
    processing_function_threads=1,
    complex_dtype=None,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """Grid residual visibilities into a frequency-resolved MVC UV cube.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or mapping
        Processing Set partition containing visibilities and imaging weights.
    img_xds : xarray.Dataset
        MVC image dataset updated with channelized residual UV grids.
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
    gcf_xds : xarray.Dataset
        The ``gcf_xds`` of the gridding kernel, from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
        or from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
        for a bare table of CASA's prolate spheroidal kernel of support 7.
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
        Complex dtype of the channelized residual UV grids.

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
    img_xds : xarray.Dataset
        Image dataset containing the accumulated MVC residual UV cube.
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

    from astroviper.processing_functions.imaging.gridders.anti_alias.gridder_anti_alias import (
        GridderAntiAlias,
    )
    from astroviper.processing_functions.imaging.utils import drop_auto_correlations

    if complex_dtype is None:
        complex_dtype = np.complex128

    T_vis_mask = 0.0
    T_vis_grid = 0.0

    for _, ms_xdt in ps_xdt.items():
        start = time.time()
        drop_auto_correlations(ms_xdt)
        T_vis_mask += time.time() - start

        start = time.time()
        add_visibility_grid_mvc_single_field(
            ms_xdt,
            gcf_xds,
            img_xds,
            ms_data_group_in_name=ms_data_group_in_name,
            image_data_group_in_name=image_data_group_out_name,
            image_data_group_out_name=image_data_group_out_name,
            image_data_group_out_modified=dict(GridderAntiAlias.grid_roles),
            overwrite=True,
            fft_padding=image_params["fft_padding"],
            processing_function_threads=(processing_function_threads),
            complex_dtype=complex_dtype,
            input_checked=True,
            kernels=kernels,
        )
        T_vis_grid += time.time() - start

    return_df = pd.DataFrame(
        {
            "T_vis_mask": [T_vis_mask],
            "T_vis_grid": [T_vis_grid],
        }
    )

    return img_xds, return_df


###############################################################################
# The imager
###############################################################################


@shares_param_docs
def make_point_spread_function_mvc_single_field(
    ps_xdt,
    img_xds,
    image_params,
    ms_data_group_in_name="base",
    image_data_group_in_name="residual",
    image_data_group_out_name="residual",
    gridding_kernel_params=None,
    processing_function_threads=1,
    complex_dtype=None,
    input_checked: bool = False,
    *,
    kernels: str | dict | None = None,
):
    """Grid a frequency-resolved PSF cube for an MVC map partition.

    Unlike direct MFS, MVC does not apply Taylor weights during gridding.  Channels use the shared cube nearest-channel policy. Map tasks subsequently
    FFT these planes and form ``2*n_taylor_terms-1`` Taylor Hessian contributions;
    reduction combines the contributions before global normalization.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or mapping
        Processing Set partition containing prepared imaging weights.
    img_xds : xarray.Dataset
        Frequency-resolved MVC image dataset updated with UV-sampling grids.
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
    ms_data_group_in_name : str, optional
        Measurement Set data group registering the imaging weights.
    image_data_group_in_name : str, optional
        Key in the image's ``data_groups`` whose ``"sky"`` (and, optionally,
        ``"mask"``) roles name the input data variables.  Datasets without
        data groups fall back to the conventional ``"SKY"`` variable.
    image_data_group_out_name : str, optional
        Output image data-group name.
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
        Complex dtype of the UV-sampling grids.

    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.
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

    Returns
    -------
    img_xds : xarray.Dataset
        Dataset containing frequency-resolved ``UV_SAMPLING`` and
        ``UV_SAMPLING_NORMALIZATION`` arrays.
    return_df : pandas.DataFrame
        One-row timing dataframe for kernel creation, visibility filtering, and
        UV-sampling gridding.
    """
    from astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function import (
        add_uv_sampling_grid_single_field,
    )

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    from astroviper.processing_functions.imaging.gridders.anti_alias.gridder_anti_alias import (
        GridderAntiAlias,
    )
    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        make_gridding_kernel,
    )
    from astroviper.processing_functions.imaging.utils import drop_auto_correlations
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        get_frequency_map,
    )

    # Validate the shared cube nearest-channel policy before gridding.
    for ms_xdt in ps_xdt.values():
        get_frequency_map(img_xds, ms_xdt)

    if complex_dtype is None:
        complex_dtype = np.complex128

    start = time.time()
    cgk_1D = make_gridding_kernel(gridding_kernel_params, image_params["fft_padding"])
    T_gcf = time.time() - start

    T_vis_mask = 0.0
    T_uv_sampling_grid = 0.0

    for _, ms_xdt in ps_xdt.items():
        start = time.time()
        drop_auto_correlations(ms_xdt)
        T_vis_mask += time.time() - start

        start = time.time()
        add_uv_sampling_grid_single_field(
            ms_xdt,
            cgk_1D,
            img_xds,
            ms_data_group_in_name=ms_data_group_in_name,
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_out_name,
            image_data_group_out_modified=dict(GridderAntiAlias.grid_uv_sampling_roles),
            overwrite=True,
            fft_padding=image_params["fft_padding"],
            processing_function_threads=processing_function_threads,
            complex_dtype=complex_dtype,
            frequency_map=get_frequency_map(img_xds, ms_xdt),
            n_frequency_planes=img_xds.sizes["frequency"],
            kernels=kernels,
        )
        T_uv_sampling_grid += time.time() - start

    return_df = pd.DataFrame(
        {
            "T_gcf": [T_gcf],
            "T_vis_mask": [T_vis_mask],
            "T_uv_sampling_grid": [T_uv_sampling_grid],
        }
    )

    return img_xds, return_df


def _restore_mvc_primary_beam_corrected(
    img_xds,
    prepared,
    image_data_group_in_residual_name,
    primary_beam_limit,
    primary_beam_key,
    restoration_output,
    restoring_beam,
    *,
    processing_function_threads,
    fft_backend,
):
    """The primary-beam corrected restore of MVC: the Taylor terms restored
    and divided by the common primary beam.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The image restored, which holds the common primary beam.
    prepared : dict
        The arrays of
        :func:`~astroviper.processing_functions.imaging.imaging_conclude.restore.prepare_continuum_restoration`.
    image_data_group_in_residual_name : str
        The data group of the residual, which names the primary beam.
    primary_beam_limit : float
        The primary-beam level below which the division gives no value.
    primary_beam_key : str
        The data-group role of the primary beam.
    restoration_output : {"primary_beam_corrected", "both"}
        The restored images; with ``"both"`` also the apparent one.
    restoring_beam : sequence of float or None
        The target beam, or ``None``.
    processing_function_threads : int
        Threads of the restore's FFTs.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library of the restore.

    Returns
    -------
    products : dict of str to numpy.ndarray
        ``"primary_beam_corrected"`` and, with ``"both"``, ``"apparent"``.
    array_timing : dict
        The seconds of each product.
    corrected_spectral_residual : xarray.DataArray
        The corrected residual, in the order of the residual to restore.
    correction_primary_beam : xarray.DataArray
        The common primary beam of every Taylor term, in the order
        ``image_dims``.
    """
    image_dims = prepared["image_dims"]
    residual_ordered = prepared["residual_ordered"]
    model_ordered = prepared["model_ordered"]
    taylor_coord = prepared["taylor_coord"]
    beam_taylor = prepared["beam_taylor"]
    pixel_size = prepared["pixel_size"]
    restoration_residual_da = prepared["restoration_residual_da"]
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        repeat_for_taylor,
        resolve_restoration_product,
        restore_taylor_terms,
    )

    primary_beam_name = resolve_restoration_product(
        img_xds, image_data_group_in_residual_name, primary_beam_key
    )
    primary_beam_plane = img_xds[primary_beam_name]
    for plane_dimension in ("frequency", "taylor_term"):
        if plane_dimension in primary_beam_plane.dims:
            if primary_beam_plane.sizes[plane_dimension] != 1:
                raise ValueError(
                    "MVC restoration requires one common primary-beam "
                    f"plane along {plane_dimension!r}."
                )
            primary_beam_plane = primary_beam_plane.isel(
                {plane_dimension: 0}, drop=True
            )
    common_primary_beam_taylor = repeat_for_taylor(
        primary_beam_plane, taylor_coord
    ).transpose(*image_dims)

    products, array_timing = restore_taylor_terms(
        residual_ordered,
        model_ordered,
        beam_taylor,
        pixel_size,
        processing_function_threads=processing_function_threads,
        primary_beam=common_primary_beam_taylor,
        primary_beam_limit=primary_beam_limit,
        restoration_output=restoration_output,
        restoring_beam=restoring_beam,
        fft_backend=fft_backend,
    )
    primary_beam_inside = (
        np.isfinite(common_primary_beam_taylor)
        & (common_primary_beam_taylor > 0.0)
        & (common_primary_beam_taylor >= primary_beam_limit)
    )
    spectral_residual_da = (
        (residual_ordered / common_primary_beam_taylor)
        .where(primary_beam_inside)
        .transpose(*restoration_residual_da.dims)
    )
    return products, array_timing, spectral_residual_da, common_primary_beam_taylor


class ImagerContinuumMvcSingleField(ImagerContinuum):
    """Single-field continuum imaging by MVC; its methods follow the contracts of :class:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum`."""

    name = "continuum_mvc_single_field"
    field_layout = "single_field"
    continuum_mode = "mvc"
    map_task_model = "model_xds"
    drops_frequency_variables = True
    static_variables = ()
    model_state_variables = ("SKY_MODEL", "PRIMARY_BEAM")
    approximate_hessian = True
    caches = (
        ("wideband_primary_beam", "wideband_primary_beam_memory_mode"),
        ("mvc_visibility_grid", "visibility_memory_mode"),
    )

    @staticmethod
    def imaging_setup(
        ps_xdt,
        img_xds,
        image_params,
        imaging_weights_params,
        processing_set_data_group_name="corrected",
        single_precision_image=True,
        processing_function_threads=1,
        fft_backend="pyfftw",
        image_data_variables_keep=None,
        image_data_group_out_name="residual",
        make_primary_beam_taylor=True,
        gridding_kernel_params=None,
        *,
        kernels: str | dict | None = None,
        input_checked: bool = False,
        gridder="anti_alias",
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.imaging_setup`: the channel PSFs and the channel primary beams."""
        if not input_checked:
            from astroviper.processing_functions.imaging.config_check import (
                CONTINUUM_SINGLE_FIELD,
                check_residual_update,
            )

            check_residual_update(
                {
                    **locals(),
                    "continuum_mode": ImagerContinuumMvcSingleField.continuum_mode,
                },
                mode=CONTINUUM_SINGLE_FIELD,
            )

        from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
            continuum_setup_timing,
            prepare_continuum_setup,
        )
        from astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam import (
            make_continuum_primary_beam_single_field,
        )

        if single_precision_image:
            float_dtype = np.float32
            complex_dtype = np.complex64
        else:
            float_dtype = np.float64
            complex_dtype = np.complex128

        n_taylor_terms = image_params["n_taylor_terms"]
        reference_frequency = image_params["reference_frequency"]

        img_xds, T_weights, weights_were_calculated = prepare_continuum_setup(
            ps_xdt,
            img_xds,
            imaging_weights_params,
            ImagerContinuumMvcSingleField.continuum_mode,
            n_taylor_terms,
            reference_frequency,
            processing_set_data_group_name=processing_set_data_group_name,
            image_data_group_out_name=image_data_group_out_name,
            processing_function_threads=processing_function_threads,
            kernels=kernels,
        )

        start = time.time()
        (
            img_xds,
            point_spread_function_return_df,
        ) = make_point_spread_function_mvc_single_field(
            ps_xdt,
            img_xds,
            image_params,
            ms_data_group_in_name=processing_set_data_group_name,
            image_data_group_in_name=image_data_group_out_name,
            image_data_group_out_name=image_data_group_out_name,
            gridding_kernel_params=gridding_kernel_params,
            processing_function_threads=processing_function_threads,
            complex_dtype=complex_dtype,
            input_checked=True,
            kernels=kernels,
        )
        T_make_point_spread_function = time.time() - start

        (
            img_xds,
            primary_beam_return_df,
        ) = make_continuum_primary_beam_single_field(
            img_xds,
            image_params,
            image_data_group_in_name=image_data_group_out_name,
            image_data_group_out_name=image_data_group_out_name,
            list_dish_diameters=image_params.get("list_dish_diameters"),
            list_blockage_diameters=image_params.get("list_blockage_diameters"),
            ipower=image_params.get("primary_beam_ipower", 2),
            float_dtype=float_dtype,
        )
        # MVC requires the full channel-dependent PB cube.
        primary_beam_name = img_xds.attrs["data_groups"][image_data_group_out_name][
            "primary_beam"
        ]

        img_xds[primary_beam_name].attrs.update(
            {
                "description": (
                    "Partition-local frequency-dependent primary beam used by MVC."
                ),
                "continuum_mode": "mvc",
            }
        )
        T_primary_beam = float(primary_beam_return_df["T_primary_beam"].iloc[0])
        return img_xds, continuum_setup_timing(
            T_weights,
            T_make_point_spread_function,
            T_primary_beam,
            n_taylor_terms,
            reference_frequency,
            weights_were_calculated,
            point_spread_function_return_df,
        )

    @staticmethod
    def residual_update(
        ps_xdt,
        img_xds,
        model_uv_xds,
        image_params,
        is_first_cycle,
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
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.residual_update`: in a later cycle the channel model visibilities and the residual, then the channel grids."""
        if not input_checked:
            from astroviper.processing_functions.imaging.config_check import (
                CONTINUUM_SINGLE_FIELD,
                check_driver_workflow,
                check_residual_update,
            )

            config = {
                **locals(),
                "continuum_mode": ImagerContinuumMvcSingleField.continuum_mode,
            }
            check_residual_update(config, mode=CONTINUUM_SINGLE_FIELD)
            check_driver_workflow(config, mode=CONTINUUM_SINGLE_FIELD)

        from astroviper.processing_functions.imaging.residual_update.calculate_residual_visibilities import (
            residual_visibilities_to_grid,
        )
        from astroviper.processing_functions.imaging.residual_update.make_visibility_model import (
            make_visibility_model_single_field,
        )
        from astroviper.processing_functions.imaging.residual_update.residual_update import (
            continuum_gridding_inputs,
            continuum_residual_update_timing,
        )

        n_taylor_terms, _, complex_dtype, _, gcf_xds, T_gcf = continuum_gridding_inputs(
            image_params, single_precision_image, gridding_kernel_params, gridder
        )
        ps_data_group_name = processing_set_data_group_name

        T_degrid = 0.0
        T_residual_vis = 0.0

        # ------------------------------------------------------------
        # Later imaging cycles:
        # predict the current model and form residual visibilities.
        # ------------------------------------------------------------
        if not is_first_cycle:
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

            ps_data_group_name, T_residual_vis = residual_visibilities_to_grid(
                ps_xdt, ps_data_group_name, visibility_memory_mode
            )

        # ------------------------------------------------------------
        # Grid residual
        # ------------------------------------------------------------

        start = time.time()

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
        return img_xds, continuum_residual_update_timing(
            T_gcf,
            T_degrid,
            T_residual_vis,
            T_grid,
            n_taylor_terms,
            is_first_cycle,
            last_residual_update,
            make_undeconvolved_image_return_df,
        )

    @staticmethod
    def prepare_combine(
        img_xds,
        image_params,
        primary_beam_xds,
        single_precision_image,
        processing_function_threads,
        fft_backend,
        visibility_memory_mode,
        is_first_cycle,
        primary_beam_limit,
        mvc_model_update_approximation,
        gridding_kernel_params,
        *,
        kernels: str | dict | None = None,
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.prepare_combine`: the channel residual and first-cycle PSF images, the map task's Taylor normal-equation contributions, and in a cached first cycle the observed grid."""
        from astroviper.processing_functions.imaging.gridders.anti_alias.gridder_anti_alias import (
            GridderAntiAlias,
        )
        from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
            make_gridding_kernel,
        )

        mvc_observed_grid_xds = None
        if is_first_cycle and visibility_memory_mode != "recompute":
            residual_group = img_xds.attrs["data_groups"]["residual"]
            visibility_name = residual_group["visibility"]
            normalization_name = residual_group["visibility_normalization"]
            mvc_observed_grid_xds = img_xds[[visibility_name, normalization_name]].copy(
                deep=True
            )
            mvc_observed_grid_xds.attrs = img_xds.attrs.copy()
            mvc_observed_grid_xds.attrs["visibility_grid_source"] = "observed_data"

        start = time.time()
        gridding_kernel = make_gridding_kernel(
            gridding_kernel_params, image_params["fft_padding"]
        )

        img_xds = GridderAntiAlias.uv_to_image(
            img_xds,
            image_params=image_params,
            image_data_group_in_name="residual",
            image_data_group_out_name="residual",
            image_data_group_out_modified={
                "sky": "SKY_RESIDUAL_MVC_CUBE",
            },
            overwrite=True,
            image_data_variables_keep=[],
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            complex_dtype=(np.complex64 if single_precision_image else np.complex128),
            gcf_xds=gridding_kernel,
            kernels=kernels,
        )

        if "SKY_RESIDUAL_MVC_CUBE" not in img_xds:
            raise RuntimeError(
                "The MVC map task did not create its channel residual image cube."
            )

        if is_first_cycle:
            img_xds = GridderAntiAlias.uv_to_image(
                img_xds,
                image_params=image_params,
                image_data_group_in_name="residual",
                image_data_group_out_name="residual",
                image_data_group_out_modified={
                    "point_spread_function": "POINT_SPREAD_FUNCTION_MVC_CUBE",
                },
                overwrite=True,
                image_data_variables_keep=[],
                processing_function_threads=processing_function_threads,
                fft_backend=fft_backend,
                complex_dtype=(
                    np.complex64 if single_precision_image else np.complex128
                ),
                gcf_xds=gridding_kernel,
                kernels=kernels,
            )

            if "POINT_SPREAD_FUNCTION_MVC_CUBE" not in img_xds:
                raise RuntimeError(
                    "The first MVC map task did not create its channel PSF image cube."
                )

        residual_group = img_xds.attrs["data_groups"]["residual"]
        primary_beam_name = residual_group.get("primary_beam")
        if primary_beam_name is not None and primary_beam_name in img_xds:
            primary_beam = img_xds[primary_beam_name]
        elif primary_beam_xds is not None:
            primary_beam_name = primary_beam_xds.attrs.get(
                "primary_beam_name",
                "PRIMARY_BEAM",
            )
            primary_beam = primary_beam_xds[primary_beam_name]
        else:
            raise RuntimeError(
                "MVC map-local Taylor construction requires its channel primary beam."
            )

        contributions = make_mvc_taylor_normal_equation_contributions(
            img_xds["SKY_RESIDUAL_MVC_CUBE"],
            (img_xds["POINT_SPREAD_FUNCTION_MVC_CUBE"] if is_first_cycle else None),
            primary_beam,
            img_xds["VISIBILITY_NORMALIZATION"],
            img_xds["UV_SAMPLING_NORMALIZATION"] if is_first_cycle else None,
            n_taylor_terms=image_params.get("n_taylor_terms", 2),
            reference_frequency=image_params["reference_frequency"],
            primary_beam_limit=primary_beam_limit,
            mvc_model_update_approximation=mvc_model_update_approximation,
            include_local_beam_static=is_first_cycle,
            input_checked=True,
        )
        for variable_name, data_array in contributions.data_vars.items():
            img_xds[variable_name] = data_array
        img_xds.attrs.update(contributions.attrs)

        if mvc_observed_grid_xds is not None:
            residual_group = mvc_observed_grid_xds.attrs["data_groups"]["residual"]
            img_xds[MVC_OBSERVED_VISIBILITY_CACHE] = mvc_observed_grid_xds[
                residual_group["visibility"]
            ]
            img_xds[MVC_OBSERVED_NORMALIZATION_CACHE] = mvc_observed_grid_xds[
                residual_group["visibility_normalization"]
            ]

        T_local_ifft = time.time() - start
        return img_xds, T_local_ifft

    @staticmethod
    def imaging_conclude(
        img_xds,
        image_data_group_in_residual_name="residual",
        image_data_group_in_model_name="model",
        image_data_group_out_restore_name="restored",
        processing_function_threads=1,
        primary_beam_limit=0.2,
        primary_beam_key="primary_beam",
        deconvolver="hogbom",
        restoration_output="apparent",
        restoring_beam=None,
        input_checked=False,
        fft_backend="scipy",
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.imaging_conclude`: the primary-beam corrected Taylor terms are restored, then divided by the common primary beam."""
        from astroviper.processing_functions.imaging.imaging_conclude.restore import (
            _resolve_restoration_continuum_mode,
            check_continuum_restore_configuration,
            prepare_continuum_restoration,
            resolve_continuum_restoration_products,
            restore_taylor_terms,
            write_continuum_restoration,
        )

        if not input_checked:
            check_continuum_restore_configuration(
                {
                    **locals(),
                    "continuum_mode": ImagerContinuumMvcSingleField.continuum_mode,
                },
                img_xds,
            )
        residual_name, model_name = resolve_continuum_restoration_products(
            img_xds, image_data_group_in_residual_name, image_data_group_in_model_name
        )
        # The image's metadata must name this imager's continuum mode.
        _resolve_restoration_continuum_mode(
            img_xds,
            img_xds[residual_name],
            ImagerContinuumMvcSingleField.continuum_mode,
        )
        prepared = prepare_continuum_restoration(
            img_xds,
            residual_name,
            model_name,
            image_data_group_in_residual_name,
            deconvolver,
        )
        if restoration_output in {"primary_beam_corrected", "both"}:
            (
                products,
                array_timing,
                corrected_spectral_residual,
                correction_primary_beam,
            ) = _restore_mvc_primary_beam_corrected(
                img_xds,
                prepared,
                image_data_group_in_residual_name,
                primary_beam_limit,
                primary_beam_key,
                restoration_output,
                restoring_beam,
                processing_function_threads=processing_function_threads,
                fft_backend=fft_backend,
            )
        else:
            products, array_timing = restore_taylor_terms(
                prepared["residual_ordered"],
                prepared["model_ordered"],
                prepared["beam_taylor"],
                prepared["pixel_size"],
                processing_function_threads=processing_function_threads,
                primary_beam=None,
                primary_beam_limit=primary_beam_limit,
                restoration_output=restoration_output,
                restoring_beam=restoring_beam,
                fft_backend=fft_backend,
            )
            corrected_spectral_residual = correction_primary_beam = None
        timing_df = write_continuum_restoration(
            img_xds,
            prepared,
            products,
            array_timing,
            corrected_spectral_residual,
            correction_primary_beam,
            image_data_group_in_residual_name,
            image_data_group_out_restore_name,
            restoration_output,
            restoring_beam,
        )
        return img_xds, timing_df

    @staticmethod
    def combine(
        img_xds,
        input_params,
        config,
        image_params,
        n_taylor_terms,
        reference_frequency,
        image_data_group_name,
        mvc_model_update_approximation,
        residual_output_name,
        gridder,
        *,
        initialize_static_products,
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.combine`: the global normalization of the reduced Taylor contributions, and the effective primary beam."""
        if (
            initialize_static_products
            and mvc_model_update_approximation == "local_beam_moments"
        ):
            # Counts must remain additive through every reduce level. Once the
            # global reduction is complete, later cycles only need count >= N.
            img_xds["MVC_RESIDUAL_BEAM_SUPPORTED"] = (
                img_xds["MVC_RESIDUAL_BEAM_CHANNEL_COUNT"] >= n_taylor_terms
            )
            img_xds["MVC_RESIDUAL_BEAM_SUPPORTED"].attrs = {
                "n_taylor_terms": n_taylor_terms,
                "description": "At least n_taylor_terms positive-weight channels above the PB cutoff.",
            }
            img_xds = img_xds.drop_vars("MVC_RESIDUAL_BEAM_CHANNEL_COUNT")
        effective_primary_beam = None
        if not initialize_static_products:
            if "static_xds" not in input_params:
                raise KeyError(
                    "static_xds must be supplied when static products are "
                    "not initialized in this node."
                )
            static_xds = input_params["static_xds"]
            static_primary_beam = static_xds["PRIMARY_BEAM"]
            effective_primary_beam = static_primary_beam.isel(
                frequency=0,
                drop=True,
            ).transpose("time", "polarization", "l", "m")

            if mvc_model_update_approximation == "local_beam_moments":
                missing = [
                    name
                    for name in MVC_LOCAL_BEAM_STATIC_VARIABLES
                    if name not in static_xds
                ]
                if missing:
                    raise KeyError(
                        f"The cached MVC local-beam state is missing {missing}."
                    )
                for name in MVC_LOCAL_BEAM_STATIC_VARIABLES:
                    # Reattach shallow views of the first-cycle global moments;
                    # finalization reads but does not modify their backing arrays.
                    img_xds[name] = static_xds[name].copy(deep=False)

        (
            residual_taylor,
            psf_taylor,
            effective_primary_beam,
        ) = finalize_mvc_taylor_normal_equations(
            img_xds,
            effective_primary_beam=effective_primary_beam,
        )

        img_xds["SKY_RESIDUAL"] = residual_taylor
        img_xds.attrs["data_groups"][image_data_group_name]["sky"] = "SKY_RESIDUAL"

        if initialize_static_products:
            if psf_taylor is None:
                raise RuntimeError(
                    "The first MVC reduction did not contain Taylor PSF contributions."
                )
            img_xds["POINT_SPREAD_FUNCTION"] = psf_taylor
            img_xds.attrs["data_groups"][image_data_group_name][
                "point_spread_function"
            ] = "POINT_SPREAD_FUNCTION"

        # ----------------------------------------------------------
        # Construct the effective PB used only by the model update.
        # ----------------------------------------------------------

        contribution_variables = [
            name for name in img_xds.data_vars if name.startswith("MVC_")
        ]
        if initialize_static_products:
            contribution_variables = [
                name
                for name in contribution_variables
                if name not in MVC_LOCAL_BEAM_STATIC_VARIABLES
            ]
        img_xds = img_xds.drop_vars(contribution_variables, errors="ignore")

        # ----------------------------------------------------------
        # Recreate the weighted common PB as a singleton-frequency image.
        # ----------------------------------------------------------

        if "time" in effective_primary_beam.dims:
            frequency_axis = effective_primary_beam.dims.index("time") + 1
        else:
            frequency_axis = 0

        effective_primary_beam = effective_primary_beam.expand_dims(
            frequency=np.asarray(
                [reference_frequency],
                dtype=np.float64,
            ),
            axis=frequency_axis,
        )

        effective_primary_beam.attrs.update(
            {
                "description": "Effective MVC primary beam",
                "type": "primary_beam",
                "continuum_mode": "mvc",
                "primary_beam_usage": "common_taylor_convention",
                "method": "airy_disk",
            }
        )

        if "frequency" in img_xds.dims:
            frequency_users = [
                variable_name
                for variable_name, variable in img_xds.data_vars.items()
                if "frequency" in variable.dims
            ]
            if frequency_users:
                raise ValueError(
                    "Cannot install the effective MVC primary beam while "
                    f"variables still use the chunk frequency: {frequency_users}."
                )
            img_xds = img_xds.drop_dims("frequency")

        img_xds["PRIMARY_BEAM"] = effective_primary_beam

        residual_group = img_xds.attrs.setdefault(
            "data_groups",
            {},
        ).setdefault(
            image_data_group_name,
            {},
        )

        residual_group["primary_beam"] = "PRIMARY_BEAM"

        return img_xds

    @staticmethod
    def static_products(
        img_xds,
        input_params,
        reference_frequency,
        image_data_group_name,
        mvc_model_update_approximation,
        static_image_variable_names,
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.static_products`: the checks of the effective primary beam, and the local-beam moments when kept."""
        # MVC already constructed PRIMARY_BEAM immediately after the
        # frequency-cube-to-Taylor conversion.
        if "PRIMARY_BEAM" not in img_xds:
            raise RuntimeError("MVC image preparation did not construct PRIMARY_BEAM.")

        primary_beam = img_xds["PRIMARY_BEAM"]

        expected_dims = (
            "time",
            "frequency",
            "polarization",
            "l",
            "m",
        )

        if primary_beam.dims != expected_dims:
            raise ValueError(
                "MVC PRIMARY_BEAM has unexpected dimensions: "
                f"{primary_beam.dims}; expected {expected_dims}."
            )

        if primary_beam.sizes["frequency"] != 1:
            raise ValueError(
                "MVC PRIMARY_BEAM must have exactly one effective frequency plane."
            )

        static_variable_names = static_image_variable_names
        if mvc_model_update_approximation == "local_beam_moments":
            static_variable_names += MVC_LOCAL_BEAM_STATIC_VARIABLES
        return img_xds, static_image_variable_names, static_variable_names

    @staticmethod
    def fit_primary_beam_taylor(input_data, input_params):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.fit_primary_beam_taylor`: the fit of the reduced MVC contributions."""
        restoration_xds = fit_mvc_primary_beam_taylor(input_data["image"]).to_dataset()
        return restoration_xds

    @staticmethod
    def prepare_model_uv(model_xds, input_params, *, input_checked=False):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.prepare_model_uv`: none; the residual update predicts from the image-domain model."""
        model_uv_xds = None
        return model_uv_xds

    @staticmethod
    def additive_variables(
        gridder, is_first_cycle, restore, mvc_model_update_approximation
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.additive_variables`: the residual Taylor sums, in the first cycle with the local-beam moments of ``"local_beam_moments"`` and the PSF and primary-beam sums."""
        mvc_residual_additive_variables = (
            "MVC_RESIDUAL_TAYLOR_NUMERATOR",
            "MVC_RESIDUAL_WEIGHT_SUM",
        )
        if is_first_cycle and mvc_model_update_approximation == "local_beam_moments":
            mvc_residual_additive_variables += MVC_LOCAL_BEAM_ADDITIVE_VARIABLES
        if is_first_cycle:
            return mvc_residual_additive_variables + (
                "MVC_PSF_TAYLOR_NUMERATOR",
                "MVC_PSF_WEIGHT_SUM",
                "MVC_PRIMARY_BEAM_WEIGHTED_SUM",
                "MVC_PRIMARY_BEAM_TAYLOR_NUMERATOR",
                "MVC_PRIMARY_BEAM_FIT_WEIGHT_MOMENTS",
            )
        else:
            return mvc_residual_additive_variables
