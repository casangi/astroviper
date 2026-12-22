import numpy as np

from astroviper.processing_functions.imaging.imager_continuum_base import (
    ImagerContinuum,
)
from astroviper.utils.param_docs import shares_param_docs

###############################################################################
# Model prediction
###############################################################################


@shares_param_docs
def prepare_model_uv_continuum_single_field(
    model_xds,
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
        Data group receiving the Fourier-domain model visibility grids (with
        the direct Fourier transform, naming the Taylor model images).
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
    model_uv_xds : xarray.Dataset
        Continuum model dataset in the instrumental correlation basis containing
        the Fourier-domain Taylor coefficients (``VISIBILITY_MODEL``), indexed by
        ``taylor_term``. With ``gridder="direct_fourier_transform"`` it
        holds the Taylor model images themselves (the ``sky`` variable, no
        FFT), which the direct Fourier transform predicts from.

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

    import copy

    import numpy as np
    import xarray as xr

    from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
        transform_polarization_basis,
    )
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        make_gridding_kernel,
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
    # update and for final restoration. Work on an independent copy.
    model_uv_xds = model_xds.copy(deep=True)
    model_uv_xds.attrs = copy.deepcopy(model_xds.attrs)

    model_uv_xds = transform_polarization_basis(
        model_uv_xds,
        new_polarization_basis=instrument_polarization_basis,
        overwrite=True,
    )

    # The direct Fourier transform predicts from the Taylor model images
    # themselves: no FFT, padding or kernel correction.
    model_uv_xds = GRIDDERS[gridder].image_to_uv(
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
        gcf_xds=(
            make_gridding_kernel(gridding_kernel_params, image_params["fft_padding"])
            if "anti_alias" in GRIDDERS[gridder].gcf_terms
            else None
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
        raise RuntimeError(
            "fft_norm_continuum_img_xds did not register a model visibility variable."
        )

    if model_visibility_name not in model_uv_xds:
        raise RuntimeError(
            "fft_norm_continuum_img_xds registered model visibility "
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
                "Global Fourier-domain continuum Taylor model used for "
                "distributed degridding."
                if GRIDDERS[gridder].degrid_role == "visibility"
                else "Global continuum Taylor model in the correlation basis, "
                "predicted by the direct Fourier transform."
            ),
            "n_taylor_terms": n_taylor_terms,
            "instrument_polarization_basis": (instrument_polarization_basis),
        }
    )

    return model_uv_xds


###############################################################################
# Primary-beam Taylor fitting
###############################################################################


def fit_mfs_primary_beam_taylor(contributions, primary_beam_limit=0.2):
    """Fit the MFS primary-beam Taylor polynomial after global reduction.

    The resulting coefficients describe ``A(nu)`` in the same fractional-
    frequency basis as the apparent-sky Taylor coefficients. They are used by
    restoration to recover intrinsic-sky model and residual coefficients via
    polynomial division before clean-beam convolution.
    """
    from astroviper.processing_functions.imaging.imager_continuum_base import (
        fit_primary_beam_taylor,
    )

    return fit_primary_beam_taylor(
        contributions,
        numerator_name="MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR",
        moments_name="MFS_PRIMARY_BEAM_FIT_MOMENTS",
        continuum_mode="mfs",
        primary_beam_limit=float(primary_beam_limit),
        usage="wideband_primary_beam_correction",
    )


def _finalize_reference_primary_beam(
    img_xds,
    *,
    reference_frequency,
    image_data_group_name="residual",
):
    """Install the static MFS primary beam evaluated at reference frequency."""
    import numpy as np

    reference_name = "PRIMARY_BEAM_REFERENCE"
    if reference_name not in img_xds:
        raise KeyError(f"MFS image is missing {reference_name!r}.")
    primary_beam = img_xds[reference_name]

    # The globally reduced continuum products use Taylor dimensions, not
    # the chunk-local frequency dimension. Remove the stale frequency
    # coordinate before creating the effective one-channel PB.
    if "frequency" in img_xds.dims:
        variables_with_frequency = [
            name
            for name, data_array in img_xds.data_vars.items()
            if "frequency" in data_array.dims
        ]

        if variables_with_frequency:
            raise ValueError(
                "Cannot replace the chunk-local frequency dimension because "
                "these variables still depend on it: "
                f"{variables_with_frequency}."
            )

        img_xds = img_xds.drop_dims(
            "frequency",
            errors="ignore",
        )

    primary_beam = primary_beam.expand_dims(
        frequency=np.asarray(
            [float(reference_frequency)],
            dtype=np.float64,
        ),
        axis=1,
    )

    primary_beam.attrs = img_xds[reference_name].attrs.copy()
    primary_beam.attrs.update(
        {
            "description": (
                "Continuum zeroth-order primary beam evaluated directly "
                "at the MT-MFS reference frequency."
            ),
            "type": "primary_beam",
            "continuum_pb_order": 0,
            "effective_frequency_hz": float(reference_frequency),
            "effective_frequency_interpretation": "direct_evaluation",
        }
    )

    img_xds["PRIMARY_BEAM"] = primary_beam

    data_groups = img_xds.attrs.setdefault("data_groups", {})
    image_data_group = data_groups.setdefault(
        image_data_group_name,
        {},
    )

    image_data_group["primary_beam"] = "PRIMARY_BEAM"
    image_data_group.pop("primary_beam_reference", None)

    img_xds = img_xds.drop_vars(
        [reference_name],
        errors="ignore",
    )

    return img_xds


# -----------------------------------------------------------------------------
# The imager
# -----------------------------------------------------------------------------


@shares_param_docs
def mfs_channel_imaging_weight_sums(
    ps_xdt,
    img_xds,
    processing_set_data_group_name,
):
    """Sum the imaging weights that contribute to each MFS image channel.

    The MFS primary-beam polynomial must use the same spectral weights as the
    apparent-sky Taylor fit. Imaging weights already encode visibility flags as
    ``NaN``; summing their finite values therefore produces CASA's ``s_nu``
    (``weightlist``) directly from the samples used by the gridder. Processing
    children and visibility channels that map to the same image channel are
    accumulated into one value per correlation.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or mapping
        Prepared processing-set partition. Auto-correlations must already have
        been removed and every child must contain registered imaging weights.
    img_xds : xarray.Dataset
        MFS image whose frequency and correlation coordinates define the output.
    processing_set_data_group_name : str
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).

    Returns
    -------
    xarray.DataArray
        Imaging-weight sums with dimensions ``(frequency, polarization)``.

    Raises
    ------
    KeyError
        If a child lacks the data group ``processing_set_data_group_name`` or
        the variable of its ``weight_imaging`` role.
    ValueError
        If a child's imaging weights do not have the dimensions ``time``,
        ``frequency``, ``polarization`` and one baseline dimension, have a
        polarization that does not match exactly one image polarization or
        have an infinite value, or if a sum is not finite.
    """
    import xarray as xr

    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        get_frequency_boundaries,
        map_visibility_frequencies_to_image,
    )

    image_frequencies = np.asarray(img_xds.frequency.values, dtype=np.float64)
    image_polarizations = np.asarray(img_xds.polarization.values).astype(str)
    weight_sums = np.zeros(
        (image_frequencies.size, image_polarizations.size), dtype=np.float64
    )

    for ms_name, ms_xdt in ps_xdt.items():
        data_groups = ms_xdt.attrs.get("data_groups", {})
        if processing_set_data_group_name not in data_groups:
            raise KeyError(
                f"Data group {processing_set_data_group_name!r} is missing "
                f"from processing-set child {ms_name!r}."
            )
        data_group = data_groups[processing_set_data_group_name]
        weight_name = data_group.get("weight_imaging")
        if weight_name is None or weight_name not in ms_xdt:
            raise KeyError(
                f"Imaging weights are missing from processing-set child {ms_name!r}."
            )

        weight = ms_xdt[weight_name]
        required_dims = {"time", "frequency", "polarization"}
        if weight.ndim != 4 or not required_dims.issubset(weight.dims):
            raise ValueError(
                f"Imaging weights in child {ms_name!r} must have time, baseline, "
                "frequency, and polarization dimensions; received "
                f"{weight.dims}."
            )
        baseline_dims = [dim for dim in weight.dims if dim not in required_dims]
        if len(baseline_dims) != 1:
            raise ValueError(
                f"Imaging weights in child {ms_name!r} must have exactly one "
                f"baseline dimension; received {weight.dims}."
            )
        weight = weight.transpose("time", baseline_dims[0], "frequency", "polarization")

        child_polarizations = np.asarray(weight.polarization.values).astype(str)
        polarization_map = []
        for polarization in child_polarizations:
            matches = np.flatnonzero(image_polarizations == polarization)
            if matches.size != 1:
                raise ValueError(
                    f"Polarization {polarization!r} from processing-set child "
                    f"{ms_name!r} does not match exactly one image polarization."
                )
            polarization_map.append(int(matches[0]))

        frequency_map = map_visibility_frequencies_to_image(
            weight.frequency.values,
            image_frequencies,
            full_image_frequencies=img_xds.frequency.attrs.get(
                "full_image_frequencies"
            ),
            frequency_boundaries=get_frequency_boundaries(img_xds, ms_xdt),
        )
        values = np.asarray(weight.values)
        if np.any(np.isinf(values)):
            raise ValueError(
                f"Imaging weights in processing-set child {ms_name!r} contain "
                "infinite values."
            )
        per_visibility_channel = np.nansum(values, axis=(0, 1), dtype=np.float64)
        for child_pol, image_pol in enumerate(polarization_map):
            np.add.at(
                weight_sums[:, image_pol],
                frequency_map,
                per_visibility_channel[:, child_pol],
            )

    if not np.all(np.isfinite(weight_sums)):
        raise ValueError("MFS channel imaging-weight sums must be finite.")

    return xr.DataArray(
        weight_sums,
        dims=("frequency", "polarization"),
        coords={
            "frequency": img_xds.frequency,
            "polarization": img_xds.polarization,
        },
        name="MFS_CHANNEL_IMAGING_WEIGHT_SUM",
        attrs={
            "description": (
                "Post-flagging imaging-weight sum used by the MFS primary-beam "
                "Taylor fit."
            )
        },
    )


def form_mfs_residual_grid_from_cache(
    observed_grid_xds,
    model_grid_xds,
    image_data_group_in_observed="residual",
    image_data_group_in_model="residual",
):
    """Form an MFS Taylor residual grid using the generic cache operation.

    Parameters
    ----------
    observed_grid_xds : xarray.Dataset
        Cached observed-data Taylor UV grid.
    model_grid_xds : xarray.Dataset
        Predicted-model Taylor UV grid for the current cycle.
    image_data_group_in_observed : str, optional
        Observed-grid data group registering the visibility arrays.
    image_data_group_in_model : str, optional
        Model-grid data group registering the visibility arrays.

    Returns
    -------
    xarray.Dataset
        Residual Taylor UV grid formed as observed minus model.
    """
    from astroviper.processing_functions.imaging.residual_update.make_residual_visibility_grid import (
        form_residual_grid_from_cache,
    )

    return form_residual_grid_from_cache(
        observed_grid_xds,
        model_grid_xds,
        image_data_group_in_observed=image_data_group_in_observed,
        image_data_group_in_model=image_data_group_in_model,
        grid_kind="MFS",
    )


def _restore_mfs_primary_beam_corrected(
    img_xds,
    prepared,
    image_data_group_in_residual_name,
    primary_beam_limit,
    restoration_output,
    restoring_beam,
    *,
    processing_function_threads,
    fft_backend,
):
    """The primary-beam corrected restore of MFS: the Taylor terms divided by
    the primary-beam Taylor polynomial, then restored.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The image restored, which holds ``PRIMARY_BEAM_TAYLOR``.
    prepared : dict
        The arrays of
        :func:`~astroviper.processing_functions.imaging.imaging_conclude.restore.prepare_continuum_restoration`.
    image_data_group_in_residual_name : str
        The data group of the residual, which names the primary-beam Taylor
        polynomial.
    primary_beam_limit : float
        The primary-beam level below which the division gives no value.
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
        The divided residual, in the order of the residual to restore.
    correction_primary_beam : xarray.DataArray
        The primary-beam Taylor polynomial, in the order ``image_dims``.
    """
    image_dims = prepared["image_dims"]
    residual_ordered = prepared["residual_ordered"]
    model_ordered = prepared["model_ordered"]
    beam_taylor = prepared["beam_taylor"]
    pixel_size = prepared["pixel_size"]
    restoration_residual_da = prepared["restoration_residual_da"]
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        divide_taylor_polynomials,
        require_backend_product,
        resolve_restoration_product,
        restore_image_arrays,
    )

    primary_beam_taylor_name = resolve_restoration_product(
        img_xds,
        image_data_group_in_residual_name,
        "primary_beam_taylor",
        fallback="PRIMARY_BEAM_TAYLOR",
    )
    mfs_primary_beam_taylor = img_xds[primary_beam_taylor_name].transpose(*image_dims)
    intrinsic_model_da = divide_taylor_polynomials(
        model_ordered,
        mfs_primary_beam_taylor,
        primary_beam_limit,
        outside_value=0.0,
    )
    intrinsic_residual_da = divide_taylor_polynomials(
        residual_ordered,
        mfs_primary_beam_taylor,
        primary_beam_limit,
    )

    products = {}
    array_timing = {"apparent": 0.0, "primary_beam_corrected": 0.0}
    if restoration_output in {"apparent", "both"}:
        apparent_products, apparent_timing = restore_image_arrays(
            residual_ordered.values,
            model_ordered.values,
            beam_taylor.values,
            pixel_size,
            processing_function_threads=processing_function_threads,
            output="apparent",
            restoring_beam=restoring_beam,
            fft_backend=fft_backend,
        )
        products["apparent"] = require_backend_product(
            apparent_products,
            "apparent",
        )
        array_timing["apparent"] = apparent_timing["apparent"]

    # With a target the divided residual terms, NaN outside the cutoff, are
    # convolved after the division, as the divided model terms are.
    corrected_products, corrected_timing = restore_image_arrays(
        intrinsic_residual_da.values,
        intrinsic_model_da.values,
        beam_taylor.values,
        pixel_size,
        processing_function_threads=processing_function_threads,
        output="apparent",
        restoring_beam=restoring_beam,
        fft_backend=fft_backend,
    )
    products["primary_beam_corrected"] = require_backend_product(
        corrected_products,
        "apparent",
    )
    array_timing["primary_beam_corrected"] = corrected_timing["apparent"]
    return (
        products,
        array_timing,
        intrinsic_residual_da.transpose(*restoration_residual_da.dims),
        mfs_primary_beam_taylor,
    )


class ImagerContinuumSingleField(ImagerContinuum):
    """Single-field continuum imaging by MFS; its methods follow the contracts of :class:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum`."""

    name = "continuum_single_field"
    field_layout = "single_field"
    continuum_mode = "mfs"
    map_task_model = "model_uv_xds"
    drops_frequency_variables = False
    static_variables = ("PRIMARY_BEAM_REFERENCE",)
    model_state_variables = ("SKY_MODEL",)
    approximate_hessian = False
    caches = (("mfs_visibility_grid", "visibility_memory_mode"),)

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
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.imaging_setup`: the Taylor PSFs and the primary beam at the reference frequency."""
        if not input_checked:
            from astroviper.processing_functions.imaging.config_check import (
                CONTINUUM_SINGLE_FIELD,
                check_residual_update,
            )

            check_residual_update(
                {
                    **locals(),
                    "continuum_mode": ImagerContinuumSingleField.continuum_mode,
                },
                mode=CONTINUUM_SINGLE_FIELD,
            )

        import time

        import numpy as np
        import pandas as pd

        from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
            continuum_setup_timing,
            convert_primary_beam_to_reference_frequency,
            prepare_continuum_setup,
        )
        from astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function import (
            make_point_spread_function_continuum_single_field,
        )

        if image_data_variables_keep is None:
            image_data_variables_keep = []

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
            ImagerContinuumSingleField.continuum_mode,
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
        ) = make_point_spread_function_continuum_single_field(
            ps_xdt,
            img_xds,
            image_params,
            n_taylor_terms=n_taylor_terms,
            reference_frequency=reference_frequency,
            ms_data_group_in_name=processing_set_data_group_name,
            image_data_group_in_name=image_data_group_out_name,
            image_data_group_out_name=image_data_group_out_name,
            image_data_variables_keep=image_data_variables_keep,
            gridding_kernel_params=gridding_kernel_params,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            complex_dtype=complex_dtype,
            input_checked=True,
            gridder=gridder,
            kernels=kernels,
        )
        T_make_point_spread_function = time.time() - start

        start = time.time()
        channel_imaging_weight_sums = None
        if make_primary_beam_taylor:
            channel_imaging_weight_sums = mfs_channel_imaging_weight_sums(
                ps_xdt, img_xds, processing_set_data_group_name
            )
        img_xds = convert_primary_beam_to_reference_frequency(
            img_xds,
            image_params=image_params,
            reference_frequency=reference_frequency,
            n_taylor_terms=n_taylor_terms,
            float_dtype=float_dtype,
            image_data_group_in_name=image_data_group_out_name,
            make_primary_beam_taylor=make_primary_beam_taylor,
            channel_imaging_weight_sums=channel_imaging_weight_sums,
        )
        primary_beam_return_df = pd.DataFrame({"T_primary_beam": [time.time() - start]})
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
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.residual_update`: in a later cycle the model visibilities and the residual, then the Taylor grids."""
        if not input_checked:
            from astroviper.processing_functions.imaging.config_check import (
                CONTINUUM_SINGLE_FIELD,
                check_driver_workflow,
                check_residual_update,
            )

            config = {
                **locals(),
                "continuum_mode": ImagerContinuumSingleField.continuum_mode,
            }
            check_residual_update(config, mode=CONTINUUM_SINGLE_FIELD)
            check_driver_workflow(config, mode=CONTINUUM_SINGLE_FIELD)

        import time

        from astroviper.processing_functions.imaging.residual_update.calculate_residual_visibilities import (
            residual_visibilities_to_grid,
        )
        from astroviper.processing_functions.imaging.residual_update.make_visibility_model import (
            make_visibility_model_continuum_single_field,
        )
        from astroviper.processing_functions.imaging.residual_update.residual_update import (
            continuum_gridding_inputs,
            continuum_residual_update_timing,
        )

        (
            n_taylor_terms,
            reference_frequency,
            complex_dtype,
            fft_padding,
            gcf_xds,
            T_gcf,
        ) = continuum_gridding_inputs(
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

            # In the cached modes the globally reduced observed-data grid is
            # retained by the append node. Grid only the predicted model
            # contribution here; the append node forms observed minus model
            # after reduction.
            ps_data_group_name, T_residual_vis = residual_visibilities_to_grid(
                ps_xdt, ps_data_group_name, visibility_memory_mode
            )

        # ------------------------------------------------------------
        # Grid residual
        # ------------------------------------------------------------

        start = time.time()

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
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.prepare_combine`: nothing to prepare; the reduction combines the Taylor grids."""
        return img_xds, 0.0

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
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.imaging_conclude`: the primary-beam corrected Taylor terms are divided by the primary-beam Taylor polynomial before they are restored."""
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
                    "continuum_mode": ImagerContinuumSingleField.continuum_mode,
                },
                img_xds,
            )
        residual_name, model_name = resolve_continuum_restoration_products(
            img_xds, image_data_group_in_residual_name, image_data_group_in_model_name
        )
        # The image's metadata must name this imager's continuum mode.
        _resolve_restoration_continuum_mode(
            img_xds, img_xds[residual_name], ImagerContinuumSingleField.continuum_mode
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
            ) = _restore_mfs_primary_beam_corrected(
                img_xds,
                prepared,
                image_data_group_in_residual_name,
                primary_beam_limit,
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
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.combine`: the residual Taylor images of the reduced products, and in the first cycle the Taylor PSFs."""
        from astroviper.processing_functions.imaging.gridders.gridder_registry import (
            GRIDDERS,
        )
        from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
            make_gridding_kernel,
        )
        from astroviper.processing_functions.imaging.imager_continuum_base import (
            check_continuum_taylor_layout,
        )

        gridding_kernel = (
            make_gridding_kernel(
                config["gridding_kernel_params"], image_params["fft_padding"]
            )
            if "anti_alias" in GRIDDERS[gridder].gcf_terms
            else None
        )
        img_xds = GRIDDERS[gridder].uv_to_image(
            img_xds,
            image_params=image_params,
            image_data_group_in_name=image_data_group_name,
            image_data_group_out_name=image_data_group_name,
            image_data_group_out_modified={
                "sky": residual_output_name,
            },
            overwrite=True,
            image_data_variables_keep=config["image_data_variables_keep"],
            processing_function_threads=config["processing_function_threads"],
            fft_backend=config["fft_backend"],
            complex_dtype=config["complex_dtype"],
            gcf_xds=gridding_kernel,
            kernels=config["kernels"],
        )

        if residual_output_name not in img_xds:
            raise RuntimeError(
                f"The global residual inverse FFT did not create {residual_output_name!r}."
            )

        # ------------------------------------------------------------------
        # Direct MFS: the inverse-FFT result is already a Taylor stack.
        # Store validated scalar values as Python numbers for Zarr serialization.
        # ------------------------------------------------------------------
        residual = img_xds["SKY_RESIDUAL"]

        check_continuum_taylor_layout(
            residual,
            name="SKY_RESIDUAL",
            term_dimension="taylor_term",
            expected_count=n_taylor_terms,
        )

        residual.attrs.update(
            {
                "description": "Continuum residual Taylor products.",
                "continuum_mode": "mfs",
                "n_taylor_terms": int(n_taylor_terms),
                "reference_frequency": float(reference_frequency),
                "placeholder": False,
            }
        )

        if initialize_static_products:
            img_xds = GRIDDERS[gridder].uv_to_image(
                img_xds,
                image_params=image_params,
                image_data_group_in_name=image_data_group_name,
                image_data_group_out_name=image_data_group_name,
                image_data_group_out_modified={
                    "point_spread_function": "POINT_SPREAD_FUNCTION",
                },
                overwrite=True,
                image_data_variables_keep=config["image_data_variables_keep"],
                processing_function_threads=config["processing_function_threads"],
                fft_backend=config["fft_backend"],
                complex_dtype=config["complex_dtype"],
                gcf_xds=gridding_kernel,
                kernels=config["kernels"],
            )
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
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.static_products`: the primary beam at the reference frequency, and the UV sampling when kept."""
        # Install the static PB evaluated at the Taylor reference frequency.
        img_xds = _finalize_reference_primary_beam(
            img_xds,
            reference_frequency=reference_frequency,
            image_data_group_name=image_data_group_name,
        )
        if "uv_sampling" in input_params.get("image_data_variables_keep", ()):
            static_image_variable_names += ("UV_SAMPLING", "UV_SAMPLING_NORMALIZATION")
        static_variable_names = static_image_variable_names
        return img_xds, static_image_variable_names, static_variable_names

    @staticmethod
    def fit_primary_beam_taylor(input_data, input_params):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.fit_primary_beam_taylor`: with ``make_primary_beam_taylor``, the fit of the reduced MFS contributions."""
        restoration_xds = None
        if input_params.get("make_primary_beam_taylor", False):
            restoration_xds = fit_mfs_primary_beam_taylor(
                input_data["image"],
                primary_beam_limit=input_params.get("primary_beam_limit", 0.2),
            ).to_dataset()
        return restoration_xds

    @staticmethod
    def prepare_model_uv(model_xds, input_params, *, input_checked=False):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.prepare_model_uv` by :func:`~astroviper.processing_functions.imaging.imager_continuum_single_field.prepare_model_uv_continuum_single_field`."""
        model_uv_xds = prepare_model_uv_continuum_single_field(
            model_xds,
            image_params=input_params["image_params"],
            instrument_polarization_basis=input_params.get(
                "instrument_polarization_basis",
                "linear",
            ),
            single_precision_image=input_params.get(
                "single_precision_image",
                True,
            ),
            processing_function_threads=input_params.get(
                "processing_function_threads",
                1,
            ),
            fft_backend=input_params.get("fft_backend", "pyfftw"),
            gridding_kernel_params=input_params.get("gridding_kernel_params"),
            kernels=input_params.get("kernels"),
            input_checked=input_checked or input_params.get("input_checked", False),
            gridder=input_params.get("gridder", "anti_alias"),
        )
        return model_uv_xds

    @staticmethod
    def additive_variables(
        gridder, is_first_cycle, restore, mvc_model_update_approximation
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.additive_variables`: what the gridder accumulates, in the first cycle with its sampling and with ``restore`` the primary-beam fit sums."""
        from astroviper.processing_functions.imaging.gridders.gridder_registry import (
            GRIDDERS,
        )

        # The map tasks return what the gridder accumulates (the uv
        # grids, or the sums of the Taylor images and PSFs of the
        # direct Fourier transform) with its normalizations.
        return (
            tuple(GRIDDERS[gridder].grid_roles.values())
            + (
                tuple(GRIDDERS[gridder].grid_uv_sampling_roles.values())
                if is_first_cycle
                else ()
            )
            + (
                (
                    "MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR",
                    "MFS_PRIMARY_BEAM_FIT_MOMENTS",
                )
                if is_first_cycle and restore
                else ()
            )
        )
