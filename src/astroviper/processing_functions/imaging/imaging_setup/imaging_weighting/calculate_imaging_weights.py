import copy

import numpy as np
import toolviper.utils.logger as logger
import xarray as xr

from astroviper.utils.param_docs import shares_param_docs

_PARALLEL_HANDS = ("RR", "LL", "XX", "YY")


def check_continuum_weight_density_products(density_xds, *, name="weight_density"):
    """Check runtime density products without reading density-grid pixels.

    Parameters
    ----------
    density_xds : xarray.Dataset
        Frequency-collapsed continuum density and summed statistical weights.
        Briggs factors are checked separately once they have been calculated.
    name : str, optional
        Product location included in diagnostics, for example a reducer input.

    Raises
    ------
    TypeError
        If the product is not a Dataset.
    KeyError
        If required variables or the frequency coordinate are absent.
    ValueError
        If dimensions or the collapsed-frequency layout are inconsistent.
    """
    # --- Required density products ---
    # Reduction and factor preparation consume the same two-variable contract.
    if not isinstance(density_xds, xr.Dataset):
        raise TypeError(
            f"{name} must be an xarray.Dataset; received {type(density_xds).__name__}."
        )
    missing = [
        key for key in ("WEIGHT_DENSITY_GRID", "SUM_WEIGHT") if key not in density_xds
    ]
    if missing:
        raise KeyError(f"{name} is missing required variables {missing}.")
    if "frequency" not in density_xds.coords:
        raise KeyError(f"{name} does not contain a frequency coordinate.")

    # --- Storage dimensions ---
    # Ordered axes are part of the gridder contract. Xarray enforces shared
    # dimension lengths within a Dataset, so separate axis-length tests add no
    # further constraint once both variables use these exact dimensions.
    for variable, dimensions in (
        ("WEIGHT_DENSITY_GRID", ("frequency", "weight_polarization", "u", "v")),
        ("SUM_WEIGHT", ("frequency", "weight_polarization")),
    ):
        if density_xds[variable].dims != dimensions:
            raise ValueError(
                f"{name} {variable} has dimensions {density_xds[variable].dims}; expected {dimensions}."
            )

    # --- Collapsed continuum frequency axis ---
    # All selected visibility channels contribute to one stored density plane.
    # Only the small frequency coordinate is read, never the density grid.
    frequency = np.asarray(density_xds.coords["frequency"].values, dtype=np.float64)
    if frequency.ndim != 1:
        raise ValueError(
            f"{name} frequency coordinate must be one-dimensional; received shape {frequency.shape}."
        )
    if frequency.size == 0:
        raise ValueError(f"{name} contains no frequency channels.")
    if not np.all(np.isfinite(frequency)):
        raise ValueError(f"{name} frequency coordinate contains non-finite values.")
    if np.unique(frequency).size != frequency.size:
        raise ValueError(f"{name} frequency coordinate contains duplicate values.")
    if not density_xds.attrs.get("continuum_frequency_collapsed", False):
        raise ValueError(
            f"{name} must contain a frequency-collapsed continuum weight-density grid."
        )
    if frequency.size != 1:
        raise ValueError(f"{name} must contain exactly one frequency plane.")


def check_continuum_briggs_factor_shape(factors, density_xds):
    """Require two factors per density frequency/polarization plane.

    Accept the freshly calculated NumPy array or the stored DataArray. This
    checks shape only; product-specific dimension and numerical checks remain
    with preparation and application. No factor values are read or converted.

    Parameters
    ----------
    factors : numpy.ndarray or xarray.DataArray
        Calculated or stored Briggs factors.
    density_xds : xarray.Dataset
        Density products whose layout has already been validated.

    Raises
    ------
    ValueError
        If the factors do not have shape (2, frequency, weight_polarization).
    """
    expected = (
        2,
        density_xds.sizes["frequency"],
        density_xds.sizes["weight_polarization"],
    )
    if factors.shape != expected:
        raise ValueError(
            f"BRIGGS_FACTORS has an unexpected shape: {factors.shape}; expected {expected} (exactly two Briggs parameters)."
        )


def _equalize_parallel_hand_weights(
    data_weight: np.ndarray,
    casa_weighting_implementation: bool,
    polarization: np.ndarray | None = None,
) -> np.ndarray:
    """Collapse parallel-hand correlation weights to a single equalized weight.

    Stokes images are formed from sums and differences of correlation pairs (see
    Moellenbrock 2025, "Weights Equalization Analysis of Correlation Combinations
    for Stokes Parameters"). To ensure each member of a correlation pair contributes
    to its grid at the correct level so that the Stokes formation identities are
    satisfied per visibility pair, the per-correlation weights must be equalized
    *before* gridding. For the parallel-hand pair forming Stokes I, the formal
    error-propagation analysis gives the equalized per-correlation weight as

        w_I / 2 = 2 * w_xx * w_yy / (w_xx + w_yy)

    CASA instead uses the arithmetic mean
    ``(w_xx + w_yy) / 2``. This is strictly incorrect except in the special case
    ``w_xx == w_yy``; it tends to overweight less-reliable visibilities and yields
    an over-optimistic sensitivity estimate. The arithmetic form is an
    option for comparisons with CASA.

    Parameters
    ----------
    data_weight : numpy.ndarray
        Weight array with polarization on the last axis. For 2 polarizations, axes
        0 and 1 are treated as the parallel-hand pair (XX/YY or RR/LL). For 4
        polarizations, axes 0 and 3, or those with a parallel hand in
        ``polarization``, are treated as the parallel-hand pair and
        their equalized weight is used for all four correlations (see
        Moellenbrock 2025 "A Small Complication"). A sample with a flagged
        (``NaN``) weight in any correlation gets a ``NaN`` weight, so that it
        is dropped for every correlation and all planes share one uv coverage
        (no pseudo Stokes I). For any other polarization count, the array is
        returned unchanged.
    casa_weighting_implementation : bool
        If True, use the arithmetic-mean equalization of CASA. If False, use the
        formally correct error-propagation equalization (default in callers).
    polarization : numpy.ndarray of str, optional
        The labels of the polarization axis, in any order.

    Returns
    -------
    numpy.ndarray
        Weight array with the polarization axis reduced to length 1, or the input
        array unchanged if its polarization count is not 2 or 4.
    """
    n_pol = data_weight.shape[-1]
    cross_flagged = None
    if n_pol == 2:
        w0, w1 = data_weight[..., 0], data_weight[..., 1]
    elif n_pol == 4:
        labels = [] if polarization is None else np.asarray(polarization).tolist()
        parallel = [i for i, name in enumerate(labels) if name in _PARALLEL_HANDS]
        parallel = parallel or [0, 3]
        cross = [i for i in range(4) if i not in parallel]
        w0, w1 = (data_weight[..., i] for i in parallel)
        cross_flagged = np.isnan(data_weight[..., cross[0]])
        cross_flagged |= np.isnan(data_weight[..., cross[1]])
    else:
        return data_weight
    if casa_weighting_implementation:
        equalized = (w0 + w1) / 2
    else:
        equalized = np.divide(
            2 * w0 * w1, w0 + w1, out=np.zeros_like(w0), where=(w0 + w1) != 0
        )
    if cross_flagged is not None and cross_flagged.any():
        # a flagged cross hand drops the sample for every correlation
        equalized = np.where(cross_flagged, np.nan, equalized)
    return equalized[..., np.newaxis]


def prepare_local_data_weights(
    ms_xds,
    ms_data_group,
    *,
    casa_weighting_implementation,
):
    """Return flagged and parallel-hand-equalized data weights.

    Parameters
    ----------
    ms_xds : xarray.Dataset
        Measurement Set partition containing statistical weights and flags.
    ms_data_group : dict
        Data-group mapping that registers the weight and flag variables.
    casa_weighting_implementation : bool
        Use CASA's arithmetic parallel-hand equalization when true; otherwise
        use the harmonic prescription.

    Returns
    -------
    numpy.ndarray
        Copy of the data weights with flagged samples set to NaN and parallel
        hands equalized.
    """
    import numpy as np

    data_weight = np.array(
        ms_xds[ms_data_group["weight"]].values,
        copy=True,
    )

    flag = ms_xds[ms_data_group["flag"]].values
    data_weight[flag == 1] = np.nan

    return _equalize_parallel_hand_weights(
        data_weight,
        casa_weighting_implementation,
        ms_xds.polarization.values,
    )


@shares_param_docs
def grid_imaging_weight_density_continuum(
    ps_xdt: xr.DataTree,
    img_xds: xr.Dataset,
    imaging_weights_params: dict,
    ms_data_group_in_name: str = "base",
    single_precision_gridding: bool = False,
    processing_function_threads: int = 1,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
) -> xr.Dataset:
    """Grid one visibility partition's contribution to the weight density.

    This function implements the first, partition-local stage of distributed
    Briggs or uniform weighting. It masks flagged data weights, equalizes the
    parallel-hand correlation weights, and grids the resulting weights onto a
    common continuum UV-density plane.

    No Briggs factors are calculated and no weights are degridded back to the
    visibility samples. The returned density and sum-of-weight products are
    intended to be accumulated across visibility partitions by a distributed
    reduction stage.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Processing-set partition containing one or more MeasurementSet-like
        datasets.

    img_xds : xarray.Dataset
        Image dataset supplying the local frequency coordinate, image size, and
        angular cell size.

    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
        ``weighting_scope`` is ``"local"`` (default) for a density per
        frequency channel or ``"global"`` for one density across all selected
        channels in distributed continuum imaging. Natural weighting is
        independent of this scope.

    ms_data_group_in_name : str, optional
        Processing-set data group containing the raw weights, flags, and UVW
        coordinates.

    single_precision_gridding : bool, optional
        If true, use ``float32`` for the weight-density grid. Otherwise use
        ``float64``. ``SUM_WEIGHT`` is always accumulated in ``float64``.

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
        Dataset containing

        ``WEIGHT_DENSITY_GRID``
            Partition-local UV-density contribution with dimensions
            ``(frequency, weight_polarization, u, v)``.

        ``SUM_WEIGHT``
            Partition-local sum of equalized data weights with dimensions
            ``(frequency, weight_polarization)``.

        The singleton frequency coordinate is the mean input frequency and the
        ``continuum_frequency_collapsed`` attribute records its continuum
        meaning.

    Notes
    -----
    This function does not modify ``ps_xdt``. In particular, flags are applied
    to a copy of the raw data-weight array rather than replacing flagged
    elements in the processing-set weight variable.

    Natural weighting does not require a UV-density grid and is therefore
    rejected by this function.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)
        from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
            check_weight_density_method,
        )

        check_weight_density_method(imaging_weights_params)

    import copy

    import numpy as np
    import xarray as xr

    from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.grid_imaging_weights import (
        grid_imaging_weights,
    )

    # ------------------------------------------------------------------
    # Validate and normalize the weighting configuration.
    # ------------------------------------------------------------------
    weight_params = copy.deepcopy(imaging_weights_params)

    weighting = weight_params.get("weighting", "natural")

    casa_weighting_implementation = weight_params.get(
        "casa_weighting_implementation", False
    )

    # ------------------------------------------------------------------
    # Resolve the common local output layout.
    # ------------------------------------------------------------------
    required_image_dimensions = ("frequency", "l", "m")

    missing_image_dimensions = [
        dim for dim in required_image_dimensions if dim not in img_xds.sizes
    ]

    if missing_image_dimensions:
        raise ValueError(
            "img_xds is missing dimensions required for weight-density "
            f"gridding: {missing_image_dimensions}."
        )

    frequency = np.asarray(
        img_xds.coords["frequency"].values,
        dtype=np.float64,
    )

    if frequency.ndim != 1:
        raise ValueError(
            "The image frequency coordinate must be one-dimensional; "
            f"received shape {frequency.shape}."
        )

    if frequency.size == 0:
        raise ValueError(
            "The image frequency coordinate must contain at least one channel."
        )

    if not np.all(np.isfinite(frequency)):
        raise ValueError("The image frequency coordinate contains non-finite values.")

    n_uv = np.asarray(
        [
            img_xds.sizes["l"],
            img_xds.sizes["m"],
        ],
        dtype=np.int64,
    )

    delta_lm = np.asarray(
        img_xds.xr_img.get_lm_cell_size(),
        dtype=np.float64,
    )

    if delta_lm.shape != (2,):
        raise ValueError(
            "The image cell-size accessor must return two angular cell sizes; "
            f"received shape {delta_lm.shape}."
        )

    density_dtype = np.float32 if single_precision_gridding else np.float64

    # The current weighting kernels operate on one equalized polarization
    # plane. The final imaging weights are tiled over the requested image
    # correlations during the later degrid stage.
    n_weight_polarization = 1

    output_frequency = np.asarray([np.mean(frequency)], dtype=np.float64)

    weight_density_grid = np.zeros(
        (
            output_frequency.size,
            n_weight_polarization,
            n_uv[0],
            n_uv[1],
        ),
        dtype=density_dtype,
    )

    sum_weight = np.zeros(
        (
            output_frequency.size,
            n_weight_polarization,
        ),
        dtype=np.float64,
    )

    # ------------------------------------------------------------------
    # Accumulate every MS child belonging to this visibility partition.
    # ------------------------------------------------------------------
    datasets_gridded = 0

    for ms_name, ms_xds in ps_xdt.items():
        data_groups = ms_xds.attrs.get("data_groups", {})

        if ms_data_group_in_name not in data_groups:
            raise KeyError(
                f"Processing-set child {ms_name!r} does not contain data "
                f"group {ms_data_group_in_name!r}."
            )

        data_group = data_groups[ms_data_group_in_name]

        required_roles = (
            "uvw",
            "weight",
            "flag",
        )

        missing_roles = [role for role in required_roles if role not in data_group]

        if missing_roles:
            raise KeyError(
                f"Processing-set data group {ms_data_group_in_name!r} in "
                f"child {ms_name!r} is missing roles {missing_roles}."
            )

        required_variables = {role: data_group[role] for role in required_roles}

        missing_variables = [
            variable_name
            for variable_name in required_variables.values()
            if variable_name not in ms_xds
        ]

        if missing_variables:
            raise KeyError(
                f"Processing-set child {ms_name!r} is missing variables "
                f"{missing_variables}."
            )

        if "frequency" not in ms_xds.coords:
            raise KeyError(
                f"Processing-set child {ms_name!r} does not contain a "
                "'frequency' coordinate."
            )

        ms_frequency = np.asarray(
            ms_xds.coords["frequency"].values,
            dtype=np.float64,
        )

        if ms_frequency.ndim != 1:
            raise ValueError(
                f"The frequency coordinate for child {ms_name!r} must be "
                f"one-dimensional; received shape {ms_frequency.shape}."
            )

        uvw = np.asarray(ms_xds[data_group["uvw"]].values)

        # Make a copy because applying the flags must not mutate the raw
        # processing-set WEIGHT variable.
        data_weight = np.array(
            ms_xds[data_group["weight"]].values,
            copy=True,
        )

        flag = np.asarray(ms_xds[data_group["flag"]].values)

        if flag.shape != data_weight.shape:
            raise ValueError(
                f"FLAG and WEIGHT have different shapes for child "
                f"{ms_name!r}: {flag.shape} != {data_weight.shape}."
            )

        data_weight[flag == 1] = np.nan

        data_weight = _equalize_parallel_hand_weights(
            data_weight,
            casa_weighting_implementation,
            ms_xds.polarization.values,
        )

        if data_weight.shape[-1] != n_weight_polarization:
            raise ValueError(
                "Parallel-hand equalization must produce one weight "
                f"polarization; received shape {data_weight.shape} for "
                f"child {ms_name!r}."
            )

        grid_imaging_weights(
            weight_density_grid,
            sum_weight,
            uvw,
            data_weight,
            ms_frequency,
            n_uv,
            delta_lm,
            processing_function_threads=processing_function_threads,
            frequency_map=np.zeros(ms_frequency.size, dtype=np.int64),
            kernels=kernels,
        )

        datasets_gridded += 1

    if datasets_gridded == 0:
        raise RuntimeError(
            "No processing-set datasets were gridded into the local "
            "weight-density contribution."
        )

    # ------------------------------------------------------------------
    # Package the numerical output with coordinates and metadata.
    # ------------------------------------------------------------------
    result_xds = xr.Dataset(
        data_vars={
            "WEIGHT_DENSITY_GRID": xr.DataArray(
                weight_density_grid,
                dims=(
                    "frequency",
                    "weight_polarization",
                    "u",
                    "v",
                ),
                coords={
                    "frequency": output_frequency,
                    "weight_polarization": np.arange(
                        n_weight_polarization,
                        dtype=np.int64,
                    ),
                    "u": np.arange(n_uv[0], dtype=np.int64),
                    "v": np.arange(n_uv[1], dtype=np.int64),
                },
                attrs={
                    "description": (
                        "Partition-local contribution to the global "
                        "imaging-weight density grid."
                    ),
                },
            ),
            "SUM_WEIGHT": xr.DataArray(
                sum_weight,
                dims=(
                    "frequency",
                    "weight_polarization",
                ),
                coords={
                    "frequency": output_frequency,
                    "weight_polarization": np.arange(
                        n_weight_polarization,
                        dtype=np.int64,
                    ),
                },
                attrs={
                    "description": (
                        "Partition-local sum of flagged and equalized "
                        "visibility data weights."
                    ),
                },
            ),
        },
        attrs={
            "weighting": weight_params.get("weighting", "natural"),
            "robust": weight_params.get("robust"),
            "casa_weighting_implementation": (casa_weighting_implementation),
            "n_processing_set_datasets_gridded": datasets_gridded,
            "cell_size_l": float(delta_lm[0]),
            "cell_size_m": float(delta_lm[1]),
            "continuum_frequency_collapsed": True,
            "n_input_frequency_channels": int(frequency.size),
        },
    )

    return result_xds


@shares_param_docs
def degrid_imaging_weights_continuum(
    ps_xdt: xr.DataTree,
    img_xds: xr.Dataset,
    global_weighting_xds: xr.Dataset,
    imaging_weights_params: dict,
    ms_data_group_in_name: str = "base",
    ms_data_group_out_name: str = "imaging",
    ms_data_group_out_modified: dict | None = None,
    overwrite: bool = False,
    processing_function_threads: int = 1,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
) -> xr.DataTree:
    """Create per-visibility imaging weights from the global density grid.

    This function implements the partition-local numerical stage of the second
    distributed continuum weighting graph. It receives the globally accumulated
    collapsed weight-density grid and globally calculated Briggs factors, and
    degrids the common continuum plane onto each visibility channel.

    Parallel-hand data weights are flagged and equalized locally before
    degridding. The resulting single-polarization imaging weights are tiled over
    the original correlation axis and registered under the logical
    ``"weight_imaging"`` role in the requested output data group.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Local processing-set partition for which imaging weights are created.
        Changed in place: ``WEIGHT_IMAGING`` is created and registered for
        every MeasurementSet-like dataset it contains.

    img_xds : xarray.Dataset
        Image dataset providing image size and angular cell size. Its frequency
        coordinate is not required to equal the full global frequency axis.

    global_weighting_xds : xarray.Dataset
        Globally reduced weighting dataset containing

        ``WEIGHT_DENSITY_GRID``
            Dimensions ``(frequency, weight_polarization, u, v)``.

        ``SUM_WEIGHT``
            Dimensions ``(frequency, weight_polarization)``.

        ``BRIGGS_FACTORS``
            Dimensions
            ``(briggs_parameter, frequency, weight_polarization)``.

    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
        ``weighting_scope`` is ``"local"`` (default) for a density per
        frequency channel or ``"global"`` for one density across all selected
        channels in distributed continuum imaging. Natural weighting is
        independent of this scope.

    ms_data_group_in_name : str, optional
        Name of the processing-set input data group containing UVW, raw weights,
        and flags.

    ms_data_group_out_name : str, optional
        Name of the processing-set data group receiving the final imaging
        weights.

    ms_data_group_out_modified : dict, optional
        Mapping describing the output imaging-weight variable. Defaults to

        ``{"weight_imaging": "WEIGHT_IMAGING"}``.

    overwrite : bool, optional
        Whether an existing output variable may be replaced.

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
    None

    Notes
    -----
    This function does not calculate a density grid or Briggs factors. Those
    products must be calculated globally before this function is called.

    Global continuum weighting always uses a single density plane accumulated
    from all selected visibility channels.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)
        from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
            check_weight_density_method,
        )

        check_weight_density_method(imaging_weights_params)

    import copy

    import numpy as np
    import xarray as xr

    from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.grid_imaging_weights import (
        degrid_imaging_weights,
    )
    from astroviper.utils.data_group_tools import (
        create_ps_xdt_data_groups_in_and_out,
        modify_data_groups_ps_xdt,
    )

    # ------------------------------------------------------------------
    # Validate and normalize configuration.
    # ------------------------------------------------------------------
    if ms_data_group_out_modified is None:
        ms_data_group_out_modified = {
            "weight_imaging": "WEIGHT_IMAGING",
        }

    check_continuum_weight_density_products(
        global_weighting_xds, name="global_weighting_xds"
    )
    if "BRIGGS_FACTORS" not in global_weighting_xds:
        raise KeyError(
            "global_weighting_xds is missing required variable 'BRIGGS_FACTORS'."
        )

    weight_params = imaging_weights_params
    weighting = weight_params.get("weighting", "natural")
    global_density_da = global_weighting_xds["WEIGHT_DENSITY_GRID"]
    global_briggs_da = global_weighting_xds["BRIGGS_FACTORS"]

    expected_briggs_dims = (
        "briggs_parameter",
        "frequency",
        "weight_polarization",
    )

    if global_briggs_da.dims != expected_briggs_dims:
        raise ValueError(
            "BRIGGS_FACTORS has dimensions "
            f"{global_briggs_da.dims}; expected "
            f"{expected_briggs_dims}."
        )

    check_continuum_briggs_factor_shape(global_briggs_da, global_weighting_xds)

    # ------------------------------------------------------------------
    # Resolve the common image geometry used by the degridder.
    # ------------------------------------------------------------------
    for dimension_name in ("l", "m"):
        if dimension_name not in img_xds.sizes:
            raise ValueError(f"img_xds does not contain dimension {dimension_name!r}.")

    n_uv = np.asarray(
        [
            img_xds.sizes["l"],
            img_xds.sizes["m"],
        ],
        dtype=np.int64,
    )

    if (
        global_density_da.sizes["u"] != n_uv[0]
        or global_density_da.sizes["v"] != n_uv[1]
    ):
        raise ValueError(
            "The global density-grid geometry does not match img_xds: "
            f"density={(global_density_da.sizes['u'], global_density_da.sizes['v'])}, "
            f"image={(n_uv[0], n_uv[1])}."
        )

    delta_lm = np.asarray(
        img_xds.xr_img.get_lm_cell_size(),
        dtype=np.float64,
    )

    if delta_lm.shape != (2,):
        raise ValueError(
            "The image cell-size accessor must return two values; "
            f"received shape {delta_lm.shape}."
        )

    # Validate stored grid geometry when available.
    for attr_name, cell_size in (
        ("cell_size_l", delta_lm[0]),
        ("cell_size_m", delta_lm[1]),
    ):
        stored_value = global_weighting_xds.attrs.get(attr_name)

        if stored_value is not None and not np.isclose(
            float(stored_value),
            float(cell_size),
            rtol=1.0e-12,
            atol=0.0,
        ):
            raise ValueError(
                f"Global weighting metadata {attr_name!r}="
                f"{stored_value} does not match img_xds value "
                f"{cell_size}."
            )

    # ------------------------------------------------------------------
    # Create the input/output processing-set data groups.
    # ------------------------------------------------------------------
    ms_data_group_in, ms_data_group_out = create_ps_xdt_data_groups_in_and_out(
        ps_xdt,
        data_group_in_name=ms_data_group_in_name,
        data_group_out_name=ms_data_group_out_name,
        data_group_out_modified=copy.deepcopy(ms_data_group_out_modified),
        overwrite=overwrite,
    )

    casa_weighting_implementation = weight_params.get(
        "casa_weighting_implementation", False
    )

    datasets_processed = 0

    # ------------------------------------------------------------------
    # Degrid the global density onto every local visibility partition.
    # ------------------------------------------------------------------
    for ms_name, ms_xds in ps_xdt.items():
        if "frequency" not in ms_xds.coords:
            raise KeyError(
                f"Processing-set child {ms_name!r} does not contain a "
                "'frequency' coordinate."
            )

        local_frequency = np.asarray(
            ms_xds.coords["frequency"].values,
            dtype=np.float64,
        )

        if local_frequency.ndim != 1:
            raise ValueError(
                f"The frequency coordinate for child {ms_name!r} must "
                f"be one-dimensional; received "
                f"shape {local_frequency.shape}."
            )

        if not np.all(np.isfinite(local_frequency)):
            raise ValueError(
                f"The frequency coordinate for child {ms_name!r} "
                "contains non-finite values."
            )

        local_density_grid = np.asarray(global_density_da.values)
        local_briggs_factors = np.asarray(global_briggs_da.values)
        frequency_map = np.zeros(local_frequency.size, dtype=np.int64)

        required_input_variables = (
            ms_data_group_in["uvw"],
            ms_data_group_in["weight"],
            ms_data_group_in["flag"],
        )

        missing_input_variables = [
            variable_name
            for variable_name in required_input_variables
            if variable_name not in ms_xds
        ]

        if missing_input_variables:
            raise KeyError(
                f"Processing-set child {ms_name!r} is missing input "
                f"variables {missing_input_variables}."
            )

        uvw = np.asarray(ms_xds[ms_data_group_in["uvw"]].values)

        data_weight = prepare_local_data_weights(
            ms_xds,
            ms_data_group_in,
            casa_weighting_implementation=(casa_weighting_implementation),
        )

        if data_weight.shape[-1] != (global_density_da.sizes["weight_polarization"]):
            raise ValueError(
                f"Equalized raw weights for child {ms_name!r} contain "
                f"{data_weight.shape[-1]} polarization planes, but the "
                "global density grid contains "
                f"{global_density_da.sizes['weight_polarization']}."
            )

        imaging_weights = degrid_imaging_weights(
            local_density_grid,
            uvw,
            data_weight,
            local_briggs_factors,
            local_frequency,
            n_uv,
            delta_lm,
            processing_function_threads=(processing_function_threads),
            frequency_map=frequency_map,
            kernels=kernels,
        )

        imaging_weights = np.asarray(imaging_weights)

        expected_equalized_shape = data_weight.shape

        if imaging_weights.shape != expected_equalized_shape:
            raise ValueError(
                f"Degridded imaging weights for child {ms_name!r} have "
                f"shape {imaging_weights.shape}; expected "
                f"{expected_equalized_shape}."
            )

        if "polarization" not in ms_xds.sizes:
            raise ValueError(
                f"Processing-set child {ms_name!r} does not contain "
                "a polarization dimension."
            )

        n_polarization = int(ms_xds.sizes["polarization"])

        if imaging_weights.shape[-1] != 1:
            raise ValueError(
                "The current continuum weighting implementation expects "
                "one equalized weight-polarization plane before tiling; "
                f"received shape {imaging_weights.shape} for child "
                f"{ms_name!r}."
            )

        output_weights = np.repeat(
            imaging_weights,
            n_polarization,
            axis=-1,
        )

        output_weight_name = ms_data_group_out["weight_imaging"]

        reference_weight = ms_xds[ms_data_group_in["weight"]]

        if output_weights.shape != reference_weight.shape:
            raise ValueError(
                f"Final imaging weights for child {ms_name!r} have "
                f"shape {output_weights.shape}; expected the raw weight "
                f"shape {reference_weight.shape}."
            )

        ms_xds[output_weight_name] = xr.DataArray(
            output_weights,
            dims=reference_weight.dims,
            coords={
                dimension_name: reference_weight.coords[dimension_name]
                for dimension_name in reference_weight.dims
                if dimension_name in reference_weight.coords
            },
            attrs={
                "description": (
                    "Per-visibility continuum imaging weights derived "
                    "from the globally reduced UV-density grid."
                ),
                "weighting": weight_params.get("weighting", "natural"),
                "robust": weight_params.get("robust"),
            },
        )

        datasets_processed += 1

    if datasets_processed == 0:
        raise RuntimeError("No processing-set datasets were assigned imaging weights.")

    modify_data_groups_ps_xdt(
        ps_xdt,
        data_group_out_name=ms_data_group_out_name,
        data_group_out=ms_data_group_out,
        description=(
            "Continuum imaging weights derived from the globally reduced "
            "weight-density grid and global Briggs factors."
        ),
    )


@shares_param_docs
def calculate_imaging_weights(
    ps_xdt: xr.DataTree,
    img_xds: xr.Dataset,
    imaging_weights_params: dict,
    ms_data_group_in_name: str = "base",
    ms_data_group_out_name: str = "imaging",
    ms_data_group_out_modified: dict | None = None,
    overwrite: bool = False,
    single_precision_gridding: bool = False,
    return_weight_density_grid: bool = False,
    processing_function_threads: int = 1,
    truncate_uv_cells: bool = False,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
) -> None | np.ndarray:
    """
    Calculate imaging weights for interferometric data.

    Grids per-visibility data weights from a Processing Set (``ps_xdt`` as an
    xarray ``DataTree``), applies the chosen weighting scheme, and degrids the
    weights back onto the constituent MeasurementSet-like datasets in the tree.
    Prior to gridding, parallel-hand correlation weights are *equalized* into a
    single weight per visibility — see Notes and
    :func:`_equalize_parallel_hand_weights` for the formal derivation.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Processing Set DataTree containing one or more MeasurementSet-like xarray
        Datasets. Each Dataset must include the fields referenced by the data
        group parameters and ``grid_params`` (e.g., UVW, WEIGHT, FLAG, frequency).
    img_xds : xarray.Dataset
        Image xarray Dataset containing image parameters (e.g., image size, cell
        size).
    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
        ``weighting_scope`` is ``"local"`` (default) for a density per
        frequency channel or ``"global"`` for one density across all selected
        channels in distributed continuum imaging. Natural weighting is
        independent of this scope.
    ms_data_group_in_name : str, default ``"base"``
        Name of the input data group.
    ms_data_group_out_name : str, default ``"imaging"``
        Name of the output data group.
    ms_data_group_out_modified : dict, optional
        Mapping of output variable names; the ``"weight_imaging"`` key sets the
        name of the output imaging-weight variable. Defaults to
        ``{"weight_imaging": "WEIGHT_IMAGING"}``.
    overwrite : bool, default ``False``
        If True, an existing data variable may be overwritten.
    single_precision_gridding : bool, default ``False``
        If True, use single precision for the weight-density grid (Briggs path
        only; ignored for natural weighting).
    return_weight_density_grid : bool, default ``False``
        If True *and* the weighting scheme requires gridding (Briggs/uniform),
        also return the 2D weight-density grid (useful for debugging). Ignored
        for natural weighting, which always returns ``None``.
    processing_function_threads : int, default ``1``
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
    truncate_uv_cells : bool, default ``False``
        If True, assign shifted UV coordinates to density cells by integer
        truncation, matching CASA continuum weighting. If False, use the
        nearest-cell convention used by cube and continuum weighting.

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
    weight_density_grid : numpy.ndarray, optional
        Only returned if ``return_weight_density_grid=True`` and the weighting
        scheme is Briggs-like. Array of shape ``(n_chan, 1, n_u, n_v)`` containing
        the weight-density grid.

    Notes
    -----
    - **Natural weighting**: No gridding is performed. Per-visibility weights are
      only equalized across the parallel-hand correlation pair (see
      :func:`_equalize_parallel_hand_weights`) and written to the output data
      group. The values themselves are not rescaled.
    - **Uniform weighting**: Implemented as Briggs with ``robust = -2.0``.
    - **Briggs weighting**: Equalized weights are scaled by robust-dependent
      factors computed from the weight-density grid and the channel-wise
      ``sum_weight``.
    - Flagged visibilities (``flag == 1``) are set to ``NaN`` *in place* on the
      input weight array prior to equalization (memory-constrained design — the
      input weights are mutated by this function).
    - Polarization handling:
        * 2 polarizations (XX, YY or RR, LL): parallel-hand pair is equalized.
        * 4 polarizations (XX, XY, YX, YY): parallel-hand pair (XX, YY) is
          equalized and the resulting weight is applied to all four
          polarizations. Cross-hand weights are not separately equalized in this
          implementation; see Moellenbrock 2025 "A Small Complication" for the
          rationale and caveats. A sample flagged in any of the four
          correlations is dropped for all of them.
    - The equalization formula is selected by
      ``imaging_weights_params["casa_weighting_implementation"]`` (see Parameters
      above).

    See Also
    --------
    _equalize_parallel_hand_weights : Parallel-hand weight equalization.
    grid_imaging_weights : Grid per-visibility weights onto a UV grid.
    degrid_imaging_weights : Interpolate imaging weights from the UV grid back to
        visibilities.
    calculate_briggs_params : Compute robust scaling factors for Briggs weighting.

    References
    ----------
    Moellenbrock, G. (2025). "Weights Equalization Analysis of Correlation
    Combinations for Stokes Parameters."

    Examples
    --------
    >>> calculate_imaging_weights(
    ...     ps_xdt,
    ...     img_xds,
    ...     imaging_weights_params={"weighting": "briggs", "robust": 0.5},
    ...     ms_data_group_in_name="base",
    ... )
    """

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CUBE_SINGLE_FIELD)

    from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.briggs_weighting import (
        calculate_briggs_params,
    )
    from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.grid_imaging_weights import (
        degrid_imaging_weights,
        grid_imaging_weights,
    )
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        get_frequency_map,
    )
    from astroviper.utils.data_group_tools import (
        create_ps_xdt_data_groups_in_and_out,
        modify_data_groups_ps_xdt,
    )

    if ms_data_group_out_modified is None:
        ms_data_group_out_modified = {"weight_imaging": "WEIGHT_IMAGING"}

    _imaging_weights_params = copy.deepcopy(imaging_weights_params)
    _ms_data_group_out_modified = copy.deepcopy(ms_data_group_out_modified)

    casa_weighting_implementation = _imaging_weights_params.get(
        "casa_weighting_implementation", False
    )

    ms_data_group_in, ms_data_group_out = create_ps_xdt_data_groups_in_and_out(
        ps_xdt,
        data_group_in_name=ms_data_group_in_name,
        data_group_out_name=ms_data_group_out_name,
        data_group_out_modified=_ms_data_group_out_modified,
        overwrite=overwrite,
    )

    # for natural weighting, we can skip the gridding and degridding operations
    if _imaging_weights_params.get("weighting", "natural") == "natural":
        logger.debug(
            "Calculating natural imaging weights (parallel-hand equalization only; "
            "no rescaling of data weights)."
        )

        # fill visibility column
        for ms_xdt in ps_xdt.values():
            data_weight = ms_xdt[ms_data_group_in["weight"]].values
            data_weight[ms_xdt[ms_data_group_in["flag"]] == 1] = np.nan
            data_weight = _equalize_parallel_hand_weights(
                data_weight,
                casa_weighting_implementation,
                ms_xdt.polarization.values,
            )

            n_pol = ms_xdt.sizes["polarization"]
            ms_xdt[ms_data_group_out["weight_imaging"]] = xr.DataArray(
                np.tile(data_weight, (1, 1, 1, n_pol)),
                dims=ms_xdt[ms_data_group_out["weight"]].dims,
            )

        modify_data_groups_ps_xdt(
            ps_xdt,
            data_group_out_name=ms_data_group_out_name,
            data_group_out=ms_data_group_out,
            description=(
                "Natural imaging weights; parallel-hand correlation weights "
                "equalized, values otherwise not rescaled."
            ),
        )

        return

    # Briggs (and uniform, routed above) requires the weight-density grid and
    # robust factors, so we grid and degrid here.
    n_uv = np.array([img_xds.sizes["l"], img_xds.sizes["m"]])
    delta_lm = img_xds.xr_img.get_lm_cell_size()
    n_imag_chan = img_xds.sizes["frequency"]
    if single_precision_gridding:
        dtype = np.float32
    else:
        dtype = np.float64
    weight_density_grid = np.zeros((n_imag_chan, 1, n_uv[0], n_uv[1]), dtype=dtype)
    sum_weight = np.zeros((n_imag_chan, 1), dtype=np.double)

    # Grid the weights.
    for ms_xdt in ps_xdt.values():
        uvw = ms_xdt[ms_data_group_in["uvw"]].values
        data_weight = ms_xdt[ms_data_group_in["weight"]].values
        data_weight[ms_xdt[ms_data_group_in["flag"]] == 1] = np.nan
        data_weight = _equalize_parallel_hand_weights(
            data_weight, casa_weighting_implementation, ms_xdt.polarization.values
        )

        freq_chan = ms_xdt.frequency.values
        # Same physical channel assignment as the visibility / PSF gridders,
        # so the weight density is accumulated on the image channel planes.
        frequency_map = get_frequency_map(img_xds, ms_xdt)

        grid_imaging_weights(
            weight_density_grid,
            sum_weight,
            uvw,
            data_weight,
            freq_chan,
            n_uv,
            delta_lm,
            processing_function_threads=processing_function_threads,
            truncate_uv_cells=truncate_uv_cells,
            frequency_map=frequency_map,
            kernels=kernels,
        )

    briggs_factors = calculate_briggs_params(
        weight_density_grid, sum_weight, _imaging_weights_params
    )  # 2 x chan x pol

    # Degrid the weights.
    for ms_xdt in ps_xdt.values():
        uvw = ms_xdt[ms_data_group_in["uvw"]].values
        data_weight = ms_xdt[ms_data_group_in["weight"]].values
        data_weight[ms_xdt[ms_data_group_in["flag"]] == 1] = np.nan
        data_weight = _equalize_parallel_hand_weights(
            data_weight, casa_weighting_implementation, ms_xdt.polarization.values
        )

        freq_chan = ms_xdt.frequency.values
        frequency_map = get_frequency_map(img_xds, ms_xdt)

        imaging_weights = degrid_imaging_weights(
            weight_density_grid,
            uvw,
            data_weight,
            briggs_factors,
            freq_chan,
            n_uv,
            delta_lm,
            processing_function_threads=processing_function_threads,
            truncate_uv_cells=truncate_uv_cells,
            frequency_map=frequency_map,
            kernels=kernels,
        )

        n_pol = ms_xdt.sizes["polarization"]
        ms_xdt[ms_data_group_out["weight_imaging"]] = xr.DataArray(
            np.tile(imaging_weights, (1, 1, 1, n_pol)),
            dims=ms_xdt[ms_data_group_out["weight"]].dims,
        )

    modify_data_groups_ps_xdt(
        ps_xdt,
        data_group_out_name=ms_data_group_out_name,
        data_group_out=ms_data_group_out,
        description=(
            f"Imaging weights with weighting={_imaging_weights_params.get('weighting', 'natural')}, robust={_imaging_weights_params.get('robust')}; "
            "parallel-hand correlation weights equalized, then rescaled by "
            "robust-dependent factors computed from the weight-density grid and "
            "channel-wise sum of data weights."
        ),
    )

    if return_weight_density_grid:
        return weight_density_grid
    else:
        return
