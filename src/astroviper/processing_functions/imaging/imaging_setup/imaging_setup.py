import time

import numpy as np

from astroviper.utils.param_docs import shares_param_docs


def _get_reference_frequency(image_params):
    """Return ``image_params["reference_frequency"]`` in Hz. Distributed
    callers must supply one common reference frequency before partitioning.
    """
    from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
        check_reference_frequency,
    )

    check_reference_frequency(
        image_params["reference_frequency"], allow_one_element=True
    )
    return float(np.asarray(image_params["reference_frequency"]).reshape(()))


def _validate_n_taylor_terms(n_taylor_terms):
    """Return ``n_taylor_terms``, a Python or NumPy integer of at least 1, as an int."""
    from astroviper.processing_functions.imaging.config_check._common import (
        require_integer,
    )

    require_integer("n_taylor_terms", n_taylor_terms, minimum=1)
    return int(n_taylor_terms)


def _validate_continuum_parameters(image_params):
    """Validate and return ``(n_taylor_terms, reference_frequency)``."""
    from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
        check_continuum_basis,
    )

    check_continuum_basis(image_params)
    return int(image_params["n_taylor_terms"]), float(
        np.asarray(image_params["reference_frequency"]).reshape(())
    )


def _imaging_weights_are_available(
    ps_xdt,
    processing_set_data_group_name,
):
    """Return True when every selected dataset has accessible imaging weights."""
    datasets_checked = 0

    for ms_name, ms_xdt in ps_xdt.items():
        data_groups = ms_xdt.attrs.get("data_groups", {})

        if processing_set_data_group_name not in data_groups:
            raise KeyError(
                f"Data group {processing_set_data_group_name!r} is missing "
                f"from processing-set child {ms_name!r}."
            )

        datasets_checked += 1

        data_group = data_groups[processing_set_data_group_name]
        weight_name = data_group.get("weight_imaging")

        if weight_name is None or weight_name not in ms_xdt:
            return False

    if datasets_checked == 0:
        raise RuntimeError("No processing-set datasets were available for imaging.")

    return True


def _attach_continuum_metadata(
    img_xds,
    *,
    n_taylor_terms,
    reference_frequency,
    continuum_mode,
):
    """Attach validated Taylor-expansion metadata to the image dataset."""
    img_xds.attrs["continuum_imaging"] = {
        "continuum_mode": continuum_mode,
        "n_taylor_terms": int(n_taylor_terms),
        "reference_frequency": float(reference_frequency),
        "n_residual_taylor_terms": int(n_taylor_terms),
        "n_psf_taylor_terms": int(2 * n_taylor_terms - 1),
    }
    return img_xds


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


@shares_param_docs
def convert_primary_beam_to_reference_frequency(
    img_xds,
    *,
    image_params,
    reference_frequency,
    n_taylor_terms,
    float_dtype,
    image_data_group_in_name="residual",
    make_primary_beam_taylor=True,
    channel_imaging_weight_sums=None,
    channel_lookup_frequency_max=None,
):
    """Build the static and polynomial primary-beam products needed by MFS.

    CASA's standard-gridder MFS path evaluates ``pb.tt0`` on the singleton
    Taylor image at its spectral coordinate, i.e. at the MT-MFS reference
    frequency.  The reference PB is independent of visibility partitioning and
    imaging weights, so it is retained as a non-additive static product.

    When ``make_primary_beam_taylor`` is true, the frequency-dependent beam is
    additionally projected onto the same Taylor basis and with the same
    post-flagging imaging-weight sums ``s_nu`` as the apparent sky. This is the
    CASA ``widebandpbcor`` weighted polynomial fit, with AstroViper deriving its
    ``weightlist`` directly from ``WEIGHT_IMAGING``. This task-local function
    stores additive polynomial-fit numerators and spectral moments. Distributed
    MFS performs this projection in each first-cycle map task, reduces those
    additive products, and fits the polynomial in the first append node. Channel
    beams are evaluated and accumulated one at a time; peak spatial working
    memory therefore depends on Taylor order, not channel count. The Airy lookup
    frequency bound is kept fixed across the task to
    preserve the beam samples of the previous batched evaluation. Runs without
    restoration skip that projection.

    ``n_taylor_terms`` and ``reference_frequency`` are the supplied Taylor basis
    already validated at the setup boundary. Do not infer a different order or
    repeat configuration validation while constructing these runtime products.

    Parameters
    ----------
    img_xds : xarray.Dataset
        MFS image with ``time``, ``polarization``, ``l`` and ``m``
        coordinates, ``frequency`` with ``make_primary_beam_taylor``, and the
        data group ``image_data_group_in_name``. Modified in place.
    image_params : dict
        Image geometry and primary-beam prescription: ``image_size`` and
        ``cell_size`` (the beam is centred at ``image_size // 2``),
        ``primary_beam_model`` (``"airy"``, the default, or ``"casa_airy"``),
        ``list_dish_diameters`` and ``list_blockage_diameters`` in metres
        (default ``[10.7]`` and ``[0.75]``), ``primary_beam_ipower`` (default
        2) and, for ``"casa_airy"``, ``primary_beam_max_radius_1ghz``. The
        dictionary is not modified.
    reference_frequency : float
        Taylor reference frequency in Hz: the reference beam is evaluated
        there, and the fit expands in
        ``(frequency - reference_frequency) / reference_frequency``.
    n_taylor_terms : int
        Number of Taylor terms of the fit.
    float_dtype : numpy.dtype
        Precision of the evaluated beams (``PRIMARY_BEAM_REFERENCE``); the
        Taylor-fit products are float64.
    image_data_group_in_name : str, optional
        Image data group that gets the ``primary_beam_reference`` role.
        Default ``"residual"``.
    make_primary_beam_taylor : bool, optional
        Collect the first-cycle inputs needed for primary-beam Taylor products.
        Distributed MFS and MVC form additive Taylor-fit inputs in map tasks,
        fit the globally reduced beam in the first append node, and keep the
        fitted diagnostic outside the iterative image and static cache.
    channel_imaging_weight_sums : xarray.DataArray or None, optional
        Imaging-weight sums with exactly the dimensions ``frequency`` and
        ``polarization`` and the image's coordinates, as
        :func:`mfs_channel_imaging_weight_sums` makes them; required with
        ``make_primary_beam_taylor``. Default ``None``.
    channel_lookup_frequency_max : array_like or None, optional
        Upper frequency in Hz of the Airy lookup table of each image channel,
        one finite value per channel, not below the channel's frequency.
        Default ``None``: the largest channel frequency for every channel.

    Returns
    -------
    xarray.Dataset
        ``img_xds`` with ``PRIMARY_BEAM_REFERENCE`` (``time, polarization, l,
        m``), the beam at ``reference_frequency``, as the
        ``primary_beam_reference`` role of ``image_data_group_in_name``, and,
        with ``make_primary_beam_taylor``, the additive Taylor-fit products
        ``MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR`` (``time, taylor_term,
        polarization, l, m``) and ``MFS_PRIMARY_BEAM_FIT_MOMENTS`` (``time,
        psf_taylor_order, polarization``, with ``2 * n_taylor_terms - 1``
        orders).

    Raises
    ------
    KeyError
        If ``img_xds`` has no data group ``image_data_group_in_name``.
    ValueError
        With ``make_primary_beam_taylor``, if the image frequencies are not a
        nonempty one-dimensional array of finite values, if
        ``channel_imaging_weight_sums`` is ``None``, does not have exactly the
        dimensions ``frequency`` and ``polarization``, differs from the image
        in either coordinate or has a value that is not finite or is negative,
        or if ``channel_lookup_frequency_max`` does not have one finite value
        per channel, none below its channel's frequency.
    """
    import numpy as np
    import xarray as xr

    from astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam import (
        evaluate_primary_beam,
    )

    data_groups = img_xds.attrs.get("data_groups", {})

    if image_data_group_in_name not in data_groups:
        raise KeyError(f"Image data group {image_data_group_in_name!r} is missing.")

    image_data_group = data_groups[image_data_group_in_name]

    reference_frequency = float(reference_frequency)
    dish_diameters = image_params.get("list_dish_diameters")
    blockage_diameters = image_params.get("list_blockage_diameters")
    if dish_diameters is None:
        dish_diameters = np.asarray([10.7])
    if blockage_diameters is None:
        blockage_diameters = np.asarray([0.75])

    pb_image_params = {
        **image_params,
        "image_center": (np.asarray(image_params["image_size"]) // 2).tolist(),
    }
    pb_params = {
        "list_dish_diameters": np.asarray(dish_diameters),
        "list_blockage_diameters": np.asarray(blockage_diameters),
        "ipower": image_params.get("primary_beam_ipower", 2),
    }
    common_coords = {
        dim: img_xds.coords[dim]
        for dim in ("time", "polarization", "l", "m")
        if dim in img_xds.coords
    }
    if make_primary_beam_taylor:
        channel_frequencies = np.asarray(img_xds.frequency.values, dtype=np.float64)
        if channel_frequencies.ndim != 1 or channel_frequencies.size == 0:
            raise ValueError("MFS primary-beam fitting requires channel frequencies.")
        if not np.all(np.isfinite(channel_frequencies)):
            raise ValueError("MFS primary-beam frequencies must be finite.")
        if channel_imaging_weight_sums is None:
            raise ValueError(
                "channel_imaging_weight_sums is required when constructing the "
                "MFS primary-beam Taylor fit."
            )
        if set(channel_imaging_weight_sums.dims) != {
            "frequency",
            "polarization",
        }:
            raise ValueError(
                "channel_imaging_weight_sums must have frequency and polarization "
                "dimensions."
            )
        channel_imaging_weight_sums = channel_imaging_weight_sums.transpose(
            "frequency", "polarization"
        )
        if not np.array_equal(
            channel_imaging_weight_sums.frequency.values,
            img_xds.frequency.values,
        ):
            raise ValueError(
                "channel_imaging_weight_sums frequency coordinates must match the "
                "MFS image."
            )
        if not np.array_equal(
            channel_imaging_weight_sums.polarization.values,
            img_xds.polarization.values,
        ):
            raise ValueError(
                "channel_imaging_weight_sums polarization coordinates must match "
                "the MFS image."
            )
        spectral_weights = np.asarray(
            channel_imaging_weight_sums.values, dtype=np.float64
        )
        if not np.all(np.isfinite(spectral_weights)) or np.any(spectral_weights < 0):
            raise ValueError(
                "MFS channel imaging-weight sums must be finite and non-negative."
            )

        x_frequency = (channel_frequencies - reference_frequency) / (
            reference_frequency
        )
        n_moments = 2 * n_taylor_terms - 1

        # Accumulate directly into Taylor images. Stream each channel's
        # beam and reuse one float64 weighted plane across terms/polarizations,
        # rather than allocating channel x polarization x l x m products.
        numerator = np.zeros(
            (
                img_xds.sizes["time"],
                n_taylor_terms,
                img_xds.sizes["polarization"],
                *pb_image_params["image_size"],
            ),
            dtype=np.float64,
        )
        weighted_beam = np.empty(pb_image_params["image_size"], dtype=np.float64)
        if channel_lookup_frequency_max is None:
            channel_lookup_frequency_max = np.full(
                channel_frequencies.shape, channel_frequencies.max()
            )
        else:
            channel_lookup_frequency_max = np.asarray(
                channel_lookup_frequency_max, dtype=np.float64
            )
            if (
                channel_lookup_frequency_max.shape != channel_frequencies.shape
                or not np.all(np.isfinite(channel_lookup_frequency_max))
                or np.any(channel_lookup_frequency_max < channel_frequencies)
            ):
                raise ValueError(
                    "MFS beam lookup bounds must cover their channel frequencies."
                )
        for channel, frequency in enumerate(channel_frequencies):
            channel_data = evaluate_primary_beam(
                np.asarray([frequency]),
                img_xds.polarization.values,
                pb_params,
                pb_image_params,
                dtype=float_dtype,
                lookup_frequency_max=channel_lookup_frequency_max[channel],
            )[0, 0]
            for polarization in range(img_xds.sizes["polarization"]):
                np.multiply(
                    channel_data[polarization],
                    spectral_weights[channel, polarization],
                    out=weighted_beam,
                    dtype=np.float64,
                )
                for order in range(n_taylor_terms):
                    numerator[:, order, polarization] += weighted_beam
                    if order + 1 < n_taylor_terms:
                        weighted_beam *= x_frequency[channel]
            # Release this view before evaluating the next channel's beam.
            del channel_data
        del weighted_beam

        # These spectral moments have no spatial axes and remain small even
        # for many channels. Keep their existing reduction and normalization.
        moments = np.stack(
            [
                np.sum(
                    spectral_weights * x_frequency[:, None] ** order,
                    axis=0,
                )
                for order in range(n_moments)
            ],
            axis=0,
        )
        moments = np.broadcast_to(
            moments[None, :, :],
            (img_xds.sizes["time"], n_moments, img_xds.sizes["polarization"]),
        ).copy()
        img_xds["MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR"] = xr.DataArray(
            numerator,
            dims=("time", "taylor_term", "polarization", "l", "m"),
            coords={
                **common_coords,
                "taylor_term": np.arange(n_taylor_terms, dtype=np.int64),
            },
            attrs={
                "description": (
                    "Additive imaging-weighted MFS primary-beam Taylor-fit numerator."
                ),
                "reference_frequency": reference_frequency,
                "spectral_weighting": "post_flagging_imaging_weight_sum",
            },
        )
        img_xds["MFS_PRIMARY_BEAM_FIT_MOMENTS"] = xr.DataArray(
            moments,
            dims=("time", "psf_taylor_order", "polarization"),
            coords={
                key: value
                for key, value in common_coords.items()
                if key in ("time", "polarization")
            }
            | {"psf_taylor_order": np.arange(n_moments, dtype=np.int64)},
            attrs={
                "description": (
                    "Additive imaging-weighted MFS primary-beam Taylor-fit moments."
                ),
                "reference_frequency": reference_frequency,
                "spectral_weighting": "post_flagging_imaging_weight_sum",
            },
        )
    reference_data = evaluate_primary_beam(
        np.asarray([reference_frequency]),
        img_xds.polarization.values,
        pb_params,
        pb_image_params,
        dtype=float_dtype,
    )[0, 0, ...][None, ...]
    reference_data = np.broadcast_to(
        reference_data,
        (img_xds.sizes["time"], *reference_data.shape[1:]),
    )
    reference_primary_beam = xr.DataArray(
        reference_data,
        dims=("time", "polarization", "l", "m"),
        coords=common_coords,
        name="PRIMARY_BEAM_REFERENCE",
        attrs={
            "description": "MFS primary beam evaluated at the reference frequency.",
            "beam_model": image_params.get("primary_beam_model", "airy"),
            "dish_diameters_m": np.asarray(dish_diameters).tolist(),
            "blockage_diameters_m": np.asarray(blockage_diameters).tolist(),
            "type": "primary_beam",
            "method": "airy_disk",
            "continuum_mode": "mfs",
            "continuum_pb_order": 0,
            "reference_frequency": reference_frequency,
            "frequency_interpretation": "direct_reference_frequency_evaluation",
        },
    )

    img_xds["PRIMARY_BEAM_REFERENCE"] = reference_primary_beam

    image_data_group["primary_beam_reference"] = "PRIMARY_BEAM_REFERENCE"

    return img_xds


@shares_param_docs
def imaging_setup_continuum_single_field(
    ps_xdt,
    img_xds,
    image_params,
    imaging_weights_params,
    continuum_mode="mfs",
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
    """Prepare static products for one continuum partition.

    Reuse prepared imaging weights or calculate local weights when absent,
    attach continuum metadata, and build the primary beam and UV sampling
    grids. MFS produces ``2*n_taylor_terms-1`` Taylor sampling planes; MVC
    retains frequency planes for map-local FFT and Taylor conversion. Residual
    calculation and global beam fitting follow in later stages.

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
    ps_xdt : xarray.DataTree or mapping
        Processing-set partition containing the visibility data and previously
        prepared imaging weights.
    img_xds : xarray.Dataset
        Empty continuum image dataset. On return, the dataset contains the
        partition-local static imaging products.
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
    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
        ``weighting_scope`` is ``"local"`` for a density per
        frequency channel or ``"global"`` for one density across all selected
        channels in distributed continuum imaging. Natural weighting is
        independent of this scope.
    processing_set_data_group_name : str, optional
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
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
    image_data_group_out_name : str, optional
        Name of the continuum image data group. Defaults to ``"residual"``.
    make_primary_beam_taylor : bool, optional
        Collect the first-cycle inputs needed for primary-beam Taylor products.
        Distributed MFS and MVC form additive Taylor-fit inputs in map tasks,
        fit the globally reduced beam in the first append node, and keep the
        fitted diagnostic outside the iterative image and static cache.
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
        Dataset containing MFS Taylor or MVC frequency UV-sampling products,
        the primary beam, and continuum metadata.
    return_df : pandas.DataFrame
        One-row timing dataframe summarizing the setup stage.

    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    import pandas as pd
    import toolviper.utils.logger as logger

    from astroviper.processing_functions.imaging.config_check import (
        CONTINUUM_SINGLE_FIELD,
    )
    from astroviper.processing_functions.imaging.imager_registry import (
        IMAGERS,
        imager_name,
    )

    imager = IMAGERS[imager_name(CONTINUUM_SINGLE_FIELD, continuum_mode)]

    if image_data_variables_keep is None:
        image_data_variables_keep = []

    if single_precision_image:
        float_dtype = np.float32
        complex_dtype = np.complex64
    else:
        float_dtype = np.float64
        complex_dtype = np.complex128

    ps_data_group_name = processing_set_data_group_name

    n_taylor_terms = image_params["n_taylor_terms"]
    reference_frequency = image_params["reference_frequency"]

    img_xds = _attach_continuum_metadata(
        img_xds,
        n_taylor_terms=n_taylor_terms,
        reference_frequency=reference_frequency,
        continuum_mode=continuum_mode,
    )

    # Create the residual group up front. The local Taylor PSFs, primary beam,
    # and later residual Taylor products are registered under this group.
    data_groups = img_xds.attrs.setdefault("data_groups", {})

    if image_data_group_out_name not in data_groups:
        img_xds.attrs["type"] = "image_dataset"
        img_xds = img_xds.xr_img.add_data_group(
            new_data_group_name=image_data_group_out_name,
            new_data_group={
                "description": (
                    "Chunk-local continuum Taylor PSF and residual products."
                ),
            },
        )

        logger.debug("continuum img_xds size " + str(img_xds.nbytes / 1.0e9) + " GB")

    # -------------------------------------------------------------
    # Load imaging weights from memory or calculate them
    # -------------------------------------------------------------

    start = time.time()

    # Determine whether the weights are already available
    weights_available = _imaging_weights_are_available(
        ps_xdt,
        processing_set_data_group_name,
    )

    weights_were_calculated = False

    # if weights are not available, we compute them locally
    if not weights_available:
        from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights import (
            calculate_imaging_weights,
        )

        # calculate weights per channel
        calculate_imaging_weights(
            ps_xdt,
            img_xds,
            imaging_weights_params=imaging_weights_params,
            return_weight_density_grid=False,
            ms_data_group_in_name=processing_set_data_group_name,
            ms_data_group_out_name=processing_set_data_group_name,
            ms_data_group_out_modified={
                "weight_imaging": "WEIGHT_IMAGING",
            },
            overwrite=True,
            processing_function_threads=processing_function_threads,
            input_checked=True,
            kernels=kernels,
        )

        weights_were_calculated = True

    # if they are available, we just load the weights
    else:
        for ms_name, ms_xdt in ps_xdt.items():
            data_groups = ms_xdt.attrs.get("data_groups", {})

            if processing_set_data_group_name not in data_groups:
                raise KeyError(
                    f"Data group {processing_set_data_group_name!r} is missing "
                    f"from processing-set child {ms_name!r}."
                )

            weight_name = data_groups[processing_set_data_group_name].get(
                "weight_imaging"
            )

            if weight_name is None:
                raise KeyError(
                    f"Imaging weights have not been registered for "
                    f"processing-set child {ms_name!r}."
                )

            if weight_name not in ms_xdt:
                raise KeyError(
                    f"Registered imaging-weight variable {weight_name!r} is absent "
                    f"from processing-set child {ms_name!r}."
                )

    T_weights = time.time() - start

    # -------------------------------------------------------------
    # Chunk-local Taylor PSF/Hessian products and the primary beam
    # -------------------------------------------------------------
    (
        img_xds,
        point_spread_function_return_df,
        T_make_point_spread_function,
        T_primary_beam,
    ) = imager.imaging_setup(
        ps_xdt,
        img_xds,
        image_params,
        n_taylor_terms=n_taylor_terms,
        reference_frequency=reference_frequency,
        processing_set_data_group_name=processing_set_data_group_name,
        ps_data_group_name=ps_data_group_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_variables_keep=image_data_variables_keep,
        make_primary_beam_taylor=make_primary_beam_taylor,
        gridding_kernel_params=gridding_kernel_params,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        complex_dtype=complex_dtype,
        float_dtype=float_dtype,
        gridder=gridder,
        kernels=kernels,
    )

    # -------------------------------------------------------------
    # Correlation -> Stokes
    # -------------------------------------------------------------

    # Deliberately no point_spread_function_gaussian_fit here. The correct beam
    # is fitted from the globally reduced zeroth-order Taylor PSF.

    return_df = pd.DataFrame(
        {
            "T_weights": [T_weights],
            "T_make_point_spread_function": [T_make_point_spread_function],
            "T_primary_beam": [T_primary_beam],
            "T_psf_fit": [0.0],
            "n_taylor_terms": [n_taylor_terms],
            "n_psf_taylor_terms": [2 * n_taylor_terms - 1],
            "reference_frequency": [reference_frequency],
            "imaging_weights_calculated": [weights_were_calculated],
        }
    )

    # Avoid duplicate columns between the setup-level summary and the
    # fine-grained PSF timing dataframe. Duplicate names cause
    # return_df[column] to return a DataFrame instead of a Series.
    overlapping_columns = return_df.columns.intersection(
        point_spread_function_return_df.columns
    )

    if len(overlapping_columns) > 0:
        point_spread_function_return_df = point_spread_function_return_df.drop(
            columns=list(overlapping_columns)
        )

    return_df = pd.concat(
        [return_df, point_spread_function_return_df],
        axis=1,
    )

    return img_xds, return_df


@shares_param_docs
def imaging_setup_single_field(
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
    psf_fitting_method="astroviper",
    gridding_kernel_params=None,
    primary_beam_params=None,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
    gridder="anti_alias",
):
    """Perform the once-per-chunk imaging setup before the imaging cycle loop.

    Everything here is independent of the sky model and therefore only needs to
    be computed a single time per chunk:

    * the imaging weights (calculated on the unmasked visibilities),
    * the UV-sampling grid and its inverse transform, giving the
      ``POINT_SPREAD_FUNCTION`` plus its Gaussian beam fit, and
    * the primary beam.

    The dirty image and the residual visibilities are NOT made here -- they are
    per-cycle work done by
    :func:`~astroviper.processing_functions.imaging.residual_update.residual_update.residual_update_cube_single_field`.
    The image dataset is returned in the Stokes basis (the state the first
    residual update expects), with the residual data group created and
    populated with the PSF and primary beam.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Visibility data.  Auto-correlations are dropped in place while gridding
        the UV-sampling function.
    img_xds : xarray.Dataset
        Image dataset to populate with the PSF and primary beam.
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
    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
        ``weighting_scope`` is ``"local"`` for a density per
        frequency channel or ``"global"`` for one density across all selected
        channels in distributed continuum imaging. Natural weighting is
        independent of this scope.
    processing_set_data_group_name : str, optional
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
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
    image_data_group_out_name : str, optional
        Image data group that the PSF, primary beam and residual image are
        registered under.  Default ``"residual"``.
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
        at 1.05) is refused. The kernel of the
        former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,
        not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``
        uses no kernel: ``gridding_kernel_params`` must then be ``None``.
    primary_beam_params : dict, optional
        The primary beam of the imager, the power pattern that gives the clean
        mask and the primary beam correction: ``telescope`` (``"alma"``,
        ``"aca"`` or ``"ngvla"``, the textbook obscured Airy disk with the
        diameters of :func:`~astroviper.utils.beam_models.airy_disk_model`, no
        cut; ``"vla"``, the EVLA beam polynomial of CASA's ``PBMath1DEVLA``,
        with the coefficients CASA picks for each channel (of its two 10052 MHz
        rows, the first), at the exact radius and zero beyond 58 arcmin at
        1 GHz, past the 5 percent power level its polynomials were fitted
        to), ``effective_dish_diameter`` and
        ``blockage_diameter`` (metres; refused for ``"vla"``) and
        ``max_rad_1GHz`` (radians at 1 GHz, scaled as 1 / frequency, beyond
        which the beam is zero; ``None`` is no cut for an Airy disk). Numbers
        given with a telescope override that telescope's values;
        no telescope means ``"alma"``. ``None`` is the ALMA 12 m beam (10.7 m,
        0.75 m, no cut). Or ``beam_model`` alone: an analytic dict
        or a beam-polynomial dataset as ``simulate_processing_set`` takes it in
        ``beam_models`` (``"vla"`` is
        ``read_beam_polynomial_coefficients("EVLA_")``). The beam is the square
        of the voltage pattern the simulator applies for the model, computed by
        the same function
        (:func:`~astroviper.processing_functions.simulation.antenna_beams.symmetric_beam_response`);
        an Airy disk (``func="airy"``) the imager interpolates from a radial
        table, within 1e-9 of it.
        The CASA variants, to compare with the ``.pb`` of ``tclean``, are such
        models: ``airy_disk_model(telescope, func="casa_airy")`` and
        ``read_beam_polynomial_coefficients("EVLA_", n_sample=10000)``.
        Zernike aperture models and Jones images are not supported: they are
        not azimuthally symmetric and depend on the parallactic angle.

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
        Image dataset in the Stokes basis with the PSF and primary beam added.
    return_df : pandas.DataFrame
        One-row timing frame for the setup step.
    """

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_model_update,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CUBE_SINGLE_FIELD)
        # Setup also selects the Gaussian fitter used by model restoration.
        check_model_update(locals(), mode=CUBE_SINGLE_FIELD)

    import numpy as np
    import toolviper.utils.logger as logger

    from astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit import (
        point_spread_function_gaussian_fit,
    )
    from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
        transform_polarization_basis,
    )
    from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights import (
        calculate_imaging_weights,
    )
    from astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function import (
        make_point_spread_function_single_field,
    )
    from astroviper.processing_functions.imaging.primary_beam.make_primary_beam import (
        make_primary_beam_single_field,
        resolve_primary_beam_params,
    )

    if image_data_variables_keep is None:
        image_data_variables_keep = []

    if single_precision_image:
        float_dtype = np.float32
        complex_dtype = np.complex64
    else:
        float_dtype = np.float64
        complex_dtype = np.complex128

    ps_data_group_name = processing_set_data_group_name

    # Create the residual data group up front: the PSF, the primary beam and the
    # residual image all live in it, and gridding writes into it.
    if image_data_group_out_name not in img_xds.attrs["data_groups"]:
        img_xds.attrs["type"] = "image_dataset"
        img_xds = img_xds.xr_img.add_data_group(
            new_data_group_name=image_data_group_out_name,
            new_data_group={"description": "test", "date": "2026"},
        )
        logger.debug("img_xds size " + str(img_xds.nbytes / 1e9) + " GB")

    # Imaging weights are computed once, on the unmasked data (the auto-
    # correlations are only dropped while gridding the UV-sampling grid below).
    T_start_weight = time.time()
    calculate_imaging_weights(
        ps_xdt,
        img_xds,
        imaging_weights_params=imaging_weights_params,
        return_weight_density_grid=False,
        ms_data_group_in_name=ps_data_group_name,
        ms_data_group_out_name=ps_data_group_name,
        ms_data_group_out_modified={"weight_imaging": "WEIGHT_IMAGING"},
        processing_function_threads=processing_function_threads,
        input_checked=True,
        kernels=kernels,
    )
    T_weights = time.time() - T_start_weight

    # Point spread function: grid the UV-sampling function and inverse-transform
    # it.  Auto-correlations are dropped in place inside this call.
    T_start_psf = time.time()
    img_xds, point_spread_function_return_df = make_point_spread_function_single_field(
        ps_xdt,
        img_xds,
        image_params,
        ms_data_group_in_name=ps_data_group_name,
        image_data_group_in_name=image_data_group_out_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_variables_keep=image_data_variables_keep,
        gridding_kernel_params=gridding_kernel_params,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        complex_dtype=complex_dtype,
        gridder=gridder,
        kernels=kernels,
    )
    T_make_point_spread_function = time.time() - T_start_psf

    # Primary beam (azimuthally-symmetric Airy disk or beam polynomial).  It is
    # independent of the PSF and is created before the transform to the Stokes
    # basis.
    img_xds, primary_beam_return_df = make_primary_beam_single_field(
        img_xds,
        image_params,
        image_data_group_in_name=image_data_group_out_name,
        image_data_group_out_name=image_data_group_out_name,
        float_dtype=float_dtype,
        **resolve_primary_beam_params(primary_beam_params),
    )
    T_primary_beam = float(primary_beam_return_df["T_primary_beam"].iloc[0])

    start = time.time()
    img_xds = transform_polarization_basis(
        img_xds, new_polarization_basis="stokes", overwrite=True
    )
    T_transform_pol = time.time() - start

    start = time.time()
    img_xds = point_spread_function_gaussian_fit(
        img_xds,
        image_data_group_in_name=image_data_group_out_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_group_out_modified={
            "beam_fit_params_point_spread_function": "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
            "max_sidelobe_point_spread_function": "MAX_SIDELOBE_POINT_SPREAD_FUNCTION",
        },
        overwrite=True,
        processing_function_threads=processing_function_threads,
        fitting_method=psf_fitting_method,
        input_checked=True,
    )
    T_psf_fit = time.time() - start

    import pandas as pd

    return_df = pd.DataFrame(
        {
            "T_weights": [T_weights],
            "T_make_point_spread_function": [T_make_point_spread_function],
            "T_primary_beam": [T_primary_beam],
            "T_transform_pol": [T_transform_pol],
            "T_psf_fit": [T_psf_fit],
        }
    )
    # Merge the fine-grained PSF timings (T_gcf, T_vis_mask, T_uv_sampling_grid,
    # T_fft_norm) produced by make_point_spread_function_single_field.
    return_df = pd.concat([return_df, point_spread_function_return_df], axis=1)

    return img_xds, return_df
