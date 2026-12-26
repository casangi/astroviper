import time

import numpy as np

from astroviper.utils.data_group_tools import set_data_group_roles_xds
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
    from astroviper.processing_functions.imaging.config_check.common import (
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
    memory therefore depends on Taylor order, not channel count. Runs without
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
        Changed in place: ``PRIMARY_BEAM_REFERENCE`` (``time, polarization, l,
        m``), the beam at ``reference_frequency``, is added as the
        ``primary_beam_reference`` role of ``image_data_group_in_name``, and,
        with ``make_primary_beam_taylor``, the additive Taylor-fit products
        ``MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR`` (``time, taylor_term,
        polarization, l, m``) and ``MFS_PRIMARY_BEAM_FIT_MOMENTS`` (``time,
        psf_taylor_order, polarization``, with ``2 * n_taylor_terms - 1``
        orders).
    image_params : dict
        The beam: ``primary_beam_model``, ``"airy"`` (default) or ``"casa_airy"``;
        ``list_dish_diameters`` and ``list_blockage_diameters`` in metres, of which
        the first is used;
        ``primary_beam_ipower``, the exponent of the voltage pattern (default 2, the
        power beam); and, for ``"casa_airy"``, ``primary_beam_max_radius_1ghz``, the
        support radius in radians at 1 GHz, which scales inversely with frequency.
        The driver adds the values that are left out from the antennas
        (:func:`~astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam.resolve_continuum_primary_beam`).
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
        :func:`~astroviper.processing_functions.imaging.weight_statistics.mfs_channel_imaging_weight_sums` makes them; required with
        ``make_primary_beam_taylor``. Default ``None``.

    Returns
    -------
    None

    Raises
    ------
    KeyError
        If ``img_xds`` has no data group ``image_data_group_in_name``.
    ValueError
        With ``make_primary_beam_taylor``, if the image frequencies are not a
        nonempty one-dimensional array of finite values, if
        ``channel_imaging_weight_sums`` is ``None``, does not have exactly the
        dimensions ``frequency`` and ``polarization``, differs from the image
        in either coordinate or has a value that is not finite or is negative.
    """
    import numpy as np
    import xarray as xr

    from astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam import (
        continuum_primary_beam_attrs,
        continuum_primary_beam_image,
    )

    data_groups = img_xds.attrs.get("data_groups", {})

    if image_data_group_in_name not in data_groups:
        raise KeyError(f"Image data group {image_data_group_in_name!r} is missing.")

    reference_frequency = float(reference_frequency)
    image_axes = (img_xds.l.values, img_xds.m.values)
    plane_shape = (img_xds.sizes["l"], img_xds.sizes["m"])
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
                *plane_shape,
            ),
            dtype=np.float64,
        )
        weighted_beam = np.empty(plane_shape, dtype=np.float64)
        for channel, frequency in enumerate(channel_frequencies):
            channel_beam = continuum_primary_beam_image(
                image_params, *image_axes, [frequency], float_dtype
            )[0]
            for polarization in range(img_xds.sizes["polarization"]):
                np.multiply(
                    channel_beam,
                    spectral_weights[channel, polarization],
                    out=weighted_beam,
                    dtype=np.float64,
                )
                for order in range(n_taylor_terms):
                    numerator[:, order, polarization] += weighted_beam
                    if order + 1 < n_taylor_terms:
                        weighted_beam *= x_frequency[channel]
            # Release this plane before evaluating the next channel's beam.
            del channel_beam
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
    reference_beam = continuum_primary_beam_image(
        image_params, *image_axes, [reference_frequency], float_dtype
    )
    reference_primary_beam = xr.DataArray(
        np.broadcast_to(
            reference_beam,
            (img_xds.sizes["time"], img_xds.sizes["polarization"], *plane_shape),
        ),
        dims=("time", "polarization", "l", "m"),
        coords=common_coords,
        name="PRIMARY_BEAM_REFERENCE",
        attrs={
            "description": "MFS primary beam evaluated at the reference frequency.",
            **continuum_primary_beam_attrs(image_params),
            "type": "primary_beam",
            "continuum_mode": "mfs",
            "continuum_pb_order": 0,
            "reference_frequency": reference_frequency,
            "frequency_interpretation": "direct_reference_frequency_evaluation",
        },
    )

    img_xds["PRIMARY_BEAM_REFERENCE"] = reference_primary_beam

    set_data_group_roles_xds(
        img_xds,
        image_data_group_in_name,
        {"primary_beam_reference": "PRIMARY_BEAM_REFERENCE"},
    )


@shares_param_docs
def prepare_continuum_setup(
    ps_xdt,
    img_xds,
    imaging_weights_params,
    continuum_mode,
    n_taylor_terms,
    reference_frequency,
    processing_set_data_group_name="corrected",
    image_data_group_out_name="residual",
    processing_function_threads=1,
    *,
    kernels: str | dict | None = None,
):
    """Prepare one continuum partition for its PSFs and primary beam.

    The steps that every continuum imager's setup takes first: attach the
    continuum metadata, create the image data group, and read the imaging
    weights or, when a measurement set has none, calculate them per channel.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or mapping
        Processing-set partition containing the visibility data and previously
        prepared imaging weights.
    img_xds : xarray.Dataset
        Empty continuum image dataset.
        Changed in place: the continuum metadata and the data group are added.
    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
        ``weighting_scope`` is ``"local"`` (default) for a density per
        frequency channel or ``"global"`` for one density across all selected
        channels in distributed continuum imaging. Natural weighting is
        independent of this scope.
    continuum_mode : str
        The ``continuum_mode`` of the imager, which the metadata records.
    n_taylor_terms : int
        Number of Taylor terms of the residual.
    reference_frequency : float
        Reference frequency of the Taylor terms in Hz.
    processing_set_data_group_name : str, optional
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
    image_data_group_out_name : str, optional
        Name of the continuum image data group. Defaults to ``"residual"``.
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

    Returns
    -------
    T_weights : float
        Seconds of the imaging weights.
    weights_were_calculated : bool
        Whether the imaging weights were calculated here.
    """
    import toolviper.utils.logger as logger

    _attach_continuum_metadata(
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
        img_xds.xr_img.add_data_group(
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

    return T_weights, weights_were_calculated


def continuum_setup_timing(
    T_weights,
    T_make_point_spread_function,
    T_primary_beam,
    n_taylor_terms,
    reference_frequency,
    weights_were_calculated,
    point_spread_function_return_df,
):
    """Make the one-row timing frame of the setup of a continuum partition.

    Parameters
    ----------
    T_weights : float
        Seconds of the imaging weights.
    T_make_point_spread_function : float
        Seconds of the PSFs.
    T_primary_beam : float
        Seconds of the primary beam.
    n_taylor_terms : int
        Number of Taylor terms of the residual.
    reference_frequency : float
        Reference frequency of the Taylor terms in Hz.
    weights_were_calculated : bool
        Whether the setup calculated the imaging weights.
    point_spread_function_return_df : pandas.DataFrame
        One-row timing frame of the PSFs.

    Returns
    -------
    pandas.DataFrame
        One-row timing dataframe summarizing the setup stage.
    """
    import pandas as pd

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

    return return_df


@shares_param_docs
def imaging_setup_single_field(
    ps_xdt,
    img_xds,
    image_params,
    imaging_weights_params,
    processing_set_data_group_name="corrected",
    single_precision_image=True,
    processing_function_threads=1,
    fft_backend="scipy",
    image_data_variables_keep=None,
    image_data_group_out_name="residual",
    psf_fitting_method="astroviper",
    gridding_kernel_params=None,
    primary_beam_params=None,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
    gridder="anti_alias",
    beam_models=None,
    beam_params=None,
    psf_beam_overlap: bool = False,
    margin: float = 0.0,
):
    """Perform the once-per-chunk imaging setup before the imaging cycle loop.

    Everything here is independent of the sky model and therefore only needs to
    be computed a single time per chunk:

    * the imaging weights (calculated on the unmasked visibilities),
    * the UV-sampling grid and its inverse transform, giving the
      ``POINT_SPREAD_FUNCTION`` plus its Gaussian beam fit, and
    * the primary beam; with ``beam_models`` that of the weights and the beams, with
      the other products of
      :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_wide_field_products`.

    The dirty image and the residual visibilities are NOT made here -- they are
    per-cycle work done by
    :meth:`~astroviper.processing_functions.imaging.imager_cube_single_field.ImagerCubeSingleField.residual_update`.
    The image dataset is left in the Stokes basis (the state the first
    residual update expects), with the residual data group created and
    populated with the PSF and primary beam.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Visibility data.  Auto-correlations are dropped in place while gridding
        the UV-sampling function. With ``beam_models`` the weights that are not
        positive become NaN.
    img_xds : xarray.Dataset
        Image dataset to populate with the PSF and primary beam. Changed in
        place: it gains them, in the Stokes basis.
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
        ``"fk5"`` (default) or ``"icrs"``. The application ``image_cube_single_field``
        with ``beam_models`` takes that of the phase centre of the data by default, and
        its node task needs it.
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
    image_data_variables_keep : list of str, optional
        Logical image-variable keys to retain on disk (e.g. ``"sky_residual"``,
        ``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``, ``"mask"``).
        The distributed cube writer does not publish UV grids; standalone
        processing functions may retain their working grids in memory. If the sky
        model can have a list of point sources (``max_point_sources``), the
        distributed applications add ``"point_source_flux"`` and
        ``"point_source_ra_dec"``: the pixels of the model do not hold them.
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
    beam_models : list of dict or xarray.Dataset, or None, optional
        Beams of the antennas, as ``simulate_processing_set`` takes them
        (:mod:`~astroviper.processing_functions.antenna_beams.beam_models`): analytic
        dicts, beam polynomial datasets and aperture (Zernike) models, which have a
        full Jones matrix. The distributed application and the node task also take an
        aperture model as its path: ``<name>.arm.zarr`` for the default model of a
        store, or ``<name>.arm.zarr/<model>``. Give paths where you can: a dataset goes
        to every task through the graph, and a path is opened there. ``None`` (default):
        no beam enters the prediction of the visibilities, and the primary beam is that
        of ``primary_beam_params``.
        With beam models every pixel of the sky model is a point source, and its
        visibilities are the exact sum: through the Jones matrices of the two
        antennas, each with its own pointing and parallactic angle, with the ``w``
        term. If there are many pixels, a degridder predicts the faint ones
        (``visibility_prediction_params``). The gridder makes only the images. So the
        residual is zero where the sky model is right, also with beams that are
        different, turn on the sky or mix the polarizations.
        A model update can change the sky model too much, most of all where the
        emission is extended. Of such a change only the best part stays
        (:func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_model_step`).
        If the residual visibilities of a channel grow all the same, in two model
        updates one after the other, the channel gets the sky model back that fits the
        data best. It goes on with one level of the cleaning if it had two
        (``refinement_fraction``), else it stops. A channel that ends without reaching
        its ``threshold``, for example by ``max_cycles``, has the best one, too
        (:func:`~astroviper.processing_functions.imaging.residual_update.chi_squared.return_to_best_model`).
        ``PRIMARY_BEAM`` is then the effective primary beam
        (:mod:`~astroviper.processing_functions.imaging.normalization.weight_matrix`),
        the same in all Stokes planes. It is 0 where the beams of the antennas have
        ended: nothing is cleaned there. The residual, the sky model and the apparent
        restored image are the sky times this beam and have flat noise in Stokes I;
        the primary beam corrected image is the sky. In Q, U and V the noise is about
        the same where ``PRIMARY_BEAM`` is above 0.01. Near the first null of the beams
        a gridder without a beam, such as ``w_projection``, makes it many times larger,
        because the beams of the two receptors cancel there: do not use these planes
        there. Q and U of the images refer to north at each pixel. During the imaging
        cycles they refer to the axis ``m`` of the image, which is north at its centre:
        so do the thresholds, the automatic masks and the record of the cycles in these
        two planes. An image of I and Q has no U for the turn to north, which makes Q
        too small far from the centre, most near a pole
        (:func:`~astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north.turn_linear_polarization`).
        The time of the sum is proportional to the visibilities times the pixels of the
        sky model that are not zero. ``kernels`` chooses its implementation (``vis``),
        and ``single_precision_image`` sets the precision of its result. One thread of the
        reference does about 2e7 visibilities times pixels in a second. A model that holds
        noise, or the wide components of Asp, fills the image and makes every prediction
        slow: give a ``threshold`` of some times the noise, or a mask.
        The visibilities must be corrected for the parallactic angle of each antenna
        at the phase centre, which must be one, at the centre of the image. The
        processing functions need them with their geometry, from
        :func:`~astroviper.processing_functions.coordinates.observation_geometry.add_observation_geometry`,
        which the node task calls. A sample counts as flagged if in one correlation its
        weight is not positive or its visibility not finite, if its ``uvw`` is not finite,
        or if it is beyond the uv grid because the cells of the image are too large. A
        channel without a sample on the grid is refused.
        ``primary_beam_params`` must be ``None``. All gridders, weightings,
        deconvolvers and masks and the other options work as without beam models, also
        ``report`` and ``find_continuum_first_round`` of the application. Of the imaging
        applications only ``image_cube_single_field`` and ``image_cube_mosaic`` take beam
        models.
        A warning tells of channels without a valid sample, and of a strong source where
        ``PRIMARY_BEAM`` is below ``primary_beam_limit``: it is not cleaned, and its
        sidelobes stay in the whole image.
        The imager refuses a gridder without the ``w`` term if ``|w| (1 - n)`` is above
        0.16 turns at the farthest pixel that the sky model can use, given by
        ``primary_beam_limit`` or ``clean_mask``; above 0.07 turns the cycles are slow
        and the sky model can keep false components. The attribute
        ``measurement_equation`` of the image tells this phase, the radius up to which
        the beams were used, and what was assumed
        (:func:`~astroviper.processing_functions.imaging.config_check.wide_field.check_wide_field_data`).
        The gridders ``"aw_projection"`` and ``"a_projection"`` (``gridder``) give the
        data the beams, too, to image many pointings together.
        A mosaic needs beam models and a gridder that applies a beam
        (:class:`~astroviper.processing_functions.imaging.imager_cube_mosaic.ImagerCubeMosaic`).
        Each time of the data has its own phase centre there, and the weighting must be
        natural.
    beam_params : dict or None, optional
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
    psf_beam_overlap : bool, optional
        Multiply the PSF by the overlap of the beams of two pointings before the
        restoring beam is fitted to it, for an image of many pointings
        (:func:`~astroviper.processing_functions.imaging.imaging_setup.mosaic_beam.apply_beam_overlap`).
        Only for a gridder that applies a beam. ``False`` (default): the PSF of the
        weights, for an image of one pointing.
    margin : float, rad, optional
        With ``beam_models``: how far beyond the image the products get a normalization,
        as for
        :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_wide_field_products`.

    Returns
    -------
    return_df : pandas.DataFrame
        One-row timing frame for the setup step.
    wide_field_products : dict
        The products of
        :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_wide_field_products`;
        empty without ``beam_models``.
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
    import xarray as xr

    from astroviper.processing_functions.coordinates.observation_geometry import (
        baselines_with_direction,
    )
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
    from astroviper.processing_functions.imaging.imaging_setup.mosaic_beam import (
        apply_beam_overlap,
    )
    from astroviper.processing_functions.imaging.imaging_setup.wide_field_products import (
        make_wide_field_products,
    )
    from astroviper.processing_functions.imaging.primary_beam.make_primary_beam import (
        complete_primary_beam_params,
        make_primary_beam_single_field,
        resolve_primary_beam_model,
    )
    from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
        samples_on_uv_grid,
        uv_grid_of_image,
    )

    if image_data_variables_keep is None:
        image_data_variables_keep = []

    float_dtype = np.float32 if single_precision_image else np.float64
    complex_dtype = np.complex64 if single_precision_image else np.complex128

    ps_data_group_name = processing_set_data_group_name

    # Create the residual data group up front: the PSF, the primary beam and the
    # residual image all live in it, and gridding writes into it.
    if image_data_group_out_name not in img_xds.attrs["data_groups"]:
        img_xds.attrs["type"] = "image_dataset"
        img_xds.xr_img.add_data_group(
            new_data_group_name=image_data_group_out_name,
            new_data_group={"description": "test", "date": "2026"},
        )
        logger.debug("img_xds size " + str(img_xds.nbytes / 1e9) + " GB")

    if beam_models is not None:
        # The images and the weight matrix are sums over the same samples. One without a
        # positive and finite weight, a finite visibility or a finite uvw counts as
        # flagged, in all correlations: the gridders look at the visibility, at uvw and at
        # the imaging weight, which comes from the parallel hands alone, and the weight
        # matrix looks at the weights. So does a sample beyond the uv grid: the PSF does
        # not have it. And one of an antenna without a direction: its beam is not known.
        uv_grid = uv_grid_of_image(image_params, gridder, gridding_kernel_params)
        for ms_xdt in ps_xdt.values():
            data_group = ms_xdt.attrs["data_groups"][ps_data_group_name]
            visibility, weight, uvw = (
                ms_xdt[data_group[role]]
                for role in ("correlated_data", "weight", "uvw")
            )
            sample = ("time", "baseline_id")
            is_used = (
                (weight > 0)
                & np.isfinite(weight)
                & np.isfinite(visibility)
                & np.isfinite(uvw).all("uvw_label")
                & xr.DataArray(baselines_with_direction(ms_xdt), dims=sample)
            )
            if uv_grid is not None:
                on_grid = samples_on_uv_grid(
                    uvw.transpose(*sample, "uvw_label").values,
                    ms_xdt.frequency.values,
                    **uv_grid,
                )
                is_used = is_used & xr.DataArray(on_grid, dims=(*sample, "frequency"))
            ms_xdt[data_group["weight"]] = weight.where(is_used)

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
    point_spread_function_return_df = make_point_spread_function_single_field(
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
        copy_equal_planes=beam_models is not None,
    )
    T_make_point_spread_function = time.time() - T_start_psf

    # Primary beam (azimuthally-symmetric Airy disk or beam polynomial).  It is
    # independent of the PSF and is created before the transform to the Stokes
    # basis.
    T_primary_beam = 0.0
    wide_field_products = {}
    if beam_models is None:
        primary_beam_return_df = make_primary_beam_single_field(
            img_xds,
            resolve_primary_beam_model(
                complete_primary_beam_params(primary_beam_params, ps_xdt)
            ),
            image_data_group_in_name=image_data_group_out_name,
            image_data_group_out_name=image_data_group_out_name,
            float_dtype=float_dtype,
        )
        T_primary_beam = float(primary_beam_return_df["T_primary_beam"].iloc[0])
    else:
        # The primary beam follows from the beams of all antennas and the weights:
        # one Airy disk for all antennas is not looked up.
        start = time.time()
        wide_field_products = make_wide_field_products(
            ps_xdt,
            img_xds,
            beam_models,
            beam_params,
            ps_data_group_name,
            image_data_group_name=image_data_group_out_name,
            processing_function_threads=processing_function_threads,
            gridder=gridder,
            gridding_kernel_params=gridding_kernel_params,
            fft_padding=image_params.get("fft_padding"),
            kernels=kernels,
            margin=margin,
        )
        T_wide_field_products = time.time() - start

    start = time.time()
    transform_polarization_basis(
        img_xds, new_polarization_basis="stokes", overwrite=True
    )
    T_transform_pol = time.time() - start

    start = time.time()
    if psf_beam_overlap:
        apply_beam_overlap(
            img_xds, wide_field_products["gcf_xds"], image_data_group_out_name
        )
    point_spread_function_gaussian_fit(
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
    if beam_models is not None:
        return_df["T_wide_field_products"] = T_wide_field_products
    # Merge the fine-grained PSF timings (T_gcf, T_vis_mask, T_uv_sampling_grid,
    # T_fft_norm) produced by make_point_spread_function_single_field.
    return_df = pd.concat([return_df, point_spread_function_return_df], axis=1)

    return return_df, wide_field_products
