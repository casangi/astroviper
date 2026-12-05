from astroviper.utils.continuum_cache import (
    MVC_OBSERVED_NORMALIZATION_CACHE as _MVC_OBSERVED_NORMALIZATION_CACHE,
)
from astroviper.utils.continuum_cache import (
    MVC_OBSERVED_VISIBILITY_CACHE as _MVC_OBSERVED_VISIBILITY_CACHE,
)
from astroviper.utils.param_docs import shares_param_docs

# -----------------------------------------------------------------------------
# Shared product layouts and coordinate adapters
# -----------------------------------------------------------------------------


def check_continuum_taylor_layout(product, *, name, term_dimension, expected_count):
    """Check the dimensions and Taylor count of an actual continuum product.

    Parameters
    ----------
    product : xarray.DataArray
        Residual/model Taylor stack or PSF Taylor-order stack. Pixel values are
        neither loaded nor modified; axis order may differ between producers.
    name : str
        Product name included in diagnostics.
    term_dimension : {"taylor_term", "psf_taylor_order"}
        Spectral basis axis of the supplied product.
    expected_count : int
        Exact count required by the configuration or a corresponding residual.

    Raises
    ------
    ValueError
        If the product has missing, extra, or empty dimensions, or an unexpected
        Taylor count.
    """
    # --- Full image layout ---
    # Every producer must retain time, polarization, and both spatial axes,
    # including singleton axes. Validation must not transpose or copy pixels.
    dimensions = ("time", term_dimension, "polarization", "l", "m")
    if set(product.dims) != set(dimensions) or any(
        product.sizes[dim] < 1 for dim in product.dims
    ):
        raise ValueError(f"{name} must have nonempty dimensions {dimensions}.")

    # --- Exact Taylor count ---
    # Residuals use the configured term count. PSFs contain all pairwise Taylor
    # orders, so their caller supplies 2 * residual_terms - 1.
    count = product.sizes[term_dimension]
    if count != expected_count:
        raise ValueError(
            f"{name} has {count} {term_dimension} planes; expected exactly {expected_count}."
        )


def _continuum_frequency_coord(img_xds):
    """Return the canonical singleton frequency coordinate for Taylor products."""
    import numpy as np

    continuum_metadata = img_xds.attrs.get("continuum_imaging", {})
    reference_frequency = continuum_metadata.get("reference_frequency")
    if reference_frequency is None:
        reference_frequency = img_xds.attrs.get("reference_frequency")
    if reference_frequency is None and img_xds.sizes.get("frequency", 0) > 0:
        reference_frequency = np.asarray(img_xds.frequency.values).reshape(-1)[0]
    if reference_frequency is None:
        reference_frequency = 0.0
    return np.asarray([float(reference_frequency)], dtype=np.float64)


def _continuum_plane_to_frequency(img_xds, data_array, plane_dimension):
    """Project plane zero of a Taylor axis onto one canonical frequency plane."""
    frequency_coord = _continuum_frequency_coord(img_xds)
    plane = data_array.isel({plane_dimension: 0}, drop=True)
    if "frequency" in plane.dims:
        if plane.sizes["frequency"] != 1:
            plane = plane.isel(frequency=0, drop=False)
        return plane.assign_coords(frequency=frequency_coord)
    axis = plane.dims.index("time") + 1 if "time" in plane.dims else 0
    return plane.expand_dims(frequency=frequency_coord, axis=axis)


###############################################################################
# Imaging setup and PSF beam fitting
###############################################################################


@shares_param_docs
def imaging_preparation_continuum_single_field(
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
    task_id=0,
    make_primary_beam_taylor=True,
    gridding_kernel_params=None,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """Prepare static products once per continuum map task.

    Require existing imaging weights and delegate metadata, PSF sampling-grid,
    and primary-beam setup to :func:`imaging_setup_continuum_single_field`.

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
    ps_xdt : xarray.DataTree
        Visibility data for this frequency chunk.

    img_xds : xarray.Dataset
        Empty image dataset carrying the geometry and coordinates for this chunk.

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
        kernels.

    fft_backend : str, optional
        FFT backend used by the gridder normalization (``"pyfftw"`` or
        ``"scipy"``).

    image_data_variables_keep : list of str, optional
        Logical image-variable keys to retain on disk (e.g. ``"sky_residual"``,
        ``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``).
        The distributed cube writer does not publish UV grids; standalone
        processing functions may retain their working grids in memory.

    task_id : int, optional
        Identifier of the parallel chunk being processed.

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
        not ``"prolate_spheroidal"``. ``{"type": "dft"}`` (no other key) replaces
        the gridding and the FFTs by the exact direct Fourier transform over the
        unpadded image, w term included: with the phase
        ``2 pi (u l + v m + w (n - 1))`` and ``n = sqrt(1 - l**2 - m**2)``, the
        model visibilities are ``sum M exp(+i phase) / n`` over the model pixels
        and the image is ``n sum W V exp(-i phase) / sum W`` over the samples,
        the measurement equation of ``simulate_processing_set``. Its cost is
        proportional to the samples times the image pixels (30 to 40 s per
        residual update of 451,500 samples, four correlations and 160 x 160
        pixels on one core), so give it several
        ``processing_function_threads``; its results do not depend on their
        number. Its ``VISIBILITY_NORMALIZATION`` and
        ``UV_SAMPLING_NORMALIZATION`` hold the sum of the imaging weights, the
        gridders' that sum times the kernel's stencil sums.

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
        Chunk-local continuum dataset containing the setup products required by
        the residual-update and reduce stages.

    return_df : pandas.DataFrame
        Timing information returned by
        :func:`imaging_setup_continuum_single_field`.

    T_setup : float
        Total wall-clock duration of the setup call, in seconds.
    """

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    import time

    import toolviper.utils.logger as logger

    from astroviper.processing_functions.imaging.imaging_setup_continuum_single_field import (
        imaging_setup_continuum_single_field,
    )

    logger.debug("Processing continuum chunk " + str(task_id))

    start = time.time()

    # wrap around imaging setup
    img_xds, return_df = imaging_setup_continuum_single_field(
        ps_xdt,
        img_xds,
        image_params,
        imaging_weights_params,
        continuum_mode=continuum_mode,
        processing_set_data_group_name=processing_set_data_group_name,
        single_precision_image=single_precision_image,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        image_data_variables_keep=image_data_variables_keep,
        make_primary_beam_taylor=make_primary_beam_taylor,
        gridding_kernel_params=gridding_kernel_params,
        input_checked=True,
        kernels=kernels,
    )

    T_setup = time.time() - start

    return (
        img_xds,
        return_df,
        T_setup,
    )


def point_spread_function_gaussian_fit_continuum(
    img_xds,
    image_data_group_in_name="residual",
    image_data_group_out_name="residual",
    processing_function_threads=1,
):
    """Fit the restoring beam from the continuum point-spread function.

    This function determines the restoring beam by temporarily projecting the
    continuum point-spread function onto a one-channel cube representation and
    reusing the existing cube Gaussian-fitting implementation.

    The procedure is

    continuum image dataset
        │
        ├── select PSF Taylor order 0
        │
        ▼
    construct temporary one-channel cube dataset
    (time, frequency=1, polarization, l, m)
        │
        ▼
    call existing cube Gaussian-fit implementation
        │
        ├── fit the restoring beam
        ├── determine the maximum PSF sidelobe
        └── return beam-fit statistics
        │
        ▼
    copy the fitted restoring-beam parameters and
    maximum PSF sidelobe back into the
    continuum dataset

    Only the zeroth Taylor-order point-spread function is used for the beam fit.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image dataset containing the point-spread function.

    image_data_group_in_name : str, optional
        Name of the data group containing the continuum point-spread function.

    image_data_group_out_name : str, optional
        Name of the data group in which the fitted restoring-beam parameters are
        registered.

    processing_function_threads : int, optional
        Number of threads supplied to the Gaussian-fitting backend.

    Returns
    -------
    img_xds : xarray.Dataset
        Continuum dataset with the fitted restoring-beam parameters and maximum
        PSF sidelobe added.

    return_df : pandas.DataFrame
        Timing information returned by the Gaussian-fitting backend.

    Notes
    -----
    This function is a compatibility layer around the existing cube
    ``point_spread_function_gaussian_fit`` implementation. The restoring beam is
    determined exclusively from the zeroth Taylor-order point-spread function,
    which is the standard convention for MT-MFS imaging."""

    import time
    from copy import deepcopy

    import pandas as pd
    import xarray as xr

    from astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit import (
        point_spread_function_gaussian_fit,
    )

    beam_fit_key = "beam_fit_params_point_spread_function"
    max_sidelobe_key = "max_sidelobe_point_spread_function"

    # ------------------------------------------------------------------
    # Validate the requested data groups and obtain the PSF variable.
    # ------------------------------------------------------------------
    data_groups = img_xds.attrs.get("data_groups", {})

    if image_data_group_in_name not in data_groups:
        raise KeyError(
            f"Input data group {image_data_group_in_name!r} was not found. "
            f"Available groups are {list(data_groups)}."
        )

    input_group = data_groups[image_data_group_in_name]

    if "point_spread_function" not in input_group:
        raise KeyError(
            "'point_spread_function' was not found in data group "
            f"{image_data_group_in_name!r}."
        )

    psf_name = input_group["point_spread_function"]

    if psf_name not in img_xds:
        raise KeyError(
            f"PSF variable {psf_name!r}, registered in data group "
            f"{image_data_group_in_name!r}, was not found in img_xds."
        )

    psf_da = img_xds[psf_name]
    for plane_dimension in ("psf_taylor_order", "taylor_term", "frequency"):
        if plane_dimension in psf_da.dims and psf_da.sizes[plane_dimension] < 1:
            raise ValueError(
                f"PSF variable {psf_name!r} contains no Taylor-order planes."
            )

    if "psf_taylor_order" not in psf_da.dims:
        raise ValueError(
            f"Continuum PSF {psf_name!r} must contain the dimension "
            f"'psf_taylor_order'. Found dimensions {psf_da.dims}."
        )

    if psf_da.sizes["psf_taylor_order"] < 1:
        raise ValueError(f"Continuum PSF {psf_name!r} has no Taylor-order entries.")

    required_psf_dims = {"time", "polarization", "l", "m"}
    missing_psf_dims = required_psf_dims.difference(psf_da.dims)

    if missing_psf_dims:
        raise ValueError(
            f"Continuum PSF {psf_name!r} is missing required dimensions "
            f"{sorted(missing_psf_dims)}. Found dimensions {psf_da.dims}."
        )

    cube_psf_da = _continuum_plane_to_frequency(img_xds, psf_da, "psf_taylor_order")

    # ------------------------------------------------------------------
    # Build a minimal, one-frequency cube dataset.
    # ------------------------------------------------------------------
    cube_xds = xr.Dataset(
        {
            psf_name: cube_psf_da,
        }
    )

    cube_xds.attrs = deepcopy(img_xds.attrs)
    cube_xds.attrs["type"] = "image_dataset"

    # The Gaussian fitter only needs the PSF registration. Using the same
    # input and output group lets it add its beam-fit entries to this group.
    cube_xds.attrs["data_groups"] = {
        image_data_group_out_name: {
            "point_spread_function": psf_name,
        }
    }

    # ------------------------------------------------------------------
    # Run the existing cube Gaussian-fit routine.
    #
    # The routine modifies and returns only the xarray.Dataset; it does not
    # return a timing dataframe.
    # ------------------------------------------------------------------
    start = time.time()

    cube_xds = point_spread_function_gaussian_fit(
        cube_xds,
        image_data_group_in_name=image_data_group_out_name,
        image_data_group_out_name=image_data_group_out_name,
        processing_function_threads=processing_function_threads,
        # This wrapper exposes no fitting options and uses the fixed defaults.
        input_checked=True,
    )

    return_df = pd.DataFrame(
        {
            "T_psf_fit": [time.time() - start],
        }
    )

    cube_group = cube_xds.attrs["data_groups"][image_data_group_out_name]

    if beam_fit_key not in cube_group:
        raise KeyError(
            f"The Gaussian fitter did not register {beam_fit_key!r} "
            f"in data group {image_data_group_out_name!r}."
        )

    if max_sidelobe_key not in cube_group:
        raise KeyError(
            f"The Gaussian fitter did not register {max_sidelobe_key!r} "
            f"in data group {image_data_group_out_name!r}."
        )

    beam_fit_name = cube_group[beam_fit_key]
    max_sidelobe_name = cube_group[max_sidelobe_key]

    if beam_fit_name not in cube_xds:
        raise KeyError(
            f"The fitted-beam variable {beam_fit_name!r} is not present "
            "in the temporary cube dataset."
        )

    if max_sidelobe_name not in cube_xds:
        raise KeyError(
            f"The maximum-sidelobe variable {max_sidelobe_name!r} is not "
            "present in the temporary cube dataset."
        )

    # ------------------------------------------------------------------
    # Copy the one-channel fit back without retaining a frequency dimension.
    #
    # This avoids conflicting with any existing continuum frequency
    # coordinate. The continuum restore wrapper should expand these arrays
    # back to one frequency channel when constructing its temporary cube.
    # ------------------------------------------------------------------
    beam_fit_da = cube_xds[beam_fit_name]

    if "frequency" in beam_fit_da.dims:
        beam_fit_da = beam_fit_da.isel(frequency=0, drop=True)

    max_sidelobe_da = cube_xds[max_sidelobe_name]

    if "frequency" in max_sidelobe_da.dims:
        max_sidelobe_da = max_sidelobe_da.isel(
            frequency=0,
            drop=True,
        )

    if "beam_params_label" in cube_xds.coords:
        img_xds = img_xds.assign_coords(
            beam_params_label=cube_xds.coords["beam_params_label"],
        )

    img_xds[beam_fit_name] = beam_fit_da
    img_xds[max_sidelobe_name] = max_sidelobe_da

    # Create the output group if input and output names differ.
    if image_data_group_out_name not in img_xds.attrs["data_groups"]:
        img_xds.attrs["data_groups"][image_data_group_out_name] = deepcopy(input_group)

    output_group = img_xds.attrs["data_groups"][image_data_group_out_name]

    output_group[beam_fit_key] = beam_fit_name
    output_group[max_sidelobe_key] = max_sidelobe_name

    return img_xds, return_df


###############################################################################
# Model prediction: MFS and MVC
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
        kernels.

    fft_backend : str, optional
        FFT backend used by the gridder normalization (``"pyfftw"`` or
        ``"scipy"``).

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
        not ``"prolate_spheroidal"``. ``{"type": "dft"}`` (no other key) replaces
        the gridding and the FFTs by the exact direct Fourier transform over the
        unpadded image, w term included: with the phase
        ``2 pi (u l + v m + w (n - 1))`` and ``n = sqrt(1 - l**2 - m**2)``, the
        model visibilities are ``sum M exp(+i phase) / n`` over the model pixels
        and the image is ``n sum W V exp(-i phase) / sum W`` over the samples,
        the measurement equation of ``simulate_processing_set``. Its cost is
        proportional to the samples times the image pixels (30 to 40 s per
        residual update of 451,500 samples, four correlations and 160 x 160
        pixels on one core), so give it several
        ``processing_function_threads``; its results do not depend on their
        number. Its ``VISIBILITY_NORMALIZATION`` and
        ``UV_SAMPLING_NORMALIZATION`` hold the sum of the imaging weights, the
        gridders' that sum times the kernel's stencil sums.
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
    model_uv_xds : xarray.Dataset
        Continuum model dataset in the instrumental correlation basis containing
        the Fourier-domain Taylor coefficients (``VISIBILITY_MODEL``), indexed by
        ``taylor_term``. With ``gridding_kernel_params={"type": "dft"}`` it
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
    from astroviper.processing_functions.imaging.fft_normalize_anti_alias_gridder import (
        fft_norm_continuum_img_xds,
    )
    from astroviper.processing_functions.imaging.gridding_convolution_functions.gridding_kernel import (
        is_direct_fourier_transform,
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

    if is_direct_fourier_transform(gridding_kernel_params):
        # The direct Fourier transform predicts from the Taylor model images
        # themselves: no FFT, padding or kernel correction.
        model_uv_xds[model_sky_name].attrs.update(
            {
                "description": (
                    "Global continuum Taylor model in the correlation basis, "
                    "predicted by the direct Fourier transform."
                ),
                "n_taylor_terms": n_taylor_terms,
                "instrument_polarization_basis": (instrument_polarization_basis),
            }
        )
        if image_data_group_out_name != image_data_group_in_name:
            from astroviper.utils.data_group_tools import modify_data_groups_xds

            modify_data_groups_xds(
                model_uv_xds,
                image_data_group_out_name,
                {"sky": model_sky_name},
                description="Continuum Taylor model for the direct Fourier transform.",
            )
        return model_uv_xds

    model_uv_xds = fft_norm_continuum_img_xds(
        model_uv_xds,
        image_params=image_params,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_group_out_modified={
            "visibility": "VISIBILITY_MODEL",
        },
        # The accumulated image-domain model is returned separately. Keeping
        # it here would double the large state copied to each map task.
        image_data_variables_keep=[],
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        complex_dtype=complex_dtype,
        gridding_kernel=make_gridding_kernel(
            gridding_kernel_params, image_params["fft_padding"]
        ),
        kernels=kernels,
    )

    output_data_groups = model_uv_xds.attrs.get("data_groups", {})

    if image_data_group_out_name not in output_data_groups:
        raise RuntimeError(
            "The model FFT removed or failed to create data group "
            f"{image_data_group_out_name!r}."
        )

    output_model_group = output_data_groups[image_data_group_out_name]
    model_visibility_name = output_model_group.get("visibility")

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
            ),
            "n_taylor_terms": n_taylor_terms,
            "instrument_polarization_basis": (instrument_polarization_basis),
        }
    )

    return model_uv_xds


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
        kernels.
    fft_backend : str, optional
        FFT backend used by the gridder normalization (``"pyfftw"`` or
        ``"scipy"``).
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
        not ``"prolate_spheroidal"``. ``{"type": "dft"}`` (no other key) replaces
        the gridding and the FFTs by the exact direct Fourier transform over the
        unpadded image, w term included: with the phase
        ``2 pi (u l + v m + w (n - 1))`` and ``n = sqrt(1 - l**2 - m**2)``, the
        model visibilities are ``sum M exp(+i phase) / n`` over the model pixels
        and the image is ``n sum W V exp(-i phase) / sum W`` over the samples,
        the measurement equation of ``simulate_processing_set``. Its cost is
        proportional to the samples times the image pixels (30 to 40 s per
        residual update of 451,500 samples, four correlations and 160 x 160
        pixels on one core), so give it several
        ``processing_function_threads``; its results do not depend on their
        number. Its ``VISIBILITY_NORMALIZATION`` and
        ``UV_SAMPLING_NORMALIZATION`` hold the sum of the imaging weights, the
        gridders' that sum times the kernel's stencil sums.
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
    from astroviper.processing_functions.imaging.fft_normalize_anti_alias_gridder import (
        fft_norm_img_xds,
    )
    from astroviper.processing_functions.imaging.gridding_convolution_functions.gridding_kernel import (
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

    mvc_xds = fft_norm_img_xds(
        mvc_xds,
        image_params=image_params,
        image_data_group_in_name=image_data_group_out_name,
        image_data_group_out_name=image_data_group_out_name,
        image_data_group_out_modified={
            "visibility": "VISIBILITY_MODEL",
        },
        image_data_variables_keep=["sky"],
        processing_function_threads=(processing_function_threads),
        fft_backend=fft_backend,
        complex_dtype=complex_dtype,
        gridding_kernel=make_gridding_kernel(
            gridding_kernel_params, image_params["fft_padding"]
        ),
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


def _fit_primary_beam_taylor(
    contributions,
    *,
    numerator_name,
    moments_name,
    continuum_mode,
    primary_beam_limit,
    usage,
):
    """Solve a globally reduced primary-beam polynomial fit.

    The reduced normal equations are expressed in the fractional-frequency
    coordinate ``x = (nu - nu_0) / nu_0``. For ``nterms > 1``, solve them in
    the numerically scaled coordinate ``z = x / s``, where
    ``s = sqrt(sum(w * x**2) / sum(w))`` is obtained from the zeroth and second
    reduced moments. This prevents a narrow but nonzero frequency span from
    appearing rank deficient. Dividing the fitted coefficient of order ``q``
    by ``s**q`` returns it to the original ``x`` basis, so the scaling changes
    only the conditioning of the solve, not the fitted primary-beam polynomial.
    A zero span or a rank-deficient scaled system remains an error. The local
    numerical boundary also rejects non-finite scaled equations, solver
    failures, and non-finite coefficients after conversion back to ``x``.
    """
    import numpy as np

    missing = [
        name for name in (numerator_name, moments_name) if name not in contributions
    ]
    if missing:
        raise KeyError(
            f"{continuum_mode.upper()} primary-beam Taylor fit is missing {missing}."
        )

    numerator = contributions[numerator_name].transpose(
        "time", "taylor_term", "polarization", "l", "m"
    )
    moments = contributions[moments_name].transpose(
        "time", "psf_taylor_order", "polarization"
    )
    nterms = numerator.sizes["taylor_term"]
    if moments.sizes["psf_taylor_order"] != 2 * nterms - 1:
        raise ValueError(
            f"{continuum_mode.upper()} primary-beam Taylor fitting requires "
            "2 * nterms - 1 moments; received "
            f"{moments.sizes['psf_taylor_order']} for nterms={nterms}."
        )

    taylor_orders = np.arange(nterms)
    hankel = np.add.outer(taylor_orders, taylor_orders)
    gram = np.asarray(
        moments.transpose("time", "polarization", "psf_taylor_order").values[
            ..., hankel
        ],
        dtype=np.float64,
    )
    rhs = np.asarray(
        numerator.transpose("time", "polarization", "taylor_term", "l", "m").values,
        dtype=np.float64,
    )
    coefficients = np.empty_like(rhs)
    for time_index in range(rhs.shape[0]):
        for polarization_index in range(rhs.shape[1]):
            matrix = gram[time_index, polarization_index]
            if nterms == 1:
                frequency_scale = 1.0
            else:
                zeroth_moment = matrix[0, 0]
                second_moment = matrix[1, 1]
                if (
                    not np.isfinite(zeroth_moment)
                    or not np.isfinite(second_moment)
                    or zeroth_moment <= 0.0
                    or second_moment <= 0.0
                ):
                    raise ValueError(
                        f"{continuum_mode.upper()} primary-beam Taylor fit is "
                        "underdetermined for "
                        f"time={time_index}, polarization={polarization_index}."
                    )
                frequency_scale = np.sqrt(second_moment / zeroth_moment)
                if not np.isfinite(frequency_scale) or frequency_scale <= 0.0:
                    raise ValueError(
                        f"{continuum_mode.upper()} primary-beam Taylor fit has "
                        "an invalid frequency scale for "
                        f"time={time_index}, polarization={polarization_index}."
                    )

            # Solve in z = x / frequency_scale so narrowly spaced channels do
            # not make otherwise independent polynomial columns appear singular.
            coefficient_scale = frequency_scale**taylor_orders
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                scaled_matrix = matrix / frequency_scale**hankel
                scaled_rhs = (
                    rhs[time_index, polarization_index].reshape(nterms, -1)
                    / coefficient_scale[:, None]
                )
            if not np.all(np.isfinite(scaled_matrix)) or not np.all(
                np.isfinite(scaled_rhs)
            ):
                raise ValueError(
                    f"{continuum_mode.upper()} primary-beam Taylor fit has "
                    "non-finite scaled normal equations for "
                    f"time={time_index}, polarization={polarization_index}."
                )
            if np.linalg.matrix_rank(scaled_matrix) < nterms:
                raise ValueError(
                    f"{continuum_mode.upper()} primary-beam Taylor fit is "
                    "underdetermined for "
                    f"time={time_index}, polarization={polarization_index}."
                )
            try:
                scaled_coefficients = np.linalg.solve(scaled_matrix, scaled_rhs)
            except np.linalg.LinAlgError as error:
                raise ValueError(
                    f"{continuum_mode.upper()} primary-beam Taylor fit could "
                    "not be solved for "
                    f"time={time_index}, polarization={polarization_index}."
                ) from error
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                fitted_coefficients = scaled_coefficients / coefficient_scale[:, None]
            if not np.all(np.isfinite(fitted_coefficients)):
                raise ValueError(
                    f"{continuum_mode.upper()} primary-beam Taylor fit produced "
                    "non-finite coefficients for "
                    f"time={time_index}, polarization={polarization_index}."
                )
            coefficients[time_index, polarization_index] = fitted_coefficients.reshape(
                rhs.shape[2:]
            )

    supported = np.isfinite(coefficients[:, :, 0]) & (
        coefficients[:, :, 0] >= primary_beam_limit
    )
    coefficients = np.where(supported[:, :, None], coefficients, np.nan)
    coefficients = coefficients.astype(numerator.dtype, copy=False)

    result = numerator.copy(
        data=coefficients.transpose(0, 2, 1, 3, 4),
    )
    result.name = "PRIMARY_BEAM_TAYLOR"
    result.attrs = {
        "description": (
            "Taylor fit to the frequency-dependent "
            f"{continuum_mode.upper()} primary beam."
        ),
        "type": "primary_beam",
        "method": "frequency_polynomial_fit",
        "continuum_mode": continuum_mode,
        "reference_frequency": contributions.attrs.get(
            "reference_frequency",
            contributions.attrs.get(
                "reference_frequency",
                numerator.attrs.get("reference_frequency"),
            ),
        ),
        "n_taylor_terms": nterms,
        "primary_beam_limit": primary_beam_limit,
        "usage": usage,
    }
    return result


def fit_mfs_primary_beam_taylor(contributions, primary_beam_limit=0.2):
    """Fit the MFS primary-beam Taylor polynomial after global reduction.

    The resulting coefficients describe ``A(nu)`` in the same fractional-
    frequency basis as the apparent-sky Taylor coefficients. They are used by
    restoration to recover intrinsic-sky model and residual coefficients via
    polynomial division before clean-beam convolution.
    """
    return _fit_primary_beam_taylor(
        contributions,
        numerator_name="MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR",
        moments_name="MFS_PRIMARY_BEAM_FIT_MOMENTS",
        continuum_mode="mfs",
        primary_beam_limit=float(primary_beam_limit),
        usage="wideband_primary_beam_correction",
    )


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
    primary_beam_limit = float(contributions.attrs.get("primary_beam_limit", 0.2))
    result = _fit_primary_beam_taylor(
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
# Residual updates and observed-grid caching
###############################################################################


def form_residual_grid_from_cache(
    observed_grid_xds,
    model_grid_xds,
    image_data_group_in_observed="residual",
    image_data_group_in_model="residual",
    grid_kind="continuum",
):
    """Form a residual UV grid from cached observed and model grids.

    The inputs may be globally reduced MFS Taylor grids or task-local,
    frequency-resolved MVC grids. Their visibility grids are subtracted, while
    the observed-data normalization is retained
    unchanged because it represents the sum of imaging weights rather than a
    visibility contribution. The model-grid normalization is intentionally
    ignored: the gridder skips exactly zero model samples, so that auxiliary
    sum need not equal the observed-data sum even though the model numerator is
    correct.

    Parameters
    ----------
    observed_grid_xds : xarray.Dataset
        Cached observed-data UV grid.
    model_grid_xds : xarray.Dataset
        Predicted-model UV grid for the current cycle.
    image_data_group_in_observed : str, optional
        Observed-grid data group registering ``visibility`` and
        ``visibility_normalization``.
    image_data_group_in_model : str, optional
        Model-grid data group registering ``visibility`` and
        ``visibility_normalization``.
    grid_kind : str, optional
        Human-readable grid type used in diagnostics and metadata.

    Returns
    -------
    xarray.Dataset
        A copy of ``model_grid_xds`` whose visibility grid is
        ``observed - model`` and whose normalization is the cached observed
        normalization.
    """
    import copy

    import numpy as np
    import xarray as xr

    def _registered_arrays(dataset, label, data_group_name):
        if not isinstance(dataset, xr.Dataset):
            raise TypeError(
                f"{label} must be an xarray.Dataset; received {type(dataset).__name__}."
            )
        data_groups = dataset.attrs.get("data_groups", {})
        if data_group_name not in data_groups:
            raise KeyError(
                f"{label} does not contain image data group {data_group_name!r}."
            )
        data_group = data_groups[data_group_name]
        variable_names = {
            role: data_group.get(role)
            for role in ("visibility", "visibility_normalization")
        }
        missing_roles = [role for role, name in variable_names.items() if name is None]
        if missing_roles:
            raise KeyError(
                f"{label} data group {data_group_name!r} does not register "
                f"roles {missing_roles}."
            )
        missing_variables = [
            name for name in variable_names.values() if name not in dataset
        ]
        if missing_variables:
            raise KeyError(f"{label} is missing variables {missing_variables}.")
        return variable_names

    observed_names = _registered_arrays(
        observed_grid_xds,
        "observed_grid_xds",
        image_data_group_in_observed,
    )
    model_names = _registered_arrays(
        model_grid_xds,
        "model_grid_xds",
        image_data_group_in_model,
    )

    observed_grid = observed_grid_xds[observed_names["visibility"]]
    model_grid = model_grid_xds[model_names["visibility"]]
    observed_normalization = observed_grid_xds[
        observed_names["visibility_normalization"]
    ]

    try:
        observed_grid, model_grid = xr.align(
            observed_grid,
            model_grid,
            join="exact",
            copy=False,
        )
    except ValueError as exc:
        raise ValueError(
            f"Cached observed and predicted-model {grid_kind} grids have "
            "incompatible "
            "coordinates."
        ) from exc

    if observed_grid.dims != model_grid.dims or observed_grid.shape != model_grid.shape:
        raise ValueError(
            f"Cached observed and predicted-model {grid_kind} visibility grids "
            "must have "
            "identical dimensions and shapes."
        )

    residual_xds = model_grid_xds.copy(deep=False)
    residual_xds.attrs = copy.deepcopy(model_grid_xds.attrs)
    residual_values = np.subtract(
        observed_grid.values,
        model_grid.values,
    )
    residual_xds[model_names["visibility"]] = xr.DataArray(
        residual_values,
        dims=model_grid.dims,
        coords=model_grid.coords,
        attrs={
            **model_grid.attrs,
            "description": (
                f"{grid_kind.upper()} residual UV grid formed from cached observed-data "
                "and reduced predicted-model grids."
            ),
        },
    )
    residual_xds[model_names["visibility_normalization"]] = observed_normalization.copy(
        deep=True
    )
    residual_xds.attrs["visibility_grid_source"] = "cached_observed_minus_model"
    return residual_xds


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
    return form_residual_grid_from_cache(
        observed_grid_xds,
        model_grid_xds,
        image_data_group_in_observed=image_data_group_in_observed,
        image_data_group_in_model=image_data_group_in_model,
        grid_kind="MFS",
    )


@shares_param_docs
def residual_update_continuum_single_field(
    ps_xdt,
    img_xds,
    image_params,
    imaging_weights_params,
    continuum_mode="mfs",
    primary_beam_xds=None,
    processing_set_data_group_name="corrected",
    deconvolver="hogbom",
    instrument_polarization_basis="linear",
    single_precision_image=True,
    processing_function_threads=1,
    fft_backend="pyfftw",
    image_data_variables_keep=None,
    visibility_memory_mode="recompute",
    observed_visibility_grid_xds=None,
    is_first_cycle=True,
    make_primary_beam_taylor=True,
    model_xds=None,
    model_uv_xds=None,
    task_id=0,
    primary_beam_limit=0.2,
    mvc_model_update_approximation="local_beam_moments",
    gridding_kernel_params=None,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """Perform one continuum imaging-cycle update for a single frequency chunk.

    This function is the primary processing entry point executed by the continuum
    map node task. It performs the operations required to compute the chunk-local
    continuum products that are later accumulated by the GraphViper reduce stage.

    During the first imaging cycle, the function first executes the one-time imaging
    preparation for the frequency chunk before computing the initial residual
    products. During subsequent imaging cycles, it reuses the existing imaging
    geometry, updates the imaging weights when required, and computes a new
    residual using the globally prepared Fourier-domain continuum model.

    The residual-update stage predicts the model visibilities (except during the
    first imaging cycle), subtracts them from the observed visibilities, grids the
    resulting residual visibilities into Taylor-weighted UV-domain products, and
    returns those products for global reduction. For MVC, the channel-resolved
    residual and first-cycle PSF grids are normalized and inverse transformed
    locally before being returned. MFS retains the globally reduced inverse-FFT
    path. No model update or restoration is performed here.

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
    primary_beam_xds : xarray.Dataset, optional
        Cached primary beam for this MVC partition.
    observed_visibility_grid_xds : xarray.Dataset, optional
        Task-local cached observed visibility grid used by later residual-update
        cycles. The distributed application supplies this only for in-memory MVC
        caching; other modes and first cycles leave it unset.
    model_xds : xarray.Dataset, optional
        Accumulated image-domain Taylor model used for MVC prediction.
    ps_xdt : xarray.DataTree
        Visibility data for this frequency chunk.

    img_xds : xarray.Dataset
        Chunk-local continuum image dataset used to accumulate the UV-domain
        products.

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

    deconvolver : str, optional
        Deconvolution algorithm for the model update. ``"hogbom"`` (C++,
        threaded across planes) requires one Taylor term. Use ``"mtmfs"``
        for two to four terms. ``"asp"``
        (C++, adaptive scale pixel) cleans Taylor term zero only and needs
        ``image_params["n_taylor_terms"] = 1``. In MVC its significance test
        (``asp_scale_significance``) needs a ``clean_mask`` or an automatic mask
        that leaves more pixels of the primary-beam support outside it than the
        image has outside that support: Asp takes the noise from the median
        absolute deviation of the pixels outside its mask, and MVC sets the
        residual to 0 outside the support. Without either that noise is 0, or
        after the residual-shaped components that of their sidelobes there (a
        warning is logged). ``"mtmfs"`` (C++, multi-term multi-frequency
        synthesis) cleans the Taylor terms together and needs
        ``image_params["n_taylor_terms"]`` from 2 to 4. Other values are
        refused before anything is written, without substituting another algorithm
        or Taylor order.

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
        kernels.

    fft_backend : str, optional
        FFT backend used by the gridder normalization (``"pyfftw"`` or
        ``"scipy"``).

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
    is_first_cycle : bool, optional
        Indicates whether this is the first imaging cycle.

    make_primary_beam_taylor : bool, optional
        Collect the first-cycle inputs needed for primary-beam Taylor products.
        Distributed MFS and MVC form additive Taylor-fit inputs in map tasks,
        fit the globally reduced beam in the first append node, and keep the
        fitted diagnostic outside the iterative image and static cache.

    model_uv_xds : xarray.Dataset, optional
        Globally prepared Fourier-domain Taylor model used for degridding during
        all imaging cycles after the first.

    task_id : int, optional
        Identifier of the parallel chunk being processed.

    primary_beam_limit : float, optional
        Channel primary-beam cutoff used by MVC map-local Taylor construction.

    mvc_model_update_approximation : {"channel_psf", "local_beam_moments"}, optional
        MVC approximation used to construct the Taylor residuals and PSFs.
        The default ``"local_beam_moments"`` is the least-squares-consistent
        operator used by the main MVC path.
        ``"channel_psf"`` retains the frequency-dependent channel PSFs while
        approximating the channel-to-common-beam ratio as one and is retained
        as the CASA-comparison option. On wide bands at low effective primary-
        beam response it can satisfy the Taylor-zero stopping threshold while
        silently biasing compact-source flux and spectral index.
        ``"local_beam_moments"`` retains local frequency-dependent primary-beam
        moments while approximating the channel PSFs by a common response. The
        setting is ignored by MFS.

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
        not ``"prolate_spheroidal"``. ``{"type": "dft"}`` (no other key) replaces
        the gridding and the FFTs by the exact direct Fourier transform over the
        unpadded image, w term included: with the phase
        ``2 pi (u l + v m + w (n - 1))`` and ``n = sqrt(1 - l**2 - m**2)``, the
        model visibilities are ``sum M exp(+i phase) / n`` over the model pixels
        and the image is ``n sum W V exp(-i phase) / sum W`` over the samples,
        the measurement equation of ``simulate_processing_set``. Its cost is
        proportional to the samples times the image pixels (30 to 40 s per
        residual update of 451,500 samples, four correlations and 160 x 160
        pixels on one core), so give it several
        ``processing_function_threads``; its results do not depend on their
        number. Its ``VISIBILITY_NORMALIZATION`` and
        ``UV_SAMPLING_NORMALIZATION`` hold the sum of the imaging weights, the
        gridders' that sum times the kernel's stencil sums.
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
        Chunk-local MFS UV products or MVC frequency images for subsequent
        map-local Taylor conversion.

    timing_df : pandas.DataFrame
        Timing summary for the setup (when applicable) and residual-update
        processing performed by this function."""

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    import time

    import numpy as np
    import pandas as pd

    from astroviper.processing_functions.imaging.residual_cycle_continuum_single_field import (
        residual_cycle_continuum_single_field,
    )
    from astroviper.processing_functions.imaging.utils import accumulate_timing

    if image_data_variables_keep is None:
        image_data_variables_keep = []

    timing = {
        "T_prep": 0.0,
        "T_residual_cycle": 0.0,
        "task_id": task_id,
    }

    # -------------------------------------------------------------
    # Setup phase
    # -------------------------------------------------------------

    if is_first_cycle:
        (
            img_xds,
            setup_return_df,
            T_setup,
        ) = imaging_preparation_continuum_single_field(
            ps_xdt,
            img_xds,
            image_params,
            imaging_weights_params,
            continuum_mode=continuum_mode,
            processing_set_data_group_name=processing_set_data_group_name,
            single_precision_image=single_precision_image,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            image_data_variables_keep=image_data_variables_keep,
            task_id=task_id,
            make_primary_beam_taylor=make_primary_beam_taylor,
            gridding_kernel_params=gridding_kernel_params,
            input_checked=True,
            kernels=kernels,
        )

        timing["T_prep"] = T_setup
        accumulate_timing(
            timing,
            setup_return_df,
            phase="prep",
        )

    else:
        # Do the empty registrations ... that are needed down the line

        # make_empty_sky_image() supplies the geometry and coordinates, but the
        # xradio image accessor requires this dataset-type marker.
        img_xds.attrs["type"] = "image_dataset"

        # Residual needs to be registered
        image_data_group_out_name = "residual"
        data_groups = img_xds.attrs.setdefault("data_groups", {})

        if image_data_group_out_name not in data_groups:
            img_xds = img_xds.xr_img.add_data_group(
                new_data_group_name=image_data_group_out_name,
                new_data_group={
                    "description": "Continuum residual products.",
                },
            )

        setup_return_df = pd.DataFrame({})

        accumulate_timing(
            timing,
            setup_return_df,
            phase="prep",
        )

    # -------------------------------------------------------------
    # Exactly one residual update
    # -------------------------------------------------------------
    start = time.time()

    img_xds, residual_return_df = residual_cycle_continuum_single_field(
        ps_xdt,
        img_xds,
        model_uv_xds,
        image_params,
        is_first_cycle,
        continuum_mode=continuum_mode,
        model_xds=model_xds,
        primary_beam_xds=primary_beam_xds,
        processing_set_data_group_name=processing_set_data_group_name,
        instrument_polarization_basis=instrument_polarization_basis,
        single_precision_image=single_precision_image,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        image_data_variables_keep=image_data_variables_keep,
        visibility_memory_mode=visibility_memory_mode,
        observed_visibility_grid_xds=observed_visibility_grid_xds,
        gridding_kernel_params=gridding_kernel_params,
        kernels=kernels,
        input_checked=True,
    )

    timing["T_residual_cycle"] = time.time() - start
    accumulate_timing(timing, residual_return_df)

    # MVC channels are exclusively owned by this map task. Normalize and
    # inverse-transform them here so the distributed reducer carries cropped
    # image cubes rather than padded UV grids. The normalization arrays remain
    # in the dataset because the global Taylor conversion reuses them as
    # spectral weights.
    timing["T_local_ifft"] = 0.0

    mvc_observed_grid_xds = None
    if (
        continuum_mode == "mvc"
        and is_first_cycle
        and visibility_memory_mode != "recompute"
    ):
        residual_group = img_xds.attrs["data_groups"]["residual"]
        visibility_name = residual_group["visibility"]
        normalization_name = residual_group["visibility_normalization"]
        mvc_observed_grid_xds = img_xds[[visibility_name, normalization_name]].copy(
            deep=True
        )
        mvc_observed_grid_xds.attrs = img_xds.attrs.copy()
        mvc_observed_grid_xds.attrs["visibility_grid_source"] = "observed_data"

    if continuum_mode == "mvc":
        from astroviper.processing_functions.imaging.fft_normalize_anti_alias_gridder import (
            ifft_norm_img_xds,
        )
        from astroviper.processing_functions.imaging.gridding_convolution_functions.gridding_kernel import (
            make_gridding_kernel,
        )

        start = time.time()
        gridding_kernel = make_gridding_kernel(
            gridding_kernel_params, image_params["fft_padding"]
        )

        img_xds = ifft_norm_img_xds(
            img_xds,
            image_params=image_params,
            image_data_group_in_name="residual",
            image_data_group_out_name="residual",
            image_data_group_out_modified={
                "sky": "SKY_RESIDUAL_MVC_CUBE",
            },
            image_data_variables_keep=[],
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            complex_dtype=(np.complex64 if single_precision_image else np.complex128),
            gridding_kernel=gridding_kernel,
            kernels=kernels,
        )

        if "SKY_RESIDUAL_MVC_CUBE" not in img_xds:
            raise RuntimeError(
                "The MVC map task did not create its channel residual image cube."
            )

        if is_first_cycle:
            img_xds = ifft_norm_img_xds(
                img_xds,
                image_params=image_params,
                image_data_group_in_name="residual",
                image_data_group_out_name="residual",
                image_data_group_out_modified={
                    "point_spread_function": "POINT_SPREAD_FUNCTION_MVC_CUBE",
                },
                image_data_variables_keep=[],
                processing_function_threads=processing_function_threads,
                fft_backend=fft_backend,
                complex_dtype=(
                    np.complex64 if single_precision_image else np.complex128
                ),
                gridding_kernel=gridding_kernel,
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
            img_xds[_MVC_OBSERVED_VISIBILITY_CACHE] = mvc_observed_grid_xds[
                residual_group["visibility"]
            ]
            img_xds[_MVC_OBSERVED_NORMALIZATION_CACHE] = mvc_observed_grid_xds[
                residual_group["visibility_normalization"]
            ]

        timing["T_local_ifft"] = time.time() - start

    timing["n_channels"] = img_xds.sizes.get(
        "frequency",
        len(img_xds.coords.get("frequency", [])),
    )
    timing["n_taylor_terms"] = image_params.get("n_taylor_terms", 2)

    timing_df = pd.DataFrame({key: [value] for key, value in timing.items()})

    return img_xds, timing_df


###############################################################################
# Convergence statistics and model updates
###############################################################################


def _continuum_clean_support(
    img_xds, image_data_group_in_name, residual_plane, control_params
):
    """The pixels of Taylor term zero that may be cleaned, or ``None``.

    One support for the stop test (:func:`build_continuum_residual_imaging_dict`)
    and every model update, so that a plane is never kept going
    for a peak its model update may not clean. It is the clean mask of the
    data group (values above 0.5) or, without one, the pixels where the
    primary beam is at least ``primary_beam_limit`` times its peak and not 0.
    When both are present, their intersection is used so an explicit mask
    cannot re-enable pixels below the primary-beam cutoff.
    ``primary_beam_limit`` defaults to 0, every pixel where the primary beam
    is above 0, as for cube imaging,
    which makes the same mask with the same default
    (:func:`~astroviper.processing_functions.image_analysis.make_mask.make_mask`):
    the residual holds the sky seen through the primary beam wherever that
    is above 0, and a source there that is not cleaned leaves its sidelobes
    across the image.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image dataset holding the residual data group.
    image_data_group_in_name : str
        Residual data group whose ``mask`` or ``primary_beam`` role gives the
        support.
    residual_plane : xarray.DataArray
        Taylor term zero of the residual, dimensions
        ``(time, polarization, l, m)``; the support is broadcast to it.
    control_params : dict
        Cycle control or model update parameters; ``primary_beam_limit``
        (default 0) is read from it.

    Returns
    -------
    numpy.ndarray or None
        Boolean support, shape ``(time, polarization, l, m)``; ``None`` when
        the data group has neither a mask nor a primary beam.
    """
    import numpy as np

    group = img_xds.attrs["data_groups"][image_data_group_in_name]

    def plane_zero(array):
        selection = {
            dim: 0
            for dim in ("taylor_term", "psf_taylor_order", "frequency")
            if dim in array.dims
        }
        return array.isel(selection, drop=True)

    mask_name = group.get("mask")
    primary_beam_name = group.get("primary_beam")
    support = None
    if mask_name is not None:
        support = plane_zero(img_xds[mask_name]).broadcast_like(residual_plane) > 0.5
    if primary_beam_name is not None:
        primary_beam = plane_zero(img_xds[primary_beam_name])
        primary_beam_limit = float(control_params.get("primary_beam_limit", 0.0))
        primary_beam_support = (
            (primary_beam >= primary_beam_limit * primary_beam.max(skipna=True))
            & (primary_beam != 0)
        ).broadcast_like(residual_plane)
        support = (
            primary_beam_support if support is None else support & primary_beam_support
        )
    if support is None:
        return None
    return np.ascontiguousarray(
        support.transpose("time", "polarization", "l", "m").values,
        dtype=bool,
    )


@shares_param_docs
def make_auto_mask_continuum(
    img_xds,
    auto_mask_params,
    auto_mask_state=None,
    primary_beam_limit=0.0,
    threshold_reached=None,
    processing_function_threads=1,
    image_data_group_in_name="residual",
    image_data_group_out_name="residual",
    *,
    input_checked: bool = False,
):
    """Update the automatic clean mask from Taylor term zero of the residual.

    Presents Taylor term zero to
    :func:`~astroviper.processing_functions.image_analysis.make_auto_mask.make_auto_mask`
    as a cube of one channel, with the clean beam and the largest sidelobe of
    the Taylor term zero PSF, and installs the mask on every Taylor term.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image with the residual and its static products. ``MASK`` is
        installed on it as the ``mask`` of the data group.
    auto_mask_params : dict
        The automatic mask parameters.
    auto_mask_state : dict, optional
        What this function returned after the preceding residual update;
        ``None`` for the first.
    primary_beam_limit : float, optional
        Fraction of the peak primary beam below which no pixel is masked.
    threshold_reached : numpy.ndarray, optional
        ``(time, 1, polarization)`` bool, the planes whose preceding
        ``threshold_per_cycle`` was the absolute ``threshold``.
    processing_function_threads : int, optional
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels.
    image_data_group_in_name : str, optional
        Data group of the residual. Default ``"residual"``.
    image_data_group_out_name : str, optional
        Data group that gets the mask. Default ``"residual"``.
    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.

    Returns
    -------
    dict
        ``"mask"``, ``(time, 1, polarization, l, m)`` bool, and
        ``"planes_stopped"``, ``(time, 1, polarization)`` bool.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check._predicates import (
            check_auto_mask_params,
            check_primary_beam_limit,
        )

        check_auto_mask_params(auto_mask_params)
        check_primary_beam_limit(primary_beam_limit)

    import numpy as np
    import xarray as xr

    from astroviper.processing_functions.image_analysis.make_auto_mask import (
        make_auto_mask,
    )
    from astroviper.utils.data_group_tools import (
        create_data_groups_in_and_out,
        modify_data_groups_xds,
    )

    group, image_data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified={"mask": "MASK"},
        overwrite=True,
    )
    frequency = _continuum_frequency_coord(img_xds)
    beam_role = "beam_fit_params_point_spread_function"
    sidelobe_role = "max_sidelobe_point_spread_function"
    cube_group = {
        "sky": "SKY_RESIDUAL",
        beam_role: group[beam_role],
        sidelobe_role: group[sidelobe_role],
    }
    cube_xds = xr.Dataset(
        {
            "SKY_RESIDUAL": _continuum_plane_to_frequency(
                img_xds, img_xds[group["sky"]], "taylor_term"
            ),
            group[beam_role]: img_xds[group[beam_role]].expand_dims(
                frequency=frequency, axis=1
            ),
            group[sidelobe_role]: img_xds[group[sidelobe_role]].expand_dims(
                frequency=frequency, axis=1
            ),
        }
    )
    primary_beam_name = group.get("primary_beam")
    if primary_beam_name is not None:
        cube_xds[primary_beam_name] = _continuum_plane_to_frequency(
            img_xds, img_xds[primary_beam_name], "frequency"
        )
        cube_group["primary_beam"] = primary_beam_name
    planes_stopped = None
    if auto_mask_state is not None:
        cube_xds["MASK"] = cube_xds["SKY_RESIDUAL"].copy(data=auto_mask_state["mask"])
        cube_group["mask"] = "MASK"
        planes_stopped = auto_mask_state["planes_stopped"]
    cube_xds.attrs["data_groups"] = {image_data_group_in_name: cube_group}

    planes_stopped = make_auto_mask(
        cube_xds,
        auto_mask_params,
        primary_beam_limit=primary_beam_limit,
        planes_stopped=planes_stopped,
        threshold_reached=threshold_reached,
        processing_function_threads=processing_function_threads,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_in_name,
        input_checked=True,
    )
    mask = cube_xds["MASK"].values
    sky = img_xds[group["sky"]]
    img_xds[image_data_group_out["mask"]] = (
        sky.dims,
        np.broadcast_to(mask, sky.shape).copy(),
        {"description": "Automatic deconvolution mask.", "type": "mask"},
    )
    modify_data_groups_xds(
        img_xds,
        image_data_group_out_name,
        image_data_group_out,
        description="Automatic deconvolution mask updated.",
    )
    return {"mask": mask, "planes_stopped": planes_stopped}


def build_continuum_residual_imaging_dict(
    img_xds, image_data_group_in_name, cycle_control_params
):
    """Present Taylor-zero residual statistics as one plane to the controller.

    Continuum Högbom updates only Taylor term zero. Its fitted sidelobe has
    dimensions (time, polarization), whereas the shared controller expects
    (time, frequency, polarization). Build a temporary view with one frequency
    plane, broadcasting masks and sidelobes by dimension name. Peaks are
    measured on finite pixels of the support every model update cleans
    (:func:`_continuum_clean_support`). No counters or history entries are
    advanced. The residual entropy and SNR and the residual statistics
    inside and outside the clean support are measured on Taylor term zero
    using that same clean support.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image containing residual, PSF-sidelobe, mask, and optional
        primary-beam products.
    image_data_group_in_name : str
        Image data group registering the residual products.
    cycle_control_params : dict
        CLEAN gain, mask/PB support, and optional entropy-stop configuration.

    Returns
    -------
    astroviper.processing_functions.imaging.utils.ImagingDict
        One synthetic frequency plane of residual statistics for the shared
        iteration controller.
    """
    import numpy as np
    import xarray as xr

    from astroviper.processing_functions.image_analysis import (
        image_statistics as imgstats,
    )
    from astroviper.processing_functions.imaging.utils import (
        ITERATION_HISTORY_FIELDS,
        ImagingDict,
        validate_entropy_params,
    )

    entropy_stop, entropy_max_snr, entropy_spatial_bins, entropy_flux_bins = (
        validate_entropy_params(cycle_control_params)
    )

    group = img_xds.attrs["data_groups"][image_data_group_in_name]

    def plane_zero(array):
        selection = {
            dim: 0
            for dim in ("taylor_term", "psf_taylor_order", "frequency")
            if dim in array.dims
        }
        return array.isel(selection, drop=True)

    residual = plane_zero(img_xds[group["sky"]]).transpose(
        "time", "polarization", "l", "m"
    )
    support = _continuum_clean_support(
        img_xds, image_data_group_in_name, residual, cycle_control_params
    )
    if support is None:
        support = np.ones(residual.shape, dtype=bool)
    absolute = np.abs(residual.values)
    sidelobe = plane_zero(
        img_xds[
            group.get(
                "max_sidelobe_point_spread_function",
                "MAX_SIDELOBE_POINT_SPREAD_FUNCTION",
            )
        ]
    )
    sidelobe = sidelobe.broadcast_like(residual.isel(l=0, m=0, drop=True))
    sidelobe = sidelobe.transpose("time", "polarization").values
    entropy_residual = residual.expand_dims(frequency=[0], axis=1)
    entropy_image = entropy_residual.to_dataset(name="SKY_RESIDUAL")
    entropy_image["MASK"] = xr.DataArray(
        support[:, np.newaxis],
        dims=entropy_residual.dims,
        coords=entropy_residual.coords,
    )
    entropy_image.attrs["data_groups"] = {
        "residual": {"sky": "SKY_RESIDUAL", "mask": "MASK"}
    }
    entropy, residual_snr = imgstats.image_residual_entropy(
        entropy_image,
        data_group_name="residual",
        spatial_bins=entropy_spatial_bins,
        flux_bins=entropy_flux_bins,
        max_snr=entropy_max_snr,
    )
    residual_statistics = imgstats.cube_residual_statistics(residual.values, support)
    statistics = ImagingDict()
    for tt in range(residual.sizes["time"]):
        for pp in range(residual.sizes["polarization"]):
            finite = np.isfinite(absolute[tt, pp])
            selected = support[tt, pp] & finite
            fields = {
                "peakres": float(np.max(absolute[tt, pp][selected], initial=0.0)),
                "peakres_nomask": float(np.max(absolute[tt, pp][finite], initial=0.0)),
                "masksum": int(np.count_nonzero(selected)),
                "iter_done": 0,
                "max_psf_sidelobe": float(sidelobe[tt, pp]),
                "gain": cycle_control_params.get("gain", 0.1),
                "entropy": float(entropy[tt, 0, pp]),
                "residual_snr": float(residual_snr[tt, 0, pp]),
                **{
                    field: float(values[tt, pp])
                    for field, values in residual_statistics.items()
                },
            }
            if cycle_control_params.get("record_iteration_history", False):
                for field in ITERATION_HISTORY_FIELDS:
                    fields[field] = np.empty(0)
            statistics.add(
                fields,
                time=tt,
                chan=0,
                pol=pp,
            )
    return statistics


# -----------------------------------------------------------------------------
# Model-update product validation
# -----------------------------------------------------------------------------


@shares_param_docs
def check_continuum_model_products(residual, psf, *, deconvolver, model=None):
    """Check actual model-update products before any image plane is changed.

    Parameters
    ----------
    residual, psf : xarray.DataArray
        Residual Taylor stack and corresponding PSF Taylor-order stack.
    deconvolver : {"hogbom", "asp", "mtmfs"}
        Deconvolution algorithm for the model update. ``"hogbom"`` (C++,
        threaded across planes) requires one Taylor term. Use ``"mtmfs"``
        for two to four terms. ``"asp"``
        (C++, adaptive scale pixel) cleans Taylor term zero only and needs
        ``image_params["n_taylor_terms"] = 1``. In MVC its significance test
        (``asp_scale_significance``) needs a ``clean_mask`` or an automatic mask
        that leaves more pixels of the primary-beam support outside it than the
        image has outside that support: Asp takes the noise from the median
        absolute deviation of the pixels outside its mask, and MVC sets the
        residual to 0 outside the support. Without either that noise is 0, or
        after the residual-shaped components that of their sidelobes there (a
        warning is logged). ``"mtmfs"`` (C++, multi-term multi-frequency
        synthesis) cleans the Taylor terms together and needs
        ``image_params["n_taylor_terms"]`` from 2 to 4. Other values are
        refused before anything is written, without substituting another algorithm
        or Taylor order.
    model : xarray.DataArray, optional
        Existing model, when present. Its basis and geometry must match the
        residual. A first update may create this product after validation.

    Notes
    -----
    Checks inspect dimensions, precision, and coordinates without reading image
    pixels. Configuration validation, masks, and numerical Hessian diagnostics
    are handled separately. No products are changed or converted.
    """
    import numpy as np

    # --- Taylor stacks and backend capacity ---
    # The actual residual fixes every PSF order even for prechecked configuration.
    nterms = residual.sizes.get("taylor_term")
    check_continuum_taylor_layout(
        residual,
        name=residual.name,
        term_dimension="taylor_term",
        expected_count=nterms,
    )
    check_continuum_taylor_layout(
        psf,
        name=psf.name,
        term_dimension="psf_taylor_order",
        expected_count=2 * nterms - 1,
    )
    if deconvolver in ("hogbom", "asp") and nterms != 1:
        raise ValueError(
            f"Continuum {deconvolver} requires n_taylor_terms=1. "
            "Use deconvolver='mtmfs' for 2 to 4 Taylor terms."
        )
    if deconvolver == "mtmfs" and not 2 <= nterms <= 4:
        raise ValueError("Continuum mtmfs requires n_taylor_terms between 2 and 4.")

    # --- Working precision ---
    # Native residual updates require real floating storage. Matching precision
    # prevents hidden conversions and applies to both PSF and existing model.
    if residual.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("Residual products must use float32 or float64.")

    # --- Model basis and shared product geometry ---
    # Equal array shapes alone do not guarantee the same sky coordinates.
    for product in (psf, model):
        if product is None:
            continue
        name = product.name
        if product.dtype != residual.dtype:
            raise TypeError(
                f"{name} and residual must have the same working precision."
            )
        if product is model:
            check_continuum_taylor_layout(
                model, name=name, term_dimension="taylor_term", expected_count=nterms
            )
            if (
                "taylor_term" in model.coords
                and "taylor_term" in residual.coords
                and not np.array_equal(model.taylor_term, residual.taylor_term)
            ):
                raise ValueError(
                    f"{name} and residual have incompatible taylor_term coordinates."
                )
        for dimension in ("time", "polarization", "l", "m"):
            if product.sizes[dimension] != residual.sizes[dimension]:
                raise ValueError(
                    f"{name} and residual have incompatible {dimension} geometry."
                )
            if (
                dimension in product.coords
                and dimension in residual.coords
                and not np.array_equal(product[dimension], residual[dimension])
            ):
                raise ValueError(
                    f"{name} and residual have incompatible {dimension} coordinates."
                )


def check_continuum_model_controls(controls, residual):
    """Check derived per-plane limits against an actual residual Taylor stack.

    Parameters
    ----------
    controls : mapping
        Supplied runtime limits. Scalars or (time, 1, polarization) arrays are
        accepted; supplied values must be finite and nonnegative, with integer
        dtype for iteration limits.
    residual : xarray.DataArray
        Residual whose layout has already been checked. Its time and polarization
        sizes define the control planes. This function does not load its pixels.
    """
    import numpy as np

    from astroviper.processing_functions.imaging.config_check._common import (
        require_finite_real,
    )

    # --- Plane correspondence ---
    # Check all limits before the first plane can be modified by a backend.
    expected_shape = (residual.sizes["time"], 1, residual.sizes["polarization"])
    for name in ("threshold_per_cycle", "max_iter_per_cycle_updated"):
        if name not in controls:
            continue
        values = require_finite_real(name, controls[name])
        if values.ndim != 0 and values.shape != expected_shape:
            raise ValueError(
                f"{name} must be scalar or have per-plane shape {expected_shape}."
            )

        # --- Physical limit values ---
        # Iteration counts cannot be fractional; neither stopping limit may be
        # negative. Configuration defaults are resolved by consumers, not here.
        if np.any(values < 0) or (
            name == "max_iter_per_cycle_updated" and values.dtype.kind not in "iu"
        ):
            raise ValueError(f"{name} contains invalid per-plane limits.")


# -----------------------------------------------------------------------------
# Model-update backends and dispatch
# -----------------------------------------------------------------------------


def _model_update_native_mtmfs(
    img_xds,
    deconvolve_params,
    residual_name,
    psf_name,
    max_sidelobe_name,
    image_data_group_in_name,
    image_data_group_out_name,
    *,
    input_checked=False,
):
    """Run MT-MFS on products validated by ``model_update_mtmfs_single_field``.

    This private adapter has one caller. Product and control validation precede
    dispatch; writable buffers and native memory layouts are handled here.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_model_update,
        )

        check_model_update(
            {"deconvolver": "mtmfs", "deconvolve_params": deconvolve_params},
            mode=CONTINUUM_SINGLE_FIELD,
        )

    import time

    import numpy as np
    import pandas as pd

    from astroviper.processing_functions.image_analysis import (
        image_statistics as imgstats,
    )
    from astroviper.processing_functions.imaging.deconvolution import (
        _divergence_factors,
    )
    from astroviper.processing_functions.imaging.deconvolvers import mtmfs
    from astroviper.processing_functions.imaging.utils import (
        ITERATION_HISTORY_FIELDS,
        ImagingDict,
        StopCode,
    )
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_CONTINUE,
        MODEL_UPDATE_STOP_DESCRIPTIONS,
    )

    stored_residual_dims = img_xds[residual_name].dims
    residual_da = img_xds[residual_name].transpose(
        "time", "taylor_term", "polarization", "l", "m"
    )
    psf_da = img_xds[psf_name].transpose(
        "time", "psf_taylor_order", "polarization", "l", "m"
    )
    residual = residual_da.values
    psf = psf_da.values
    ntime, n_taylor_terms, npol, nl, nm = residual.shape

    # A read-only source cannot receive the native kernel's residual update.
    # Give the dataset writable storage while preserving its current layout;
    # individual non-canonical Taylor stacks are handled below.
    if not residual.flags.writeable:
        residual = np.array(residual, copy=True, order="K")
        residual_da = residual_da.copy(data=residual)
        img_xds[residual_name] = residual_da.transpose(*stored_residual_dims)

    reference_plane = residual_da.isel(taylor_term=0, drop=True)
    support = _continuum_clean_support(
        img_xds, image_data_group_in_name, reference_plane, deconvolve_params
    )
    if support is None:
        support = reference_plane.notnull().values

    max_sidelobe = img_xds[max_sidelobe_name]
    selection = {
        dim: 0
        for dim in ("taylor_term", "frequency", "psf_taylor_order")
        if dim in max_sidelobe.dims
    }
    max_sidelobe = (
        max_sidelobe.isel(selection, drop=True)
        .broadcast_like(reference_plane.isel(l=0, m=0, drop=True))
        .transpose("time", "polarization")
        .values
    )

    def plane_control(name, tt, pp, default):
        value = deconvolve_params.get(name, default)
        if value is None:
            value = default
        if np.ndim(value) == 0:
            return value
        values = np.asarray(value)
        return values[tt, 0, pp]

    # A call without the per-cycle limits (outside the imaging cycle loop) is
    # one model update with all of max_iter left, as in deconvolve():
    # min(max_iter_per_cycle, max_iter), a negative cap meaning no cap, and
    # the absolute threshold.
    max_iter_total = int(deconvolve_params.get("max_iter", 0))
    cap = deconvolve_params.get("max_iter_per_cycle")
    cap = max_iter_total if cap is None or int(cap) < 0 else int(cap)
    default_max_iter = min(cap, max_iter_total)
    default_threshold = deconvolve_params.get("threshold")
    default_threshold = 0.0 if default_threshold is None else default_threshold
    # The divergence test of the model update, made by the kernel on the
    # Taylor-zero residual: a plane is stopped as diverged when the RMS of
    # that residual has been above (1 + gain) times the lowest RMS of the
    # model update for max_iter_divergence consecutive iterations, or at once
    # when its peak exceeds (1 + gain) times its peak at the start of the
    # model update. max_iter_divergence defaults to 1 as in deconvolve(), and
    # -1 turns the test off. The RMS limit is that of Asp, not Hogbom's
    # (1 + gain / 10): in healthy MT-MFS model updates the Taylor-zero RMS
    # can rise by more than gain / 10 above its lowest value (a component
    # subtracted where that residual is not shaped like the PSF raises it),
    # and the tighter limit stopped such updates after a few components.
    # The peak limit is Hogbom's; it stops a runaway. gain and
    # max_iter_divergence are checked as deconvolve() checks them: the
    # limits need 0 < gain <= 1, so the kernel's adaptive gain (gain <= 0)
    # is refused as on the Hogbom path.
    gain = deconvolve_params.get("gain", 0.1)
    max_iter_divergence = deconvolve_params.get("max_iter_divergence", 1)
    _, limit = _divergence_factors(gain)
    divergence = {
        "max_iter_divergence": int(max_iter_divergence),
        "divergence_rms_factor": limit,
        "divergence_peak_factor": limit,
    }

    record_iteration_history = bool(
        deconvolve_params.get("record_iteration_history", False)
    )
    # The components are added to the model in place, as in the cube.
    model = (
        img_xds["SKY_MODEL"].transpose(*residual_da.dims).values
        if "SKY_MODEL" in img_xds
        else np.zeros_like(residual)
    )
    imaging_dict = ImagingDict()
    start = time.time()
    for tt in range(ntime):
        for pp in range(npol):
            residual_view = residual[tt, :, pp, :, :]
            itemsize = residual_view.dtype.itemsize
            plane_bytes = nl * nm * itemsize
            native_layout = (
                residual_view.flags.writeable
                and residual_view.strides[2] == itemsize
                and residual_view.strides[1] == nm * itemsize
                and residual_view.strides[0] >= plane_bytes
                and residual_view.strides[0] % itemsize == 0
            )
            # Preserve the zero-copy path for canonical image storage. MVC and
            # external callers may instead place Taylor terms after the image
            # axes; copy those stacks into the native layout and write them back.
            residual_work = (
                residual_view
                if native_layout
                else np.array(residual_view, copy=True, order="C")
            )
            psf_view = psf[tt, :, pp, :, :]
            psf_work = (
                psf_view
                if psf_view.flags.c_contiguous
                else np.ascontiguousarray(psf_view)
            )
            model_view = model[tt, :, pp, :, :]
            model_native_layout = model_view.flags.c_contiguous
            model_work = (
                model_view if model_native_layout else np.ascontiguousarray(model_view)
            )
            start_model_flux = float(model_work[0].sum())
            mask_work = np.ascontiguousarray(support[tt, pp], dtype=residual_work.dtype)
            selected = support[tt, pp] & np.isfinite(residual_work[0])
            start_peak = float(np.max(np.abs(residual_work[0][selected]), initial=0.0))
            start_peak_nomask = float(np.max(np.abs(residual_work[0]), initial=0.0))
            threshold_per_cycle = float(
                plane_control("threshold_per_cycle", tt, pp, default_threshold)
            )
            max_iter = int(
                plane_control(
                    "max_iter_per_cycle_updated",
                    tt,
                    pp,
                    default_max_iter,
                )
            )
            result = mtmfs.clean(
                residual_work,
                psf_work,
                model_work,
                mask=mask_work,
                scales=img_xds.attrs["input_validation"]["model_products"][
                    "effective_scales"
                ],
                small_scale_bias=deconvolve_params.get("small_scale_bias", 0.0),
                max_iter_per_cycle_updated=max_iter,
                gain=deconvolve_params.get("gain", 0.1),
                threshold_per_cycle=threshold_per_cycle,
                mask_threshold=deconvolve_params.get("mask_threshold", 0.9),
                **divergence,
                record_iteration_history=record_iteration_history,
            )
            if not native_layout:
                residual_view[...] = residual_work
            if not model_native_layout:
                model_view[...] = model_work
            final_selected = support[tt, pp] & np.isfinite(residual_work[0])
            model_update_stop_code = int(result["stop_code"])
            fields = {
                "max_iter": deconvolve_params.get("max_iter"),
                "threshold_per_cycle": threshold_per_cycle,
                "iter_done": int(result["iterations_performed"]),
                "gain": deconvolve_params.get("gain", 0.1),
                "max_psf_sidelobe": float(max_sidelobe[tt, pp]),
                "stop_code": StopCode(
                    imaging=IMAGING_CONTINUE,
                    model_update=model_update_stop_code,
                ),
                "stop_description": MODEL_UPDATE_STOP_DESCRIPTIONS[
                    model_update_stop_code
                ],
                "stokes": img_xds.coords["polarization"].values[pp],
                "frequency": float(_continuum_frequency_coord(img_xds)[0]),
                "time": img_xds.coords["time"].values[tt],
                "start_model_flux": start_model_flux,
                "model_flux": float(result["model_flux"]),
                "start_peakres": start_peak,
                "start_peakres_nomask": start_peak_nomask,
                "peakres": float(result["peak_residual"]),
                "peakres_nomask": float(np.max(np.abs(residual_work[0]), initial=0.0)),
                "masksum": int(np.count_nonzero(final_selected)),
                "scales": result["scales"],
                "hessian_condition_number": result["hessian_condition_number"],
                "n_point_components": int(result["n_point_components"]),
                "n_scale_components": int(result["n_scale_components"]),
                **imgstats.plane_residual_statistics(residual_work[0], support[tt, pp]),
                "taylor_hessian_condition_number": result["hessian_condition_number"],
            }
            positive, negative = imgstats.cube_flux_by_sign(model_work[0])
            fields["model_flux_positive"] = float(positive)
            fields["model_flux_negative"] = float(negative)
            if record_iteration_history:
                for field in ITERATION_HISTORY_FIELDS:
                    if field in result:
                        fields[field] = np.asarray(result[field])
                fields["iteration_model_flux"] = start_model_flux + np.cumsum(
                    fields["iteration_component_flux"]
                )
            imaging_dict.add(fields, time=tt, pol=pp, chan=0)

    img_xds["SKY_MODEL"] = residual_da.copy(data=model)
    img_xds.attrs.setdefault("data_groups", {})[image_data_group_out_name] = {
        "sky": "SKY_MODEL"
    }
    elapsed = time.time() - start
    return imaging_dict, pd.DataFrame(
        {"T_mtmfs": [elapsed], "T_model_update_cycle": [elapsed]}
    )


@shares_param_docs
def model_update_mtmfs_single_field(
    img_xds,
    deconvolver,
    deconvolve_params,
    is_first_cycle=True,
    processing_function_threads=1,
    image_data_group_in_name="residual",
    image_data_group_out_name="model",
    write_back_deconvolver_residual=False,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
    product_config=None,
    hessian_cache=None,
):
    """Perform one continuum model update.

    Dispatch the continuum model update to native MT-MFS or to the cube
    deconvolvers (Högbom or Asp). Native MT-MFS receives each complete Taylor
    stack directly as ``(n_taylor_terms, l, m)``. Högbom and Asp temporarily
    project Taylor term zero onto a single-frequency cube representation.

    The procedure is

    continuum image dataset
        │
        ├── select residual Taylor term 0
        ├── select PSF Taylor order 0
        ├── select model Taylor term 0
        │
        ▼
    construct temporary one-channel cube dataset
    (time, frequency=1, polarization, l, m)
        │
        ▼
    call existing cube model-update implementation
        │
        ├── construct the deconvolution mask (if required)
        ├── determine CLEAN components
        ├── update the temporary cube model
        └── return deconvolution statistics
        │
        ▼
    copy the updated model back into
    SKY_MODEL[taylor_term=0]

    Only the zeroth Taylor coefficient is modified during the model update.
    Higher-order model terms remain unchanged; subsequent residual updates
    recalculate the residual Taylor terms.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Globally reduced continuum image dataset. The residual and model images
        are expected to use the ``taylor_term`` dimension, while the point-spread
        function uses ``psf_taylor_order``. The components are added to its
        ``SKY_MODEL`` in place, as in the cube, or to zeros when it has none.

    deconvolver : str
        Deconvolution algorithm for the model update. ``"hogbom"`` (C++,
        threaded across planes) requires one Taylor term. Use ``"mtmfs"``
        for two to four terms. ``"asp"``
        (C++, adaptive scale pixel) cleans Taylor term zero only and needs
        ``image_params["n_taylor_terms"] = 1``. In MVC its significance test
        (``asp_scale_significance``) needs a ``clean_mask`` or an automatic mask
        that leaves more pixels of the primary-beam support outside it than the
        image has outside that support: Asp takes the noise from the median
        absolute deviation of the pixels outside its mask, and MVC sets the
        residual to 0 outside the support. Without either that noise is 0, or
        after the residual-shaped components that of their sidelobes there (a
        warning is logged). ``"mtmfs"`` (C++, multi-term multi-frequency
        synthesis) cleans the Taylor terms together and needs
        ``image_params["n_taylor_terms"]`` from 2 to 4. Other values are
        refused before anything is written, without substituting another algorithm
        or Taylor order.

    deconvolve_params : dict
        Model-update control parameters. These typically include entries such as
        ``max_iter``, ``max_iter_per_cycle_updated``, ``threshold_per_cycle``,
        ``gain``, ``scales``, ``small_scale_bias``, and ``mask_threshold``.
        The per-cycle limits and thresholds accept scalars or per-plane arrays,
        using the same keys as the cube deconvolver. Without them the limit is
        ``min(max_iter_per_cycle, max_iter)`` (a negative
        ``max_iter_per_cycle`` means no cap) and ``threshold_per_cycle`` is
        ``threshold``, as in the cube deconvolver. ``max_iter_divergence``
        (default 1, ``-1`` turns the test off) sets the divergence test of
        the model update, made on the Taylor-zero residual. With
        ``"mtmfs"`` a plane stops when its RMS has been above ``(1 + gain)``
        times the lowest RMS of the model update for that many iterations
        in a row (the limit of Asp), or at once when its peak exceeds
        ``(1 + gain)`` times the peak at the start of the model update;
        ``"hogbom"`` and ``"asp"`` take the limits of their cube kernels
        (Hogbom: RMS ``1 + gain / 10``, peak ``1 + gain``; Asp: RMS
        ``1 + gain``, no peak limit). ``gain`` (``0 < gain <= 1``) and
        ``max_iter_divergence`` are checked as in the cube deconvolver.
        Every deconvolver places its component centres on pixels where the
        primary beam is at least ``primary_beam_limit`` (default 0) times its
        peak and not 0 (Asp components reach past them, Gaussians with
        ``asp_min_mask_coverage`` of their flux on them). When a clean mask is
        present, its intersection with that PB support is used; the stop
        test measures the same pixels. With ``"asp"`` the keys of
        :func:`~astroviper.processing_functions.imaging.deconvolution.asp_clean`
        (``asp_largest_scale``, ``asp_residual_components``,
        ``asp_scale_significance`` and the others) reach the Asp kernel
        unchanged.

    is_first_cycle : bool, optional
        Indicates whether this is the first model update.

    processing_function_threads : int, optional
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels.

    image_data_group_in_name : str, optional
        Key in the image's ``data_groups`` whose ``"sky"`` (and, optionally,
        ``"mask"``) roles name the input data variables.  Datasets without
        data groups fall back to the conventional ``"SKY"`` variable.

    image_data_group_out_name : str, optional
        Name of the output model data group.

    write_back_deconvolver_residual : bool, optional
        If ``True``, Högbom and Asp copy their updated residual back into
        Taylor term zero of the residual, the only term they update. Where
        they work on a view of that term, they have updated it in place
        already, and the copy changes nothing. Native MT-MFS always updates
        the residual in place.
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

    product_config : mapping or None, optional
        Full validated workflow configuration for runtime product/basis checks.
        The supplied deconvolver and current deconvolution controls take precedence.
    hessian_cache : mutable mapping or None, optional
        Workflow-owned mutable cache for content-verified PSF/Hessian diagnostics.
        Reuse requires matching PSF contents, coordinates, precision, Taylor basis,
        geometry, scales, scale bias, and cell sampling. Changing-product checks
        always run. None disables reuse; input_checked does not control this cache.

    Returns
    -------
    deconvolve_dict : ImagingDict
        Per-plane deconvolution statistics returned by the selected backend.

    return_df : pandas.DataFrame
        Timing information for the continuum model update.

    Notes
    -----
    Native MT-MFS updates the selected residual Taylor stacks in ``img_xds``
    in place. Their spatial planes are contiguous while the binding explicitly
    honors the Taylor-term stride introduced by the polarization axis, so no
    residual copy or reshape is made.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_model_update,
        )

        check_model_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    import copy
    import time

    import numpy as np
    import pandas as pd
    import xarray as xr

    from astroviper.processing_functions.imaging.config_check._common import (
        CONTINUUM_SINGLE_FIELD,
    )
    from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
        check_model_products,
    )
    from astroviper.utils.data_group_tools import (
        create_data_groups_in_and_out,
        modify_data_groups_xds,
    )

    max_sidelobe_name = "MAX_SIDELOBE_POINT_SPREAD_FUNCTION"

    if max_sidelobe_name not in img_xds:
        raise KeyError(
            f"{max_sidelobe_name} is required before running the "
            "continuum model update. It must be created by "
            "point_spread_function_gaussian_fit_continuum() during "
            "the first append node and restored from static_xds during "
            "later append nodes."
        )

    product_diagnostics = check_model_products(
        img_xds,
        {
            **({} if product_config is None else product_config),
            "deconvolver": deconvolver,
            "cycle_control_params": deconvolve_params,
        },
        mode=CONTINUUM_SINGLE_FIELD,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        hessian_cache=hessian_cache,
    )
    img_xds.attrs.setdefault("input_validation", {})["model_products"] = (
        product_diagnostics
    )

    residual_data_group = img_xds.attrs["data_groups"][image_data_group_in_name]
    residual_name = residual_data_group.get("sky", "SKY_RESIDUAL")
    psf_name = residual_data_group.get("point_spread_function", "POINT_SPREAD_FUNCTION")
    residual = img_xds[residual_name]

    # make a cube-compatible copy of the per-plane controls
    cube_deconvolve_params = copy.deepcopy(deconvolve_params)

    for parameter_name in (
        "max_iter_per_cycle_updated",
        "threshold_per_cycle",
    ):
        parameter_value = cube_deconvolve_params.get(parameter_name)

        if parameter_value is None or np.ndim(parameter_value) == 0:
            continue

        parameter_array = np.asarray(parameter_value)

        # Limits already have validated (time, 1, polarization) shape. Only
        # prepare contiguous storage for the cube/native backend adapters.
        cube_deconvolve_params[parameter_name] = np.ascontiguousarray(
            parameter_array[:, 0:1, :]
        )

    start = time.time()

    data_groups = img_xds.attrs.setdefault(
        "data_groups",
        {},
    )

    residual_data_group = data_groups.setdefault(
        image_data_group_in_name,
        {},
    )

    residual_data_group["max_sidelobe_point_spread_function"] = max_sidelobe_name

    if deconvolver == "mtmfs":
        return _model_update_native_mtmfs(
            img_xds,
            cube_deconvolve_params,
            residual_name,
            psf_name,
            max_sidelobe_name,
            image_data_group_in_name,
            image_data_group_out_name,
            input_checked=True,
        )

    # Högbom and Asp share this path; only the labels below name the backend.
    backend_label = "Asp" if deconvolver == "asp" else "Högbom"

    # ------------------------------------------------------------------
    # Build a temporary cube-like image dataset.
    #
    # The existing Högbom and Asp backends expect
    #
    #     time x frequency x polarization x l x m
    #
    # whereas the continuum products use Taylor dimensions.
    # ------------------------------------------------------------------

    frequency_coord = _continuum_frequency_coord(img_xds)

    hogbom_xds = xr.Dataset(attrs=copy.deepcopy(img_xds.attrs))

    # Preserve coordinates that do not depend on a Taylor-order dimension.
    for coord_name, coord in img_xds.coords.items():
        if (
            "taylor_term" not in coord.dims
            and "psf_taylor_order" not in coord.dims
            and coord_name != "frequency"
        ):
            hogbom_xds = hogbom_xds.assign_coords({coord_name: coord.copy(deep=False)})

    hogbom_xds = hogbom_xds.assign_coords(frequency=("frequency", frequency_coord))

    # Copy Taylor-dependent variables into the temporary cube layout.
    max_sidelobe_name = "MAX_SIDELOBE_POINT_SPREAD_FUNCTION"

    for variable_name, data_array in img_xds.data_vars.items():
        if variable_name == max_sidelobe_name:
            if data_array.dims == ("time", "polarization"):
                hogbom_xds[variable_name] = xr.DataArray(
                    data_array.values[:, np.newaxis, :],
                    dims=(
                        "time",
                        "frequency",
                        "polarization",
                    ),
                    coords={
                        "time": data_array.coords["time"],
                        "frequency": frequency_coord,
                        "polarization": data_array.coords["polarization"],
                    },
                    attrs=data_array.attrs.copy(),
                )

            elif "psf_taylor_order" in data_array.dims:
                hogbom_xds[variable_name] = _continuum_plane_to_frequency(
                    img_xds, data_array, "psf_taylor_order"
                )

            elif "frequency" in data_array.dims:
                hogbom_xds[variable_name] = data_array.isel(
                    frequency=slice(0, 1)
                ).assign_coords(frequency=frequency_coord)

            else:
                raise ValueError(
                    f"{variable_name} has unsupported dimensions {data_array.dims}."
                )

        elif "taylor_term" in data_array.dims:
            hogbom_xds[variable_name] = _continuum_plane_to_frequency(
                img_xds, data_array, "taylor_term"
            )

        elif "psf_taylor_order" in data_array.dims:
            hogbom_xds[variable_name] = _continuum_plane_to_frequency(
                img_xds, data_array, "psf_taylor_order"
            )

        elif "frequency" in data_array.dims:
            # Primary beam and similar products may retain a frequency
            # dimension. Högbom only needs one plane here.
            if data_array.sizes["frequency"] == 1:
                hogbom_xds[variable_name] = data_array.assign_coords(
                    frequency=frequency_coord
                )
            else:
                hogbom_xds[variable_name] = data_array.isel(
                    frequency=0, drop=False
                ).assign_coords(frequency=frequency_coord)

        else:
            hogbom_xds[variable_name] = data_array.copy(deep=False)

    # The components are added to Taylor term zero of the model in place, as
    # in the cube, or to zeros when there is no model; it is copied back below.
    if "SKY_MODEL" not in hogbom_xds:
        hogbom_xds["SKY_MODEL"] = xr.zeros_like(hogbom_xds["SKY_RESIDUAL"])

    # Clean the support of the stop test, as the C-contiguous bool mask
    # Högbom's C++ binding requires.
    support = _continuum_clean_support(
        img_xds,
        image_data_group_in_name,
        residual.isel(taylor_term=0, drop=True),
        cube_deconvolve_params,
    )
    if support is not None:
        hogbom_data_group = hogbom_xds.attrs["data_groups"][image_data_group_in_name]
        hogbom_mask_name = hogbom_data_group.setdefault("mask", "MASK")
        hogbom_xds[hogbom_mask_name] = (
            ("time", "frequency", "polarization", "l", "m"),
            support[:, np.newaxis],
        )

    # Register the temporary model through the data-group interface expected by
    # deconvolve() and starting_statistics().
    _, hogbom_model_group = create_data_groups_in_and_out(
        hogbom_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified={"sky": "SKY_MODEL"},
        overwrite=True,
    )
    modify_data_groups_xds(
        hogbom_xds,
        data_group_out_name=image_data_group_out_name,
        data_group_out=hogbom_model_group,
        description=f"Temporary single-plane {backend_label} continuum model.",
    )
    model_name = hogbom_model_group["sky"]

    T_make_hogbom_view = time.time() - start

    # Högbom and Asp operate on real arrays and support both image precisions.
    # Match the residual precision throughout and avoid copying arrays already
    # in the required real dtype.
    float_dtype = hogbom_xds[residual_name].real.dtype
    hogbom_xds[residual_name] = hogbom_xds[residual_name].real.astype(
        float_dtype, copy=False
    )
    psf = hogbom_xds[psf_name].real
    hogbom_xds[psf_name] = psf.copy(
        data=np.ascontiguousarray(psf.values, dtype=float_dtype)
    )
    hogbom_xds[model_name] = hogbom_xds[model_name].real.astype(float_dtype, copy=False)

    # ------------------------------------------------------------------
    # Run the existing single-frequency cube model-update backend
    # (Högbom or Asp).
    # ------------------------------------------------------------------
    start = time.time()

    from astroviper.processing_functions.imaging.model_update import (
        model_update_cube_single_field,
    )

    deconvolve_dict, hogbom_return_df = model_update_cube_single_field(
        hogbom_xds,
        deconvolver,
        cube_deconvolve_params,
        model_exists=not is_first_cycle,
        processing_function_threads=processing_function_threads,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        kernels=kernels,
        input_checked=True,
    )

    T_hogbom = time.time() - start

    # ------------------------------------------------------------------
    # Copy the cube model back into Taylor term zero.
    # ------------------------------------------------------------------
    start = time.time()

    if "SKY_MODEL" not in hogbom_xds:
        raise RuntimeError(
            f"The {backend_label} model-update backend did not produce SKY_MODEL."
        )

    model_zero = hogbom_xds["SKY_MODEL"].isel(
        frequency=0,
        drop=True,
    )

    if "SKY_MODEL" not in img_xds:
        # Create all model Taylor terms, initialized to zero.
        img_xds["SKY_MODEL"] = xr.zeros_like(residual)

    # Use positional assignment because the Taylor coordinate need not
    # literally contain the value zero.
    img_xds["SKY_MODEL"].data[:, 0, ...] = model_zero.data
    if write_back_deconvolver_residual:
        img_xds[residual_name].data[:, 0, ...] = (
            hogbom_xds[residual_name].isel(frequency=0, drop=True).data
        )

    _, continuum_model_group = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified={"sky": "SKY_MODEL"},
        overwrite=True,
    )
    modify_data_groups_xds(
        img_xds,
        data_group_out_name=image_data_group_out_name,
        data_group_out=continuum_model_group,
        description=f"Continuum model updated by {backend_label} CLEAN.",
    )

    T_copy_model = time.time() - start

    return_df = pd.DataFrame(
        {
            "T_make_hogbom_view": [T_make_hogbom_view],
            "T_hogbom": [T_hogbom],
            "T_copy_model": [T_copy_model],
            "T_model_update_cycle": [T_make_hogbom_view + T_hogbom + T_copy_model],
        }
    )

    if hogbom_return_df is not None:
        hogbom_return_df = hogbom_return_df.reset_index(drop=True)
        return_df = pd.concat(
            [return_df, hogbom_return_df],
            axis=1,
        )

    return deconvolve_dict, return_df


def accumulate_continuum_model(
    model_increment_xds,
    previous_model_xds=None,
    continuum_mode="mfs",
    input_checked=False,
):
    """Create the accumulated continuum model for the next residual update.

    The model update adds its components to the model in place, so the image
    it returns holds the model, which is copied as the model state. Cycle
    acceleration replaces the step of the model update by its own step, which
    is added to the previous model: positional array addition, after
    validating dimensions and shapes.

    Parameters
    ----------
    model_increment_xds : xarray.Dataset
        Image dataset returned by the current model-update cycle, or with
        ``previous_model_xds`` the step to add to that model. It must contain
        ``SKY_MODEL``. Without ``previous_model_xds`` in MVC it must also
        contain the singleton effective ``PRIMARY_BEAM``.
    previous_model_xds : xarray.Dataset, optional
        Accumulated model returned by the preceding append node. If omitted,
        the model of ``model_increment_xds`` is copied as the model state.
    continuum_mode : {"mfs", "mvc"}, default ``"mfs"``
        Continuum execution mode. MVC retains the effective primary beam with
        the accumulated Taylor model.

    input_checked : bool, optional
        Whether an upper layer has validated this unchanged configuration.
        Direct calls default to False.

    Returns
    -------
    xarray.Dataset
        Independent, in-memory accumulated model state containing
        ``SKY_MODEL`` and, for MVC, ``PRIMARY_BEAM``.

    Raises
    ------
    TypeError
        If either supplied model object is not an xarray dataset.
    KeyError
        If a required model or MVC primary-beam variable is absent.
    ValueError
        If the mode is unsupported or the increment layout differs from the
        previous accumulated model.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    import xarray as xr

    if not isinstance(model_increment_xds, xr.Dataset):
        raise TypeError(
            "model_increment_xds must be an xarray.Dataset; received "
            f"{type(model_increment_xds).__name__}."
        )

    if "SKY_MODEL" not in model_increment_xds:
        raise KeyError("model_increment_xds does not contain 'SKY_MODEL'.")

    if previous_model_xds is None:
        model_variable_names = ["SKY_MODEL"]
        if continuum_mode == "mvc":
            model_variable_names.append("PRIMARY_BEAM")

        missing = [
            name for name in model_variable_names if name not in model_increment_xds
        ]
        if missing:
            raise KeyError(
                "The initial continuum model state is missing required "
                f"variables: {missing}."
            )

        return model_increment_xds[model_variable_names].copy(deep=True)

    if not isinstance(previous_model_xds, xr.Dataset):
        raise TypeError(
            "previous_model_xds must be an xarray.Dataset; received "
            f"{type(previous_model_xds).__name__}."
        )
    if "SKY_MODEL" not in previous_model_xds:
        raise KeyError("previous_model_xds does not contain 'SKY_MODEL'.")

    model_increment = model_increment_xds["SKY_MODEL"]
    previous_model = previous_model_xds["SKY_MODEL"]

    if model_increment.dims != previous_model.dims:
        raise ValueError(
            "The continuum model increment dimensions do not match the "
            "accumulated model: "
            f"{model_increment.dims} != {previous_model.dims}."
        )
    if model_increment.shape != previous_model.shape:
        raise ValueError(
            "The continuum model increment shape does not match the "
            "accumulated model: "
            f"{model_increment.shape} != {previous_model.shape}."
        )

    accumulated_model_xds = previous_model_xds.copy(deep=True)
    accumulated_model = accumulated_model_xds["SKY_MODEL"]
    accumulated_model.data = accumulated_model.data + model_increment.data
    accumulated_model.attrs = previous_model.attrs.copy()

    return accumulated_model_xds


###############################################################################
# Restoration and primary-beam correction
###############################################################################


def _mtmfs_principal_residual_for_restoration(residual_da, psf_da):
    """Return an MT-MFS principal-solution residual copy for restoration.

    The stored MT-MFS Taylor residuals are normal-equation right-hand sides,
    not independent sky-coefficient residual images. At the central pixel of
    the Taylor PSF stack, form the Taylor Hessian ``H`` and apply its inverse to
    every residual pixel,

    ``R_principal[:, l, m] = inv(H) @ R[:, l, m]``.

    Restoration then adds these coefficient-space residuals to the separately
    restored model coefficients. The transformation is performed on a private
    contiguous copy so the residual used for cycle control and written to the
    output remains unchanged. Pixels containing a non-finite value in any
    Taylor term are temporarily zeroed for the native solver and restored to
    NaN afterwards.
    """
    import numpy as np

    from astroviper.processing_functions.imaging.deconvolvers import mtmfs

    residual_dims = ("time", "taylor_term", "polarization", "l", "m")
    psf_dims = ("time", "psf_taylor_order", "polarization", "l", "m")
    missing_residual_dims = [
        dim for dim in residual_dims if dim not in residual_da.dims
    ]
    missing_psf_dims = [dim for dim in psf_dims if dim not in psf_da.dims]
    if missing_residual_dims:
        raise ValueError(
            "MT-MFS restoration requires residual dimensions "
            f"{residual_dims}; missing {missing_residual_dims}."
        )
    if missing_psf_dims:
        raise ValueError(
            "MT-MFS restoration requires PSF dimensions "
            f"{psf_dims}; missing {missing_psf_dims}."
        )

    residual_ordered = residual_da.transpose(*residual_dims)
    psf_ordered = psf_da.transpose(*psf_dims)
    n_taylor_terms = residual_ordered.sizes["taylor_term"]
    expected_psf_terms = 2 * n_taylor_terms - 1
    if psf_ordered.sizes["psf_taylor_order"] != expected_psf_terms:
        raise ValueError(
            "MT-MFS restoration requires 2 * n_taylor_terms - 1 PSF Taylor "
            f"orders; received {psf_ordered.sizes['psf_taylor_order']} for "
            f"n_taylor_terms={n_taylor_terms}."
        )

    principal_values = np.array(residual_ordered.values, copy=True, order="C")
    psf_values = psf_ordered.values
    for time_index in range(residual_ordered.sizes["time"]):
        for polarization_index in range(residual_ordered.sizes["polarization"]):
            psf_stack = np.ascontiguousarray(
                psf_values[time_index, :, polarization_index]
            )
            inverse_hessian = mtmfs.hessian(psf_stack)["inverse_hessian"][0]
            residual_stack = np.ascontiguousarray(
                principal_values[time_index, :, polarization_index]
            )
            finite_pixels = np.all(np.isfinite(residual_stack), axis=0)
            residual_stack[:, ~finite_pixels] = 0
            mtmfs.principal_solution(residual_stack, inverse_hessian)
            residual_stack[:, ~finite_pixels] = np.nan
            principal_values[time_index, :, polarization_index] = residual_stack

    principal = residual_ordered.copy(data=principal_values)
    return principal.transpose(*residual_da.dims)


def _restored_spectral_products(
    restored_da,
    restoration_residual_da,
    *,
    flat_noise_restored_zero_da=None,
    flat_noise_residual_zero_da=None,
):
    """Derive CASA-style alpha, alpha error, and beta image products.

    Product values use flat-sky restored Taylor coefficients and their
    corresponding corrected residuals when those are supplied. Their validity
    mask instead uses the flat-noise Taylor-zero restored image and the
    flat-noise principal Taylor-zero residual, avoiding amplification of edge
    noise by primary-beam division. Each time/polarization plane is selected
    independently using the absolute signal and residual, so negative Q, U,
    or V emission is treated symmetrically with positive emission. For MT-MFS
    the residuals are principal-solution residuals, not the stored Taylor
    right-hand sides. Invalid pixels are represented by NaN because xarray
    does not attach CASA lattice masks.

    The optional flat-noise inputs are zeroth-order four-dimensional arrays.
    Omitting them preserves the helper's standalone behavior by using the
    zeroth-order planes of ``restored_da`` and ``restoration_residual_da``.

    ``ALPHA_ERROR`` uses CASA's residual-based diagnostic,

    ``sqrt(R1**2 + alpha**2 * R0**2) / abs(I0)``.

    It is a pixel-residual measure, not a statistically calibrated one-sigma
    uncertainty. This algebraic form remains finite when ``I1`` and therefore
    ``alpha`` are zero.
    """
    import numpy as np
    import xarray as xr

    if restored_da.sizes.get("taylor_term", 0) < 2:
        return {}

    spatial_dims = tuple(dim for dim in ("l", "m") if dim in restored_da.dims)
    restored_zero = restored_da.isel(taylor_term=0, drop=True)
    restored_one = restored_da.isel(taylor_term=1, drop=True)
    residual_zero = restoration_residual_da.isel(taylor_term=0, drop=True)
    residual_one = restoration_residual_da.isel(taylor_term=1, drop=True)
    if flat_noise_restored_zero_da is None:
        flat_noise_restored_zero_da = restored_zero
    if flat_noise_residual_zero_da is None:
        flat_noise_residual_zero_da = residual_zero
    spectral_threshold = (
        abs(flat_noise_residual_zero_da).max(dim=spatial_dims, skipna=True) / 10.0
    )
    valid = (
        np.isfinite(restored_zero)
        & np.isfinite(restored_one)
        & np.isfinite(flat_noise_restored_zero_da)
        & (abs(flat_noise_restored_zero_da) > spectral_threshold)
        & (restored_zero != 0.0)
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = xr.where(valid, restored_one / restored_zero, np.nan)
        alpha_error = np.sqrt(residual_one**2 + (alpha * residual_zero) ** 2) / abs(
            restored_zero
        )
    alpha_error = xr.where(valid & np.isfinite(alpha_error), alpha_error, np.nan)

    alpha = alpha.astype(restored_da.dtype, copy=False)
    alpha_error = alpha_error.astype(restored_da.dtype, copy=False)
    alpha.attrs = {
        "type": "spectral_index",
        "units": "dimensionless",
        "description": "Spectral index alpha derived from restored tt1 / tt0.",
        "spectral_product_threshold": (
            "abs(flat-noise tt0) > peak abs flat-noise principal tt0 residual / 10"
        ),
    }
    alpha_error.attrs = {
        "type": "spectral_index_error",
        "units": "dimensionless",
        "description": (
            "CASA-style residual-based spectral-index diagnostic; not a "
            "calibrated one-sigma uncertainty."
        ),
        "spectral_product_threshold": (
            "abs(flat-noise tt0) > peak abs flat-noise principal tt0 residual / 10"
        ),
    }
    products = {"ALPHA": alpha, "ALPHA_ERROR": alpha_error}

    if restored_da.sizes["taylor_term"] >= 3:
        restored_two = restored_da.isel(taylor_term=2, drop=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            beta = restored_two / restored_zero - 0.5 * alpha * (alpha - 1.0)
        beta = xr.where(valid & np.isfinite(restored_two), beta, np.nan).astype(
            restored_da.dtype, copy=False
        )
        beta.attrs = {
            "type": "spectral_curvature",
            "units": "dimensionless",
            "description": "Spectral curvature beta derived from restored Taylor terms.",
            "spectral_product_threshold": (
                "abs(flat-noise tt0) > peak abs flat-noise principal tt0 residual / 10"
            ),
        }
        products["BETA"] = beta

    return products


def _resolve_restoration_continuum_mode(img_xds, residual_da, continuum_mode):
    """Resolve and cross-check the continuum convention used for restoration."""
    metadata_modes = {
        "residual variable": residual_da.attrs.get("continuum_mode"),
        "image dataset": img_xds.attrs.get("continuum_mode"),
        "continuum_imaging metadata": img_xds.attrs.get("continuum_imaging", {}).get(
            "continuum_mode"
        ),
    }
    metadata_modes = {
        source: mode for source, mode in metadata_modes.items() if mode is not None
    }

    allowed_modes = {"mfs", "mvc"}
    for source, mode in metadata_modes.items():
        if mode not in allowed_modes:
            raise ValueError(
                f"Invalid continuum_mode {mode!r} in {source}; expected 'mfs' or 'mvc'."
            )

    distinct_metadata_modes = set(metadata_modes.values())
    if len(distinct_metadata_modes) > 1:
        details = ", ".join(
            f"{source}={mode!r}" for source, mode in metadata_modes.items()
        )
        raise ValueError(f"Conflicting continuum_mode metadata: {details}.")

    metadata_mode = next(iter(distinct_metadata_modes), None)
    if continuum_mode is None:
        if metadata_mode is None:
            raise ValueError(
                "continuum_mode is required because the residual and image "
                "dataset contain no continuum-mode metadata."
            )
        return metadata_mode

    if continuum_mode not in allowed_modes:
        raise ValueError(
            f"continuum_mode must be 'mfs' or 'mvc'; received {continuum_mode!r}."
        )
    if metadata_mode is not None and continuum_mode != metadata_mode:
        raise ValueError(
            f"Explicit continuum_mode {continuum_mode!r} conflicts with image "
            f"metadata {metadata_mode!r}."
        )
    return continuum_mode


def install_continuum_model(img_xds, model_xds):
    """Install an independent accumulated model in a continuum image.

    This final-state operation is shared by the restoration node and the
    driver's no-restoration fast path. The deep copy keeps the returned image
    independent of the separately retained model state.
    """
    from astroviper.utils.data_group_tools import modify_data_groups_xds

    if "SKY_MODEL" not in model_xds:
        raise KeyError("model_xds does not contain 'SKY_MODEL'.")

    img_xds = img_xds.drop_vars("SKY_MODEL", errors="ignore")
    img_xds["SKY_MODEL"] = model_xds["SKY_MODEL"].copy(deep=True)
    modify_data_groups_xds(
        img_xds,
        data_group_out_name="model",
        data_group_out={"sky": "SKY_MODEL"},
        description="Accumulated continuum model installed in the final image.",
    )
    return img_xds


@shares_param_docs
def restore_continuum_image(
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
    continuum_mode=None,
    input_checked=False,
):
    """Restore the continuum image.

    Taylor planes are passed directly to the same array-level restoration core
    used by cube imaging. No temporary frequency cube is constructed. The
    caller may request the apparent restored stack, the intrinsic
    primary-beam-corrected stack, or both. These are stored as
    ``SKY_RESTORED_FLAT_NOISE`` and ``SKY_RESTORED_FLAT_SKY``, respectively.

    Every Taylor coefficient is restored independently with the same fitted
    clean beam. MFS first divides the apparent model and residual Taylor
    polynomials by ``PRIMARY_BEAM_TAYLOR``; MVC retains its common-primary-beam
    correction. Spectral-product values use the primary-beam-corrected Taylor
    stack whenever it is calculated, because that stack represents the
    inferred on-sky emission; their validity mask remains in the flat-noise
    convention so primary-beam-amplified edge noise cannot set its threshold.
    Invalid pixels are represented by NaN rather than a CASA lattice mask.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image dataset containing the residual image, sky model,
        point-spread function, and fitted restoring-beam parameters.

    image_data_group_in_residual_name : str, optional
        Name of the residual image data group.

    image_data_group_in_model_name : str, optional
        Name of the sky-model data group.

    image_data_group_out_restore_name : str, optional
        Name under which the restored image is registered.

    processing_function_threads : int, optional
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels.

    primary_beam_limit : float, optional
        Primary-beam cutoff below which the corrected image is blanked.

    primary_beam_key : str, optional
        Role key of the primary beam in the residual data group.

    deconvolver : {"hogbom", "asp", "mtmfs"}, optional
        Deconvolver that produced the model. MT-MFS restoration applies the
        Taylor Hessian's principal solution to a private copy of every residual
        Taylor term before restoration. The stored residual remains unchanged.

    restoration_output : {"apparent", "primary_beam_corrected", "both"}, default "apparent"
        Restored products to compute: ``"apparent"``, ``"primary_beam_corrected"``,
        or ``"both"``. Cube outputs are ``SKY_RESTORED`` and
        ``SKY_RESTORED_PRIMARY_BEAM_CORRECTED``; continuum outputs are
        ``SKY_RESTORED_FLAT_NOISE`` and ``SKY_RESTORED_FLAT_SKY``.
        Cube corrects the model and residual by the channel power primary beam
        before convolution. MFS divides their Taylor polynomials; MVC divides
        by its common power primary beam. Corrected pixels below
        ``primary_beam_limit`` are blanked with NaN. Imaging workflows use this
        selector only when ``restore=True``.

    restoring_beam : list of float, optional
        ``None`` restores each plane with its own PSF fit [CASA ``tclean``
        ``restoringbeam=''``]. ``[major, minor, pa]`` (FWHM and position angle
        in radians, as ``BEAM_FIT_PARAMS``; ``major >= minor > 0``,
        ``|pa| <= pi``) restores every plane to that beam as ``tclean`` does
        since CASA 5.6 (CAS-12148): the model is convolved with the unit-peak
        target beam, and the residual with the Gaussian that takes the plane's
        PSF beam to the target, times the ratio of the beam areas, so it is in
        Jy per target beam. ``SKY_RESIDUAL`` is unchanged. A plane whose PSF
        beam the target does not contain, or that has no PSF fit, keeps its
        residual unconvolved and unscaled, as ``tclean`` does, and is named in a
        warning. The continuum imager refuses a target that does not contain its
        PSF beam, and any target when its PSF fit failed, right after that fit
        in its first imaging cycle: the residual update has run, but no model
        update. With primary-beam correction a restore cutoff below 1e-3 is
        refused (``primary_beam_limit``; in cube imaging that of
        ``cycle_control_params``, where 0 restores at 0.2): in the transform to
        the target, the float32 rounding of the residual divided by the primary
        beam, large near its nulls, would spread over the corrected image. The
        beam is recorded as ``BEAM_FIT_PARAMS_SKY_RESTORED``. For
        ``tclean``'s ``restoringbeam='common'``, see
        :func:`~astroviper.processing_functions.image_analysis.common_beam.common_beam`.

    continuum_mode : {"mfs", "mvc"} or None, optional
        Continuum construction convention. When omitted, infer it from the
        residual or image metadata. An explicit value must agree with any
        stored metadata. MFS corrects the Taylor polynomial as a whole; MVC
        divides each coefficient by its already-constructed common primary
        beam.

    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.

    Returns
    -------
    img_xds : xarray.Dataset
        Continuum dataset with the requested restored Taylor product or
        products. For at least two Taylor terms it also contains ``ALPHA`` and
        ``ALPHA_ERROR``; for at least three terms it additionally contains
        ``BETA``. It also holds ``BEAM_FIT_PARAMS_SKY_RESTORED`` (role
        ``beam_fit_params_sky``), the beam the restore applied: the target, or
        without one the Taylor-zero PSF beam of the first polarization
        (Stokes I), in every polarization. Without a target a plane without a
        fit holds the beam ``tclean`` gives it, the first beam of largest area
        of the planes with a fit, or a circle of 1e-6 arcsec when no plane has
        one.

    timing_df : pandas.DataFrame
        Timing information returned by the shared restoration core.

    Notes
    -----
    Primary-beam correction is not a post-restoration division: the apparent
    model and residual coefficients are corrected before clean-beam
    convolution. When corrected Taylor images are available, ``ALPHA`` and
    ``BETA`` are therefore formed from those images, and ``ALPHA_ERROR`` uses
    the corresponding corrected residual coefficients. ``ALPHA_ERROR`` is a
    CASA-style pixel-residual diagnostic, not a statistically calibrated
    one-sigma uncertainty. Validity is determined per time/polarization plane
    from the absolute flat-noise Taylor-zero image and one tenth of the peak
    absolute flat-noise principal Taylor-zero residual.

    With ``restoring_beam`` every Taylor term takes the Taylor-zero correction
    of its residual, as CASA restores every term with the Taylor-zero beam. For
    MFS with primary-beam correction it acts on the Taylor-divided residual
    terms, zero outside the cutoff, after the division,
    ``TaylorDivide(M) * B_T + TaylorDivide(R) * K``: the residual is divided
    before it is convolved, as the model is. ``ALPHA_ERROR`` and the validity
    threshold keep the unconvolved residuals, as CASA's ``calculateAlphaBeta``
    does."""

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_driver_workflow,
        )
        from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
            check_deconvolver,
        )

        check_deconvolver(deconvolver, mode=CONTINUUM_SINGLE_FIELD)
        check_driver_workflow(
            {**locals(), "restore": True}, mode=CONTINUUM_SINGLE_FIELD
        )
        if restoring_beam is not None:
            from astroviper.processing_functions.imaging.config_check._predicates import (
                check_restoring_beam_within_image,
            )

            check_restoring_beam_within_image(
                restoring_beam,
                [img_xds.sizes["l"], img_xds.sizes["m"]],
                [
                    img_xds.l.values[1] - img_xds.l.values[0],
                    img_xds.m.values[1] - img_xds.m.values[0],
                ],
            )

    import numpy as np
    import pandas as pd

    from astroviper.processing_functions.imaging.restore import (
        NO_FIT_BEAM,
        _divide_taylor_polynomials,
        _restore_image_arrays,
        _restored_beam_variable,
        fill_planes_without_fit,
        resolve_restoration_product,
    )
    from astroviper.utils.data_group_tools import (
        create_data_groups_in_and_out,
        modify_data_groups_xds,
    )

    # ------------------------------------------------------------------
    # Resolve the residual and model variables using the shared role contract.
    # Taylor-axis checks and cube-view construction remain local to continuum.
    # ------------------------------------------------------------------
    residual_name = resolve_restoration_product(
        img_xds, image_data_group_in_residual_name, "sky"
    )
    model_name = resolve_restoration_product(
        img_xds, image_data_group_in_model_name, "sky"
    )

    residual_da = img_xds[residual_name]
    model_da = img_xds[model_name]

    for variable_name, data_array in (
        (residual_name, residual_da),
        (model_name, model_da),
    ):
        if "taylor_term" not in data_array.dims:
            raise ValueError(
                f"{variable_name!r} must contain a 'taylor_term' "
                f"dimension. Found {data_array.dims}."
            )

        if data_array.sizes["taylor_term"] < 1:
            raise ValueError(f"{variable_name!r} contains no Taylor terms.")

    continuum_mode = _resolve_restoration_continuum_mode(
        img_xds,
        residual_da,
        continuum_mode,
    )

    # ------------------------------------------------------------------
    # Resolve the PSF.
    # ------------------------------------------------------------------
    psf_name = resolve_restoration_product(
        img_xds,
        image_data_group_in_residual_name,
        "point_spread_function",
        fallback="POINT_SPREAD_FUNCTION",
    )

    psf_da = img_xds[psf_name]
    for plane_dimension in ("psf_taylor_order", "taylor_term", "frequency"):
        if plane_dimension in psf_da.dims and psf_da.sizes[plane_dimension] < 1:
            raise ValueError(
                f"PSF variable {psf_name!r} contains no Taylor-order planes."
            )

    restoration_residual_da = residual_da
    if deconvolver == "mtmfs":
        restoration_residual_da = _mtmfs_principal_residual_for_restoration(
            residual_da, psf_da
        )

    # ------------------------------------------------------------------
    # Resolve the fitted restoring beam.
    # ------------------------------------------------------------------
    beam_fit_key = "beam_fit_params_point_spread_function"
    beam_name = resolve_restoration_product(
        img_xds,
        image_data_group_in_residual_name,
        beam_fit_key,
        fallback="BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
    )

    beam_da = img_xds[beam_name]

    needs_primary_beam = restoration_output in {"primary_beam_corrected", "both"}

    image_dims = ("time", "taylor_term", "polarization", "l", "m")
    for variable_name, data_array in (
        (residual_name, restoration_residual_da),
        (model_name, model_da),
    ):
        missing_dims = [dim for dim in image_dims if dim not in data_array.dims]
        if missing_dims:
            raise ValueError(
                f"{variable_name!r} is missing restoration dimensions {missing_dims}."
            )
    residual_ordered = restoration_residual_da.transpose(*image_dims)
    model_ordered = model_da.transpose(*image_dims)
    taylor_coord = residual_ordered.taylor_term

    def _repeat_for_taylor(data_array):
        """Repeat one continuum plane across the Taylor coordinate."""
        axis = data_array.dims.index("time") + 1 if "time" in data_array.dims else 0
        return data_array.expand_dims(
            taylor_term=taylor_coord.values,
            axis=axis,
        )

    beam_plane = beam_da
    for plane_dimension in ("frequency", "taylor_term", "psf_taylor_order"):
        if plane_dimension in beam_plane.dims:
            beam_plane = beam_plane.isel({plane_dimension: 0}, drop=True)
    beam_taylor = _repeat_for_taylor(beam_plane)
    expected_beam_dims = ("time", "taylor_term", "polarization", "beam_params")
    missing_beam_dims = [
        dim for dim in expected_beam_dims if dim not in beam_taylor.dims
    ]
    if missing_beam_dims:
        raise ValueError(
            f"Beam variable {beam_name!r} cannot be converted to dimensions "
            f"{expected_beam_dims}. Missing dimensions: {missing_beam_dims}."
        )
    beam_taylor = beam_taylor.transpose(*expected_beam_dims)

    common_primary_beam_taylor = None
    mfs_primary_beam_taylor = None
    intrinsic_model_da = None
    intrinsic_residual_da = None
    if needs_primary_beam:
        if continuum_mode == "mfs":
            primary_beam_taylor_name = resolve_restoration_product(
                img_xds,
                image_data_group_in_residual_name,
                "primary_beam_taylor",
                fallback="PRIMARY_BEAM_TAYLOR",
            )
            mfs_primary_beam_taylor = img_xds[primary_beam_taylor_name].transpose(
                *image_dims
            )
            intrinsic_model_da = _divide_taylor_polynomials(
                model_ordered,
                mfs_primary_beam_taylor,
                primary_beam_limit,
                outside_value=0.0,
            )
            intrinsic_residual_da = _divide_taylor_polynomials(
                residual_ordered,
                mfs_primary_beam_taylor,
                primary_beam_limit,
            )
        else:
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
            common_primary_beam_taylor = _repeat_for_taylor(
                primary_beam_plane
            ).transpose(*image_dims)

    pixel_size = abs(float(img_xds.l.values[1] - img_xds.l.values[0]))

    def _require_backend_product(backend_products, product_name):
        if product_name not in backend_products:
            raise RuntimeError(
                f"The shared restoration backend did not create {product_name!r}."
            )
        return backend_products[product_name]

    if continuum_mode == "mfs" and needs_primary_beam:
        products = {}
        array_timing = {"apparent": 0.0, "primary_beam_corrected": 0.0}
        if restoration_output in {"apparent", "both"}:
            apparent_products, apparent_timing = _restore_image_arrays(
                residual_ordered.values,
                model_ordered.values,
                beam_taylor.values,
                pixel_size,
                processing_function_threads=processing_function_threads,
                output="apparent",
                restoring_beam=restoring_beam,
            )
            products["apparent"] = _require_backend_product(
                apparent_products,
                "apparent",
            )
            array_timing["apparent"] = apparent_timing["apparent"]

        # With a target the divided residual terms, NaN outside the cutoff, are
        # convolved after the division, as the divided model terms are.
        corrected_products, corrected_timing = _restore_image_arrays(
            intrinsic_residual_da.values,
            intrinsic_model_da.values,
            beam_taylor.values,
            pixel_size,
            processing_function_threads=processing_function_threads,
            output="apparent",
            restoring_beam=restoring_beam,
        )
        products["primary_beam_corrected"] = _require_backend_product(
            corrected_products,
            "apparent",
        )
        array_timing["primary_beam_corrected"] = corrected_timing["apparent"]
    else:
        products, array_timing = _restore_image_arrays(
            residual_ordered.values,
            model_ordered.values,
            beam_taylor.values,
            pixel_size,
            processing_function_threads=processing_function_threads,
            primary_beam=(
                common_primary_beam_taylor.values
                if common_primary_beam_taylor is not None
                else None
            ),
            primary_beam_limit=primary_beam_limit,
            output=restoration_output,
            restoring_beam=restoring_beam,
        )
        for required_product in (
            {"apparent"} if restoration_output in {"apparent", "both"} else set()
        ) | (
            {"primary_beam_corrected"}
            if restoration_output in {"primary_beam_corrected", "both"}
            else set()
        ):
            _require_backend_product(products, required_product)

    apparent_name = "SKY_RESTORED_FLAT_NOISE"
    corrected_name = "SKY_RESTORED_FLAT_SKY"
    sky_name = (
        corrected_name
        if restoration_output == "primary_beam_corrected"
        else apparent_name
    )
    _, continuum_restored_group = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_residual_name,
        data_group_out_name=image_data_group_out_restore_name,
        data_group_out_modified={"sky": sky_name},
        overwrite=True,
    )
    if restoring_beam is None:
        # The restore applies the plane zero beam of the first polarization to
        # every Taylor term and polarization.
        restored_beams = fill_planes_without_fit(
            beam_da.isel(
                {
                    dim: [0]
                    for dim in (
                        "frequency",
                        "taylor_term",
                        "psf_taylor_order",
                        "polarization",
                    )
                    if dim in beam_da.dims
                }
            ).values,
            NO_FIT_BEAM,
        )
    else:
        restored_beams = restoring_beam
    img_xds["BEAM_FIT_PARAMS_SKY_RESTORED"] = _restored_beam_variable(
        beam_da, restored_beams
    )
    continuum_restored_group["beam_fit_params_sky"] = "BEAM_FIT_PARAMS_SKY_RESTORED"

    apparent_da = None
    if "apparent" in products:
        apparent_da = residual_ordered.copy(data=products["apparent"]).transpose(
            *residual_da.dims
        )
        img_xds[apparent_name] = apparent_da

    corrected_da = None
    if "primary_beam_corrected" in products:
        corrected_da = residual_ordered.copy(
            data=products["primary_beam_corrected"]
        ).transpose(*residual_da.dims)
        img_xds[corrected_name] = corrected_da
        if restoration_output == "both":
            continuum_restored_group["sky_flat_sky"] = corrected_name

    spectral_restored_da = apparent_da
    spectral_residual_da = restoration_residual_da
    if corrected_da is not None:
        # The corrected Taylor stack is the best estimate of the intrinsic sky.
        spectral_restored_da = corrected_da
        if continuum_mode == "mfs":
            spectral_residual_da = intrinsic_residual_da.transpose(
                *restoration_residual_da.dims
            )
        else:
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

    flat_noise_residual_zero_da = restoration_residual_da.isel(taylor_term=0, drop=True)
    flat_noise_restored_zero_da = None
    if spectral_restored_da is not None:
        if apparent_da is not None:
            flat_noise_restored_zero_da = apparent_da.isel(taylor_term=0, drop=True)
        elif corrected_da is not None:
            correction_beam_zero = (
                mfs_primary_beam_taylor
                if continuum_mode == "mfs"
                else common_primary_beam_taylor
            ).isel(taylor_term=0, drop=True)
            # Corrected-only output deliberately avoids constructing another
            # full restored Taylor stack; only its tt0 flat-noise proxy is
            # needed for the spectral-product validity mask.
            flat_noise_restored_zero_da = (
                corrected_da.isel(taylor_term=0, drop=True) * correction_beam_zero
            )
    spectral_products = (
        _restored_spectral_products(
            spectral_restored_da,
            spectral_residual_da,
            flat_noise_restored_zero_da=flat_noise_restored_zero_da,
            flat_noise_residual_zero_da=flat_noise_residual_zero_da,
        )
        if spectral_restored_da is not None
        else {}
    )
    for product_name, product in spectral_products.items():
        img_xds[product_name] = product
    if "ALPHA" in spectral_products:
        continuum_restored_group["alpha"] = "ALPHA"
        continuum_restored_group["alpha_error"] = "ALPHA_ERROR"
    if "BETA" in spectral_products:
        continuum_restored_group["beta"] = "BETA"

    description = (
        "Continuum Taylor images restored with the shared clean-beam and "
        "primary-beam implementation."
    )
    if restoring_beam is not None:
        description += f" Restored to the beam {list(map(float, restoring_beam))} rad."
    modify_data_groups_xds(
        img_xds,
        data_group_out_name=image_data_group_out_restore_name,
        data_group_out=continuum_restored_group,
        description=description,
    )
    timing = {"T_restore": [float(array_timing["apparent"])]}
    if needs_primary_beam:
        timing["T_correct_sky_by_primary_beam"] = [
            float(array_timing["primary_beam_corrected"])
        ]
    return img_xds, pd.DataFrame(timing)
