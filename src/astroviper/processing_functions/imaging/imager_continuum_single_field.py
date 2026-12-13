from astroviper.processing_functions.imaging.imager_base import Imager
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


def continuum_frequency_coord(img_xds):
    """Return the canonical singleton frequency coordinate for Taylor products.

    The frequency is the ``reference_frequency`` of the ``continuum_imaging``
    attribute of ``img_xds``; without it, the ``reference_frequency`` attribute
    of ``img_xds``; without that, the first value of its ``frequency``
    coordinate when that dimension is not empty; otherwise 0.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image dataset.

    Returns
    -------
    numpy.ndarray
        The frequency as a float64 array of shape ``(1,)``.
    """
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


def continuum_plane_to_frequency(img_xds, data_array, plane_dimension):
    """Project plane zero of a Taylor axis onto one canonical frequency plane.

    Plane 0 of ``plane_dimension`` is selected and that dimension dropped. A
    remaining ``frequency`` dimension, of length 1, takes the frequency of
    :func:`continuum_frequency_coord` as its coordinate; without one, a
    ``frequency`` dimension with that coordinate is inserted after ``time``, or
    first when there is no ``time`` dimension.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image dataset that gives the frequency.
    data_array : xarray.DataArray
        Product with the dimension ``plane_dimension``.
    plane_dimension : str
        Dimension of ``data_array`` whose plane 0 is kept, such as
        ``"taylor_term"``, ``"psf_taylor_order"`` or ``"frequency"``.

    Returns
    -------
    xarray.DataArray
        Plane 0 of ``data_array`` on one ``frequency`` plane.
    """
    frequency_coord = continuum_frequency_coord(img_xds)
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
    gridder="anti_alias",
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

    from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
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
        gridder=gridder,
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

    cube_psf_da = continuum_plane_to_frequency(img_xds, psf_da, "psf_taylor_order")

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


@shares_param_docs
def fit_primary_beam_taylor(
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

    Parameters
    ----------
    contributions : xarray.Dataset
        Globally reduced contributions holding the variables ``numerator_name``
        and ``moments_name``.
    numerator_name : str
        Variable of the weighted primary-beam projections, the right-hand
        sides, with the dimensions ``time``, ``taylor_term``, ``polarization``,
        ``l`` and ``m``.
    moments_name : str
        Variable of the spectral weight moments, the entries of the Hankel
        normal matrix, with the dimensions ``time``, ``psf_taylor_order`` and
        ``polarization`` and ``2 * nterms - 1`` orders for the ``nterms``
        Taylor terms of the numerator.
    continuum_mode : str
        ``"mfs"`` or ``"mvc"``, the continuum mode of the contributions; it
        names the fit in the error messages and in the ``description`` and
        ``continuum_mode`` attributes of the result.
    primary_beam_limit : float
        Pixels whose fitted zeroth-order coefficient is below this value are
        NaN in every Taylor term. Stored as the ``primary_beam_limit``
        attribute of the result.
    usage : str
        Stored as the ``usage`` attribute of the result.

    Returns
    -------
    xarray.DataArray
        ``PRIMARY_BEAM_TAYLOR``, the fitted coefficients in the ``x`` basis,
        with the dimensions ``(time, taylor_term, polarization, l, m)`` and the
        coordinates and dtype of the numerator, and the attributes
        ``description``, ``type``, ``method``, ``continuum_mode``,
        ``reference_frequency``, ``n_taylor_terms``, ``primary_beam_limit`` and
        ``usage``.

    Raises
    ------
    KeyError
        If ``contributions`` lacks ``numerator_name`` or ``moments_name``.
    ValueError
        If the moments do not have ``2 * nterms - 1`` orders, or, for a time and
        polarization, the zeroth or second moment (``nterms > 1``) or the
        frequency scale is not finite and positive, the scaled normal equations
        are not finite, rank deficient or cannot be solved, or a fitted
        coefficient is not finite.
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


###############################################################################
# Residual updates and observed-grid caching
###############################################################################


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
    gridder="anti_alias",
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

    import pandas as pd

    from astroviper.processing_functions.imaging.config_check import (
        CONTINUUM_SINGLE_FIELD,
    )
    from astroviper.processing_functions.imaging.imager_registry import (
        IMAGERS,
        imager_name,
    )
    from astroviper.processing_functions.imaging.residual_update.residual_update import (
        residual_update_grid_continuum_single_field,
    )
    from astroviper.processing_functions.imaging.utils import accumulate_timing

    imager = IMAGERS[imager_name(CONTINUUM_SINGLE_FIELD, continuum_mode)]

    if image_data_variables_keep is None:
        image_data_variables_keep = []

    timing = {
        "T_prep": 0.0,
        "T_residual_update": 0.0,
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
            gridder=gridder,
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

    img_xds, residual_return_df = residual_update_grid_continuum_single_field(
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
        gridder=gridder,
    )

    timing["T_residual_update"] = time.time() - start
    accumulate_timing(timing, residual_return_df)

    # MVC channels are exclusively owned by this map task. Normalize and
    # inverse-transform them here so the distributed reducer carries cropped
    # image cubes rather than padded UV grids. The normalization arrays remain
    # in the dataset because the global Taylor conversion reuses them as
    # spectral weights.
    timing["T_local_ifft"] = 0.0

    img_xds, timing["T_local_ifft"] = imager.prepare_combine(
        img_xds,
        image_params,
        primary_beam_xds=primary_beam_xds,
        single_precision_image=single_precision_image,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        visibility_memory_mode=visibility_memory_mode,
        is_first_cycle=is_first_cycle,
        primary_beam_limit=primary_beam_limit,
        mvc_model_update_approximation=mvc_model_update_approximation,
        gridding_kernel_params=gridding_kernel_params,
        kernels=kernels,
    )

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


@shares_param_docs
def continuum_clean_support(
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
    fft_backend="scipy",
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
    image_data_group_in_name : str, optional
        Data group of the residual. Default ``"residual"``.
    image_data_group_out_name : str, optional
        Data group that gets the mask. Default ``"residual"``.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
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
        from astroviper.processing_functions.imaging.config_check._common import (
            check_fft_backend,
        )
        from astroviper.processing_functions.imaging.config_check._predicates import (
            check_auto_mask_params,
            check_primary_beam_limit,
        )

        check_auto_mask_params(auto_mask_params)
        check_primary_beam_limit(primary_beam_limit)
        check_fft_backend(fft_backend)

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
    frequency = continuum_frequency_coord(img_xds)
    beam_role = "beam_fit_params_point_spread_function"
    sidelobe_role = "max_sidelobe_point_spread_function"
    cube_group = {
        "sky": "SKY_RESIDUAL",
        beam_role: group[beam_role],
        sidelobe_role: group[sidelobe_role],
    }
    cube_xds = xr.Dataset(
        {
            "SKY_RESIDUAL": continuum_plane_to_frequency(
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
        cube_xds[primary_beam_name] = continuum_plane_to_frequency(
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
        fft_backend=fft_backend,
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
    """Present Taylor-zero residual statistics as one plane to cycle control.

    Continuum Högbom updates only Taylor term zero. Its fitted sidelobe has
    dimensions (time, polarization), whereas shared cycle control expects
    (time, frequency, polarization). Build a temporary view with one frequency
    plane, broadcasting masks and sidelobes by dimension name. Peaks are
    measured on finite pixels of the support every model update cleans
    (:func:`continuum_clean_support`). No counters or history entries are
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
    dict
        One synthetic frequency plane of residual statistics for shared
        cycle control.
    """
    import numpy as np
    import xarray as xr

    from astroviper.processing_functions.image_analysis import (
        image_statistics as imgstats,
    )
    from astroviper.processing_functions.imaging.utils import (
        ITERATION_HISTORY_FIELDS,
        add_to_imaging_dict,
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
    support = continuum_clean_support(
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
    statistics = {}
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
            add_to_imaging_dict(
                statistics,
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
# Model-update backends
# -----------------------------------------------------------------------------


@shares_param_docs
def model_update_native_mtmfs(
    img_xds,
    deconvolve_params,
    residual_name,
    psf_name,
    max_sidelobe_name,
    image_data_group_in_name,
    image_data_group_out_name,
    processing_function_threads=1,
    *,
    input_checked=False,
):
    """Run MT-MFS on products validated by ``model_update_mtmfs_single_field``.

    It implements
    :meth:`~astroviper.processing_functions.imaging.model_update.deconvolvers.mtmfs.deconvolver_mtmfs.DeconvolverMtmfs.deconvolve`.
    Product and control validation precede dispatch; writable buffers and native
    memory layouts are handled here. The C++ MT-MFS kernel cleans the residual
    Taylor terms of each time and polarization in place and adds the components
    to the model.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image dataset with the residual, PSF and largest-sidelobe
        variables and the scales
        ``attrs["input_validation"]["model_products"]["effective_scales"]``.
        The residual is updated in place, in writable storage installed first
        when its own is read-only. ``SKY_MODEL`` (zeros without one) receives
        the components.
    deconvolve_params : dict
        Iteration controls (``gain``, ``max_iter``, ``max_iter_per_cycle``,
        ``threshold``, ``max_iter_divergence``, ``small_scale_bias``,
        ``mask_threshold``, ``record_iteration_history`` and
        ``primary_beam_limit``) and the per-plane limits
        ``threshold_per_cycle`` and ``max_iter_per_cycle_updated``, scalars or
        ``(time, 1, polarization)`` arrays. Without a per-plane limit,
        ``threshold`` (0 when None) and ``min(max_iter_per_cycle, max_iter)``
        (``max_iter`` when ``max_iter_per_cycle`` is None or negative) apply.
    residual_name : str
        Variable of the residual Taylor stack.
    psf_name : str
        Variable of the PSF Taylor-order stack.
    max_sidelobe_name : str
        Variable of the largest PSF sidelobe.
    image_data_group_in_name : str
        Residual data group whose ``mask`` or ``primary_beam`` role gives the
        clean support (:func:`continuum_clean_support`); without either, the
        support is every non-NaN pixel of Taylor term zero.
    image_data_group_out_name : str
        Data group set to ``{"sky": "SKY_MODEL"}``.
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
    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.

    Returns
    -------
    imaging_dict : dict
        The record of the model update, keyed by ``Key(time, pol, chan)``.
    timing : pandas.DataFrame
        One row: ``T_mtmfs`` and ``T_model_update_cycle``, both the elapsed
        seconds.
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
    from astroviper.processing_functions.imaging.model_update.deconvolve import (
        divergence_factors,
    )
    from astroviper.processing_functions.imaging.model_update.deconvolvers import mtmfs
    from astroviper.processing_functions.imaging.utils import (
        ITERATION_HISTORY_FIELDS,
        StopCode,
        add_to_imaging_dict,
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
    support = continuum_clean_support(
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
    _, limit = divergence_factors(gain)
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
    imaging_dict = {}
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
                processing_function_threads=processing_function_threads,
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
                "frequency": float(continuum_frequency_coord(img_xds)[0]),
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
            add_to_imaging_dict(imaging_dict, fields, time=tt, pol=pp, chan=0)

    img_xds["SKY_MODEL"] = residual_da.copy(data=model)
    img_xds.attrs.setdefault("data_groups", {})[image_data_group_out_name] = {
        "sky": "SKY_MODEL"
    }
    elapsed = time.time() - start
    return imaging_dict, pd.DataFrame(
        {"T_mtmfs": [elapsed], "T_model_update_cycle": [elapsed]}
    )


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
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
        )
        from astroviper.processing_functions.imaging.imager_registry import (
            IMAGERS,
            imager_name,
        )

        imager = IMAGERS[imager_name(CONTINUUM_SINGLE_FIELD, continuum_mode)]
        model_variable_names = list(imager.model_state_variables)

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
# Restoration
###############################################################################


def mtmfs_principal_residual_for_restoration(residual_da, psf_da):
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

    Parameters
    ----------
    residual_da : xarray.DataArray
        MT-MFS residual Taylor stack with the dimensions ``time``,
        ``taylor_term``, ``polarization``, ``l`` and ``m``, in any order. It is
        not modified.
    psf_da : xarray.DataArray
        PSF Taylor-order stack with the dimensions ``time``,
        ``psf_taylor_order``, ``polarization``, ``l`` and ``m``, in any order,
        and ``2 * n_taylor_terms - 1`` orders.

    Returns
    -------
    xarray.DataArray
        The principal-solution residual, with the dimension order,
        coordinates, attributes and dtype of ``residual_da``.

    Raises
    ------
    ValueError
        If ``residual_da`` or ``psf_da`` lacks one of its dimensions, or
        ``psf_da`` does not have ``2 * n_taylor_terms - 1`` orders.
    """
    import numpy as np

    from astroviper.processing_functions.imaging.model_update.deconvolvers import mtmfs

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


# -----------------------------------------------------------------------------
# The imager
# -----------------------------------------------------------------------------


class ImagerContinuumSingleField(Imager):
    """Single-field continuum imaging by MFS; its methods follow the contracts of :class:`Imager`."""

    name = "continuum_single_field"
    imaging_kind = "continuum"
    field_layout = "single_field"
    continuum_mode = "mfs"
    image_formation = "reduced"
    static_variables = ("PRIMARY_BEAM_REFERENCE",)
    model_state_variables = ("SKY_MODEL",)
    approximate_hessian = False

    @staticmethod
    def imaging_setup(
        ps_xdt,
        img_xds,
        image_params,
        n_taylor_terms,
        reference_frequency,
        processing_set_data_group_name,
        ps_data_group_name,
        image_data_group_out_name,
        image_data_variables_keep,
        make_primary_beam_taylor,
        gridding_kernel_params,
        processing_function_threads,
        fft_backend,
        complex_dtype,
        float_dtype,
        *,
        gridder,
        kernels: str | dict | None = None,
    ):
        """:meth:`Imager.imaging_setup`: the Taylor PSFs and the primary beam at the reference frequency."""
        import time

        import pandas as pd

        from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
            convert_primary_beam_to_reference_frequency,
            mfs_channel_imaging_weight_sums,
        )
        from astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function import (
            make_point_spread_function_continuum_single_field,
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
            ms_data_group_in_name=ps_data_group_name,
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
        return (
            img_xds,
            point_spread_function_return_df,
            T_make_point_spread_function,
            T_primary_beam,
        )

    @staticmethod
    def residual_update(
        ps_xdt,
        img_xds,
        model_uv_xds,
        image_params,
        is_first_cycle,
        model_xds,
        primary_beam_xds,
        instrument_polarization_basis,
        single_precision_image,
        processing_function_threads,
        fft_backend,
        visibility_memory_mode,
        observed_visibility_grid_xds,
        image_data_group_in_name,
        image_data_group_out_name,
        gridding_kernel_params,
        n_taylor_terms,
        reference_frequency,
        complex_dtype,
        ps_data_group_name,
        fft_padding,
        gcf_xds,
        *,
        gridder,
        kernels: str | dict | None = None,
    ):
        """:meth:`Imager.residual_update`: in a later cycle the model visibilities and the residual, then the Taylor grids."""
        import time

        from astroviper.processing_functions.imaging.residual_update.calculate_residual_visibilities import (
            residual_visibilities_to_grid,
        )
        from astroviper.processing_functions.imaging.residual_update.make_visibility_model import (
            make_visibility_model_continuum_single_field,
        )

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
        return (
            img_xds,
            T_degrid,
            T_residual_vis,
            T_grid,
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
        """:meth:`Imager.prepare_combine`: nothing to prepare; the reduction combines the Taylor grids."""
        return img_xds, 0.0

    @staticmethod
    def imaging_conclude(
        img_xds,
        image_data_group_in_residual_name,
        processing_function_threads,
        primary_beam_limit,
        primary_beam_key,
        restoration_output,
        restoring_beam,
        fft_backend,
        restoration_residual_da,
        image_dims,
        residual_ordered,
        model_ordered,
        taylor_coord,
        beam_taylor,
        pixel_size,
    ):
        """:meth:`Imager.imaging_conclude`: the Taylor terms divided by the primary-beam Taylor polynomial, then restored."""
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
        mfs_primary_beam_taylor = img_xds[primary_beam_taylor_name].transpose(
            *image_dims
        )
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
        """:meth:`Imager.combine`: the residual Taylor images of the reduced products, and in the first cycle the Taylor PSFs."""
        from astroviper.processing_functions.imaging.gridders.gridder_registry import (
            GRIDDERS,
        )
        from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
            make_gridding_kernel,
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
        """:meth:`Imager.static_products`: the primary beam at the reference frequency, and the UV sampling when kept."""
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
        """:meth:`Imager.fit_primary_beam_taylor`: with ``make_primary_beam_taylor``, the fit of the reduced MFS contributions."""
        restoration_xds = None
        if input_params.get("make_primary_beam_taylor", False):
            restoration_xds = fit_mfs_primary_beam_taylor(
                input_data["image"],
                primary_beam_limit=input_params.get("primary_beam_limit", 0.2),
            ).to_dataset()
        return restoration_xds

    @staticmethod
    def model_update(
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
        """:meth:`Imager.model_update` by :func:`~astroviper.processing_functions.imaging.model_update.model_update.model_update_mtmfs_single_field`."""
        from astroviper.processing_functions.imaging.model_update.model_update import (
            model_update_mtmfs_single_field,
        )

        return model_update_mtmfs_single_field(
            img_xds,
            deconvolver,
            deconvolve_params,
            is_first_cycle=is_first_cycle,
            processing_function_threads=processing_function_threads,
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_out_name,
            write_back_deconvolver_residual=write_back_deconvolver_residual,
            kernels=kernels,
            input_checked=input_checked,
            product_config=product_config,
            hessian_cache=hessian_cache,
        )

    @staticmethod
    def prepare_model_uv(model_xds, input_params, *, input_checked=False):
        """:meth:`Imager.prepare_model_uv` by :func:`~astroviper.processing_functions.imaging.imager_continuum_single_field.prepare_model_uv_continuum_single_field`."""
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
        """:meth:`Imager.additive_variables`: what the gridder accumulates, in the first cycle with its sampling and with ``restore`` the primary-beam fit sums."""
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
