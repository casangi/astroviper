import time

from astroviper.processing_functions.imaging.get_visibility_grid import (
    get_visibility_grid_single_field,
)
from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)
from astroviper.utils.param_docs import shares_param_docs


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
    restoring_beam=None,
):
    """Perform the once-per-chunk imaging setup before the imaging cycle loop.

    Everything here is independent of the sky model and therefore only needs to
    be computed a single time per chunk:

    * the imaging weights (calculated on the unmasked visibilities),
    * the UV-sampling grid and its inverse transform, giving the
      ``POINT_SPREAD_FUNCTION`` plus its Gaussian beam fit, and
    * the primary beam.

    The dirty image and the residual visibilities are NOT made here -- they are
    per-cycle work done by :func:`residual_update_cube_single_field`.  The image
    dataset is returned in the Stokes basis (the state the first residual update
    expects), with the residual data group created and populated with the PSF and
    primary beam.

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
        kernels.
    fft_backend : str, optional
        FFT backend used by the gridder normalization (``"pyfftw"`` or
        ``"scipy"``).
    image_data_variables_keep : list of str, optional
        Logical image-variable keys to retain on disk (e.g. ``"sky_residual"``,
        ``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``).
        The distributed cube writer does not publish UV grids; standalone
        processing functions may retain their working grids in memory.
    image_data_group_out_name : str, optional
        Image data group that the PSF, primary beam and residual image are
        registered under.  Default ``"residual"``.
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
    primary_beam_params : dict, optional
        The primary beam of the imager, the power pattern that gives the clean
        mask and the primary beam correction: ``telescope`` (``"alma"``,
        ``"aca"``, ``"ngvla"`` or ``"vla_nvss"`` for the textbook Airy disk with the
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

    restoring_beam : list of float or None, optional
        ``None`` restores each plane with its own PSF fit [CASA ``tclean``
        ``restoringbeam=''``]. ``[major, minor, pa]`` (FWHM and position angle
        in radians, as ``BEAM_FIT_PARAMS``; ``major >= minor > 0``,
        ``|pa| <= pi``) restores planes with data to that beam as ``tclean`` does
        since CASA 5.6 (CAS-12148): the model is convolved with the unit-peak
        target beam, and the residual with the Gaussian that takes the plane's
        PSF beam to the target, times the ratio of the beam areas, so it is in
        Jy per target beam. SKY_RESIDUAL records the residual at the target beam,
        preserving the public restoration identity. In a cube, planes known
        to have no usable data from their zero UV sampling normalization
        are left untransformed. For all other planes, a missing native beam
        or a target that cannot contain it raises ValueError. Imaging checks
        this immediately after the PSF fit, before any model update; standalone
        restoration checks the supplied metadata before convolution. With
        primary-beam correction a restore cutoff below 1e-3 is
        refused (``primary_beam_limit``; in cube imaging that of
        ``cycle_control_params``, where 0 restores at 0.2): in the transform to
        the target, the float32 rounding of the residual divided by the primary
        beam, large near its nulls, would spread over the corrected image. The
        beam is recorded as ``BEAM_FIT_PARAMS_SKY_RESTORED``. For
        ``tclean``'s ``restoringbeam='common'``, see
        :func:`~astroviper.processing_functions.image_analysis.common_beam.common_beam`.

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
    from astroviper.processing_functions.imaging.calculate_imaging_weights import (
        calculate_imaging_weights,
    )
    from astroviper.processing_functions.imaging.make_point_spread_function import (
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
    if restoring_beam is not None:
        from astroviper.processing_functions.imaging.restore import (
            _correcting_transforms,
            _cube_planes_without_data,
        )

        beam_name = img_xds.attrs["data_groups"][image_data_group_out_name][
            "beam_fit_params_point_spread_function"
        ]
        _correcting_transforms(
            img_xds[beam_name].values[:, :, 0],
            restoring_beam,
            abs(float(img_xds.l.values[1] - img_xds.l.values[0])),
            ("frequency in Hz", img_xds.frequency.values.tolist()),
            empty_planes=_cube_planes_without_data(img_xds, image_data_group_out_name),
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


# from memory_profiler import profile
# @profile(precision=1)
@shares_param_docs
def residual_update_cube_single_field(
    ps_xdt,
    img_xds,
    image_params,
    model_exists,
    processing_set_data_group_name="corrected",
    instrument_polarization_basis="linear",
    single_precision_image=True,
    processing_function_threads=1,
    fft_backend="pyfftw",
    image_data_variables_keep=None,
    image_data_group_in_name="model",
    image_data_group_out_name="residual",
    last_residual_update=False,
    gridding_kernel_params=None,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """Run one residual update.

    Degrids the current sky model, forms the residual visibilities, grids them
    and inverse-transforms the grid to a residual image.  The once-per-chunk
    setup (imaging weights, PSF, primary beam and PSF fit) is done beforehand in
    :func:`imaging_setup_single_field`, so this function only performs the
    per-cycle work.

    With ``gridding_kernel_params={"type": "dft"}`` the model visibilities and
    the residual image are the exact direct Fourier transforms, w term
    included, of the model and of the residual visibilities over the unpadded
    image (no kernel, padding, FFT or correction; see
    :mod:`~astroviper.processing_functions.imaging.direct_fourier_transform`
    for the convention); everything else is unchanged.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Visibility data for this chunk.  Model and residual visibilities are
        written into it in place on every non-first cycle.
    img_xds : xarray.Dataset
        Image dataset holding the sky model (input) and residual image (output).
        Modified in place; the model is left as it is.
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
    model_exists : bool
        ``False`` for the first residual update (the dirty image: there is no
        sky model to degrid yet); ``True`` once a model update has run, in
        which case the current model is degridded and subtracted first.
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
    image_data_group_in_name : str, optional
        Key in the image's ``data_groups`` whose ``"sky"`` (and, optionally,
        ``"mask"``) roles name the input data variables.  Datasets without
        data groups fall back to the conventional ``"SKY"`` variable.
    image_data_group_out_name : str, optional
        Image data group that the residual image is written into.  Default
        ``"residual"``.
    last_residual_update : bool, optional
        Unused placeholder retained for call-site compatibility.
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
        Image dataset with the updated residual image (Stokes basis).
    return_df : pandas.DataFrame
        One-row timing frame for this cycle (``T_gcf``, ``T_degrid``,
        ``T_residual_vis``, ``T_grid``, ``T_fft_norm``, ``T_transform_pol`` and
        the fine-grained gridding timings). With the direct Fourier transform
        ``T_degrid`` and ``T_grid`` time the two transforms and the FFT
        timings are zero.
    """

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CUBE_SINGLE_FIELD)

    import numpy as np
    import toolviper.utils.logger as logger

    from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
        transform_polarization_basis,
    )
    from astroviper.processing_functions.imaging.fft_normalize_anti_alias_gridder import (
        fft_norm_img_xds,
        ifft_norm_img_xds,
    )
    from astroviper.processing_functions.imaging.gridding_convolution_functions.gridding_kernel import (
        is_direct_fourier_transform,
        make_gridding_kernel,
    )

    if image_data_variables_keep is None:
        image_data_variables_keep = []

    if single_precision_image:
        complex_dtype = np.complex64
    else:
        complex_dtype = np.complex128

    ps_data_group_name = processing_set_data_group_name

    # The type "dft" replaces the degridding, the gridding and their FFTs by
    # the exact direct Fourier transforms (no kernel, padding or correction).
    direct_fourier_transform = is_direct_fourier_transform(gridding_kernel_params)
    T_start_gcf = time.time()
    if not direct_fourier_transform:
        cgk_1D = make_gridding_kernel(
            gridding_kernel_params, image_params["fft_padding"]
        )
    T_gcf = time.time() - T_start_gcf

    T_transform_pol = 0.0
    T_fft_degrid = 0.0
    T_fft_grid = 0.0
    T_degrid = 0.0
    T_residual_vis = 0.0

    # Degrid the current model and form the residual visibilities.
    if model_exists:
        residual_data_group = img_xds.attrs["data_groups"][image_data_group_out_name]
        # Delete the SKY_RESIDUAL so the gridded residual image is rebuilt below.
        img_xds.xr_img.delete_data_variables(variables=[residual_data_group["sky"]])

        # The model stays in the Stokes basis, out of the dataset's round trip
        # to the correlation basis and back, which rounds with Q, U or V in
        # it, and is put back below. Its uv grid is made from its Stokes
        # planes, combined into the correlations as they are padded, before
        # the dataset turns to that basis (which relabels the grid).
        if not direct_fourier_transform:
            start = time.time()
            img_xds = fft_norm_img_xds(
                img_xds,
                image_params=image_params,
                image_data_group_in_name=image_data_group_in_name,
                image_data_group_out_name=image_data_group_in_name,
                image_data_group_out_modified={
                    "visibility": "VISIBILITY_MODEL",
                },
                image_data_variables_keep=["sky"],
                processing_function_threads=processing_function_threads,
                fft_backend=fft_backend,
                complex_dtype=complex_dtype,
                gridding_kernel=cgk_1D,
                new_polarization_basis=instrument_polarization_basis,
                kernels=kernels,
            )
            T_fft_degrid += time.time() - start
        model_name = img_xds.attrs["data_groups"][image_data_group_in_name]["sky"]
        model = img_xds[model_name]
        del img_xds[model_name]

        # The dataset in the correlation (instrument) basis of the gridding.
        start = time.time()
        img_xds = transform_polarization_basis(
            img_xds,
            new_polarization_basis=instrument_polarization_basis,
            overwrite=True,
        )
        T_transform_pol += time.time() - start

        if direct_fourier_transform:
            from astroviper.processing_functions.imaging.direct_fourier_transform import (
                make_dft_visibility_model_single_field,
            )

            # The direct Fourier transform reads a copy of the model in the
            # correlation basis.
            start = time.time()
            img_xds[model_name] = transform_polarization_basis(
                model.to_dataset().copy(deep=True),
                new_polarization_basis=instrument_polarization_basis,
                overwrite=True,
            )[model_name]
            T_transform_pol += time.time() - start
            start = time.time()
            make_dft_visibility_model_single_field(
                ps_xdt,
                img_xds,
                ms_data_group_in_name=ps_data_group_name,
                ms_data_group_out_name="model",
                ms_data_group_out_modified={
                    "correlated_data": "VISIBILITY_MODEL",
                },
                image_data_group_in_name=image_data_group_in_name,
                processing_function_threads=processing_function_threads,
                kernels=kernels,
            )
            T_degrid += time.time() - start
            del img_xds[model_name]
        else:
            start = time.time()
            make_visibility_model_single_field(
                ps_xdt,
                img_xds,
                cgk_1D,
                ms_data_group_in_name=ps_data_group_name,
                ms_data_group_out_name="model",
                ms_data_group_out_modified={
                    "correlated_data": "VISIBILITY_MODEL",
                },
                image_data_group_in_name=image_data_group_in_name,
                processing_function_threads=processing_function_threads,
                fft_padding=image_params["fft_padding"],
                kernels=kernels,
            )
            T_degrid += time.time() - start

            # The model uv grid is fully consumed by the degridder above and is
            # rebuilt from the sky model by fft_norm_img_xds next cycle, so free
            # its ~2.9 GB (13 500² x 2 pol complex64) now. Otherwise it sits
            # resident through the gridding phase below, coexisting with the
            # equally sized VISIBILITY grid -- at 14 workers per node that
            # doubled grid residency was part of the 2026-08-16 multi-cycle OOM.
            model_uv_grid_name = img_xds.attrs["data_groups"][image_data_group_in_name][
                "visibility"
            ]
            img_xds.xr_img.delete_data_variables(variables=[model_uv_grid_name])

        start = time.time()
        calculate_residual_visibilities(
            ps_xdt,
            ms_data_group_out_residual="residual",
            ms_data_group_in_model="model",
            ms_data_group_in_observed=ps_data_group_name,
        )
        T_residual_vis += time.time() - start

        # After the first cycle the residual data group becomes the input group.
        ps_data_group_name = "residual"
    else:
        # First (dirty image) cycle: the image dataset arrives from
        # imaging_setup_single_field in the Stokes basis. Flip it to the
        # correlation (instrument) basis so the gridded residual image is created
        # in the same basis as the visibility grid, before the transform back to
        # Stokes below.
        start = time.time()
        img_xds = transform_polarization_basis(
            img_xds,
            new_polarization_basis=instrument_polarization_basis,
            overwrite=True,
        )
        T_transform_pol += time.time() - start

    # Grid the (residual) visibilities into the undeconvolved image grid. The
    # PSF / UV-sampling grid is built once in imaging_setup_single_field, so only
    # the visibility grid is made here.
    from astroviper.processing_functions.imaging.make_undeconvolved_image import (
        make_undeconvolved_image_single_field,
    )

    T_start_grid = time.time()
    if direct_fourier_transform:
        from astroviper.processing_functions.imaging.direct_fourier_transform import (
            make_dft_undeconvolved_image_single_field,
        )

        img_xds, make_undeconvolved_image_return_df = (
            make_dft_undeconvolved_image_single_field(
                ps_xdt,
                img_xds,
                ms_data_group_in_name=ps_data_group_name,
                image_data_group_out_name=image_data_group_out_name,
                processing_function_threads=processing_function_threads,
                complex_dtype=complex_dtype,
                kernels=kernels,
            )
        )
        T_grid = time.time() - T_start_grid
    else:
        img_xds, make_undeconvolved_image_return_df = (
            make_undeconvolved_image_single_field(
                ps_xdt,
                img_xds,
                image_params,
                cgk_1D,
                False,
                ms_data_group_in_name=ps_data_group_name,
                image_data_group_out_name=image_data_group_out_name,
                processing_function_threads=processing_function_threads,
                complex_dtype=complex_dtype,
                kernels=kernels,
            )
        )
        T_grid = time.time() - T_start_grid

        start = time.time()
        img_xds = ifft_norm_img_xds(
            img_xds,
            image_params=image_params,
            image_data_group_in_name=image_data_group_out_name,
            image_data_group_out_name=image_data_group_out_name,
            image_data_group_out_modified={
                "sky": "SKY_RESIDUAL",
            },
            image_data_variables_keep=image_data_variables_keep,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            complex_dtype=complex_dtype,
            gridding_kernel=cgk_1D,
            kernels=kernels,
        )
        T_fft_grid += time.time() - start

    from toolviper.utils.memory_management import get_rss_gb

    logger.debug("Memory usage after residual update " + str(get_rss_gb()) + " GB")
    start = time.time()
    img_xds = transform_polarization_basis(
        img_xds, new_polarization_basis="stokes", overwrite=True
    )
    if model_exists:
        img_xds[model_name] = model
    T_transform_pol += time.time() - start
    logger.debug(
        "Memory usage after transform polarization " + str(get_rss_gb()) + " GB"
    )

    import pandas as pd

    # Per-cycle timing for each processing function.  T_uv_sampling_grid inside
    # make_undeconvolved_image_return_df is zero here (the UV-sampling grid is
    # built once in imaging_setup_single_field); T_degrid/T_residual_vis are zero
    # on the first (dirty image) cycle.
    return_df = pd.DataFrame(
        {
            "T_gcf": [T_gcf],
            "T_degrid": [T_degrid],
            "T_fft_degrid": [T_fft_degrid],
            "T_residual_vis": [T_residual_vis],
            "T_grid": [T_grid],
            "T_fft_grid": [T_fft_grid],
            "T_transform_pol": [T_transform_pol],
        }
    )
    # Add the fine-grained gridding timings (T_vis_mask, T_uv_sampling_grid,
    # T_vis_grid) from make_undeconvolved_image_single_field.
    return_df = pd.concat([return_df, make_undeconvolved_image_return_df], axis=1)

    return img_xds, return_df


def make_visibility_model_single_field(
    ps_xdt,
    img_xds,
    cgk_1D,
    ms_data_group_in_name="base",
    ms_data_group_out_name="model",
    ms_data_group_out_modified=None,
    image_data_group_in_name="model",
    processing_function_threads=1,
    fft_padding=1.2,
    *,
    kernels: str | dict | None = None,
):
    """Degrid the model image into model visibilities for every measurement set.

    Wraps
    :func:`~astroviper.processing_functions.imaging.get_visibility_grid.get_visibility_grid_single_field`
    over each measurement set in the processing set, writing the degridded model
    visibilities (``VISIBILITY_MODEL``) into the ``model`` data group.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Processing set; model visibilities are written into each measurement set
        in place.
    img_xds : xarray.Dataset
        Image dataset holding the model uv-grid to degrid from.
    cgk_1D : GriddingKernel or numpy.ndarray
        The gridding kernel
        (:class:`~astroviper.processing_functions.imaging.gridding_convolution_functions.gridding_kernel.GriddingKernel`),
        or a bare table of CASA's prolate spheroidal kernel of support 7.
    ms_data_group_in_name : str, optional
        Measurement-set data group being imaged (the caller's
        ``processing_set_data_group_name``).  The degridder reads its ``uvw``
        and the shape of its ``correlated_data``, and the output group inherits
        its remaining roles (``flag``, ``weight``, ...).  Must exist in every
        measurement set.  Default ``"base"``.
    ms_data_group_out_name : str, optional
        Measurement-set data group for the model visibilities.  Default
        ``"model"``.
    ms_data_group_out_modified : dict, optional
        Data-variable override for the output group.  Default
        ``{"correlated_data": "VISIBILITY_MODEL"}``.
    image_data_group_in_name : str, optional
        Image data group holding the model uv-grid.  Default ``"model"``.
    processing_function_threads : int, optional
        Threads handed to the degridder kernel.  Default ``1``.
    fft_padding : float, optional
        Padding factor used during degridding.  Default ``1.2``.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    if ms_data_group_out_modified is None:
        ms_data_group_out_modified = {
            "correlated_data": "VISIBILITY_MODEL",
        }
    for ms_xdt in ps_xdt.values():
        get_visibility_grid_single_field(
            ms_xdt,
            cgk_1D,
            img_xds,
            ms_data_group_in_name=ms_data_group_in_name,
            ms_data_group_out_name=ms_data_group_out_name,
            ms_data_group_out_modified=ms_data_group_out_modified,
            image_data_group_in_name=image_data_group_in_name,
            overwrite=True,
            chan_mode="cube",
            fft_padding=fft_padding,
            processing_function_threads=processing_function_threads,
            kernels=kernels,
        )


def calculate_residual_visibilities(
    ps_xdt,
    ms_data_group_out_residual="residual",
    ms_data_group_in_model="model",
    ms_data_group_in_observed="base",
):
    """Form residual visibilities (observed minus model) for every measurement set.

    For each measurement set, subtracts the model visibilities from the observed
    visibilities and registers the result as ``VISIBILITY_RESIDUAL`` under
    ``ms_data_group_out_residual``.

    This helper consumes two measurement-set input groups (the observed
    visibilities and the model visibilities) and writes one output group, so it
    uses the appended-role naming convention rather than a single
    ``ms_data_group_in_name`` / ``ms_data_group_out_name`` pair.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Processing set; residual visibilities are written into each measurement
        set in place.
    ms_data_group_out_residual : str, optional
        Output data group for the residual visibilities.  Default ``"residual"``.
    ms_data_group_in_model : str, optional
        Input data group holding the model visibilities.  Default ``"model"``.
    ms_data_group_in_observed : str, optional
        Input data group holding the observed visibilities.  Default ``"base"``.
    """

    import numpy as np

    for ms_xdt in ps_xdt.values():
        ms_data_group_model = ms_xdt.attrs["data_groups"][ms_data_group_in_model]

        ms_data_group_observed, ms_data_group_residual = create_data_groups_in_and_out(
            ms_xdt,
            data_group_in_name=ms_data_group_in_observed,
            data_group_out_name=ms_data_group_out_residual,
            data_group_out_modified={
                "correlated_data": "VISIBILITY_RESIDUAL",
            },
            overwrite=True,
        )

        residual_name = ms_data_group_residual["correlated_data"]
        observed = ms_xdt[ms_data_group_observed["correlated_data"]]
        model = ms_xdt[ms_data_group_model["correlated_data"]]
        existing = ms_xdt.dataset.get(residual_name)
        if (
            existing is not None
            and existing.dtype == np.result_type(observed.dtype, model.dtype)
            and existing.shape == observed.shape
        ):
            # Later cycles: subtract into the existing residual buffer instead
            # of allocating a fresh full-size visibility array every cycle
            # (which also left the old one transiently co-resident).
            np.subtract(observed.values, model.values, out=existing.values)
        else:
            ms_xdt[residual_name] = observed - model

        modify_data_groups_xds(
            ms_xdt,
            data_group_out_name=ms_data_group_out_residual,
            data_group_out=ms_data_group_residual,
            description="Calculated residual visibilities by subtracting model visibilities from observed visibilities.",
        )
