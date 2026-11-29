import numpy as np
import toolviper.utils.logger as logger
import xarray as xr

from astroviper.processing_functions.image_analysis import image_statistics as imgstats
from astroviper.processing_functions.imaging.deconvolvers import aspclean, hogbom
from astroviper.processing_functions.imaging.utils.imaging_dict import (
    COMPONENT_COUNT_FIELDS,
    ITERATION_HISTORY_FIELDS,
    ImagingDict,
)
from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)

# lg = logger.get_logger()
# lg.setLevel(logging.DEBUG)

# Divergence test of a model update, shared by the deconvolvers
# (deconvolvers/include/plane_stop_test.hpp). A healthy clean does not lower its
# residual monotonically: every subtraction changes all other pixels by
# gain x PSF sidelobe, so the residual jitters above the lowest level it has
# reached by an amount proportional to the loop gain. The RMS of the residual
# is an average over all searched pixels and jitters far less than the peak
# (measured in healthy Hogbom cleans: at most 0.09 x gain for the RMS, 0.44 x
# gain for the peak), so the soft limit tests the RMS. Both limits scale with
# the gain.
# See ``hogbom_clean``.
DIVERGENCE_RMS_GAIN_FRACTION = 0.1  # soft limit: (1 + gain / 10) x lowest RMS
DIVERGENCE_PEAK_GAIN_FRACTION = 1.0  # hard limit: (1 + gain) x starting peak

# The deconvolvers that record the history of every iteration of a model
# update (``record_iteration_history``).
ITERATION_HISTORY_ALGORITHMS = (
    "hogbom",
    "hogbom_many_threads",
    "asp",
    "mtmfs",
)

# The deconvolvers that subtract a PSF of twice the image size
# (``exact_psf_subtraction``).
EXACT_PSF_SUBTRACTION_ALGORITHMS = ("hogbom", "hogbom_many_threads")

# XXX : TODO: As of 2025-10-07 there is no way to supply an initial model image to the deconvolver


def get_phase_center(residual_image_xds):
    """
    Get the phase center from the residual image coordinates.

    Parameters
    ----------
    residual_image_xds : xarray.Dataset
        Residual image dataset with 2-D ``right_ascension`` and
        ``declination`` coordinate arrays.

    Returns
    -------
    phase_center : str
        The phase center in the format ``"RA,Dec"`` (e.g.
        ``"12.345,-67.890"``), taken from the central pixel of the
        coordinate grids.
    """
    ra_shape = residual_image_xds.coords["right_ascension"].shape
    dec_shape = residual_image_xds.coords["declination"].shape

    cx_ra, cy_ra = ra_shape[0] // 2, ra_shape[1] // 2
    cx_dec, cy_dec = dec_shape[0] // 2, dec_shape[1] // 2

    ra0 = residual_image_xds.coords["right_ascension"].values[cx_ra, cy_ra]
    dec0 = residual_image_xds.coords["declination"].values[cx_dec, cy_dec]
    return f"{ra0},{dec0}"


def progress_callback(
    iter_num: int,
    px: int,
    py: int,
    peak: float,
    niter_log: int = 100,
):
    """
    Log CLEAN progress at a fixed iteration cadence.

    Parameters
    ----------
    iter_num : int
        Current iteration number.
    px : int
        X-coordinate of the current peak.
    py : int
        Y-coordinate of the current peak.
    peak : float
        Value of the current peak.
    niter_log : int, optional
        Frequency (in iterations) at which to emit log messages.
        Default is 100.
    """
    if iter_num % niter_log == 0:
        logger.debug(f"  Iteration {iter_num}, peak at ({px}, {py}): {peak:.6f}")


def _validate_deconvolve_params(deconvolve_params, *, input_checked=False):
    """
    Validate a deconvolution parameter dict and fill in defaults.

    Parameters
    ----------
    deconvolve_params : dict or None
        Parameter dict; missing keys are populated with defaults. If
        ``None``, a fresh dict of defaults is returned.

        Supported keys

        - ``gain`` : float, CLEAN loop gain in ``(0, 1]``. Default 0.1.
        - ``max_iter`` : int, maximum number of iterations. Default 1000.
        - ``threshold`` : float, stopping threshold, non-negative.
          Default 0.0.
        - ``max_iter_per_cycle`` : int, cap on the iterations of one model
          update; negative for no cap. Used only without
          ``max_iter_per_cycle_updated``.
        - ``max_iter_per_cycle_updated`` : int or ``(nt, nf, np)`` int array,
          iteration limit of each plane for this model update, as the cycle
          controller sets it. Default ``min(max_iter_per_cycle, max_iter)``.
        - ``threshold_per_cycle`` : float or ``(nt, nf, np)`` array, stopping
          threshold of each plane for this model update, as the cycle
          controller sets it. Default ``threshold``.
        - ``primary_beam_limit`` : float in ``[0, 1]``, primary-beam mask
          cutoff as a fraction of the peak primary beam (used to build the
          deconvolution mask, *not* the deconvolver stopping threshold).
          Default 0.0.
        - ``clean_box`` : 4-tuple ``(xmin, xmax, ymin, ymax)`` with exclusive
          upper bounds. The x axis follows ``m`` and y follows ``l``; the
          nonempty rectangle must fit the image. Default
          ``(-1, -1, -1, -1)`` meaning the full image.
        - ``max_iter_divergence`` : int, number of consecutive iterations the
          RMS of a plane's residual may be above ``(1 + gain / 10)`` times
          (``(1 + gain)`` for :func:`asp_clean`) the
          lowest RMS it has reached before its model update is stopped as
          diverged. ``-1`` disables the divergence test. Default 1:
          the model update stops at the first such iteration.
        - ``record_iteration_history`` : bool, record every component: the
          peak residual before it, the residual RMS and the model flux after
          it, its pixel, scale and flux (see :func:`create_imaging_dict`).
          Default ``False``.
        - ``exact_psf_subtraction`` : bool, subtract every component over the
          whole image with ``subtraction_psf_cube`` (Hogbom only, see
          :func:`deconvolve`). Default ``False``.
        - ``subtraction_psf_cube`` : ``(nt, nf, np_psf, 2 ny, 2 nx)`` array,
          the PSF of twice the image size that ``exact_psf_subtraction``
          subtracts, as
          :func:`~astroviper.processing_functions.imaging.make_point_spread_function.make_subtraction_point_spread_function_single_field`
          makes it. Read by :func:`deconvolve` only.
        - ``asp_stop_after_hogbom_run`` : bool, end an Asp model update after
          a Hogbom run as CASA and LibRA do (see :func:`asp_clean`). Default
          ``False``.
        - ``asp_residual_components`` : bool, start each Asp model update with
          components shaped by the residual (see :func:`asp_clean`). Default
          ``True``.
        - ``asp_scale_significance`` : bool, let Asp clean a smoothed residual
          that is significant at its scale below the threshold (see
          :func:`asp_clean`). Default ``True``.

    Returns
    -------
    dict
        The validated parameter dict, with defaults applied.

    Raises
    ------
    ValueError
        If any supplied value is outside its allowed range.
    """
    # NOTE : XXX : This should probably not live here. This validation
    # function should live in utils or something.

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_model_update,
        )

        check_model_update(
            {"deconvolve_params": deconvolve_params or {}}, mode=CUBE_SINGLE_FIELD
        )
    deconvolve_params = dict(deconvolve_params or {})

    default_params = {
        "gain": 0.1,
        "max_iter": 1000,
        "threshold": 0.0,
        "primary_beam_limit": 0.0,
        "clean_box": (-1, -1, -1, -1),
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
        "max_iter_divergence": 1,
        "record_iteration_history": False,
        "exact_psf_subtraction": False,
        "asp_stop_after_hogbom_run": False,
        "asp_residual_components": True,
        "asp_scale_significance": True,
    }

    # Defaults are effective kernel inputs, not additions to the caller's config.
    return {**default_params, **deconvolve_params}


def validate_record_iteration_history(deconvolver, record_iteration_history):
    """Refuse ``record_iteration_history`` for a deconvolver that cannot record it.

    Every deconvolver records, for every component it subtracts, the signed
    peak of the masked residual before it (for a residual-shaped component of
    Asp with ``asp_residual_component_positive_only``, the default, the
    largest positive residual), the RMS of the masked residual after it and
    the component (:data:`ITERATION_HISTORY_ALGORITHMS`).

    Parameters
    ----------
    deconvolver : str
        Deconvolution algorithm.
    record_iteration_history : bool
        Whether the iteration history is requested.

    Raises
    ------
    ValueError
        If ``record_iteration_history`` is not a bool, or if the history is
        requested from a deconvolver not in :data:`ITERATION_HISTORY_ALGORITHMS`.
    """
    from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
        check_hogbom_option,
    )

    try:
        check_hogbom_option(
            deconvolver, "record_iteration_history", record_iteration_history
        )
    except TypeError as error:
        raise ValueError(str(error)) from error


def validate_exact_psf_subtraction(deconvolver, exact_psf_subtraction):
    """Refuse ``exact_psf_subtraction`` for a deconvolver that cannot do it.

    A Hogbom kernel subtracts every component over the PSF offsets it is
    given, so a PSF of twice the image size reaches every pixel. Asp convolves
    by FFT on the image grid, where the PSF outside the image wraps around
    instead.

    Parameters
    ----------
    deconvolver : str
        Deconvolution algorithm.
    exact_psf_subtraction : bool
        Whether the subtraction with the PSF of twice the image size is
        requested.

    Raises
    ------
    ValueError
        If ``exact_psf_subtraction`` is not a bool, or if it is requested from
        a deconvolver other than ``"hogbom"`` or ``"hogbom_many_threads"``.
    """
    from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
        check_hogbom_option,
    )

    try:
        check_hogbom_option(deconvolver, "exact_psf_subtraction", exact_psf_subtraction)
    except TypeError as error:
        raise ValueError(str(error)) from error


def _divergence_factors(gain):
    """Factors of the soft and the hard limit of the divergence test.

    Both scale with the loop gain, because the ordinary jitter of the residual
    above its lowest level does (see ``hogbom_clean``).

    Parameters
    ----------
    gain : float
        CLEAN loop gain.

    Returns
    -------
    rms_factor : float
        ``1 + gain / 10``. A plane whose residual RMS stays above
        ``rms_factor`` times the lowest RMS it has reached for
        ``max_iter_divergence`` consecutive iterations is stopped as diverged
        (soft limit).
    peak_factor : float
        ``1 + gain``. A plane whose peak exceeds ``peak_factor`` times its peak
        at the start of the model update is stopped at once (hard limit).
    """
    return (
        1.0 + DIVERGENCE_RMS_GAIN_FRACTION * float(gain),
        1.0 + DIVERGENCE_PEAK_GAIN_FRACTION * float(gain),
    )


def _divergence_kwargs(deconvolve_params, asp=False):
    """Divergence test arguments of the deconvolver kernels.

    Parameters
    ----------
    deconvolve_params : dict
        Validated deconvolution parameters (:func:`_validate_deconvolve_params`).
    asp : bool, optional
        ``True`` gives the limits of the Asp kernel. Its least-squares
        components can raise the peak of a healthy residual, and its RMS by
        more than ``gain / 10``, so the RMS limit takes the factor of the hard
        limit, ``1 + gain``, and there is no peak limit
        (``divergence_peak_factor`` is infinite). Default ``False``.

    Returns
    -------
    dict
        ``max_iter_divergence``, ``divergence_rms_factor`` and
        ``divergence_peak_factor`` (see :func:`_divergence_factors`).
    """
    rms_factor, peak_factor = _divergence_factors(deconvolve_params["gain"])
    if asp:
        rms_factor, peak_factor = peak_factor, np.inf
    return {
        "max_iter_divergence": int(deconvolve_params["max_iter_divergence"]),
        "divergence_rms_factor": rms_factor,
        "divergence_peak_factor": peak_factor,
    }


def _per_plane_per_cycle_limits(deconvolve_params, nt, nf, npol, threshold_dtype):
    """Build the per-plane ``max_iter_per_cycle_updated`` and ``threshold_per_cycle`` cubes.

    Iteration control is performed independently for every
    ``(time, frequency, polarization)`` plane, so the deconvolvers are driven
    with a per-plane iteration limit and a per-plane stopping threshold rather
    than single scalars. ``deconvolve_params["max_iter_per_cycle_updated"]``
    and ``deconvolve_params["threshold_per_cycle"]`` may each be either a
    scalar or an ``(nt, nf, npol)`` array (supplied by the
    :class:`CycleController`, indexed ``(time, frequency, polarization)``).
    A scalar is broadcast to every plane. A call without them (outside the
    imaging cycle loop) is one model update with all of ``max_iter`` left:
    ``max_iter_per_cycle_updated`` is ``min(max_iter_per_cycle, max_iter)``
    (``max_iter`` when ``max_iter_per_cycle`` is absent or negative), and
    ``threshold_per_cycle`` is the absolute ``threshold``.

    Parameters
    ----------
    deconvolve_params : dict
        Validated parameter dict.
    nt, nf, npol : int
        Cube dimensions (time, frequency, polarization).
    threshold_dtype : numpy dtype
        Dtype for the returned threshold cube (image dtype for Hogbom,
        ``float64`` for Asp).

    Returns
    -------
    max_iter_per_cycle_updated : numpy.ndarray
        ``(nt, nf, npol)`` int32 per-plane iteration limits for this model
        update.
    threshold_per_cycle : numpy.ndarray
        ``(nt, nf, npol)`` per-plane stopping thresholds in ``threshold_dtype``.
    """
    shape = (nt, nf, npol)

    max_iter = int(deconvolve_params["max_iter"])
    max_iter_per_cycle_updated = deconvolve_params.get(
        "max_iter_per_cycle_updated", None
    )
    if max_iter_per_cycle_updated is None:
        cap = deconvolve_params.get("max_iter_per_cycle", None)
        cap = max_iter if cap is None or int(cap) < 0 else int(cap)
        max_iter_per_cycle_updated = min(cap, max_iter)
    if np.ndim(max_iter_per_cycle_updated) == 0:
        max_iter_per_cycle_updated = np.full(
            shape, int(max_iter_per_cycle_updated), dtype=np.int32
        )
    else:
        max_iter_per_cycle_updated = np.ascontiguousarray(
            max_iter_per_cycle_updated, dtype=np.int32
        )
        if max_iter_per_cycle_updated.shape != shape:
            raise ValueError(
                "max_iter_per_cycle_updated shape "
                f"{max_iter_per_cycle_updated.shape} does not match the image "
                f"plane grid {shape}"
            )

    threshold_per_cycle = deconvolve_params.get("threshold_per_cycle", None)
    if threshold_per_cycle is None or np.ndim(threshold_per_cycle) == 0:
        scalar = (
            deconvolve_params.get("threshold", 0.0)
            if threshold_per_cycle is None
            else threshold_per_cycle
        )
        scalar = 0.0 if scalar is None else float(scalar)
        threshold_per_cycle = np.full(shape, scalar, dtype=threshold_dtype)
    else:
        threshold_per_cycle = np.ascontiguousarray(
            threshold_per_cycle, dtype=threshold_dtype
        )
        if threshold_per_cycle.shape != shape:
            raise ValueError(
                f"threshold_per_cycle shape {threshold_per_cycle.shape} does "
                f"not match the image plane grid {shape}"
            )

    return max_iter_per_cycle_updated, threshold_per_cycle


def _plane_peak_abs_signed(arr, mask=None):
    """
    Return the signed value of a 2-D plane at its absolute-value peak.

    The plane is scanned in blocks of rows
    (:func:`~astroviper.processing_functions.image_analysis.image_statistics.plane_peak_abs_signed`),
    so no copy of the plane is made.

    Parameters
    ----------
    arr : numpy.ndarray
        2-D image plane.
    mask : numpy.ndarray, optional
        2-D mask of the same shape as ``arr``. If provided, only pixels
        where ``mask > 0.5`` are considered.

    Returns
    -------
    float
        Signed value of ``arr`` at its absolute-value maximum within the
        mask. NaN if every pixel is masked.
    """
    return imgstats.plane_peak_abs_signed(arr, mask=mask)


def starting_statistics(
    img_xds: xr.Dataset,
    image_data_group_in_name: str,
    image_data_group_out_name: str,
    zero_model: bool,
):
    """
    Compute per-plane starting peak residuals and model fluxes before
    CLEAN runs.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset providing the residual via the input data group
        and the (possibly zero) starting model via the modified output
        data group.
    image_data_group_in_name : str
        Name of the input data group whose ``"sky"`` key resolves to the
        residual variable and ``"mask"`` to the optional mask variable.
    image_data_group_out_name : str
        Name of the modified output data group whose ``"sky"`` key
        resolves to the starting model variable.
    zero_model : bool
        If ``True``, the starting model is assumed to be all zeros and
        ``start_model_flux`` is filled with zeros without reading
        ``model_arr``.

    Returns
    -------
    dict
        Dictionary with keys ``start_peakres``, ``start_peakres_nomask``,
        and ``start_model_flux`` — each a ``(nt, nf, np)`` float64 array.
        Suitable for merging into the ``selected_calculations`` argument
        of :func:`create_imaging_dict`.
    """
    residual_data_group = img_xds.attrs["data_groups"][image_data_group_in_name]
    model_data_group = img_xds.attrs["data_groups"][image_data_group_out_name]

    residual_arr = img_xds[residual_data_group["sky"]].values
    model_arr = img_xds[model_data_group["sky"]].values

    mask_name = residual_data_group.get("mask", None)
    mask_arr = img_xds[mask_name].values if mask_name in img_xds else None

    ntime = img_xds.sizes["time"]
    nchan = img_xds.sizes["frequency"]
    npol = img_xds.sizes["polarization"]

    start_peakres = np.empty((ntime, nchan, npol), dtype=np.float64)
    start_peakres_nomask = np.empty((ntime, nchan, npol), dtype=np.float64)
    start_model_flux = np.empty((ntime, nchan, npol), dtype=np.float64)

    for tt in range(ntime):
        for nn in range(nchan):
            for pp in range(npol):
                rp = residual_arr[tt, nn, pp]
                mp = mask_arr[tt, nn, pp] if mask_arr is not None else None
                start_peakres[tt, nn, pp] = _plane_peak_abs_signed(rp, mask=mp)
                start_peakres_nomask[tt, nn, pp] = _plane_peak_abs_signed(rp)
                start_model_flux[tt, nn, pp] = (
                    0.0 if zero_model else float(model_arr[tt, nn, pp].sum())
                )

    return {
        "start_peakres": start_peakres,
        "start_peakres_nomask": start_peakres_nomask,
        "start_model_flux": start_model_flux,
    }


def create_imaging_dict(
    img_xds: xr.Dataset,
    image_data_group_in_name: str,
    image_data_group_out_name: str,
    deconvolve_params: dict,
    selected_calculations: dict,
):
    """
    Build the per-plane :class:`ImagingDict` summarizing a CLEAN run.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset providing the residual via the input data group
        and the model and (optional) mask via the modified output data
        group, plus the ``time``, ``frequency``, and ``polarization``
        coordinates.
    image_data_group_in_name : str
        Name of the input data group whose ``"sky"`` key resolves to the
        post-CLEAN residual variable and ``"mask"`` to the optional mask.
    image_data_group_out_name : str
        Name of the modified output data group whose ``"sky"`` key
        resolves to the post-CLEAN model variable.
    deconvolve_params : dict
        Validated deconvolution parameter dict; ``max_iter`` and ``gain`` are
        recorded per plane, along with the ``threshold_per_cycle`` each plane
        was cleaned to (the per-plane array or scalar in the dict, else the
        absolute ``threshold``).
    selected_calculations : dict
        Precomputed inputs for the return dict. Required keys:

        - ``iters`` : ``(nt, nf, np)`` int array of iterations performed.
        - ``start_peakres`` : ``(nt, nf, np)`` masked starting peaks.
        - ``start_peakres_nomask`` : ``(nt, nf, np)`` unmasked starting peaks.
        - ``start_model_flux`` : ``(nt, nf, np)`` starting model fluxes.
        - ``min_psf_fraction``, ``max_psf_fraction``, ``max_psf_sidelobe``
        - ``masksum`` : ``(nt, nf, np)`` per-plane count of valid (unmasked)
          pixels.

        Optional key: ``stop_code``, an ``(nt, nf, np)`` int array of the
        reason the deconvolver ended each plane's model update (its iteration
        control stop code: 0 did not run, 1 spent
        ``max_iter_per_cycle_updated``, 2 reached ``threshold_per_cycle``, 4
        diverged, 5 a test of the deconvolver itself). Every plane's
        ``stop_code`` placeholder carries it as the model update stop code,
        which the :class:`CycleController` keeps when it stamps the imaging
        stop code, and its ``model_update_stop_code`` field records it, so
        that the merged record holds the code of every model update.

        Optional keys: the iteration history of the deconvolver
        (``iteration_peak_residual``, ``iteration_residual_rms``,
        ``iteration_component_l``, ``iteration_component_m``,
        ``iteration_component_scale`` and ``iteration_component_flux``),
        nested lists indexed ``[t][f][p]`` of 1-D float64 arrays with one
        value per component (see :func:`hogbom_clean`); every plane's entry
        gets its arrays and ``iteration_model_flux``, its
        ``start_model_flux`` plus the cumulative sum of its component fluxes.
        The component counts of the deconvolver
        (:data:`~astroviper.processing_functions.imaging.utils.imaging_dict.COMPONENT_COUNT_FIELDS`),
        ``(nt, nf, np)`` int arrays, are recorded per plane as well.

    Returns
    -------
    ImagingDict
        Per-plane deconvolution statistics indexed by
        ``(time, chan, pol)``.
    """
    residual_data_group = img_xds.attrs["data_groups"][image_data_group_in_name]
    model_data_group = img_xds.attrs["data_groups"][image_data_group_out_name]

    residual_arr = img_xds[residual_data_group["sky"]].values
    model_arr = img_xds[model_data_group["sky"]].values

    mask_name = residual_data_group.get("mask", None)
    mask_arr = img_xds[mask_name].values if mask_name in img_xds else None

    ntime = img_xds.sizes["time"]
    nchan = img_xds.sizes["frequency"]
    npol = img_xds.sizes["polarization"]

    pol_vals = img_xds.coords["polarization"].values
    freq_vals = img_xds.coords["frequency"].values
    time_vals = img_xds.coords["time"].values

    iters = selected_calculations["iters"]
    start_peakres = selected_calculations["start_peakres"]
    start_peakres_nomask = selected_calculations["start_peakres_nomask"]
    start_model_flux = selected_calculations["start_model_flux"]
    min_psf_fraction = selected_calculations["min_psf_fraction"]
    max_psf_fraction = selected_calculations["max_psf_fraction"]
    max_psf_sidelobe = selected_calculations["max_psf_sidelobe"]
    masksum = selected_calculations["masksum"]
    stop_code = selected_calculations.get("stop_code", None)
    iteration_history = {
        field: selected_calculations[field]
        for field in ITERATION_HISTORY_FIELDS
        if field in selected_calculations
    }
    component_counts = {
        field: selected_calculations[field]
        for field in COMPONENT_COUNT_FIELDS
        if field in selected_calculations
    }
    residual_statistics = imgstats.cube_residual_statistics(residual_arr, mask_arr)
    model_flux_positive, model_flux_negative = imgstats.cube_flux_by_sign(model_arr)
    if stop_code is not None:
        from astroviper.processing_functions.imaging.utils.cycle_control import (
            IMAGING_CONTINUE,
            StopCode,
        )

    # Record the threshold_per_cycle each plane was actually cleaned to: the
    # controller supplies a per-plane array; standalone callers a scalar (or
    # nothing, in which case the absolute ``threshold`` applies).
    threshold_per_cycle_used = deconvolve_params.get("threshold_per_cycle", None)
    if threshold_per_cycle_used is None:
        threshold_per_cycle_used = deconvolve_params.get("threshold", None)
    threshold_per_cycle_is_per_plane = np.ndim(threshold_per_cycle_used) > 0

    imaging_dict = ImagingDict()

    for tt in range(ntime):
        for nn in range(nchan):
            for pp in range(npol):
                rp = residual_arr[tt, nn, pp]
                mp = mask_arr[tt, nn, pp] if mask_arr is not None else None
                peakres = _plane_peak_abs_signed(rp, mask=mp)
                peakres_nomask = _plane_peak_abs_signed(rp)
                model_flux = float(model_arr[tt, nn, pp].sum())
                threshold_per_cycle = (
                    float(threshold_per_cycle_used[tt, nn, pp])
                    if threshold_per_cycle_is_per_plane
                    else threshold_per_cycle_used
                )

                returnvals = {
                    "max_iter": deconvolve_params.get("max_iter", None),
                    "threshold_per_cycle": threshold_per_cycle,
                    "iter_done": int(iters[tt, nn, pp]),
                    "gain": deconvolve_params.get("gain", None),
                    "min_psf_fraction": min_psf_fraction,
                    "max_psf_fraction": max_psf_fraction,
                    "max_psf_sidelobe": max_psf_sidelobe[tt, nn, pp],
                    "stop_code": (
                        StopCode(
                            imaging=IMAGING_CONTINUE,
                            model_update=int(stop_code[tt, nn, pp]),
                        )
                        if stop_code is not None
                        else None
                    ),
                    "stokes": pol_vals[pp],
                    "frequency": freq_vals[nn],
                    "time": time_vals[tt],
                    "start_model_flux": start_model_flux[tt, nn, pp],
                    "model_flux": model_flux,
                    "start_peakres": start_peakres[tt, nn, pp],
                    "start_peakres_nomask": start_peakres_nomask[tt, nn, pp],
                    "peakres": peakres,
                    "peakres_nomask": peakres_nomask,
                    "masksum": int(masksum[tt, nn, pp]),
                }
                if stop_code is not None:
                    # The code of every model update; ``stop_code`` keeps
                    # only that of the last one that ran.
                    returnvals["model_update_stop_code"] = int(stop_code[tt, nn, pp])
                for field, history in iteration_history.items():
                    returnvals[field] = history[tt][nn][pp]
                if iteration_history:
                    returnvals["iteration_model_flux"] = start_model_flux[
                        tt, nn, pp
                    ] + np.cumsum(returnvals["iteration_component_flux"])
                for field, counts in component_counts.items():
                    returnvals[field] = int(counts[tt, nn, pp])
                for field, values in residual_statistics.items():
                    returnvals[field] = float(values[tt, nn, pp])
                returnvals["model_flux_positive"] = float(
                    model_flux_positive[tt, nn, pp]
                )
                returnvals["model_flux_negative"] = float(
                    model_flux_negative[tt, nn, pp]
                )

                imaging_dict.add(returnvals, time=tt, pol=pp, chan=nn)

    return imaging_dict


def deconvolve(
    img_xds: xr.Dataset = None,
    algorithm: str = "hogbom",
    deconvolve_params: dict | None = None,
    processing_function_threads: int = 1,
    image_data_group_in_name: str = "residual",
    image_data_group_out_name: str = "model",
    image_data_group_out_modified: dict | None = None,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """
    Deconvolve a residual image cube, in place, with planes parallelized
    in C++.

    The residual and model image variables of ``img_xds`` are mutated in
    place: the residual has CLEAN components subtracted from it, and the
    model has the same components added. The per-plane ``(time,
    frequency, polarization)`` loop is delegated to the C++ binding,
    which dispatches planes across ``processing_function_threads`` ``std::thread``
    workers. No per-plane copies of the ``(ny, nx)`` arrays are retained
    on the Python side; the full ``(nt, nf, np, ny, nx)`` numpy buffers
    are handed directly to the CLEAN routine.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset containing the residual, PSF, and (optionally)
        model variables with dimensions
        ``(time, frequency, polarization, y, x)``. The residual and
        model variables are updated in place.
    algorithm : str, optional
        Deconvolution algorithm to use. ``"hogbom"`` (default) for Hogbom
        CLEAN or ``"asp"`` for Adaptive Scale Pixel CLEAN.
    deconvolve_params : dict, optional
        Algorithm-specific parameters. See
        :func:`_validate_deconvolve_params` for the common keys and
        defaults. The ``"asp"`` algorithm additionally honours the
        ``asp_*`` keys (see :func:`asp_clean`).
    processing_function_threads : int, optional
        Number of ``std::thread`` workers to use for per-plane CLEAN
        execution. Values ``<= 1`` disable threading and run in the
        calling thread. Values larger than the number of planes are
        clamped to the plane count. Default 1.
    image_data_group_in_name : str, optional
        Name of the input data group in ``img_xds`` that provides the
        residual sky image and PSF. For Högbom, a registered mask must already
        be a materialized, C-contiguous boolean array; it is passed to the C++
        binding without conversion. Default is ``"residual"``.
    image_data_group_out_name : str, optional
        Name of the output data group to create or update for the model
        image. Default is ``"model"``.
    image_data_group_out_modified : dict, optional
        Mapping from logical names to data-variable names for the output
        data group. Defaults to ``{"sky": "SKY_MODEL"}``.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active.

    Returns
    -------
    imaging_dict : ImagingDict
        Per-plane deconvolution statistics, indexed by
        ``(time, chan, pol)``. Each entry contains iteration count, peak
        residuals before and after, model fluxes, and PSF bookkeeping.
        Each entry also holds the statistics of the residual after the model
        update
        (:data:`~astroviper.processing_functions.image_analysis.image_statistics.RESIDUAL_STATISTICS`),
        the positive and negative model flux (``model_flux_positive``,
        ``model_flux_negative``) and the components it subtracted
        (``n_point_components``, ``n_scale_components`` and the Asp counts).
        With ``record_iteration_history`` every entry also holds the
        iteration history: 1-D float64 arrays with one value per component of
        the plane (see :func:`create_imaging_dict`).

    Raises
    ------
    ValueError
        If ``algorithm`` is not recognized, if the PSF polarization
        dimension is incompatible with the image polarization dimension,
        if ``exact_psf_subtraction`` is requested from the Asp algorithm
        (see :func:`validate_exact_psf_subtraction`), or if
        ``exact_psf_subtraction`` is set without a ``subtraction_psf_cube``
        of the PSF's ``(time, frequency, polarization)`` shape and twice the
        image size.

    Notes
    -----
    - The PSF may be single-polarization (Stokes I only), in which case
      it is broadcast across all image polarizations.
    - With ``exact_psf_subtraction`` the Hogbom deconvolvers subtract
      ``deconvolve_params["subtraction_psf_cube"]``, the PSF of twice the
      image size, so every component is subtracted from the whole image;
      without it they subtract the image-sized PSF, about ``n/2`` pixels
      either side of the component along each axis (see
      :func:`hogbom_clean` and :func:`hogbom_clean_many_threads`). The
      image-sized PSF gives ``max_psf_sidelobe`` either way.
    - Deconvolution is performed independently on each
      ``(time, frequency, polarization)`` plane; parallelization across
      planes happens inside the C++ binding.
    - The underlying CLEAN C++ binding operates directly on the
      Python-owned numpy buffers: the full ``(nt, nf, np, ny, nx)``
      residual and model cubes are the only per-plane allocations,
      and they are updated in place.
    - Because the update is in place, the residual and model data
      variables must be **materialised** (real numpy arrays), not lazy
      (dask-backed). Images opened lazily -- e.g. via
      ``xradio.image.open_image`` / ``load_image`` -- must be realised
      first with ``img_xds = img_xds.load()`` (or ``.compute()``);
      otherwise ``.values`` returns throwaway copies, the in-place CLEAN
      writes are lost, and the model stays zero. ``deconvolve`` raises a
      ``ValueError`` if handed lazy residual/model variables.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_model_update,
        )
        from astroviper.processing_functions.imaging.config_check._common import (
            check_kernels,
        )

        check_model_update(
            {"deconvolver": algorithm, "deconvolve_params": deconvolve_params or {}},
            mode=CUBE_SINGLE_FIELD,
        )
        check_kernels(kernels)

    exact_psf_subtraction = (deconvolve_params or {}).get(
        "exact_psf_subtraction", False
    )

    if image_data_group_out_modified is None:
        image_data_group_out_modified = {"sky": "SKY_MODEL"}

    data_group_in, data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified=image_data_group_out_modified,
        overwrite=True,
    )

    residual_name = data_group_in["sky"]
    psf_name = data_group_in["point_spread_function"]
    model_name = data_group_out["sky"]
    max_sidelobe_point_spread_function_name = data_group_out[
        "max_sidelobe_point_spread_function"
    ]

    subtraction_psf_cube = None
    if exact_psf_subtraction:
        subtraction_psf_cube = deconvolve_params.get("subtraction_psf_cube")
        nt, nf, npol_psf, n_l, n_m = img_xds[psf_name].shape
        expected = (nt, nf, npol_psf, 2 * n_l, 2 * n_m)
        got = getattr(subtraction_psf_cube, "shape", None)
        if got != expected:
            raise ValueError(
                "exact_psf_subtraction needs deconvolve_params"
                f"['subtraction_psf_cube'] of shape {expected}; got {got}."
            )

    if model_name not in img_xds.data_vars:
        img_xds[model_name] = xr.zeros_like(img_xds[residual_name])
        zero_model = True
        modify_data_groups_xds(
            img_xds,
            image_data_group_out_name,
            data_group_out,
            description="Created model.",
        )
    else:
        zero_model = False

    npol = img_xds.sizes["polarization"]
    npol_psf = img_xds[psf_name].sizes["polarization"]

    broadcast_psf = npol_psf == 1 and npol > 1
    if broadcast_psf:
        logger.debug(f"PSF is single-plane, will broadcast to {npol} polarizations")
    elif npol_psf != npol:
        raise ValueError(
            "PSF should have same number of polarizations as the input image, "
            "or be Stokes I only. "
            f"(npol_psf = {npol_psf}, npol_image = {npol})"
        )

    masksum = imgstats.get_image_masksum(
        img_xds, data_group_name=image_data_group_in_name
    )

    deconvolve_params = _validate_deconvolve_params(
        deconvolve_params, input_checked=True
    )

    max_psf_fraction = deconvolve_params["max_psf_fraction"]
    min_psf_fraction = deconvolve_params["min_psf_fraction"]

    # CLEAN mutates the residual/model numpy buffers in place. A lazy
    # (dask-backed) DataArray returns a *fresh* array from ``.values`` on every
    # access, so the C++ writes would land in a throwaway copy and the model
    # would silently stay unchanged. Fail loudly instead: materialise first.
    lazy_vars = [
        name for name in (residual_name, model_name) if img_xds[name].chunks is not None
    ]
    if lazy_vars:
        raise ValueError(
            f"deconvolve() modifies the residual/model in place, but these image "
            f"data variables are lazy (dask-backed): {lazy_vars}. Materialise the "
            f"image before calling, e.g. `img_xds = img_xds.load()` (or "
            f"`.compute()`); otherwise the in-place CLEAN updates are lost."
        )

    residual_arr = img_xds[residual_name].values
    psf_arr = (
        img_xds[psf_name].values
        if subtraction_psf_cube is None
        else subtraction_psf_cube
    )
    model_arr = img_xds[model_name].values
    max_psf_sidelobe = img_xds[
        max_sidelobe_point_spread_function_name
    ].values  # time, frequency, polarization

    # Pass the optional mask buffer through unchanged. In particular, do not
    # silently copy or reinterpret a user-supplied numeric mask before the
    # Högbom binding checks its bool dtype and C-contiguous layout.
    mask_name = img_xds.attrs["data_groups"][image_data_group_in_name].get("mask", None)
    mask_arr = img_xds[mask_name].values if mask_name in img_xds else None

    # Collect per-plane starting statistics in-place (no copies, just
    # reads). The actual CLEAN iteration is driven in C++.
    start_stats = starting_statistics(
        img_xds=img_xds,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        zero_model=zero_model,
    )

    # Drive the CLEAN loop in C++. The helper owns the full
    # (time, frequency, polarization) iteration and the parallel worker
    # pool.
    # print("The start_peakres is ", start_peakres)
    # print("The start_peakres_nomask is ", start_peakres_nomask)
    # print("The start_model_flux is ", start_model_flux)

    # import matplotlib.pyplot as plt
    # plt.figure(figsize=(20,10))
    # plt.imshow(psf_arr[0,0,1])
    # plt.colorbar()
    # plt.title("PSF ")

    # plt.figure(figsize=(20,10))
    # plt.imshow(residual_arr[0,0,1])
    # plt.colorbar()
    # plt.title("REsidual ")

    # plt.figure(figsize=(20,10))
    # plt.imshow(mask_arr[0,0,1])
    # plt.colorbar()
    # plt.title("Mask ")

    # plt.figure(figsize=(20,10))
    # plt.imshow(mask_arr[0,0,0])
    # plt.colorbar()
    # plt.title("Mask ")

    #     idx = np.unravel_index(np.abs(arr).argmax(), arr.shape)
    # return float(arr[idx])
    # print("The max abs value in PSF:", np.max(np.abs(psf_arr[0,0,1])))
    # print("The max abs value in Residual:", np.max(np.abs(residual_arr[0,0,1])))

    # print(np.unravel_index(np.abs(residual_arr[0,0,1]).argmax(), residual_arr.shape))

    # plt.show()

    if algorithm == "hogbom":
        results = hogbom_clean(
            residual_cube=residual_arr,
            psf_cube=psf_arr,
            model_cube=model_arr,
            deconvolve_params=deconvolve_params,
            processing_function_threads=processing_function_threads,
            mask_cube=mask_arr,
            kernels=kernels,
            input_checked=True,
        )
    elif algorithm == "hogbom_many_threads":
        results = hogbom_clean_many_threads(
            residual_cube=residual_arr,
            psf_cube=psf_arr,
            model_cube=model_arr,
            deconvolve_params=deconvolve_params,
            processing_function_threads=processing_function_threads,
            mask_cube=mask_arr,
            kernels=kernels,
            input_checked=True,
        )
    else:  # asp
        results = asp_clean(
            residual_cube=residual_arr,
            psf_cube=psf_arr,
            model_cube=model_arr,
            deconvolve_params=deconvolve_params,
            processing_function_threads=processing_function_threads,
            mask_cube=mask_arr,
            kernels=kernels,
            input_checked=True,
        )

    iters = np.asarray(results["iterations_performed"])
    # Every Hogbom component is a point.
    results.setdefault("n_point_components", iters)
    results.setdefault("n_scale_components", np.zeros_like(iters))
    stop_code = np.asarray(results["stop_code"], dtype=int)
    diverged = results.get("diverged", None)
    if diverged is not None:
        diverged = np.asarray(diverged, dtype=bool)
        if diverged.any():
            logger.debug(
                f"Model update stopped as diverged on {int(diverged.sum())} of "
                f"{diverged.size} planes (max_iter_divergence="
                f"{deconvolve_params['max_iter_divergence']})."
            )

    imaging_dict = create_imaging_dict(
        img_xds=img_xds,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        deconvolve_params=deconvolve_params,
        selected_calculations={
            **start_stats,
            "iters": iters,
            "min_psf_fraction": min_psf_fraction,
            "max_psf_fraction": max_psf_fraction,
            "max_psf_sidelobe": max_psf_sidelobe,
            "masksum": masksum,
            "stop_code": stop_code,
            **{
                field: results[field]
                for field in ITERATION_HISTORY_FIELDS + COMPONENT_COUNT_FIELDS
                if field in results
            },
        },
    )
    return imaging_dict


def _hogbom_peak_cube(residual_cube, mask_cube, clean_box):
    """Return the absolute residual peak in each CLEAN search region.

    Every plane is scanned in blocks of rows, so no copy of the cube or of a
    plane is made (``np.abs`` of the cube followed by ``np.where`` with the
    mask used to allocate two of them for every model update).
    """
    _, _, _, ny, nx = residual_cube.shape
    xbeg, xend, ybeg, yend = clean_box
    xbeg = 0 if xbeg == -1 else max(0, min(xbeg, nx - 1))
    xend = nx if xend == -1 else max(xbeg + 1, min(xend, nx))
    ybeg = 0 if ybeg == -1 else max(0, min(ybeg, ny - 1))
    yend = ny if yend == -1 else max(ybeg + 1, min(yend, ny))

    plane_shape = residual_cube.shape[:-2]
    peak = np.zeros(plane_shape, dtype=np.float64)
    for index in np.ndindex(plane_shape):
        plane = residual_cube[index][ybeg:yend, xbeg:xend]
        mask = None if mask_cube is None else mask_cube[index][ybeg:yend, xbeg:xend]
        # np.where(mask, |residual|, 0).max(): NaN propagates, 0 if none selected
        peak[index] = imgstats.plane_abs_max(plane, mask=mask)
    return peak


def _run_hogbom(
    clean_cube,
    *,
    residual_cube,
    psf_cube,
    model_cube,
    peak_mask_cube,
    mask_arg,
    clean_box,
    max_iter_per_cycle_updated,
    threshold_per_cycle,
    deconvolve_params,
    processing_function_threads,
):
    """Run a Hogbom kernel once over the cube; its stop tests run inside it.

    The kernel skips pixels that are not a number, so a plane whose peak over
    the search region is not a number gets no iterations. The final peak is
    taken over the search region, as the starting one (the kernel's covers the
    whole plane, skips NaN and is 1e20 when no pixel counts).
    """
    start_peak = _hogbom_peak_cube(residual_cube, peak_mask_cube, clean_box)
    max_iter_per_cycle_updated = np.where(
        np.isnan(start_peak), 0, max_iter_per_cycle_updated
    ).astype(max_iter_per_cycle_updated.dtype)
    result = clean_cube(
        residual_cube=residual_cube,
        psf_cube=psf_cube,
        model_cube=model_cube,
        mask_cube=mask_arg,
        clean_box=clean_box,
        max_iter_per_cycle_updated=max_iter_per_cycle_updated,
        gain=deconvolve_params["gain"],
        threshold_per_cycle=threshold_per_cycle,
        processing_function_threads=int(processing_function_threads),
        **_divergence_kwargs(deconvolve_params),
        record_iteration_history=bool(deconvolve_params["record_iteration_history"]),
    )
    final_peak = _hogbom_peak_cube(residual_cube, peak_mask_cube, clean_box)
    result["final_peak"] = final_peak
    result["converged"] = final_peak <= threshold_per_cycle
    return result


def hogbom_clean(
    residual_cube: np.ndarray,
    psf_cube: np.ndarray,
    model_cube: np.ndarray,
    deconvolve_params: dict | None = None,
    processing_function_threads: int = 1,
    mask_cube: np.ndarray | None = None,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """
    Run Hogbom CLEAN over an entire ``(time, frequency, polarization,
    y, x)`` image cube, parallelized across planes in C++.

    The residual and model cubes are updated in place: the residual has
    CLEAN components subtracted from it, and the model accumulates the
    same components. The per-plane loop and the ``std::thread`` worker
    pool live entirely in the C++ binding
    (:func:`hogbom.clean_cube`); this Python layer only validates inputs
    and forwards them.

    Parameters
    ----------
    residual_cube : numpy.ndarray
        5-D residual array with shape ``(nt, nf, np, ny, nx)``. Must be
        C-contiguous, writeable, and float32 or float64. Updated in
        place with the post-CLEAN residual.
    psf_cube : numpy.ndarray
        5-D PSF array with shape ``(nt, nf, np_psf, ny, nx)`` or
        ``(nt, nf, np_psf, 2 ny, 2 nx)``, peak at its centre
        (``psf_ny // 2, psf_nx // 2``), where
        ``np_psf`` equals ``np`` or is ``1`` (Stokes-I broadcast across
        all image polarizations). Must be C-contiguous and share the
        dtype of ``residual_cube``. Not modified. An image-sized PSF
        subtracts a component over the offsets ``-(n // 2) .. (n - 1) // 2``
        of each axis, one of twice the image size over the whole image (see
        Notes).
    model_cube : numpy.ndarray
        5-D model array with shape ``(nt, nf, np, ny, nx)``. CLEAN
        components are **added** into this array in place, allowing
        callers to start from a non-zero initial model or accumulate
        across calls. Must be C-contiguous, writeable, and share the
        dtype of ``residual_cube``.
    deconvolve_params : dict, optional
        Algorithm parameters. See :func:`_validate_deconvolve_params`
        for supported keys and defaults.
    processing_function_threads : int, optional
        Number of ``std::thread`` workers used to run per-plane CLEAN in
        parallel. ``processing_function_threads <= 1`` disables threading; values larger
        than the number of planes are clamped to the plane count.
        Default 1.
    mask_cube : numpy.ndarray, optional
        5-D bool mask array with the same shape as ``residual_cube``.
        Must be C-contiguous and of dtype ``bool`` (the C++ binding
        accepts the buffer directly without a copy). Pixels with mask
        value ``True`` are considered in the peak search; others are
        ignored. ``None`` disables masking.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active.

    Returns
    -------
    dict
        Per-plane summary arrays with shape ``(nt, nf, np)`` and keys
        ``iterations_performed`` (int), ``final_peak`` (float),
        ``total_flux_cleaned`` (float), ``converged`` (bool), ``stop_code``
        (int: 1 iteration budget spent, 2 threshold reached, 4 diverged, 0
        did not run) and ``diverged`` (bool). The final residual and model
        cubes are the caller-supplied arrays, updated in place. With
        ``record_iteration_history`` (``deconvolve_params``) also the
        iteration history, ``iteration_peak_residual``,
        ``iteration_residual_rms``, ``iteration_component_l``,
        ``iteration_component_m``, ``iteration_component_scale`` and
        ``iteration_component_flux``: nested lists indexed ``[t][f][p]`` of
        1-D float64 arrays, one per plane with one value per iteration of the
        plane (see Notes).

    Raises
    ------
    ValueError
        If the input arrays are not 5-D, do not share a floating-point
        dtype, or have incompatible shapes.

    Notes
    -----
    The 5-D layout is the same one used by ``xarray`` image datasets in
    astroviper, so a plain ``img_xds[name].values`` call produces an
    array that can be passed to this function without any copy.

    **PSF size.** A component found at pixel ``p`` is subtracted at pixel
    ``x`` with the PSF value at offset ``x - p`` from its centre, for every
    sample of the PSF (offsets ``-(psf_n // 2) .. (psf_n - 1) // 2`` along
    each axis) that falls in the image. With an image-sized PSF
    (``psf_n = n``) pixels farther from the component keep the sidelobes of
    the flux cleaned until the next residual update. With a PSF of twice the
    image size every pixel is subtracted at its true offset, at the cost of a
    subtraction over the whole image at every iteration.

    **Stop tests (iteration control).** Every plane is tested at every
    iteration, inside the C++ kernel, and stops when

    - it has spent its iteration limit for this model update
      (``max_iter_per_cycle_updated``);
    - its peak residual is at or below its ``threshold_per_cycle`` (so an
      all-zero plane does no iterations);
    - it diverges. The test follows the RMS of the residual over the pixels
      the peak search covers (the clean box inside the mask). In a healthy
      clean the RMS rises by at most about ``0.09 * gain`` above the lowest
      value it has reached, so the test allows ``(1 + gain / 10)`` times that
      lowest RMS and stops the plane when its RMS has been above this *soft
      limit* for ``max_iter_divergence`` consecutive iterations (default 1,
      the first such iteration; ``-1`` disables the divergence test). A
      runaway is stopped at once by the *hard limit*, a peak above
      ``(1 + gain)`` times the peak at the start of the model update. An
      infinite peak always stops the plane. A plane whose search region
      holds a pixel that is not a number gets no iterations instead
      (``stop_code`` 0, not ``diverged``).

    A diverged model update does not end the plane's imaging cycles: the next
    residual update recomputes the true residual and cleaning resumes from it,
    unless the plane's last ``max_cycles_divergence`` model updates all
    diverged (cycle control, see :class:`CycleController`).

    **Iteration history.** With ``record_iteration_history`` every plane
    records, for iteration ``k`` of the model update,
    ``iteration_peak_residual[k]``, the signed residual value at the peak of
    ``|residual|`` the iteration cleaned (it subtracts ``gain`` times this
    value times the PSF; Jy/beam, as the residual image), and
    ``iteration_residual_rms[k]``, the RMS (about zero) of the residual after
    that subtraction over the pixels the peak search covers (the clean box
    inside the mask). It also records the component the iteration
    subtracted: its pixel (``iteration_component_l[k]``,
    ``iteration_component_m[k]``), its scale (``iteration_component_scale[k]``,
    0 for a point) and its flux (``iteration_component_flux[k]``). The RMS
    costs no extra pass over the image: the peak
    search of every iteration already sums the squares of the residual for
    the divergence test, so the RMS after iteration ``k`` is exactly the sum
    found by the search of iteration ``k + 1``; only a plane that spends its
    whole budget is scanned once more, for the RMS after its last iteration.
    Recording does not change the residual or the model: they are the same
    to the bit with and without it.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_model_update,
        )
        from astroviper.processing_functions.imaging.config_check._common import (
            check_kernels,
        )

        check_model_update(
            {"deconvolver": "hogbom", "deconvolve_params": deconvolve_params or {}},
            mode=CUBE_SINGLE_FIELD,
        )
        check_kernels(kernels)

    deconvolve_params = _validate_deconvolve_params(
        deconvolve_params, input_checked=True
    )

    for name, arr in (
        ("residual_cube", residual_cube),
        ("psf_cube", psf_cube),
        ("model_cube", model_cube),
    ):
        if not isinstance(arr, np.ndarray) or arr.ndim != 5:
            raise ValueError(
                f"{name} must be a 5D numpy array with shape (nt, nf, np, ny, nx)"
            )

    if residual_cube.shape != model_cube.shape:
        raise ValueError(
            "residual_cube and model_cube must have same shape. "
            f"Got {residual_cube.shape} and {model_cube.shape}"
        )

    # PSF cube may broadcast on the polarization axis.
    nt, nf, npol_img, ny, nx = residual_cube.shape
    nt_p, nf_p, npol_psf, ny_p, nx_p = psf_cube.shape
    if (nt_p, nf_p) != (nt, nf) or (ny_p, nx_p) not in ((ny, nx), (2 * ny, 2 * nx)):
        raise ValueError(
            "psf_cube must match residual_cube on (time, frequency, y, x), or "
            "on (time, frequency) with twice its (y, x) size. "
            f"Got psf shape {psf_cube.shape} vs residual shape "
            f"{residual_cube.shape}"
        )
    if npol_psf not in (npol_img, 1):
        raise ValueError(
            "psf_cube polarization axis must equal residual_cube "
            "polarization axis or be 1 (Stokes I broadcast). "
            f"Got np_psf={npol_psf}, np_img={npol_img}"
        )

    if mask_cube is not None:
        if mask_cube.shape != residual_cube.shape:
            raise ValueError(
                "mask_cube must have the same shape as residual_cube. "
                f"Got {mask_cube.shape} and {residual_cube.shape}"
            )

    logger.debug(f"Residual cube shape: {residual_cube.shape}")
    logger.debug(f"PSF cube shape: {psf_cube.shape}")
    logger.debug(
        f"Running Hogbom CLEAN on cube with processing_function_threads={processing_function_threads}"
    )

    clean_box = deconvolve_params["clean_box"]
    if clean_box is None:
        clean_box = (-1, -1, -1, -1)

    mask_arg = (
        mask_cube if mask_cube is not None else np.array([], dtype=residual_cube.dtype)
    )

    # Per-plane iteration control: each (time, frequency, polarization) plane
    # is cleaned with its own iteration limit and threshold_per_cycle.
    max_iter_per_cycle_updated, threshold_per_cycle = _per_plane_per_cycle_limits(
        deconvolve_params, nt, nf, npol_img, residual_cube.dtype
    )

    clean_cube = hogbom.clean_cube
    if kernels is not None:
        from astroviper._kernels import resolve

        clean_cube = resolve(kernels, "hogbom", "clean_cube")

    return _run_hogbom(
        clean_cube,
        residual_cube=residual_cube,
        psf_cube=psf_cube,
        model_cube=model_cube,
        peak_mask_cube=mask_cube,
        mask_arg=mask_arg,
        clean_box=clean_box,
        max_iter_per_cycle_updated=max_iter_per_cycle_updated,
        threshold_per_cycle=threshold_per_cycle,
        deconvolve_params=deconvolve_params,
        processing_function_threads=processing_function_threads,
    )


def hogbom_clean_many_threads(
    residual_cube: np.ndarray,
    psf_cube: np.ndarray,
    model_cube: np.ndarray,
    deconvolve_params: dict | None = None,
    processing_function_threads: int = 1,
    mask_cube: np.ndarray | None = None,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """Run Högbom with threads across and within image planes.

    Parameters
    ----------
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_model_update,
        )
        from astroviper.processing_functions.imaging.config_check._common import (
            check_kernels,
        )

        check_model_update(
            {
                "deconvolver": "hogbom_many_threads",
                "deconvolve_params": deconvolve_params or {},
            },
            mode=CUBE_SINGLE_FIELD,
        )
        check_kernels(kernels)

    deconvolve_params = _validate_deconvolve_params(
        deconvolve_params, input_checked=True
    )

    for name, arr in (
        ("residual_cube", residual_cube),
        ("psf_cube", psf_cube),
        ("model_cube", model_cube),
    ):
        if not isinstance(arr, np.ndarray) or arr.ndim != 5:
            raise ValueError(
                f"{name} must be a 5D numpy array with shape (nt, nf, np, ny, nx)"
            )
    if residual_cube.shape != model_cube.shape:
        raise ValueError(
            "residual_cube and model_cube must have same shape. "
            f"Got {residual_cube.shape} and {model_cube.shape}"
        )

    nt, nf, npol_img, ny, nx = residual_cube.shape
    nt_p, nf_p, npol_psf, ny_p, nx_p = psf_cube.shape
    if (nt_p, nf_p) != (nt, nf) or (ny_p, nx_p) not in ((ny, nx), (2 * ny, 2 * nx)):
        raise ValueError(
            "psf_cube must match residual_cube on (time, frequency, y, x), or "
            "on (time, frequency) with twice its (y, x) size. "
            f"Got psf shape {psf_cube.shape} vs residual shape {residual_cube.shape}"
        )
    if npol_psf not in (npol_img, 1):
        raise ValueError(
            "psf_cube polarization axis must equal residual_cube polarization "
            f"axis or be 1 (Stokes I broadcast). Got np_psf={npol_psf}, np_img={npol_img}"
        )
    if mask_cube is not None and mask_cube.shape != residual_cube.shape:
        raise ValueError(
            "mask_cube must have the same shape as residual_cube. "
            f"Got {mask_cube.shape} and {residual_cube.shape}"
        )

    logger.debug(
        f"Running many-threads Hogbom CLEAN on cube with processing_function_threads={processing_function_threads}"
    )

    clean_box = deconvolve_params["clean_box"]
    if clean_box is None:
        clean_box = (-1, -1, -1, -1)

    mask_arg = (
        mask_cube if mask_cube is not None else np.array([], dtype=residual_cube.dtype)
    )

    # Per-plane iteration control: each plane has its own iteration limit and
    # threshold_per_cycle (shared with the C++ path via _per_plane_per_cycle_limits).
    max_iter_per_cycle_updated, threshold_per_cycle = _per_plane_per_cycle_limits(
        deconvolve_params, nt, nf, npol_img, residual_cube.dtype
    )

    clean_cube_many_threads = hogbom.clean_cube_many_threads
    if kernels is not None:
        from astroviper._kernels import resolve

        clean_cube_many_threads = resolve(kernels, "hogbom", "clean_cube_many_threads")

    return _run_hogbom(
        clean_cube_many_threads,
        residual_cube=residual_cube,
        psf_cube=psf_cube,
        model_cube=model_cube,
        peak_mask_cube=mask_cube,
        mask_arg=mask_arg,
        clean_box=clean_box,
        max_iter_per_cycle_updated=max_iter_per_cycle_updated,
        threshold_per_cycle=threshold_per_cycle,
        deconvolve_params=deconvolve_params,
        processing_function_threads=processing_function_threads,
    )


def asp_clean(
    residual_cube: np.ndarray,
    psf_cube: np.ndarray,
    model_cube: np.ndarray,
    deconvolve_params: dict | None = None,
    processing_function_threads: int = 1,
    mask_cube: np.ndarray | None = None,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """
    Run Adaptive Scale Pixel (Asp / AAspClean) CLEAN over an entire
    ``(time, frequency, polarization, y, x)`` image cube, parallelized
    across planes in C++.

    Like :func:`hogbom_clean`, the residual and model cubes are updated
    in place: the residual has the PSF response of each found component
    subtracted from it, and the model accumulates the components. The
    per-plane loop and the ``std::thread`` worker pool live entirely in
    the C++ binding (:func:`aspclean.clean_cube`); this Python layer only
    validates inputs and forwards them.

    Parameters
    ----------
    residual_cube : numpy.ndarray
        5-D residual array with shape ``(nt, nf, np, ny, nx)``. Must be
        C-contiguous, writeable, and float32 or float64. Updated in
        place with the post-CLEAN residual.
    psf_cube : numpy.ndarray
        5-D PSF array with shape ``(nt, nf, np_psf, ny, nx)`` where
        ``np_psf`` equals ``np`` or is ``1`` (Stokes-I broadcast). Must
        be C-contiguous and share the dtype of ``residual_cube``. Not
        modified.
    model_cube : numpy.ndarray
        5-D model array with shape ``(nt, nf, np, ny, nx)``. Components
        are **added** into this array in place. Must be C-contiguous,
        writeable, and share the dtype of ``residual_cube``.
    deconvolve_params : dict, optional
        Algorithm parameters. The common keys (``gain``, ``max_iter``,
        ``threshold``) are validated by
        :func:`_validate_deconvolve_params`. The following Asp-specific
        keys are read with sensible defaults if present:

        - ``asp_fused_threshold`` : float, residual/strength level below which
          the algorithm fuses to Hogbom-style point cleaning for speed.
          A negative value disables the switch. Default 0.0.
        - ``asp_psf_width`` : float, PSF Gaussian width in pixels used to
          seed the initial scales. ``-1`` estimates it internally.
          Default -1.
        - ``asp_largest_scale`` : int, largest initial scale in pixels.
          ``-1`` uses the default (0, w, 2w, 4w, 8w); a value between 0 and
          the PSF width ``w`` gives the scales 0, ``asp_largest_scale`` and
          ``w`` (as LibRA), and 0 the point scale only. Default -1.
        - ``asp_stop_point_mode`` : int, stop after this many consecutive
          smallest-scale (point) components. ``-1`` disables. Default -1.
        - ``asp_scale_normalization_method`` : int, scale-normalization method,
          1 or 2 (1 is the preferred CASA default). Default 1.
        - ``asp_stop_after_hogbom_run`` : bool, end the model update after a
          Hogbom run of Asp (51 or 510 point components) unless the RMS of
          the residual has fallen, by less than a factor 1.5, since the model
          update started, as CASA and LibRA do. Their residual drifts from
          the true one during a model update; here the residual is the exact
          one, so by default (``False``) the model update goes on to its
          ``threshold_per_cycle``, its iteration limit or the divergence
          test, which takes fewer imaging cycles.
        - ``asp_residual_components`` : bool, start each model update with
          components shaped by the residual (Ma, Zhang & Zhang 2026, A&A 713,
          A164): ``C = R tanh((s R - T) / eps)`` on the mask pixels with
          ``s R >= T``, where ``R`` is the residual, ``s`` the sign of its
          peak ``R_p``, ``T = max(frac |R_p|, threshold_per_cycle)`` and
          ``eps = eps_frac |R_p|``, with ``(frac, eps_frac)`` fitted by least
          squares of the masked residual. They take the residual down to
          ``threshold_per_cycle``, and the Asp iterations go on from there.
          They remove the ring residuals Asp leaves on resolved emission in
          far fewer iterations; on a plane of noise they take up no more
          noise than Asp. Default ``True``.
        - ``asp_scale_significance`` : bool, measure the noise of the
          residual smoothed with each initial scale and, once the peak is
          below ``threshold_per_cycle``, go on cleaning the most significant
          smoothed residual while it is as significant as the threshold is
          at scale 0. The noise is measured on the pixels outside the clean
          mask, without the outermost row and column of the image, sampling
          one in every ``max(1, npix // 400000)`` of the ``npix`` pixels of
          the image (one in 2 at 1024 x 1024, one in 10 at 2048 x 2048).
          With fewer than 100 sampled pixels (no mask, or one that covers
          the image, for example), or a noise of 0 there (a residual that is
          mostly 0 outside the mask), nothing is cleaned below
          ``threshold_per_cycle``. Default ``True``.
        - ``asp_significance`` : float, the significance the smoothed
          residual must reach instead, when ``> 0``. It also needs the noise
          of the residual measured as for ``asp_scale_significance``: without
          it nothing is cleaned below ``threshold_per_cycle``. Default 0.0.
        - ``asp_significance_gain`` : float, the gain of the components cleaned
          below ``threshold_per_cycle`` for their significance. Each is a
          least-squares fit, so any gain up to 1 lowers the misfit; 0.3 needs
          about half the iterations of the gain 0.1 for the same deconvolution
          error (within 3 % on four test skies), 0.5 is worse on
          crescent-like emission.
          Must not exceed 1; ``<= 0`` uses ``gain``. Default 0.3.
        - ``asp_residual_component_min_fraction``,
          ``asp_residual_component_max_epsilon_fraction`` : float, lower bound
          of ``frac`` (upper 0.99) and upper bound of ``eps_frac`` (lower 1e-3)
          in the fit of the residual-shaped components. The lower fraction
          must not exceed 0.99 and the upper epsilon fraction must be at
          least 1e-3. Defaults 0.3 and
          10.0; a lower ``frac`` or a larger ``eps_frac`` makes broad weak
          components that fail on crescent-like emission.
        - ``asp_residual_component_noise_floor`` : float, ``T`` is also at least
          this many times the robust noise of the residual outside the mask.
          Default 2.0.
        - ``asp_residual_component_switch_factor`` : float, hand over to the Asp
          iterations at this multiple of ``threshold_per_cycle``. Default 1.0
          (handing over earlier brings the rings back).
        - ``asp_residual_component_floor_at_threshold`` : bool, keep ``T`` at
          least ``threshold_per_cycle``; without it a component takes residual
          below the threshold (down to ``asp_residual_component_noise_floor``),
          which takes up noise. Default ``True``.
        - ``asp_residual_component_positive_only`` : bool, the residual-shaped
          components take only positive residual (their peak is the largest
          positive residual in the mask); the Asp iterations clean the
          negative residual. Default ``True``.
        - ``asp_no_change_tolerance`` : float, an Asp iteration that changes
          the peak residual by less than this fraction of the previous peak
          counts as no change, and two such iterations switch to a Hogbom
          run. ``0`` keeps CASA's and LibRA's absolute 1e-4 (Jy/beam), which
          counts every iteration once the peak residual is below about a
          mJy/beam. Default 0.
        - ``asp_min_mask_coverage`` : float, the least share of the flux of a
          Gaussian component on the clean mask, at least 0 and below 1. An
          initial scale is searched only on the mask pixels where it has this
          share, so a scale too wide for the mask is not searched; a fit that
          falls short of it is cut back to the widest Gaussian that has it. A
          share of 0.995 takes about 3.3 scale sizes of mask around the centre;
          a source that fills its mask loses its wide scales, which can take
          two to four times the iterations. With 0 only the centre must be on
          the mask. Default 0.995.

        Note: ``clean_box`` is ignored by the Asp algorithm (use a mask
        instead).
    processing_function_threads : int, optional
        Number of ``std::thread`` workers used to run per-plane CLEAN in
        parallel. ``processing_function_threads <= 1`` disables threading.
        Threads beyond the number of planes go to the FFTs of each plane
        (``processing_function_threads // n_planes`` per plane), so a
        single-channel model update uses them too. Default 1.
    mask_cube : numpy.ndarray, optional
        5-D mask array with the same shape as ``residual_cube``. Unlike
        the Hogbom binding (which takes a ``bool`` mask), the Asp binding
        takes a numeric mask of the same dtype as the images (it is
        convolved with each scale internally). A ``bool`` mask is
        converted to that dtype (the only place a copy may be made).
        ``None`` cleans the whole image.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active.

    Returns
    -------
    dict
        Per-plane summary arrays with shape ``(nt, nf, np)`` and keys
        ``iterations_performed`` (int), ``retval`` (int), ``stop_code``
        (int, as for :func:`hogbom_clean`, and 5 for a test of Asp itself:
        optimum strength, end of a Hogbom run, stop point mode),
        ``converged`` (bool), ``diverged`` (bool), ``peak_residual`` (float),
        and ``model_flux`` (float). A plane stops as diverged (``retval`` -3)
        when the RMS of its residual inside the mask has been above
        ``(1 + gain)`` times the lowest RMS of the model update for
        ``max_iter_divergence`` consecutive iterations, or when its peak is
        infinite. Asp has no peak limit: its least-squares components can
        raise the peak of a healthy residual. A plane whose search region (the
        pixels whose mask value is above 0.99, or the whole plane without a
        mask) holds a pixel that is not a number gets no iterations (not
        ``diverged``); pixels outside the search region that are not finite are
        zero during the model update and keep their value. The final residual
        and model cubes are the caller-supplied arrays, updated in place.
        With ``record_iteration_history`` also the iteration history of
        :func:`hogbom_clean`, with one value per component
        (``iteration_component_scale`` -1 for a residual-shaped component).

    Raises
    ------
    ValueError
        If the input arrays are not 5-D, do not share a floating-point
        dtype, or have incompatible shapes, or if ``exact_psf_subtraction``
        is requested (see :func:`validate_exact_psf_subtraction`).
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_model_update,
        )
        from astroviper.processing_functions.imaging.config_check._common import (
            check_kernels,
        )

        check_model_update(
            {"deconvolver": "asp", "deconvolve_params": deconvolve_params or {}},
            mode=CUBE_SINGLE_FIELD,
        )
        check_kernels(kernels)

    deconvolve_params = _validate_deconvolve_params(
        deconvolve_params, input_checked=True
    )

    for name, arr in (
        ("residual_cube", residual_cube),
        ("psf_cube", psf_cube),
        ("model_cube", model_cube),
    ):
        if not isinstance(arr, np.ndarray) or arr.ndim != 5:
            raise ValueError(
                f"{name} must be a 5D numpy array with shape (nt, nf, np, ny, nx)"
            )

    if residual_cube.shape != model_cube.shape:
        raise ValueError(
            "residual_cube and model_cube must have same shape. "
            f"Got {residual_cube.shape} and {model_cube.shape}"
        )

    # PSF cube may broadcast on the polarization axis.
    nt, nf, npol_img, ny, nx = residual_cube.shape
    nt_p, nf_p, npol_psf, ny_p, nx_p = psf_cube.shape
    if (nt_p, nf_p, ny_p, nx_p) != (nt, nf, ny, nx):
        raise ValueError(
            "psf_cube must match residual_cube on (time, frequency, y, x). "
            f"Got psf shape {psf_cube.shape} vs residual shape "
            f"{residual_cube.shape}"
        )
    if npol_psf not in (npol_img, 1):
        raise ValueError(
            "psf_cube polarization axis must equal residual_cube "
            "polarization axis or be 1 (Stokes I broadcast). "
            f"Got np_psf={npol_psf}, np_img={npol_img}"
        )

    if mask_cube is not None and mask_cube.shape != residual_cube.shape:
        raise ValueError(
            "mask_cube must have the same shape as residual_cube. "
            f"Got {mask_cube.shape} and {residual_cube.shape}"
        )

    logger.debug(f"Residual cube shape: {residual_cube.shape}")
    logger.debug(f"PSF cube shape: {psf_cube.shape}")
    logger.debug(
        f"Running Asp CLEAN on cube with processing_function_threads={processing_function_threads}"
    )

    # The Asp binding takes a numeric mask matching the image dtype (it is
    # convolved with each scale). Convert if needed; an empty array means
    # "clean everywhere". ``ascontiguousarray`` is a no-op when the mask is
    # already the right dtype and layout.
    if mask_cube is not None:
        mask_arg = np.ascontiguousarray(mask_cube, dtype=residual_cube.dtype)
    else:
        mask_arg = np.array([], dtype=residual_cube.dtype)

    # Per-plane iteration control: each (time, frequency, polarization) plane
    # is cleaned with its own iteration limit and threshold_per_cycle. Asp uses a
    # float64 threshold_per_cycle regardless of the image dtype.
    max_iter_per_cycle_updated, threshold_per_cycle = _per_plane_per_cycle_limits(
        deconvolve_params, nt, nf, npol_img, np.float64
    )
    # A plane whose search region (mask above the kernel's 0.99) holds a pixel
    # that is not a number gets no iterations, as with the Hogbom kernels.
    search = None if mask_cube is None else mask_cube > 0.99
    start_peak = _hogbom_peak_cube(residual_cube, search, (-1, -1, -1, -1))
    max_iter_per_cycle_updated = np.where(
        np.isnan(start_peak), 0, max_iter_per_cycle_updated
    ).astype(max_iter_per_cycle_updated.dtype)

    clean_cube = aspclean.clean_cube
    if kernels is not None:
        from astroviper._kernels import resolve

        clean_cube = resolve(kernels, "asp", "clean_cube")

    return clean_cube(
        residual=residual_cube,
        psf=psf_cube,
        model=model_cube,
        mask=mask_arg,
        gain=deconvolve_params["gain"],
        threshold_per_cycle=threshold_per_cycle,
        max_iter_per_cycle_updated=max_iter_per_cycle_updated,
        asp_fused_threshold=deconvolve_params.get("asp_fused_threshold", 0.0),
        asp_psf_width=deconvolve_params.get("asp_psf_width", -1.0),
        asp_largest_scale=deconvolve_params.get("asp_largest_scale", -1),
        asp_stop_point_mode=deconvolve_params.get("asp_stop_point_mode", -1),
        asp_scale_normalization_method=deconvolve_params.get(
            "asp_scale_normalization_method", 1
        ),
        processing_function_threads=int(processing_function_threads),
        asp_stop_after_hogbom_run=bool(
            deconvolve_params.get("asp_stop_after_hogbom_run", False)
        ),
        asp_min_mask_coverage=float(
            deconvolve_params.get("asp_min_mask_coverage", 0.995)
        ),
        # Options beyond CASA and LibRA (off by default in the kernel).
        asp_scale_significance=bool(
            deconvolve_params.get("asp_scale_significance", True)
        ),
        asp_significance=float(deconvolve_params.get("asp_significance", 0.0)),
        asp_residual_components=bool(
            deconvolve_params.get("asp_residual_components", True)
        ),
        asp_residual_component_noise_floor=float(
            deconvolve_params.get("asp_residual_component_noise_floor", 2.0)
        ),
        asp_residual_component_min_fraction=float(
            deconvolve_params.get("asp_residual_component_min_fraction", 0.3)
        ),
        asp_residual_component_max_epsilon_fraction=float(
            deconvolve_params.get("asp_residual_component_max_epsilon_fraction", 10.0)
        ),
        asp_residual_component_switch_factor=float(
            deconvolve_params.get("asp_residual_component_switch_factor", 1.0)
        ),
        asp_residual_component_floor_at_threshold=bool(
            deconvolve_params.get("asp_residual_component_floor_at_threshold", True)
        ),
        asp_significance_gain=float(
            deconvolve_params.get("asp_significance_gain", 0.3)
        ),
        asp_residual_component_positive_only=bool(
            deconvolve_params.get("asp_residual_component_positive_only", True)
        ),
        asp_no_change_tolerance=float(
            deconvolve_params.get("asp_no_change_tolerance", 0.0)
        ),
        record_iteration_history=bool(
            deconvolve_params.get("record_iteration_history", False)
        ),
        **_divergence_kwargs(deconvolve_params, asp=True),
    )
