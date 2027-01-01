import functools
import math
import time

import numpy as np
import toolviper.utils.logger as logger
import xarray as xr

from astroviper.processing_functions.image_analysis import image_statistics as imgstats
from astroviper.processing_functions.image_analysis.make_mask import (
    primary_beam_of_noise,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers import (
    aspclean,
    hogbom,
)
from astroviper.processing_functions.imaging.model_update.fit_point_sources import (
    fit_point_sources,
)
from astroviper.processing_functions.imaging.residual_update.sky_model_pixels import (
    with_pixels,
)
from astroviper.processing_functions.imaging.utils.cycle_control import (
    record_cycle_time,
)
from astroviper.processing_functions.imaging.utils.imaging_dict import (
    COMPONENT_COUNT_FIELDS,
    ITERATION_HISTORY_FIELDS,
    add_to_imaging_dict,
)
from astroviper.processing_functions.imaging.utils.row_blocks import copy_planes
from astroviper.processing_functions.imaging.utils.shared_planes import (
    one_of_shared_planes,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    point_source_flux_by_sign,
)
from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)
from astroviper.utils.param_docs import shares_param_docs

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


@shares_param_docs
def validate_deconvolve_params(deconvolve_params, *, input_checked=False):
    """
    Validate a deconvolution parameter dict and fill in defaults.

    Parameters
    ----------
    deconvolve_params : dict or None
        Parameter dict, not modified. If ``None``, a fresh dict of defaults is
        returned.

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
          controller sets it. Not filled in here; without it the model update
          uses ``min(max_iter_per_cycle, max_iter)``.
        - ``threshold_per_cycle`` : float or ``(nt, nf, np)`` array, stopping
          threshold of each plane for this model update, as the cycle
          controller sets it. Not filled in here; without it the model update
          uses ``threshold``.
        - ``refinement_threshold_per_cycle`` : float or ``(nt, nf, np)`` array,
          the lower level of the point sources that the model has already
          (:mod:`~astroviper.processing_functions.imaging.model_update.model_update_levels`),
          as the cycle controller sets it. Hogbom only, read by
          :func:`deconvolve` only. Without it a model update has one level.
        - ``max_point_sources`` : int, length of the list of point sources
          between the pixels
          (:mod:`~astroviper.processing_functions.visibility_prediction.point_source_list`).
          Above 0 a model update fits them first. Read by :func:`deconvolve`
          only. Without it the sky model has no list.
        - ``primary_beam_limit`` : float in ``[0, 1]``, primary-beam mask
          cutoff: no pixel with a smaller primary beam is cleaned (used to build the
          deconvolution mask, *not* the deconvolver stopping threshold).
          Default 0.0.
        - ``clean_box`` : 4-tuple ``(xmin, xmax, ymin, ymax)`` with exclusive
          upper bounds. The x axis follows ``m`` and y follows ``l``; the
          nonempty rectangle must fit the image. Default
          ``(-1, -1, -1, -1)`` meaning the full image.
        - ``min_psf_fraction`` and ``max_psf_fraction`` : float in ``[0, 1]``,
          the first not above the second, recorded per plane in the
          imaging_dict for cycle control (see :func:`create_imaging_dict`).
          Defaults 0.05 and 0.8.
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
          :func:`~astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function.make_subtraction_point_spread_function_single_field`
          makes it. Read by :func:`deconvolve` only.
        - ``region_psf_xds`` : xarray.Dataset, the PSFs of the regions of a mosaic, as
          :func:`~astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions.make_region_point_spread_functions`
          makes them. Read by :func:`deconvolve` only, which then cleans region by region.
          ``clean_box``, ``record_iteration_history`` and ``exact_psf_subtraction`` need
          one PSF for the image and are refused beside it.
        - ``keep_residual`` : bool, leave the residual image as it is, and clean a copy of
          one plane after the other, or of all planes with ``max_point_sources``: the fit
          needs them at once. Only with ``region_psf_xds``, where the planes follow each
          other in any case. The imaging cycles set it: the rule for the length of a change
          of the sky model needs the residual from before the model update. Read by
          :func:`deconvolve` only. Default ``False``.
        - ``asp_stop_after_hogbom_run`` : bool, end an Asp model update after
          a Hogbom run as CASA and LibRA do (see :func:`asp_clean`). Default
          ``False``.
        - ``asp_residual_components`` : bool, start each Asp model update with
          components shaped by the residual (see :func:`asp_clean`). Default
          ``True``.
        - ``asp_scale_significance`` : bool, let Asp clean a smoothed residual
          that is significant at its scale below the threshold (see
          :func:`asp_clean`). Default ``True``.

    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.

    Returns
    -------
    dict
        A new dict: the defaults given above, updated with
        ``deconvolve_params``.

    Raises
    ------
    ValueError
        If ``input_checked`` is ``False`` and a key is unknown or a supplied
        value is outside its allowed range.
    TypeError
        If ``input_checked`` is ``False`` and a supplied value has the wrong
        type.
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
        "keep_residual": False,
        "asp_stop_after_hogbom_run": False,
        "asp_residual_components": True,
        "asp_scale_significance": True,
    }

    # Defaults are effective kernel inputs, not additions to the caller's config.
    return {**default_params, **deconvolve_params}


def divergence_factors(gain):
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
        Validated deconvolution parameters (:func:`validate_deconvolve_params`).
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
        ``divergence_peak_factor`` (see :func:`divergence_factors`).
    """
    rms_factor, peak_factor = divergence_factors(deconvolve_params["gain"])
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
    scalar or an ``(nt, nf, npol)`` array (supplied by
    ``get_per_cycle_limits``, indexed ``(time, frequency, polarization)``).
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


def _plane_peak_abs_signed(arr, mask=None, processing_function_threads=1):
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
    return imgstats.plane_peak_abs_signed(arr, mask, processing_function_threads)


def _peaks(residual, mask, processing_function_threads):
    """The residual with the largest absolute value inside the mask and in the whole plane,
    each ``[time, frequency, polarization]``."""
    peak, peak_nomask = np.zeros((2, *residual.shape[:-2]))
    of_each = max(1, processing_function_threads // peak.size)

    def of_plane(plane):
        inside = None if mask is None else mask[plane]
        peak[plane] = _plane_peak_abs_signed(residual[plane], inside, of_each)
        peak_nomask[plane] = _plane_peak_abs_signed(residual[plane], None, of_each)

    imgstats.for_planes(of_plane, residual, processing_function_threads)
    return peak, peak_nomask


def _model_flux(model, processing_function_threads):
    """The sum of each plane of the model, ``[time, frequency, polarization]``."""
    model_flux = np.zeros(model.shape[:-2])

    def of_plane(plane):
        model_flux[plane] = float(model[plane].sum())

    imgstats.for_planes(of_plane, model, processing_function_threads)
    return model_flux


def _statistics_after_update(
    residual, mask, processing_function_threads, primary_beam, primary_beam_limit
):
    """What :func:`create_imaging_dict` needs of the residual after a model update."""
    peakres, peakres_nomask = _peaks(residual, mask, processing_function_threads)
    return {
        **imgstats.cube_residual_statistics(
            residual,
            mask,
            processing_function_threads,
            primary_beam,
            primary_beam_limit,
        ),
        "peakres": peakres,
        "peakres_nomask": peakres_nomask,
    }


def starting_statistics(
    img_xds: xr.Dataset,
    image_data_group_in_name: str,
    image_data_group_out_name: str,
    zero_model: bool,
    processing_function_threads: int = 1,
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
        If ``True``, the pixels of the starting model are assumed to be all
        zeros and are not read for ``start_model_flux``.
    processing_function_threads : int, optional
        Number of planes at a time.

    Returns
    -------
    dict
        Dictionary with keys ``start_peakres``, ``start_peakres_nomask``,
        and ``start_model_flux`` — each a ``(nt, nf, np)`` float64 array. The
        model flux is that of the pixels and of the listed point sources, these
        times the primary beam.
        Suitable for merging into the ``selected_calculations`` argument
        of :func:`create_imaging_dict`.
    """
    residual_data_group = img_xds.attrs["data_groups"][image_data_group_in_name]
    model_data_group = img_xds.attrs["data_groups"][image_data_group_out_name]

    residual_arr = img_xds[residual_data_group["sky"]].values
    model_arr = img_xds[model_data_group["sky"]].values

    mask_name = residual_data_group.get("mask", None)
    mask_arr = img_xds[mask_name].values if mask_name in img_xds else None

    start_peakres, start_peakres_nomask = _peaks(
        residual_arr, mask_arr, processing_function_threads
    )
    if zero_model:
        start_model_flux = np.zeros(model_arr.shape[:-2])
    else:
        start_model_flux = _model_flux(model_arr, processing_function_threads)
    start_model_flux += sum(
        point_source_flux_by_sign(
            img_xds, image_data_group_in_name, image_data_group_out_name
        )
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
    processing_function_threads: int = 1,
):
    """
    Build the per-plane ``imaging_dict`` summarizing a CLEAN run.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset providing the model via the output data group, plus the
        ``time``, ``frequency``, and ``polarization`` coordinates.
    image_data_group_in_name : str
        Name of the data group with the primary beam, for the flux of the listed
        point sources.
    image_data_group_out_name : str
        Name of the modified output data group whose ``"sky"`` key
        resolves to the post-CLEAN model variable.
    deconvolve_params : dict
        Validated deconvolution parameter dict; ``max_iter``, ``gain`` and, for
        two levels, ``refinement_fraction`` are recorded per plane, along with
        the ``threshold_per_cycle`` each plane was cleaned to (the per-plane
        array or scalar in the dict, else the absolute ``threshold``).
    selected_calculations : dict
        Precomputed inputs for the return dict. Required keys:

        - ``iters`` : ``(nt, nf, np)`` int array of iterations performed.
        - ``start_peakres`` : ``(nt, nf, np)`` masked starting peaks.
        - ``start_peakres_nomask`` : ``(nt, nf, np)`` unmasked starting peaks.
        - ``start_model_flux`` : ``(nt, nf, np)`` starting model fluxes.
        - ``min_psf_fraction``, ``max_psf_fraction``, ``max_psf_sidelobe``
        - ``masksum`` : ``(nt, nf, np)`` per-plane count of valid (unmasked)
          pixels.
        - ``peakres``, ``peakres_nomask`` and the statistics of
          :data:`~astroviper.processing_functions.image_analysis.image_statistics.RESIDUAL_STATISTICS` :
          ``(nt, nf, np)``, of the residual after the model update.

        Optional key: ``stop_code``, an ``(nt, nf, np)`` int array of the
        reason the deconvolver ended each plane's model update (its iteration
        control stop code: 0 did not run, 1 spent
        ``max_iter_per_cycle_updated``, 2 reached ``threshold_per_cycle``, 4
        diverged, 5 a test of the deconvolver itself). Every plane's
        ``stop_code`` placeholder carries it as the model update stop code,
        which cycle control keeps when it stamps the imaging
        stop code, and its ``model_update_stop_code`` field records it, so
        that the merged record holds the code of every model update.

        Optional keys: the iteration history of the deconvolver
        (``iteration_peak_residual``, ``iteration_residual_rms``,
        ``iteration_component_l``, ``iteration_component_m``,
        ``iteration_component_scale`` and ``iteration_component_flux``),
        nested lists indexed ``[t][f][p]`` of 1-D float64 arrays with one
        value per component (see :func:`hogbom_clean`); every plane's entry
        gets its arrays and ``iteration_model_flux``, its model flux when the
        iterations started plus the cumulative sum of its component fluxes.
        This model flux is ``model_flux_before_iterations``, an
        ``(nt, nf, np)`` array, and ``start_model_flux`` without it: the fit
        of the listed point sources comes before the iterations.
        The component counts of the deconvolver
        (:data:`~astroviper.processing_functions.imaging.utils.imaging_dict.COMPONENT_COUNT_FIELDS`),
        ``(nt, nf, np)`` int arrays, are recorded per plane as well.
    processing_function_threads : int, optional
        Number of planes at a time.

    Returns
    -------
    dict
        Per-plane deconvolution statistics keyed by
        ``Key(time, pol, chan)``.
    """
    model_data_group = img_xds.attrs["data_groups"][image_data_group_out_name]
    model_arr = img_xds[model_data_group["sky"]].values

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
    residual_statistics = {
        field: selected_calculations[field] for field in imgstats.RESIDUAL_STATISTICS
    }
    peakres = selected_calculations["peakres"]
    peakres_nomask = selected_calculations["peakres_nomask"]
    model_flux_positive, model_flux_negative = imgstats.cube_flux_by_sign(
        model_arr, processing_function_threads
    )
    model_flux = _model_flux(model_arr, processing_function_threads)
    # The model flux is that of the pixels and of the listed point sources.
    listed_positive, listed_negative = point_source_flux_by_sign(
        img_xds, image_data_group_in_name, image_data_group_out_name
    )
    model_flux_positive += listed_positive
    model_flux_negative += listed_negative
    model_flux += listed_positive + listed_negative
    model_flux_before_iterations = selected_calculations.get(
        "model_flux_before_iterations", start_model_flux
    )
    if stop_code is not None:
        from astroviper.processing_functions.imaging.utils.cycle_control import (
            IMAGING_CONTINUE,
            StopCode,
        )

    # Record the threshold_per_cycle each plane was actually cleaned to: cycle
    # control supplies a per-plane array; standalone callers a scalar (or
    # nothing, in which case the absolute ``threshold`` applies).
    threshold_per_cycle_used = deconvolve_params.get("threshold_per_cycle", None)
    if threshold_per_cycle_used is None:
        threshold_per_cycle_used = deconvolve_params.get("threshold", None)
    threshold_per_cycle_is_per_plane = np.ndim(threshold_per_cycle_used) > 0
    refinement_threshold = deconvolve_params.get("refinement_threshold_per_cycle")
    if refinement_threshold is not None:
        refinement_threshold = np.broadcast_to(refinement_threshold, iters.shape)

    imaging_dict = {}

    for tt in range(ntime):
        for nn in range(nchan):
            for pp in range(npol):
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
                    "model_flux": float(model_flux[tt, nn, pp]),
                    "start_peakres": start_peakres[tt, nn, pp],
                    "start_peakres_nomask": start_peakres_nomask[tt, nn, pp],
                    "peakres": float(peakres[tt, nn, pp]),
                    "peakres_nomask": float(peakres_nomask[tt, nn, pp]),
                    "masksum": int(masksum[tt, nn, pp]),
                }
                if refinement_threshold is not None:
                    returnvals["refinement_threshold_per_cycle"] = float(
                        refinement_threshold[tt, nn, pp]
                    )
                    if "refinement_fraction" in deconvolve_params:
                        returnvals["refinement_fraction"] = deconvolve_params[
                            "refinement_fraction"
                        ]
                if stop_code is not None:
                    # The code of every model update; ``stop_code`` keeps
                    # only that of the last one that ran.
                    returnvals["model_update_stop_code"] = int(stop_code[tt, nn, pp])
                for field, history in iteration_history.items():
                    returnvals[field] = history[tt][nn][pp]
                if iteration_history:
                    returnvals["iteration_model_flux"] = model_flux_before_iterations[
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

                add_to_imaging_dict(imaging_dict, returnvals, time=tt, pol=pp, chan=nn)

    return imaging_dict


def deconvolve(
    img_xds: xr.Dataset = None,
    deconvolver: str = "hogbom",
    deconvolve_params: dict | None = None,
    processing_function_threads: int = 1,
    image_data_group_in_name: str = "residual",
    image_data_group_out_name: str = "model",
    image_data_group_out_modified: dict | None = None,
    *,
    n_planes_at_once: int | None = None,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """
    Deconvolve a residual image cube, in place, with planes parallelized
    in C++.

    The residual and model image variables of ``img_xds`` are mutated in
    place: the residual has CLEAN components subtracted from it, unless
    ``deconvolve_params["keep_residual"]``, and the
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
        model variables are updated in place, the residual not with
        ``deconvolve_params["keep_residual"]``.
    deconvolver : str, optional
        Deconvolver to use. ``"hogbom"`` (default) for Hogbom
        CLEAN or ``"asp"`` for Adaptive Scale Pixel CLEAN.
    deconvolve_params : dict, optional
        Algorithm-specific parameters. See
        :func:`validate_deconvolve_params` for the common keys and
        defaults. The ``"asp"`` deconvolver additionally honours the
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
    n_planes_at_once : int or None, optional
        The most planes cleaned at the same time, at least 1; ``None``
        (default) for as many as ``processing_function_threads``. The result
        does not depend on it. With fewer planes at once ``asp`` needs less
        memory, and its FFTs get the threads that are left; ``hogbom`` only
        takes longer.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active.

    Returns
    -------
    imaging_dict : dict
        Per-plane deconvolution statistics, keyed by
        ``Key(time, pol, chan)``. Each entry contains iteration count, peak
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
        If ``deconvolver`` is not recognized, if the PSF polarization
        dimension is incompatible with the image polarization dimension,
        if ``exact_psf_subtraction`` is requested from the Asp deconvolver
        (see :func:`~astroviper.processing_functions.imaging.config_check.param_check_model_update.check_deconvolver_capability`), or if
        ``exact_psf_subtraction`` is set without a ``subtraction_psf_cube``
        of the PSF's ``(time, frequency, polarization)`` shape and twice the
        image size, or if ``region_psf_xds`` is for other times, channels or
        pixels than those of the image.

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
    - With ``deconvolve_params["region_psf_xds"]`` each region of the image is cleaned
      with its own PSF
      (:func:`~astroviper.processing_functions.imaging.model_update.model_update_by_regions.model_update_by_regions`),
      and the PSF of the image is not used.
    - With ``deconvolve_params["max_point_sources"]`` above 0 the point sources
      between the pixels are fitted first
      (:func:`~astroviper.processing_functions.imaging.model_update.fit_point_sources.fit_point_sources`).
      This changes the list of the sky model, which it makes if there is none, the
      residual, and the pixels of the model where a new source takes the place of
      components. The deconvolver cleans what is left, down to a level that can be
      above ``threshold_per_cycle``. The image needs Stokes I and flat noise, as
      the imager with beam models makes it (``sky_convention``).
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
        from astroviper.processing_functions.imaging.config_check.common import (
            check_kernels,
        )

        check_model_update(
            {
                "deconvolver": deconvolver,
                "deconvolve_params": deconvolve_params or {},
                "n_planes_at_once": n_planes_at_once,
            },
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
    # The regions of a mosaic have one level, that of cycle control.
    max_sidelobe_name = data_group_out.get(
        "max_sidelobe_all_regions", data_group_out["max_sidelobe_point_spread_function"]
    )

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

    region_psf_xds = (deconvolve_params or {}).get("region_psf_xds")
    if region_psf_xds is not None:
        nt, nf, _, n_l, n_m = img_xds[residual_name].shape
        squares_end = region_psf_xds.SQUARE_PIXELS.values[:, 1::2].max(axis=0)
        got = (*region_psf_xds.POINT_SPREAD_FUNCTION.shape[:2], *squares_end.tolist())
        if got != (nt, nf, n_l, n_m):
            raise ValueError(
                "deconvolve_params['region_psf_xds'] must be for the times, channels and "
                f"pixels of the image, {(nt, nf, n_l, n_m)}, got {got}."
            )

    if model_name not in img_xds.data_vars:
        img_xds[model_name] = with_pixels(img_xds[residual_name], {})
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

    deconvolve_params = validate_deconvolve_params(
        deconvolve_params, input_checked=True
    )
    keep_residual = deconvolve_params["keep_residual"]
    if keep_residual and region_psf_xds is None:
        raise ValueError("keep_residual = True needs region_psf_xds.")

    max_psf_fraction = deconvolve_params["max_psf_fraction"]
    min_psf_fraction = deconvolve_params["min_psf_fraction"]
    positive_only = "asp_residual_component_positive_only"
    if deconvolve_params.get(positive_only, True) is None:
        stokes = img_xds.polarization.values.tolist()
        deconvolve_params[positive_only] = tuple(name == "I" for name in stokes)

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
    psf_arr = one_of_shared_planes(
        img_xds[psf_name].values
        if subtraction_psf_cube is None
        else subtraction_psf_cube
    )
    model_arr = img_xds[model_name].values
    max_psf_sidelobe = img_xds[
        max_sidelobe_name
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
        processing_function_threads=processing_function_threads,
    )

    limits = _per_plane_per_cycle_limits(
        deconvolve_params, *residual_arr.shape[:3], np.float64
    )

    # The point sources between the pixels come first. The deconvolver cleans what is left.
    of_point_sources = {}
    if deconvolve_params.get("max_point_sources"):
        start = time.time()
        if keep_residual:
            # The fit takes all planes of a channel together.
            copied = np.empty_like(residual_arr)
            copy_planes(copied, residual_arr, processing_function_threads)
            residual_arr = copied
        of_point_sources = fit_point_sources(
            img_xds,
            residual_arr,
            psf_arr,
            _mask_in_box(mask_arr, deconvolve_params["clean_box"], residual_arr.shape),
            limits[1],
            limits[0] > 0,
            deconvolve_params,
            processing_function_threads,
            image_data_group_in_name,
            image_data_group_out_name,
        )
        threshold_per_cycle = of_point_sources.pop("threshold_per_cycle")
        lower = deconvolve_params.get("refinement_threshold_per_cycle")
        if lower is not None:
            # A plane with one level keeps one.
            deconvolve_params["refinement_threshold_per_cycle"] = np.where(
                lower < limits[1], lower, threshold_per_cycle
            )
        deconvolve_params["threshold_per_cycle"] = threshold_per_cycle
        limits = limits[0], threshold_per_cycle
        t_fit_point_sources = time.time() - start
        if deconvolve_params.get("record_iteration_history"):
            start_stats["model_flux_before_iterations"] = sum(
                imgstats.cube_flux_by_sign(model_arr, processing_function_threads)
            ) + sum(
                point_source_flux_by_sign(
                    img_xds, image_data_group_in_name, image_data_group_out_name
                )
            )

    # Drive the CLEAN loop in C++. The helper owns the full
    # (time, frequency, polarization) iteration and the parallel worker
    # pool.

    from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
        DECONVOLVERS,
    )
    from astroviper.processing_functions.imaging.model_update.model_update_by_regions import (
        diverged_windows_message,
        model_update_by_regions,
    )
    from astroviper.processing_functions.imaging.model_update.model_update_levels import (
        make_ring,
        model_update_in_levels,
    )

    refinement_threshold = deconvolve_params.get("refinement_threshold_per_cycle")
    if refinement_threshold is not None:
        _check_mask_type(mask_arr)
        role = "beam_fit_params_point_spread_function"
        if role not in data_group_in:
            raise ValueError(
                "refinement_threshold_per_cycle needs the clean beam, but the data group "
                f"{image_data_group_in_name!r} has no {role!r}."
            )
        beams = img_xds[data_group_in[role]].values
        refinement_threshold = np.broadcast_to(
            refinement_threshold, residual_arr.shape[:3]
        )
    beam_of_noise = primary_beam_of_noise(img_xds, image_data_group_in_name)

    def update(planes, residual_cube):
        """Run the model update of the ``planes``, three slices of the cube, whose residual
        is ``residual_cube``. Changes it and the model in place. Returns what the deconvolver
        does and the statistics of the residual after it."""
        model_cube = model_arr[planes]
        mask_of_planes = None if mask_arr is None else mask_arr[planes]
        params = dict(deconvolve_params)
        if isinstance(params.get(positive_only), tuple):
            params[positive_only] = params[positive_only][planes[2]]
        if np.ndim(params.get("threshold")) > 0:
            of_all = np.broadcast_to(params["threshold"], residual_arr.shape[:3])
            params["threshold"] = of_all[planes]

        def clean(mask_cube, max_iter_per_cycle_updated, threshold_per_cycle):
            """Run the deconvolver once for all of these planes."""
            if region_psf_xds is not None:
                return model_update_by_regions(
                    deconvolver,
                    region_psf_xds.isel(time=planes[0], frequency=planes[1]),
                    residual_cube,
                    model_cube,
                    mask_cube,
                    max_iter_per_cycle_updated,
                    threshold_per_cycle,
                    params,
                    processing_function_threads,
                    n_planes_at_once=n_planes_at_once,
                    kernels=kernels,
                )
            return DECONVOLVERS[deconvolver].deconvolve(
                residual_cube=residual_cube,
                psf_cube=psf_arr,
                model_cube=model_cube,
                deconvolve_params={
                    **params,
                    "max_iter_per_cycle_updated": max_iter_per_cycle_updated,
                    "threshold_per_cycle": threshold_per_cycle,
                },
                processing_function_threads=processing_function_threads,
                mask_cube=mask_cube,
                n_planes_at_once=n_planes_at_once,
                kernels=kernels,
                input_checked=True,
            )

        of_planes = [limit[planes] for limit in limits]
        if refinement_threshold is None:
            results = clean(mask_of_planes, *of_planes)
        else:
            of_beams = planes if beams.shape[2] > 1 else planes[:2]
            selected_beams = beams[of_beams]
            cell = [np.diff(img_xds[axis].values[:2]).item() for axis in ("l", "m")]
            results = model_update_in_levels(
                clean,
                residual_cube[:, :, :, None],
                model_cube[:, :, :, None],
                _mask_in_box(
                    mask_of_planes, deconvolve_params["clean_box"], residual_cube.shape
                ),
                *of_planes,
                refinement_threshold[planes],
                lambda time, channel, polarization: make_ring(
                    selected_beams[
                        time, channel, polarization % selected_beams.shape[2]
                    ],
                    cell,
                ),
            )
        statistics = _statistics_after_update(
            residual_cube,
            mask_of_planes,
            processing_function_threads,
            None if beam_of_noise is None else beam_of_noise[planes],
            deconvolve_params.get("primary_beam_limit", 0.0),
        )
        return {**results, **statistics}

    if keep_residual:
        is_copy = bool(of_point_sources)
        results = _update_in_copies(
            update, residual_arr, processing_function_threads, is_copy
        )
    else:
        results = update(3 * (slice(None),), residual_arr)
    n_diverged_windows = results.get("n_diverged_windows")
    if n_diverged_windows is not None and n_diverged_windows.any():
        # The caller sees one part of the image, and only this model update. A warning for
        # the whole run comes from its record (wide_field_warnings).
        logger.debug(diverged_windows_message(deconvolver, n_diverged_windows))

    iters = np.asarray(results["iterations_performed"])
    # Every Hogbom component is a point.
    results.setdefault("n_point_components", iters)
    results.setdefault("n_scale_components", np.zeros_like(iters))
    results.update(of_point_sources)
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
                for field in (
                    *ITERATION_HISTORY_FIELDS,
                    *COMPONENT_COUNT_FIELDS,
                    *imgstats.RESIDUAL_STATISTICS,
                    "peakres",
                    "peakres_nomask",
                )
                if field in results
            },
        },
        processing_function_threads=processing_function_threads,
    )
    if of_point_sources:
        record_cycle_time(imaging_dict, "t_fit_point_sources", t_fit_point_sources)
    return imaging_dict


def n_planes_copied(n_polarization, image_shape):
    """
    How many planes a model update with ``keep_residual`` copies and cleans at once.

    Large ones follow each other: then all threads take one plane. The threads would spend
    a good part of their time on starting for the statistics of small ones. The fit of the
    listed point sources comes before and needs a copy of all planes. Then no other copy is
    made, and so many planes are cleaned at once.

    Parameters
    ----------
    n_polarization : int
    image_shape : sequence of int, [2]
        Pixels along ``l`` and ``m``.

    Returns
    -------
    int
        Those of one time and channel that have together at most four million pixels, or one.
    """
    return min(n_polarization, max(1, (1 << 22) // math.prod(image_shape)))


def _update_in_copies(
    update, residual_cube, processing_function_threads, is_copy=False
):
    """Run the model update of :func:`n_planes_copied` planes after the other, each time with
    a copy of their residual, or with the residual itself if this is a copy.

    ``update`` takes the three slices of the planes and their residual, which it changes.
    Returns its results for all planes. No plane has an iteration history."""
    results = {}
    *n_time_channel, n_polarization = residual_cube.shape[:3]
    n_at_once = n_planes_copied(n_polarization, residual_cube.shape[3:])
    if not is_copy:
        copied = np.empty_like(residual_cube[:1, :1, :n_at_once])
    for i_time, i_channel in np.ndindex(*n_time_channel):
        for first in range(0, n_polarization, n_at_once):
            last = min(first + n_at_once, n_polarization)
            planes = np.s_[i_time : i_time + 1, i_channel : i_channel + 1, first:last]
            residual = residual_cube[planes]
            if not is_copy:
                copy = copied[:, :, : last - first]
                copy_planes(copy, residual, processing_function_threads)
                residual = copy
            for name, value in update(planes, residual).items():
                of_all = results.setdefault(
                    name, np.zeros(residual_cube.shape[:3], np.asarray(value).dtype)
                )
                of_all[planes] = value
    return results


def _check_mask_type(mask_cube):
    """Refuse a clean mask that the Hogbom binding refuses. The steps of a model update give
    the binding masks of their own, so it does not see this one."""
    if mask_cube is None:
        return
    if mask_cube.dtype != bool:
        raise RuntimeError(
            f"mask has wrong dtype; expected bool, got {mask_cube.dtype}; no implicit "
            "conversion is performed"
        )
    if not mask_cube.flags.c_contiguous:
        raise RuntimeError("mask must be C-contiguous (no copy is made)")


def _slices_of_box(clean_box, ny, nx):
    """The rows and the columns of ``clean_box`` in an image of ``ny`` x ``nx`` pixels."""
    xbeg, xend, ybeg, yend = (-1, -1, -1, -1) if clean_box is None else clean_box
    xbeg = 0 if xbeg == -1 else max(0, min(xbeg, nx - 1))
    xend = nx if xend == -1 else max(xbeg + 1, min(xend, nx))
    ybeg = 0 if ybeg == -1 else max(0, min(ybeg, ny - 1))
    yend = ny if yend == -1 else max(ybeg + 1, min(yend, ny))
    return slice(ybeg, yend), slice(xbeg, xend)


def _mask_in_box(mask_cube, clean_box, shape):
    """The clean mask of a cube of ``shape`` without the pixels outside of ``clean_box``. It
    is ``mask_cube`` itself, which can be ``None``, if the box is the whole image."""
    box = _slices_of_box(clean_box, *shape[-2:])
    if box == _slices_of_box(None, *shape[-2:]):
        return mask_cube
    in_box = np.zeros(shape, dtype=bool)
    in_box[(..., *box)] = True if mask_cube is None else mask_cube[(..., *box)]
    return in_box


def _hogbom_peak_cube(residual_cube, mask_cube, clean_box):
    """Return the absolute residual peak in each CLEAN search region.

    Every plane is scanned in blocks of rows, so no copy of the cube or of a
    plane is made.
    """
    box = _slices_of_box(clean_box, *residual_cube.shape[-2:])
    plane_shape = residual_cube.shape[:-2]
    peak = np.zeros(plane_shape, dtype=np.float64)
    for index in np.ndindex(plane_shape):
        plane = residual_cube[index][box]
        mask = None if mask_cube is None else mask_cube[index][box]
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


def _check_cubes(residual_cube, psf_cube, model_cube, mask_cube, allow_twice_psf):
    """Refuse residual, PSF, model and mask cubes that do not fit together.

    The checks of :func:`hogbom_clean`, :func:`hogbom_clean_many_threads`
    and :func:`asp_clean`; ``allow_twice_psf`` also accepts a PSF of twice
    the image size, as the Hogbom kernels do.
    """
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
    if allow_twice_psf:
        if (nt_p, nf_p) != (nt, nf) or (ny_p, nx_p) not in (
            (ny, nx),
            (2 * ny, 2 * nx),
        ):
            raise ValueError(
                "psf_cube must match residual_cube on (time, frequency, y, x), or "
                "on (time, frequency) with twice its (y, x) size. "
                f"Got psf shape {psf_cube.shape} vs residual shape "
                f"{residual_cube.shape}"
            )
    elif (nt_p, nf_p, ny_p, nx_p) != (nt, nf, ny, nx):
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


def _hogbom_clean(
    entry,
    deconvolver,
    residual_cube,
    psf_cube,
    model_cube,
    deconvolve_params,
    processing_function_threads,
    mask_cube,
    input_checked,
    *,
    n_planes_at_once: int | None = None,
    kernels: str | dict | None = None,
):
    """The body of :func:`hogbom_clean` and :func:`hogbom_clean_many_threads`.

    ``entry`` is the name of the function's Hogbom kernel in ``hogbom`` and
    ``deconvolver`` the function's deconvolver name.

    Parameters
    ----------
    n_planes_at_once : int or None, optional
        The most planes that ``clean_cube`` cleans at the same time; the
        many-threads kernel cleans all planes together.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_model_update,
        )
        from astroviper.processing_functions.imaging.config_check.common import (
            check_kernels,
        )

        check_model_update(
            {
                "deconvolver": deconvolver,
                "deconvolve_params": deconvolve_params or {},
                "n_planes_at_once": n_planes_at_once,
            },
            mode=CUBE_SINGLE_FIELD,
        )
        check_kernels(kernels)

    deconvolve_params = validate_deconvolve_params(
        deconvolve_params, input_checked=True
    )

    _check_cubes(residual_cube, psf_cube, model_cube, mask_cube, allow_twice_psf=True)
    nt, nf, npol_img = residual_cube.shape[:3]

    logger.debug(
        f"Running {deconvolver} on a residual cube of shape {residual_cube.shape} "
        f"with a PSF cube of shape {psf_cube.shape} and "
        f"processing_function_threads={processing_function_threads}"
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

    clean_cube = getattr(hogbom, entry)
    if kernels is not None:
        from astroviper._kernels import resolve

        clean_cube = resolve(kernels, "hogbom", entry)
    if entry == "clean_cube":
        clean_cube = functools.partial(clean_cube, n_planes_at_once=n_planes_at_once)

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


def hogbom_clean(
    residual_cube: np.ndarray,
    psf_cube: np.ndarray,
    model_cube: np.ndarray,
    deconvolve_params: dict | None = None,
    processing_function_threads: int = 1,
    mask_cube: np.ndarray | None = None,
    *,
    n_planes_at_once: int | None = None,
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
        Algorithm parameters. See :func:`validate_deconvolve_params`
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
    n_planes_at_once : int or None, optional
        The most planes cleaned at the same time, at least 1; ``None``
        (default) for as many as ``processing_function_threads``. The result
        does not depend on it.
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
    diverged (cycle control, see ``check_convergence``).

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
    return _hogbom_clean(
        "clean_cube",
        "hogbom",
        residual_cube,
        psf_cube,
        model_cube,
        deconvolve_params,
        processing_function_threads,
        mask_cube,
        input_checked,
        n_planes_at_once=n_planes_at_once,
        kernels=kernels,
    )


def hogbom_clean_many_threads(
    residual_cube: np.ndarray,
    psf_cube: np.ndarray,
    model_cube: np.ndarray,
    deconvolve_params: dict | None = None,
    processing_function_threads: int = 1,
    mask_cube: np.ndarray | None = None,
    *,
    n_planes_at_once: int | None = None,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """Run Högbom with threads across and within image planes.

    Parameters
    ----------
    residual_cube : numpy.ndarray
        As for :func:`hogbom_clean`.
    psf_cube : numpy.ndarray
        As for :func:`hogbom_clean`.
    model_cube : numpy.ndarray
        As for :func:`hogbom_clean`.
    deconvolve_params : dict, optional
        As for :func:`hogbom_clean`.
    processing_function_threads : int, optional
        Number of ``std::thread`` workers of the reference kernel, which
        share each iteration's peak search and PSF subtraction over the rows
        of all planes; a count below 1 runs one, and the count is capped at
        the planes times their rows. Default 1.
    mask_cube : numpy.ndarray, optional
        As for :func:`hogbom_clean`.
    n_planes_at_once : int or None, optional
        Not used: all planes are cleaned together, with a few bytes for each.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active.

    Returns
    -------
    dict
        As for :func:`hogbom_clean`.
    """
    return _hogbom_clean(
        "clean_cube_many_threads",
        "hogbom_many_threads",
        residual_cube,
        psf_cube,
        model_cube,
        deconvolve_params,
        processing_function_threads,
        mask_cube,
        input_checked,
        n_planes_at_once=n_planes_at_once,
        kernels=kernels,
    )


def asp_clean(
    residual_cube: np.ndarray,
    psf_cube: np.ndarray,
    model_cube: np.ndarray,
    deconvolve_params: dict | None = None,
    processing_function_threads: int = 1,
    mask_cube: np.ndarray | None = None,
    *,
    n_planes_at_once: int | None = None,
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
        :func:`validate_deconvolve_params`. The following Asp-specific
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
          ``threshold_per_cycle``. In a plane that goes down to
          ``threshold``, the noise of a scale is at most the one that follows
          from the noise of the residual and the PSF with natural weights:
          emission that is not cleaned yet leaves a negative bowl around it,
          which can make the measured noise of a wide scale several times too
          large. A scale is not used if the PSF sees less than a tenth of what
          it sees of a narrower one, because hardly any baseline is short
          enough for it. Every component must lower the chi squared of the
          visibilities. The yardstick is a component with the width of the tested
          scale and the amplitude that lowers the chi squared most: the smoothed
          residual at its place, over the smoothed response of the PSF to a
          component of this width. One of the fit that does less than a tenth of
          this is replaced by it. Default ``True``.
        - ``asp_significance`` : float, the significance the smoothed
          residual must reach instead, when ``> 0``. It also needs the noise
          of the residual measured as for ``asp_scale_significance``: without
          it nothing is cleaned below ``threshold_per_cycle``. Default 0.0.
        - ``asp_significance_gain`` : float, the gain of the components cleaned
          below ``threshold_per_cycle`` for their significance. The mean error
          of 120 test images was the same within 3 % for gains from 0.1 to 1.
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
          negative residual. Default ``True``. :func:`deconvolve` also takes
          ``None``: ``True`` for Stokes I, and ``False`` for the other planes,
          which can be negative. If these wide components had only one sign
          there, they would add false flux on the scales that no baseline
          measures.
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
          the mask. Default 0.995; an imager with ``beam_models`` gives 0.7.

        Note: ``clean_box`` is ignored by the Asp algorithm (use a mask
        instead).
    processing_function_threads : int, optional
        Number of ``std::thread`` workers used to run per-plane CLEAN in
        parallel. ``processing_function_threads <= 1`` disables threading.
        Threads beyond the number of planes that are cleaned at the same time
        go to the FFTs of these planes, in equal shares, so a single-channel
        model update uses them too. Default 1.
    mask_cube : numpy.ndarray, optional
        5-D mask array with the same shape as ``residual_cube``, which is
        convolved with each scale internally. A C-contiguous ``bool`` mask is
        read where it lies; a mask of numbers is converted to the dtype of the
        images, a copy where it has another one. ``None`` cleans the whole
        image.
    n_planes_at_once : int or None, optional
        The most planes cleaned at the same time, at least 1; ``None``
        (default) for as many as ``processing_function_threads``. Each of them
        has work arrays of its own, up to about 80 bytes per pixel, so fewer
        planes at once need less memory. The result does not depend on it.
        With ``asp=gpu`` also the largest number of planes on the device.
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
        is requested (see :func:`~astroviper.processing_functions.imaging.config_check.param_check_model_update.check_deconvolver_capability`).
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CUBE_SINGLE_FIELD,
            check_model_update,
        )
        from astroviper.processing_functions.imaging.config_check.common import (
            check_kernels,
        )

        check_model_update(
            {
                "deconvolver": "asp",
                "deconvolve_params": deconvolve_params or {},
                "n_planes_at_once": n_planes_at_once,
            },
            mode=CUBE_SINGLE_FIELD,
        )
        check_kernels(kernels)

    deconvolve_params = validate_deconvolve_params(
        deconvolve_params, input_checked=True
    )

    _check_cubes(residual_cube, psf_cube, model_cube, mask_cube, allow_twice_psf=False)
    nt, nf, npol_img = residual_cube.shape[:3]

    logger.debug(f"Residual cube shape: {residual_cube.shape}")
    logger.debug(f"PSF cube shape: {psf_cube.shape}")
    logger.debug(
        f"Running Asp CLEAN on cube with processing_function_threads={processing_function_threads}"
    )

    # The Asp binding takes a bool mask, one byte per pixel, or one of the
    # images' dtype; an empty array means "clean everywhere".
    # ``ascontiguousarray`` is a no-op when the mask is already the right dtype
    # and layout.
    if mask_cube is None:
        mask_arg = np.array([], dtype=residual_cube.dtype)
    else:
        mask_dtype = bool if mask_cube.dtype == bool else residual_cube.dtype
        mask_arg = np.ascontiguousarray(mask_cube, dtype=mask_dtype)

    # Per-plane iteration control: each (time, frequency, polarization) plane
    # is cleaned with its own iteration limit and threshold_per_cycle. Asp uses a
    # float64 threshold_per_cycle regardless of the image dtype.
    max_iter_per_cycle_updated, threshold_per_cycle = _per_plane_per_cycle_limits(
        deconvolve_params, nt, nf, npol_img, np.float64
    )
    threshold = deconvolve_params.get("threshold")
    threshold = np.broadcast_to(
        0.0 if threshold is None else threshold, threshold_per_cycle.shape
    )
    threshold_reached = (threshold > 0) & (threshold_per_cycle <= threshold)
    # A plane whose search region (mask above the kernel's 0.99) holds a pixel
    # that is not a number gets no iterations, as with the Hogbom kernels.
    search = mask_cube
    if mask_cube is not None and mask_cube.dtype != bool:
        search = mask_cube > 0.99
    start_peak = _hogbom_peak_cube(residual_cube, search, (-1, -1, -1, -1))
    del search
    max_iter_per_cycle_updated = np.where(
        np.isnan(start_peak), 0, max_iter_per_cycle_updated
    ).astype(max_iter_per_cycle_updated.dtype)

    clean_cube = aspclean.clean_cube
    if kernels is not None:
        from astroviper._kernels import resolve

        clean_cube = resolve(kernels, "asp", "clean_cube")

    positive_only = deconvolve_params.get("asp_residual_component_positive_only", True)
    if positive_only is None:
        raise ValueError(
            "asp_residual_component_positive_only must be True or False here, got None: "
            "asp_clean does not know the Stokes parameters of its planes."
        )

    return clean_cube(
        residual=residual_cube,
        psf=psf_cube,
        model=model_cube,
        mask=mask_arg,
        gain=deconvolve_params["gain"],
        threshold_per_cycle=threshold_per_cycle,
        max_iter_per_cycle_updated=max_iter_per_cycle_updated,
        threshold_reached=threshold_reached,
        asp_fused_threshold=deconvolve_params.get("asp_fused_threshold", 0.0),
        asp_psf_width=deconvolve_params.get("asp_psf_width", -1.0),
        asp_largest_scale=deconvolve_params.get("asp_largest_scale", -1),
        asp_stop_point_mode=deconvolve_params.get("asp_stop_point_mode", -1),
        asp_scale_normalization_method=deconvolve_params.get(
            "asp_scale_normalization_method", 1
        ),
        processing_function_threads=int(processing_function_threads),
        n_planes_at_once=n_planes_at_once,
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
        asp_residual_component_positive_only=bool(positive_only),
        asp_no_change_tolerance=float(
            deconvolve_params.get("asp_no_change_tolerance", 0.0)
        ),
        record_iteration_history=bool(
            deconvolve_params.get("record_iteration_history", False)
        ),
        **_divergence_kwargs(deconvolve_params, asp=True),
    )
