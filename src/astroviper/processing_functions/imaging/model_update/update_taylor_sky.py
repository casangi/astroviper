"""Clean the Taylor terms of a continuum image with beam models into its sky model."""

import functools
import time

import numpy as np
import pandas as pd
import toolviper.utils.logger as logger

from astroviper.processing_functions.image_analysis import image_statistics as imgstats
from astroviper.processing_functions.image_analysis.make_mask import (
    primary_beam_of_noise,
)
from astroviper.processing_functions.imaging.model_update.continuum_clean_mask import (
    continuum_clean_support,
)
from astroviper.processing_functions.imaging.model_update.deconvolve import (
    validate_deconvolve_params,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)
from astroviper.processing_functions.imaging.model_update.model_update_levels import (
    largest_residual,
    make_ring,
    model_update_levels,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    largest_terms,
    moments_to_orthonormal,
    orthonormal_to_moments,
    orthonormal_to_taylor_terms,
    point_source_width,
    size_of_terms,
    taylor_factor,
    taylor_to_orthonormal_terms,
)
from astroviper.processing_functions.imaging.residual_update.predict_taylor_sky import (
    make_sky_xds,
)
from astroviper.processing_functions.imaging.utils.cycle_control import (
    IMAGING_CONTINUE,
    MODEL_UPDATE_CONTINUE,
    MODEL_UPDATE_DIVERGENCE,
    MODEL_UPDATE_MAX_ITER_PER_CYCLE,
    MODEL_UPDATE_STOP_DESCRIPTIONS,
    MODEL_UPDATE_THRESHOLD_PER_CYCLE,
    StopCode,
)
from astroviper.processing_functions.imaging.utils.imaging_dict import (
    COMPONENT_COUNT_FIELDS,
    ITERATION_HISTORY_FIELDS,
    add_to_imaging_dict,
)
from astroviper.processing_functions.imaging.utils.taylor_planes import (
    continuum_frequency_coord,
    plane_zero,
)


def update_taylor_sky(
    img_xds,
    sky_xds,
    taylor_normalization_xds,
    deconvolver,
    deconvolve_params,
    processing_function_threads=1,
    image_data_group_in_name="residual",
    *,
    kernels: str | dict | None = None,
):
    """Clean the residual of a continuum image with beam models into its sky model.

    All Taylor terms of a Stokes parameter are cleaned together, with one set of point
    spread functions for the whole image: that of a source at its centre. The Stokes
    parameters do not depend on each other.

    Sources where the primary beam is below about 0.7 need the functions of their region.
    Those of the centre are wrong there by up to a third of their peak, and a source can get
    false components beside it that later model updates do not always take away.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image with one time. The data group has the roles
        ``point_spread_function``, ``max_sidelobe_point_spread_function``,
        ``beam_fit_params_point_spread_function``, ``primary_beam`` and ``sky``, which is
        ``SKY_RESIDUAL_ORTHONORMAL``: the clean changes it in place. Components can be
        placed at the pixels of
        :func:`~astroviper.processing_functions.imaging.model_update.continuum_clean_mask.continuum_clean_support`.
    sky_xds : xarray.Dataset or None
        The sky model so far, as this function returns it; ``None`` for none.
    taylor_normalization_xds : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`.
    deconvolver : str
        One for Taylor terms, or any if there is one term.
    deconvolve_params : dict
        ``cycle_control_params``, and the limits of this model update for each plane,
        ``(time, 1, polarization)``: ``max_iter_per_cycle_updated``,
        ``threshold_per_cycle`` and ``refinement_threshold_per_cycle``, the levels of
        :func:`~astroviper.processing_functions.imaging.model_update.model_update_levels.model_update_levels`.
        Without the last, or if it is ``None``, a model update has one level.
    processing_function_threads : int, optional
    image_data_group_in_name : str, optional
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    sky_xds : xarray.Dataset
        The sky model with the new components: ``SKY`` ``(pixel, taylor_term,
        polarization)`` float64, the Taylor terms of the true sky in Jy, Q and U relative
        to the axis ``m``, with ``L_INDEX`` and ``M_INDEX``. ``ORTHONORMAL_STEP``, of the
        same shape, is what this update has added, in the orthonormal terms of the
        residual.
    imaging_dict : dict
        The record of the model update, keyed by ``Key(time, pol, chan)``. A residual in it
        is the size of all orthonormal terms
        (:func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.size_of_terms`).
        The fluxes of the model have a value for each Taylor term, and count the pixels
        inside ``primary_beam_limit``. The history of the iterations has the components as
        the clean finds them, those of a source at the centre of the image.
    timing : pandas.DataFrame
        One row with ``T_deconvolve`` and ``T_model_update_cycle`` in seconds.

    Raises
    ------
    ValueError
        If the image has more than one time, or the band does not determine the Taylor
        terms at the centre of the image.
    """
    start = time.time()
    if img_xds.sizes["time"] != 1:
        raise ValueError(f"img_xds must have one time, got {img_xds.sizes['time']}.")
    group = img_xds.attrs["data_groups"][image_data_group_in_name]
    dims = ("time", "taylor_term", "polarization", "l", "m")
    terms = img_xds[group["sky"]].transpose(*dims).values
    psf = img_xds[group["point_spread_function"]]
    psf = psf.transpose("time", "psf_taylor_order", "polarization", "l", "m").values
    primary_beam = plane_zero(img_xds[group["primary_beam"]])
    primary_beam = primary_beam.isel(time=0, polarization=0).transpose("l", "m").values
    sidelobe = plane_zero(img_xds[group["max_sidelobe_point_spread_function"]])
    beams = plane_zero(img_xds[group["beam_fit_params_point_spread_function"]])
    beams = beams.isel(time=0).transpose("polarization", ...).values
    cell = [np.diff(img_xds[axis].values[:2]).item() for axis in ("l", "m")]
    mask = continuum_clean_support(img_xds, image_data_group_in_name, deconvolve_params)
    params = validate_deconvolve_params(deconvolve_params, input_checked=True)
    stokes = img_xds.polarization.values.tolist()
    n_terms, n_pol, n_l, n_m = terms.shape[1:]
    factor = _factor_of_the_center(psf[0, :, 0, n_l // 2, n_m // 2], n_terms)

    old_pixels, old_sky = np.zeros(0, dtype=np.int64), np.zeros((0, n_terms, n_pol))
    if sky_xds is not None:
        old_pixels = sky_xds.L_INDEX.values.astype(np.int64) * n_m
        old_pixels += sky_xds.M_INDEX.values
        old_sky = sky_xds.SKY.values
    normalization_at = functools.partial(
        _normalization_at, img_xds, taylor_normalization_xds, primary_beam
    )
    old_factor, old_beam = normalization_at(old_pixels)
    apparent_sky = old_beam[:, None, None] * old_sky

    start_deconvolve = time.time()
    beam_of_noise = primary_beam_of_noise(img_xds, image_data_group_in_name)
    records, steps = [], []
    refinement_threshold = params.get("refinement_threshold_per_cycle")
    positive_only = "asp_residual_component_positive_only"
    for pol in range(n_pol):
        own_params = {}
        if params.get(positive_only) is None:
            # Only Stokes I has no negative sources.
            own_params[positive_only] = stokes[pol] == "I"
        record, found = _clean_plane(
            functools.partial(
                _clean,
                deconvolver,
                psf[0, :, pol],
                {**params, **own_params},
                processing_function_threads,
                kernels=kernels,
            ),
            terms[0, :, pol],
            factor,
            mask[0, pol],
            (
                old_pixels,
                taylor_to_orthonormal_terms(old_factor, apparent_sky[:, :, pol]),
            ),
            int(params["max_iter_per_cycle_updated"][0, 0, pol]),
            float(params["threshold_per_cycle"][0, 0, pol]),
            None
            if refinement_threshold is None
            else float(refinement_threshold[0, 0, pol]),
            functools.partial(
                _ring_of, img_xds, taylor_normalization_xds, beams[pol], cell
            ),
            params["record_iteration_history"],
        )
        record.update(
            imgstats.plane_residual_statistics(
                size_of_terms(terms[0, :, pol]),
                mask[0, pol],
                processing_function_threads,
                None if beam_of_noise is None else beam_of_noise[0, 0, pol],
                params["primary_beam_limit"],
            )
        )
        records.append(record)
        steps.append(found)
    T_deconvolve = time.time() - start_deconvolve

    pixels, step, sky = _add_components(normalization_at, old_pixels, old_sky, steps)
    l_index, m_index = np.divmod(pixels, n_m)
    new_sky_xds = make_sky_xds(img_xds, l_index, m_index, sky)
    new_sky_xds["ORTHONORMAL_STEP"] = (new_sky_xds.SKY.dims, step)

    inside = primary_beam[l_index, m_index] >= params["primary_beam_limit"]
    flux = sky[inside]
    start_flux = old_sky[inside[np.searchsorted(pixels, old_pixels)]].sum(axis=0)
    imaging_dict = {}
    for pol, record in enumerate(records):
        if params["record_iteration_history"]:
            record["iteration_model_flux"] = start_flux[0, pol] + np.cumsum(
                record["iteration_component_flux"]
            )
        fields = {
            "max_iter": params["max_iter"],
            "gain": params["gain"],
            "max_psf_sidelobe": float(sidelobe.isel(time=0, polarization=pol)),
            "stokes": stokes[pol],
            "frequency": float(continuum_frequency_coord(img_xds)[0]),
            "time": img_xds.time.values[0],
            "n_component_pixels": int((sky[:, :, pol] != 0).any(axis=1).sum()),
            "start_model_flux": start_flux[:, pol],
            "model_flux": flux[:, :, pol].sum(axis=0),
            "model_flux_positive": np.maximum(flux[:, :, pol], 0).sum(axis=0),
            "model_flux_negative": np.minimum(flux[:, :, pol], 0).sum(axis=0),
            **record,
        }
        add_to_imaging_dict(imaging_dict, fields, time=0, pol=pol, chan=0)
    diverged = [
        label
        for label, record in zip(stokes, records, strict=True)
        if record["model_update_stop_code"] == MODEL_UPDATE_DIVERGENCE
    ]
    if diverged:
        logger.warning(
            f"The deconvolver {deconvolver!r} diverged in Stokes {', '.join(diverged)}. "
            "The model has the components up to the smallest residual only. A larger "
            "min_psf_fraction or refinement_fraction stops a model update earlier."
        )
    timing = pd.DataFrame(
        {
            "T_deconvolve": [T_deconvolve],
            "T_model_update_cycle": [time.time() - start],
        }
    )
    return new_sky_xds, imaging_dict, timing


def _normalization_at(img_xds, taylor_normalization_xds, primary_beam, pixels):
    """``L`` of :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.taylor_factor`
    and the primary beam at pixels that are indices into the flat plane."""
    l_index, m_index = np.divmod(pixels, primary_beam.shape[1])
    factor, _ = taylor_factor(
        taylor_normalization_xds, img_xds.l.values[l_index], img_xds.m.values[m_index]
    )
    return factor, primary_beam[l_index, m_index].astype(np.float64)


def _ring_of(img_xds, taylor_normalization_xds, beam, cell, pixels, sources):
    """The ring of the levels for ``sources`` ``[taylor_term, n]``, orthonormal terms, at
    pixels that are indices into the flat plane. ``beam`` is the clean beam, that of a source
    without a spectrum at the centre of the image."""
    l_index, m_index = np.divmod(pixels, img_xds.sizes["m"])
    width = point_source_width(
        taylor_normalization_xds,
        img_xds.l.values[l_index],
        img_xds.m.values[m_index],
        sources.T,
    )
    return make_ring(beam, cell, width=width)


def _add_components(normalization_at, old_pixels, old_sky, steps):
    """The sky model with the components of a model update.

    Parameters
    ----------
    normalization_at : callable
        :func:`_normalization_at` of the pixels.
    old_pixels, old_sky : numpy.ndarray
        The sky model before: pixels as indices into the flat plane, in ascending order,
        and their Taylor terms ``[pixel, taylor_term, polarization]``.
    steps : list
        For each Stokes parameter the ``steps`` of :func:`_clean_plane`.

    Returns
    -------
    pixels : numpy.ndarray
        The pixels that hold a component in one of the Stokes parameters.
    step : numpy.ndarray
        ``[pixel, taylor_term, polarization]``, the orthonormal terms of ``steps``.
    sky : numpy.ndarray
        The same shape, the Taylor terms of the sky after the model update.
    """
    pixels = np.unique(
        np.concatenate([old_pixels, *(where for found in steps for where, _ in found)])
    )
    step = np.zeros((len(pixels), *old_sky.shape[1:]))
    for pol, found in enumerate(steps):
        for where, components in found:
            step[np.searchsorted(pixels, where), :, pol] += components
    factor, beam = normalization_at(pixels)
    sky = np.empty_like(step)
    for pol in range(sky.shape[2]):
        sky[:, :, pol] = orthonormal_to_taylor_terms(factor, step[:, :, pol])
    # A wide component can reach over the end of the beams, where nothing is seen.
    beam = np.where(beam > 0, beam, np.inf)
    sky /= beam[:, None, None]
    sky[np.searchsorted(pixels, old_pixels)] += old_sky
    return pixels, step, sky


def _factor_of_the_center(psf_at_center, n_terms):
    """``L`` with ``L L^T = [PSF_(t+q)]``, which turns orthonormal terms into the moments
    that the point spread functions of a source at the centre have."""
    orders = np.add.outer(np.arange(n_terms), np.arange(n_terms))
    try:
        return np.linalg.cholesky(psf_at_center[orders].astype(np.float64))
    except np.linalg.LinAlgError as error:
        raise ValueError(
            f"The point spread functions do not determine {n_terms} Taylor terms at the "
            "centre of the image. Take fewer terms, or a reference_frequency inside the "
            "band."
        ) from error


def _clean_plane(
    clean,
    terms,
    factor,
    mask,
    known,
    max_iter,
    threshold_per_cycle,
    refinement_threshold_per_cycle,
    ring_of,
    record_iteration_history,
):
    """Clean one Stokes parameter in the steps of its levels, in place.

    The rules are those of
    :func:`~astroviper.processing_functions.imaging.model_update.model_update_levels.model_update_in_levels`.
    A search that diverges or does nothing ends the model update. A step at the known point
    sources that diverges ends only itself: it sees nothing but these few pixels, and two
    components side by side are enough to raise their RMS. It gets at most half of the
    iterations that are left, so that some remain for the search. A plane with a value in the
    mask that is not finite gets no iterations.

    Parameters
    ----------
    clean : callable
        :func:`_clean` with the arguments that do not depend on the step.
    terms : numpy.ndarray
        The orthonormal terms of the residual ``[taylor_term, l, m]``.
    factor : numpy.ndarray
        ``[taylor_term, taylor_term]``, turns them into the moments that ``clean`` takes.
    mask : numpy.ndarray
        ``[l, m]`` bool.
    known : tuple
        This Stokes parameter in the sky model: pixels as indices into the flat plane, and
        the orthonormal terms ``[pixel, taylor_term]`` of their components.
    max_iter : int
        The iterations of all steps together.
    threshold_per_cycle : float
    refinement_threshold_per_cycle : float or None
        ``None`` for one level.
    ring_of : callable
        :func:`_ring_of` of the pixels and of the sources there.
    record_iteration_history : bool

    Returns
    -------
    record : dict
        Fields of the imaging_dict.
    steps : list of tuple
        For each step the pixels with a new component and what it has added there, as
        ``known``.
    """
    record = {
        "threshold_per_cycle": threshold_per_cycle,
        "masksum": int(np.count_nonzero(mask)),
        "start_peakres": largest_residual(terms, mask),
        "start_peakres_nomask": largest_residual(terms, None),
    }
    if not np.isfinite(record["start_peakres"]):
        max_iter = 0
    # During a step ``model`` has its new components as moments. Between two steps it has all
    # components of the sky model in the terms of the residual, which the levels read.
    residual, model = (np.empty(terms.shape, terms.dtype) for _ in range(2))
    if refinement_threshold_per_cycle is not None:
        record["refinement_threshold_per_cycle"] = refinement_threshold_per_cycle
        _put_components(model, [known])
        to_clean = model_update_levels(
            terms,
            model,
            mask,
            threshold_per_cycle,
            refinement_threshold_per_cycle,
            ring_of,
        )
    elif record["start_peakres"] > threshold_per_cycle:
        to_clean = [(None, threshold_per_cycle)]
    else:
        to_clean = []
    code = MODEL_UPDATE_THRESHOLD_PER_CYCLE if max_iter else MODEL_UPDATE_CONTINUE
    n_left = max_iter
    steps, results = [], []
    for pixels, threshold in to_clean if max_iter else ():
        is_search = pixels is None
        places, n_iter = mask, n_left
        if not is_search:
            places, n_iter = np.zeros_like(mask), (n_left + 1) // 2
            places.flat[pixels] = True
        residual[:] = terms
        orthonormal_to_moments(factor, residual)
        model[:] = 0.0
        result = clean(residual, model, places, n_iter, threshold)
        code = int(result["stop_code"])
        if code == MODEL_UPDATE_DIVERGENCE:
            # Once more, up to its best iteration.
            size = size_of_terms(terms)
            rms_before = np.sqrt(np.mean(np.square(size[places], dtype=np.float64)))
            n_best = np.nanargmin([rms_before, *result["iteration_residual_rms"]])
            residual[:] = terms
            orthonormal_to_moments(factor, residual)
            model[:] = 0.0
            result = clean(residual, model, places, int(n_best), threshold)
        results.append(result)
        n_left -= int(result["iterations_performed"])
        if not is_search:
            code = MODEL_UPDATE_THRESHOLD_PER_CYCLE
            if n_left == 0:
                code = MODEL_UPDATE_MAX_ITER_PER_CYCLE
        moments_to_orthonormal(factor, residual)
        terms[:] = residual
        where = np.flatnonzero((model != 0).any(axis=0))
        found = model.reshape(len(model), -1)[:, where].astype(np.float64)
        steps.append((where, np.einsum("qp,qt->pt", found, factor)))
        if n_left == 0 or (
            is_search
            and (code == MODEL_UPDATE_DIVERGENCE or not result["iterations_performed"])
        ):
            break
        _put_components(model, [known, *steps])

    record.update(
        iter_done=max_iter - n_left,
        # Every component of Hogbom is a point.
        n_point_components=max_iter - n_left,
        n_scale_components=0,
        peakres=largest_residual(terms, mask),
        peakres_nomask=largest_residual(terms, None),
        peakres_taylor_terms=largest_terms(terms, mask),
        stop_code=StopCode(imaging=IMAGING_CONTINUE, model_update=code),
        model_update_stop_code=code,
        stop_description=MODEL_UPDATE_STOP_DESCRIPTIONS[code],
    )
    for name in COMPONENT_COUNT_FIELDS:
        if any(name in result for result in results):
            record[name] = sum(int(result[name]) for result in results)
    if record_iteration_history:
        for name in ITERATION_HISTORY_FIELDS:
            if name != "iteration_model_flux":
                record[name] = np.concatenate(
                    [np.zeros(0), *(result[name] for result in results)]
                )
    return record, steps


def _put_components(model, components):
    """Make ``model`` ``[taylor_term, l, m]`` the image of some components, in place: a list
    of pixels, as indices into the flat plane, with their terms ``[pixel, taylor_term]``."""
    model[:] = 0.0
    for pixels, terms in components:
        model.reshape(len(model), -1)[:, pixels] += terms.T


def _clean(
    deconvolver,
    psf,
    deconvolve_params,
    processing_function_threads,
    residual,
    model,
    places,
    max_iter,
    threshold,
    *,
    kernels: str | dict | None = None,
):
    """Clean ``residual`` into ``model``, both ``[taylor_term, l, m]``, in place.

    Returns the results of the deconvolver for this plane, with the history of its
    iterations. ``kernels`` is that of :func:`update_taylor_sky`.
    """
    params = {**deconvolve_params, "record_iteration_history": True}
    if DECONVOLVERS[deconvolver].model_basis == "taylor_terms":
        return DECONVOLVERS[deconvolver].clean_plane(
            residual,
            psf,
            model,
            places,
            max_iter,
            threshold,
            params,
            processing_function_threads,
            all_terms=True,
            kernels=kernels,
        )
    # One Taylor term is a plane of a cube.
    results = DECONVOLVERS[deconvolver].deconvolve(
        residual[None, None],
        psf[None, None],
        model[None, None],
        {
            **params,
            "max_iter_per_cycle_updated": max_iter,
            "threshold_per_cycle": threshold,
        },
        processing_function_threads,
        places[None, None, None],
        kernels=kernels,
        input_checked=True,
    )
    names = (
        "iterations_performed",
        "stop_code",
        *COMPONENT_COUNT_FIELDS,
        *ITERATION_HISTORY_FIELDS,
    )
    return {name: results[name][0][0][0] for name in names if name in results}
