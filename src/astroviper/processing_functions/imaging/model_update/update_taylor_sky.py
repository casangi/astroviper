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
from astroviper.processing_functions.imaging.model_update.clean_orthonormal_terms import (
    HISTORY_OF_TERMS,
    clean_orthonormal_terms,
)
from astroviper.processing_functions.imaging.model_update.continuum_clean_mask import (
    continuum_clean_support,
)
from astroviper.processing_functions.imaging.model_update.deconvolve import (
    validate_deconvolve_params,
)
from astroviper.processing_functions.imaging.model_update.merge_components import (
    merge_components,
)
from astroviper.processing_functions.imaging.model_update.model_update_by_regions import (
    clean_terms_by_regions,
    subtract_components_by_regions,
)
from astroviper.processing_functions.imaging.model_update.model_update_levels import (
    largest_residual,
    make_ring,
    model_update_in_levels,
)
from astroviper.processing_functions.imaging.model_update.subtract_response import (
    subtract_response_of_terms,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    largest_terms,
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
    MODEL_UPDATE_DIVERGENCE,
    MODEL_UPDATE_STOP_DESCRIPTIONS,
    StopCode,
)
from astroviper.processing_functions.imaging.utils.imaging_dict import (
    COMPONENT_COUNT_FIELDS,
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
    regions_xds=None,
    read_region=None,
    n_planes_at_once: int | None = None,
    kernels: str | dict | None = None,
):
    """Clean the residual of a continuum image with beam models into its sky model.

    All Taylor terms of a Stokes parameter are cleaned together. The Stokes parameters do
    not depend on each other. Each region of the image has its own point spread functions
    (:func:`~astroviper.processing_functions.imaging.model_update.model_update_by_regions.clean_terms_by_regions`).

    Without regions the whole image has those of a source at its centre. They are wrong by
    up to a third of their peak where the primary beam is below about 0.7. A source can get
    false components beside it there that later model updates do not always take away.

    With two levels an update first gathers the components that stand around a point source
    at its pixel
    (:func:`~astroviper.processing_functions.imaging.model_update.merge_components.merge_components`).
    Each pixel whose component changes counts as a point component, but not as an iteration.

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
    regions_xds : xarray.Dataset or None, optional
        The regions, from
        :func:`~astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions.make_regions`;
        ``None`` for none.
    read_region : callable or None, optional
        ``read_region(region)`` gives the functions and the factor of a region as
        :func:`~astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions.make_taylor_region_functions`
        makes them. Only those of one region are in memory at a time.
    n_planes_at_once : int or None, optional
        The most Stokes planes that a deconvolver of pixels cleans at the same time in a
        region; ``None`` for as many as threads. One for Taylor terms cleans them one after
        the other. Without regions they follow each other, too.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    sky_xds : xarray.Dataset
        The sky model with the new components: ``SKY`` ``(pixel, taylor_term,
        polarization)`` float64, the Taylor terms of the true sky in Jy, Q and U relative
        to the axis ``m``, with ``L_INDEX`` and ``M_INDEX``. Two more variables of the same
        shape are for
        :func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_taylor_model_step`:
        ``ORTHONORMAL_STEP``, what this update has added, in the orthonormal terms of the
        residual, and ``PREVIOUS_SKY``, ``SKY`` without it. A moved component leaves
        a zero at its former pixel until the next model update.
    imaging_dict : dict
        The record of the model update, keyed by ``Key(time, pol, chan)``. A residual in it
        is the size of all orthonormal terms
        (:func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.size_of_terms`).
        The fluxes of the model have a value for each Taylor term, and count the pixels
        inside ``primary_beam_limit``. The history of the iterations has the components as
        the clean finds them, those of a source at the centre of the image. With regions
        there is none, but ``n_diverged_windows``.
    timing : pandas.DataFrame
        One row with ``T_deconvolve`` and ``T_model_update_cycle`` in seconds.

    Raises
    ------
    ValueError
        If the image has more than one time, or if there are no regions and the band does
        not determine the Taylor terms at the centre of the image.
    """
    start = time.time()
    if img_xds.sizes["time"] != 1:
        raise ValueError(f"img_xds must have one time, got {img_xds.sizes['time']}.")
    group = img_xds.attrs["data_groups"][image_data_group_in_name]
    dims = ("time", "taylor_term", "polarization", "l", "m")
    terms = img_xds[group["sky"]].transpose(*dims).values
    primary_beam = plane_zero(img_xds[group["primary_beam"]])
    primary_beam = primary_beam.isel(time=0, polarization=0).transpose("l", "m").values
    # One level for all regions, from the largest sidelobe of their functions.
    sidelobe_name = group.get(
        "max_sidelobe_all_regions", group["max_sidelobe_point_spread_function"]
    )
    sidelobe = plane_zero(img_xds[sidelobe_name])
    beams = plane_zero(img_xds[group["beam_fit_params_point_spread_function"]])
    beams = beams.isel(time=0).transpose("polarization", ...).values
    cell = [np.diff(img_xds[axis].values[:2]).item() for axis in ("l", "m")]
    mask = continuum_clean_support(img_xds, image_data_group_in_name, deconvolve_params)
    params = validate_deconvolve_params(deconvolve_params, input_checked=True)
    stokes = img_xds.polarization.values.tolist()
    n_terms, n_pol, n_l, n_m = terms.shape[1:]
    if regions_xds is None:
        psf = img_xds[group["point_spread_function"]].isel(time=0)
        psf = psf.transpose("psf_taylor_order", "polarization", "l", "m").values
        factor = _factor_of_the_center(psf[:, 0, n_l // 2, n_m // 2], n_terms)

    old_pixels, old_sky = np.zeros(0, dtype=np.int64), np.zeros((0, n_terms, n_pol))
    if sky_xds is not None:
        old_pixels = sky_xds.L_INDEX.values.astype(np.int64) * n_m
        old_pixels += sky_xds.M_INDEX.values
        old_sky = sky_xds.SKY.values
        # A component that the update before has moved leaves an empty pixel.
        has_flux = old_sky.any(axis=(1, 2))
        old_pixels, old_sky = old_pixels[has_flux], old_sky[has_flux]
    normalization_at = functools.partial(
        _normalization_at, img_xds, taylor_normalization_xds, primary_beam
    )
    width_of = functools.partial(_width_of, img_xds, taylor_normalization_xds)
    old_factor, old_beam = normalization_at(old_pixels)
    apparent_sky = old_beam[:, None, None] * old_sky
    # For each Stokes parameter the components of the sky model in the terms of the residual,
    # and behind them those of each step of this update.
    components = [
        [(old_pixels, taylor_to_orthonormal_terms(old_factor, apparent_sky[:, :, pol]))]
        for pol in range(n_pol)
    ]
    thresholds = np.broadcast_to(params.get("threshold", 0.0), (1, 1, n_pol))[0, 0]
    positive_only = params.get("asp_residual_component_positive_only")
    if positive_only is None:
        # Only Stokes I has no negative sources.
        positive_only = [name == "I" for name in stokes]
    positive_only = tuple(np.broadcast_to(positive_only, n_pol).tolist())

    def clean(places, max_iter, threshold):
        """Clean all Stokes parameters down to one level each."""
        if regions_xds is not None:
            results, found = clean_terms_by_regions(
                deconvolver,
                regions_xds,
                read_region,
                terms[0],
                places[0, 0],
                max_iter[0, 0],
                threshold[0, 0],
                {**params, "asp_residual_component_positive_only": positive_only},
                processing_function_threads,
                n_planes_at_once=n_planes_at_once,
                kernels=kernels,
            )
            for of_plane, of_step in zip(components, found, strict=True):
                of_plane.extend(of_step)
            return _of_one_channel(results)
        results = []
        for pol in range(n_pol):
            result, *found = clean_orthonormal_terms(
                deconvolver,
                terms[0, :, pol],
                psf[:, pol],
                factor,
                places[0, 0, pol],
                int(max_iter[0, 0, pol]),
                float(threshold[0, 0, pol]),
                {
                    **params,
                    "threshold": float(thresholds[pol]),
                    "asp_residual_component_positive_only": positive_only[pol],
                },
                processing_function_threads,
                kernels=kernels,
            )
            components[pol].append(found)
            results.append(result)
        return _of_one_channel(results)

    def components_of_plane(_time, _channel, pol):
        return _sum_of(components[pol])

    def ring_of_plane(_time, _channel, pol):
        return lambda where, sources: make_ring(
            beams[pol], cell, width=width_of(where, sources)
        )

    def merge(max_iter):
        """Put the components beside a point source to its pixel, in the Stokes parameters
        that have iterations left. Returns their changes."""
        changes = []
        for pol in range(n_pol):
            n_old = len(old_pixels) if max_iter[0, 0, pol] > 0 else 0
            changes.append(
                merge_components(
                    terms[0, :, pol],
                    old_pixels[:n_old],
                    components[pol][0][1][:n_old].T,
                    mask[0, pol],
                    beams[pol],
                    cell,
                    width_of,
                )
            )
        if regions_xds is not None:
            subtract_components_by_regions(
                regions_xds,
                read_region,
                terms[0],
                changes,
                processing_function_threads,
                kernels=kernels,
            )
        else:
            for pol, (where, change) in enumerate(changes):
                subtract_response_of_terms(
                    terms[0, :, pol],
                    np.array(np.divmod(where, n_m)),
                    change,
                    psf[:, pol],
                    factor,
                    processing_function_threads,
                    kernels=kernels,
                )
        for of_plane, change in zip(components, changes, strict=True):
            of_plane.append(change)
        return changes

    start_peaks = [
        [largest_residual(terms[0, :, pol], where) for where in (mask[0, pol], None)]
        for pol in range(n_pol)
    ]
    limits = [params["max_iter_per_cycle_updated"], params["threshold_per_cycle"]]
    beam_of_noise = primary_beam_of_noise(img_xds, image_data_group_in_name)
    finite = np.isfinite([peaks[0] for peaks in start_peaks])
    if not finite.all():
        limits[0] = np.where(finite, limits[0], 0)
    refinement_threshold = params.get("refinement_threshold_per_cycle")
    merged = []
    start_deconvolve = time.time()
    if refinement_threshold is None:
        results = clean(mask[:, None], *limits)
    else:
        merged = merge(limits[0])
        results = model_update_in_levels(
            clean,
            # The one channel is an axis before the Stokes parameters, and the terms follow.
            np.moveaxis(terms, 1, 2)[:, None],
            components_of_plane,
            mask[:, None],
            *limits,
            refinement_threshold,
            ring_of_plane,
        )
        # They have changed the residual, also where nothing is left to clean.
        for pol, (where, _) in enumerate(merged):
            results["n_point_components"][0, 0, pol] += len(where)
    T_deconvolve = time.time() - start_deconvolve

    steps = [of_plane[1:] for of_plane in components]
    pixels, step, previous_sky, sky = _add_components(
        normalization_at, old_pixels, old_sky, steps
    )
    for pol, (where, _) in enumerate(merged):
        # A component that went to another pixel is 0, and not a rounding error.
        with_component, left = _sum_of(components[pol])
        is_empty = ~left[:, np.searchsorted(with_component, where)].any(axis=0)
        sky[np.searchsorted(pixels, where[is_empty]), :, pol] = 0.0
    l_index, m_index = np.divmod(pixels, n_m)
    new_sky_xds = make_sky_xds(img_xds, l_index, m_index, sky)
    new_sky_xds["ORTHONORMAL_STEP"] = (new_sky_xds.SKY.dims, step)
    new_sky_xds["PREVIOUS_SKY"] = (new_sky_xds.SKY.dims, previous_sky)

    inside = primary_beam[l_index, m_index] >= params["primary_beam_limit"]
    flux = sky[inside]
    start_flux = previous_sky[inside].sum(axis=0)
    imaging_dict, diverged = {}, []
    for pol in range(n_pol):
        record = _record_of_plane(
            terms[0, :, pol],
            mask[0, pol],
            {name: of_all[0][0][pol] for name, of_all in results.items()},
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
        if record["model_update_stop_code"] == MODEL_UPDATE_DIVERGENCE:
            in_windows = ""
            if regions_xds is not None:
                in_windows = f" ({record['n_diverged_windows']} windows)"
            diverged.append(f"{stokes[pol]}{in_windows}")
        if refinement_threshold is not None:
            record["refinement_threshold_per_cycle"] = float(
                refinement_threshold[0, 0, pol]
            )
        if params["record_iteration_history"]:
            record |= {
                name: np.asarray(results[name][0][0][pol], dtype=np.float64)
                for name in HISTORY_OF_TERMS
            }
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
            "threshold_per_cycle": float(limits[1][0, 0, pol]),
            "masksum": int(np.count_nonzero(mask[0, pol])),
            "start_peakres": start_peaks[pol][0],
            "start_peakres_nomask": start_peaks[pol][1],
            "n_component_pixels": int((sky[:, :, pol] != 0).any(axis=1).sum()),
            "start_model_flux": start_flux[:, pol],
            "model_flux": flux[:, :, pol].sum(axis=0),
            "model_flux_positive": np.maximum(flux[:, :, pol], 0).sum(axis=0),
            "model_flux_negative": np.minimum(flux[:, :, pol], 0).sum(axis=0),
            **record,
        }
        add_to_imaging_dict(imaging_dict, fields, time=0, pol=pol, chan=0)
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


def _width_of(img_xds, taylor_normalization_xds, pixels, sources):
    """How many times as wide as the clean beam, that of a source without a spectrum at the
    centre of the image, are point sources with the orthonormal terms ``sources``
    ``[taylor_term, n]`` at pixels that are indices into the flat plane."""
    l_index, m_index = np.divmod(pixels, img_xds.sizes["m"])
    return point_source_width(
        taylor_normalization_xds,
        img_xds.l.values[l_index],
        img_xds.m.values[m_index],
        sources.T,
    )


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
        For each Stokes parameter the pixels and the orthonormal terms ``[n, taylor_term]``
        of the components of each step.

    Returns
    -------
    pixels : numpy.ndarray
        The pixels that hold a component in one of the Stokes parameters.
    step : numpy.ndarray
        ``[pixel, taylor_term, polarization]``, the orthonormal terms of ``steps``.
    previous_sky, sky : numpy.ndarray
        The same shape, the Taylor terms of the sky before and after the model update.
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
    of_old = np.searchsorted(pixels, old_pixels)
    sky[of_old] += old_sky
    previous_sky = np.zeros_like(sky)
    previous_sky[of_old] = old_sky
    return pixels, step, previous_sky, sky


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


def _sum_of(components):
    """The components of several steps in one list.

    Parameters
    ----------
    components : list of tuple
        For each step the pixels, as indices into the flat plane, and the terms of what it
        has added there ``[n, taylor_term]``.

    Returns
    -------
    pixels : numpy.ndarray, [n]
        In ascending order.
    terms : numpy.ndarray, [taylor_term, n]
    """
    pixels = np.unique(np.concatenate([where for where, _ in components]))
    terms = np.zeros((components[0][1].shape[1], len(pixels)))
    for where, of_step in components:
        terms[:, np.searchsorted(pixels, where)] += of_step.T
    return pixels, terms


def _of_one_channel(results):
    """The results of the Stokes parameters as those of a cube with one time and one
    channel: arrays, and lists for the history of the iterations, if there is one."""
    cube = {
        name: np.array([[[of_plane.get(name, 0) for of_plane in results]]])
        for name in ("iterations_performed", "stop_code", *COMPONENT_COUNT_FIELDS)
        if any(name in of_plane for of_plane in results)
    }
    for name in HISTORY_OF_TERMS:
        if name in results[0]:
            cube[name] = [[[of_plane[name] for of_plane in results]]]
    return cube


def _record_of_plane(terms, mask, results):
    """What the imaging_dict tells of a Stokes parameter after its model update.

    Parameters
    ----------
    terms : numpy.ndarray
        The orthonormal terms of the residual ``[taylor_term, l, m]``.
    mask : numpy.ndarray
        ``[l, m]`` bool.
    results : dict
        Those of all steps together.
    """
    code = int(results["stop_code"])
    return {
        "iter_done": int(results["iterations_performed"]),
        **{
            name: int(results[name])
            for name in COMPONENT_COUNT_FIELDS
            if name in results
        },
        "peakres": largest_residual(terms, mask),
        "peakres_nomask": largest_residual(terms, None),
        "peakres_taylor_terms": largest_terms(terms, mask),
        "stop_code": StopCode(imaging=IMAGING_CONTINUE, model_update=code),
        "model_update_stop_code": code,
        "stop_description": MODEL_UPDATE_STOP_DESCRIPTIONS[code],
    }
