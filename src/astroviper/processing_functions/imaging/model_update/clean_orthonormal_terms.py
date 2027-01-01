"""One run of a deconvolver on one plane of an image, or on the Taylor terms of one."""

import numpy as np

from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)
from astroviper.processing_functions.imaging.model_update.model_update_levels import (
    largest_residual,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    moments_to_orthonormal,
    orthonormal_to_moments,
    size_of_terms,
)
from astroviper.processing_functions.imaging.utils.cycle_control import (
    MODEL_UPDATE_CONTINUE,
    MODEL_UPDATE_DIVERGENCE,
    MODEL_UPDATE_THRESHOLD_PER_CYCLE,
)
from astroviper.processing_functions.imaging.utils.imaging_dict import (
    COMPONENT_COUNT_FIELDS,
    ITERATION_HISTORY_FIELDS,
)

#: The history of the iterations. The flux of the model is not in it: it belongs to the sky,
#: and a component here is what it takes out of the residual.
HISTORY_OF_TERMS = tuple(
    name for name in ITERATION_HISTORY_FIELDS if name != "iteration_model_flux"
)


def clean_orthonormal_terms(
    deconvolver,
    residual,
    psf,
    factor,
    mask,
    max_iter,
    threshold,
    deconvolve_params,
    processing_function_threads=1,
    *,
    update_residual=True,
    kernels: str | dict | None = None,
):
    """Clean one Stokes parameter, or a window of it, down to one level.

    The residual has the orthonormal terms ``c`` of
    :mod:`~astroviper.processing_functions.imaging.normalization.taylor_normalization`. The
    deconvolvers take moments: those of a source at the place to which ``psf`` belongs are
    ``L c``. A run that diverges is repeated up to its best iteration, the one with the
    smallest RMS of the size of all terms inside the mask. The history of its iterations tells
    which one. Other runs have a history only if ``record_iteration_history`` asks for it: the
    kernel for the graphics card records none.

    Parameters
    ----------
    deconvolver : str
        One for Taylor terms, or any if there is one term.
    residual : numpy.ndarray, [taylor_term, l, m]
        Changed in place, unless ``update_residual`` is false.
    psf : numpy.ndarray, [psf_taylor_order, l, m]
        The moments of a point source, of the type and with the pixels of the residual, its
        peak at the pixel ``n // 2`` of each axis. Without ``update_residual`` also what
        ``prepare_psf`` of a deconvolver for Taylor terms has made of it.
    factor : numpy.ndarray, [taylor_term, taylor_term]
        ``L``, with ``L L^T = [psf_(t+q)]`` at the peak.
    mask : numpy.ndarray of bool, [l, m]
        The pixels where a component may be placed.
    max_iter : int
    threshold : float
        Level of the size of all terms.
    deconvolve_params : dict
        The other controls of the deconvolver.
    processing_function_threads : int, optional
    update_residual : bool, optional
        Subtract the response to the components from the residual, as far as ``psf`` goes.
        Without it a deconvolver for Taylor terms saves this time.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    results : dict
        ``iterations_performed``, ``stop_code``, the counts of components and, with
        ``record_iteration_history``, :data:`HISTORY_OF_TERMS`. The deconvolver is not called
        without iterations or if a value in the mask is not a number, with the code that ends
        the update of the plane, and if no residual is above the threshold.
    pixels : numpy.ndarray of int, [n]
        The pixels with a component, as ascending indices into the flat image.
    components : numpy.ndarray, [n, taylor_term]
        What each of them takes out of the residual at its pixel, orthonormal terms, float64.
    """
    n_terms = len(residual)
    has_history = bool(deconvolve_params.get("record_iteration_history", False))
    largest = largest_residual(residual, mask)
    if max_iter <= 0 or not largest > threshold:
        is_ready = max_iter > 0 and np.isfinite(largest)
        code = MODEL_UPDATE_THRESHOLD_PER_CYCLE if is_ready else MODEL_UPDATE_CONTINUE
        results = {"iterations_performed": 0, "stop_code": code}
        if has_history:
            results |= {name: np.zeros(0) for name in HISTORY_OF_TERMS}
        no_components = np.zeros(0, dtype=np.intp), np.zeros((0, n_terms))
        return with_component_counts(results), *no_components

    def run(max_iter, with_history=has_history):
        """The results, the moments of the residual after it, and the components."""
        moments = residual.copy()
        orthonormal_to_moments(factor, moments)
        model = np.zeros_like(moments)
        results = _run(
            deconvolver,
            moments,
            psf,
            model,
            mask,
            max_iter,
            threshold,
            {**deconvolve_params, "record_iteration_history": with_history},
            processing_function_threads,
            update_residual,
            kernels=kernels,
        )
        return results, moments, model

    results, moments, model = run(max_iter)
    if results["stop_code"] == MODEL_UPDATE_DIVERGENCE:
        del moments, model
        if not has_history:
            results = run(max_iter, with_history=True)[0]
        size = size_of_terms(residual)[mask]
        rms_before = np.sqrt(np.mean(np.square(size, dtype=np.float64)))
        n_best = np.nanargmin([rms_before, *results["iteration_residual_rms"]])
        results, moments, model = run(int(n_best))
        results["stop_code"] = MODEL_UPDATE_DIVERGENCE
    if update_residual:
        moments_to_orthonormal(factor, moments)
        residual[:] = moments
    pixels = np.flatnonzero((model != 0).any(axis=0))
    components = model.reshape(n_terms, -1)[:, pixels].astype(np.float64)
    components = np.einsum("qp,qt->pt", components, factor)
    return with_component_counts(results), pixels, components


def with_component_counts(results):
    """The results of a run with the two counts of components that Hogbom does not give. All
    of its components are points."""
    of_hogbom = {
        "n_point_components": results["iterations_performed"],
        "n_scale_components": 0,
    }
    return {**of_hogbom, **results}


def _run(
    deconvolver,
    residual,
    psf,
    model,
    mask,
    max_iter,
    threshold,
    deconvolve_params,
    processing_function_threads,
    update_residual,
    *,
    kernels: str | dict | None = None,
):
    """Clean ``residual`` into ``model``, both moments ``[taylor_term, l, m]``, in place. The
    parameters are those of :func:`clean_orthonormal_terms`."""
    if DECONVOLVERS[deconvolver].model_basis == "taylor_terms":
        return DECONVOLVERS[deconvolver].clean_plane(
            residual,
            psf,
            model,
            mask,
            max_iter,
            threshold,
            deconvolve_params,
            processing_function_threads,
            all_terms=True,
            update_residual=update_residual,
            kernels=kernels,
        )
    # One Taylor term is a plane of a cube.
    return clean_one_plane(
        deconvolver,
        residual[0],
        psf[0],
        model[0],
        mask,
        max_iter,
        threshold,
        deconvolve_params,
        processing_function_threads,
        kernels=kernels,
    )


def clean_one_plane(
    deconvolver,
    residual,
    psf,
    model,
    mask,
    max_iter,
    threshold,
    deconvolve_params,
    processing_function_threads=1,
    *,
    n_planes_at_once: int | None = None,
    kernels: str | dict | None = None,
):
    """Run a deconvolver of pixels on one plane, or on a window of it, in place.

    Parameters
    ----------
    deconvolver : str
    residual, model : numpy.ndarray, [l, m]
        Changed in place.
    psf : numpy.ndarray
        With the pixels that the deconvolver needs.
    mask : numpy.ndarray or None, [l, m]
    max_iter : int
    threshold : float
    deconvolve_params : dict
        The other controls of the deconvolver.
    processing_function_threads : int, optional
    n_planes_at_once : int or None, optional
        Handed to the deconvolver, which gets one plane here.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    dict
        ``iterations_performed``, ``stop_code``, the counts of components and those of
        :data:`HISTORY_OF_TERMS` that the deconvolver has.
    """
    results = DECONVOLVERS[deconvolver].deconvolve(
        residual_cube=residual[None, None, None],
        psf_cube=psf[None, None, None],
        model_cube=model[None, None, None],
        deconvolve_params={
            **deconvolve_params,
            "max_iter_per_cycle_updated": max_iter,
            "threshold_per_cycle": threshold,
        },
        processing_function_threads=processing_function_threads,
        mask_cube=None if mask is None else mask[None, None, None],
        n_planes_at_once=n_planes_at_once,
        kernels=kernels,
        input_checked=True,
    )
    names = (
        "iterations_performed",
        "stop_code",
        *COMPONENT_COUNT_FIELDS,
        *HISTORY_OF_TERMS,
    )
    return {name: results[name][0][0][0] for name in names if name in results}
