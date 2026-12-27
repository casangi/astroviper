"""Adaptive Scale Pixel (Asp) CLEAN."""

import numpy as np

from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_base import (
    DeconvolverPixels,
)


class DeconvolverAsp(DeconvolverPixels):
    """Asp CLEAN; its methods follow the contracts of :class:`DeconvolverPixels`."""

    name = "asp"
    imaging_kinds = ("cube", "continuum")
    label = "Asp"
    own_controls = (
        "asp_stop_after_hogbom_run",
        "asp_residual_components",
        "asp_scale_significance",
        "asp_residual_component_max_epsilon_fraction",
        "asp_residual_component_floor_at_threshold",
        "asp_residual_component_min_fraction",
        "asp_residual_component_noise_floor",
        "asp_residual_component_switch_factor",
        "asp_residual_component_positive_only",
        "asp_no_change_tolerance",
        "asp_min_mask_coverage",
        "asp_significance",
        "asp_significance_gain",
        "asp_fused_threshold",
        "asp_largest_scale",
        "asp_scale_normalization_method",
        "asp_psf_width",
        "asp_stop_point_mode",
    )
    records_iteration_history = True
    # A least-squares fit of a component can raise the peak elsewhere.
    peak_residual_can_rise = True

    @staticmethod
    def deconvolve(
        residual_cube,
        psf_cube,
        model_cube,
        deconvolve_params=None,
        processing_function_threads=1,
        mask_cube=None,
        *,
        n_planes_at_once: int | None = None,
        kernels: str | dict | None = None,
        input_checked=False,
    ):
        """:meth:`DeconvolverPixels.deconvolve` by :func:`~astroviper.processing_functions.imaging.model_update.deconvolve.asp_clean`.

        ``asp_residual_component_positive_only`` can also be a tuple with one value for
        each polarization plane.
        """
        from astroviper.processing_functions.imaging.model_update import deconvolve

        params = deconvolve_params or {}
        name = "asp_residual_component_positive_only"
        if not isinstance(params.get(name), tuple):
            return deconvolve.asp_clean(
                residual_cube=residual_cube,
                psf_cube=psf_cube,
                model_cube=model_cube,
                deconvolve_params=params,
                processing_function_threads=processing_function_threads,
                mask_cube=mask_cube,
                n_planes_at_once=n_planes_at_once,
                kernels=kernels,
                input_checked=input_checked,
            )

        # One call has one value. Its planes must follow each other in memory.
        positive_only, shape = params[name], residual_cube.shape[:3]
        limits = ("max_iter_per_cycle_updated", "threshold_per_cycle", "threshold")
        per_plane = {
            key: np.broadcast_to(params[key], shape)
            for key in limits
            if np.ndim(params.get(key)) > 0
        }
        edges = [0, *np.flatnonzero(np.diff(positive_only)) + 1, shape[2]]
        parts = []
        for time, channel in np.ndindex(shape[:2]):
            for first, last in zip(edges[:-1], edges[1:], strict=True):
                planes = np.s_[time : time + 1, channel : channel + 1, first:last]
                parts.append(
                    deconvolve.asp_clean(
                        residual_cube=residual_cube[planes],
                        psf_cube=psf_cube[
                            planes if psf_cube.shape[2] > 1 else planes[:2]
                        ],
                        model_cube=model_cube[planes],
                        deconvolve_params={
                            **params,
                            **{key: v[planes] for key, v in per_plane.items()},
                            name: positive_only[first],
                        },
                        processing_function_threads=processing_function_threads,
                        mask_cube=None if mask_cube is None else mask_cube[planes],
                        n_planes_at_once=n_planes_at_once,
                        kernels=kernels,
                        input_checked=input_checked,
                    )
                )
        return {key: _join([part[key] for part in parts], shape) for key in parts[0]}


def _join(parts, shape):
    """One result of the kernel for all planes, from those of the parts of a cube: an array,
    or for the iteration history a list for each time, channel and polarization."""
    if isinstance(parts[0], np.ndarray):
        return np.concatenate(parts, axis=2).reshape(shape)
    of_planes = iter([of_plane for part in parts for of_plane in part[0][0]])
    n_time, n_channel, n_polarization = shape
    return [
        [[next(of_planes) for _ in range(n_polarization)] for _ in range(n_channel)]
        for _ in range(n_time)
    ]
