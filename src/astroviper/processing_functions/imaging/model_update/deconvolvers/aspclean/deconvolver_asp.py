"""Adaptive Scale Pixel (Asp) CLEAN."""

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
        kernels: str | dict | None = None,
        input_checked=False,
    ):
        """:meth:`DeconvolverPixels.deconvolve` by :func:`~astroviper.processing_functions.imaging.model_update.deconvolve.asp_clean`."""
        from astroviper.processing_functions.imaging.model_update import deconvolve

        return deconvolve.asp_clean(
            residual_cube=residual_cube,
            psf_cube=psf_cube,
            model_cube=model_cube,
            deconvolve_params=deconvolve_params,
            processing_function_threads=processing_function_threads,
            mask_cube=mask_cube,
            kernels=kernels,
            input_checked=input_checked,
        )

    @staticmethod
    def prepare_restoration(residual_da, psf_da):
        """:meth:`DeconvolverPixels.prepare_restoration`: the residual itself."""
        return residual_da
