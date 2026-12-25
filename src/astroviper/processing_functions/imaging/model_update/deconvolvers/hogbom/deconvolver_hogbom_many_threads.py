"""Hogbom CLEAN, with threads across and within the image planes."""

from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_base import (
    DeconvolverPixels,
)


class DeconvolverHogbomManyThreads(DeconvolverPixels):
    """Hogbom CLEAN with threads within the planes; its methods follow the contracts of :class:`DeconvolverPixels`."""

    name = "hogbom_many_threads"
    imaging_kinds = ("cube",)
    label = "Högbom (many threads)"
    own_controls = ("refinement_fraction", "refinement_threshold_per_cycle")
    records_iteration_history = True
    subtracts_double_size_psf = True
    changes_one_pixel_per_iteration = True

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
        """:meth:`DeconvolverPixels.deconvolve` by :func:`~astroviper.processing_functions.imaging.model_update.deconvolve.hogbom_clean_many_threads`."""
        from astroviper.processing_functions.imaging.model_update import deconvolve

        return deconvolve.hogbom_clean_many_threads(
            residual_cube=residual_cube,
            psf_cube=psf_cube,
            model_cube=model_cube,
            deconvolve_params=deconvolve_params,
            processing_function_threads=processing_function_threads,
            mask_cube=mask_cube,
            n_planes_at_once=n_planes_at_once,
            kernels=kernels,
            input_checked=input_checked,
        )
