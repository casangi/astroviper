"""Hogbom CLEAN, with threads across the image planes."""

from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_base import (
    DeconvolverPixels,
)


class DeconvolverHogbom(DeconvolverPixels):
    """Hogbom CLEAN; its methods follow the contracts of :class:`DeconvolverPixels`."""

    name = "hogbom"
    imaging_kinds = ("cube", "continuum")
    label = "Högbom"
    records_iteration_history = True
    subtracts_double_size_psf = True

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
        """:meth:`DeconvolverPixels.deconvolve` by :func:`~astroviper.processing_functions.imaging.model_update.deconvolve.hogbom_clean`."""
        from astroviper.processing_functions.imaging.model_update import deconvolve

        return deconvolve.hogbom_clean(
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
