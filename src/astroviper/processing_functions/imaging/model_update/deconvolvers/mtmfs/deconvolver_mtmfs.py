"""Multi-term multi-frequency synthesis (MT-MFS) CLEAN of the Taylor terms of a continuum image."""

from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_base import (
    DeconvolverTaylorTerms,
)


class DeconvolverMtmfs(DeconvolverTaylorTerms):
    """MT-MFS CLEAN; its methods follow the contracts of :class:`DeconvolverTaylorTerms`."""

    name = "mtmfs"
    imaging_kinds = ("continuum",)
    label = "MT-MFS"
    n_taylor_terms_range = (2, 4)
    own_controls = ("scales", "small_scale_bias", "mask_threshold")
    records_iteration_history = True

    @staticmethod
    def deconvolve(
        img_xds,
        deconvolve_params,
        residual_name,
        psf_name,
        max_sidelobe_name,
        image_data_group_in_name,
        image_data_group_out_name,
        processing_function_threads=1,
        *,
        kernels: str | dict | None = None,
        input_checked=False,
    ):
        """:meth:`DeconvolverTaylorTerms.deconvolve` by ``model_update_native_mtmfs`` of
        :mod:`~astroviper.processing_functions.imaging.imager_continuum_base`.

        The threads are those of the kernel's FFTs; the timing holds
        ``T_mtmfs`` too.

        Parameters
        ----------
        kernels : str, dict or None, optional
            Not used: no kernel of the MT-MFS model update has other
            implementations (see :mod:`astroviper._kernels`).
        """
        from astroviper.processing_functions.imaging import (
            imager_continuum_base,
        )

        return imager_continuum_base.model_update_native_mtmfs(
            img_xds,
            deconvolve_params,
            residual_name,
            psf_name,
            max_sidelobe_name,
            image_data_group_in_name,
            image_data_group_out_name,
            processing_function_threads,
            input_checked=input_checked,
        )

    @staticmethod
    def prepare_restoration(residual_da, psf_da):
        """:meth:`DeconvolverTaylorTerms.prepare_restoration`: the principal solution of the Taylor residual.

        A copy, made by ``mtmfs_principal_residual_for_restoration`` of
        :mod:`~astroviper.processing_functions.imaging.imager_continuum_base`.
        """
        from astroviper.processing_functions.imaging import (
            imager_continuum_base,
        )

        return imager_continuum_base.mtmfs_principal_residual_for_restoration(
            residual_da, psf_da
        )
