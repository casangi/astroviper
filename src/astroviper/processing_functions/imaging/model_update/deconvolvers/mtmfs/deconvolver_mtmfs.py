"""Multi-term multi-frequency synthesis (MT-MFS) CLEAN of the Taylor terms of a continuum image."""

from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_base import (
    DeconvolverTaylorTerms,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.mtmfs.mtmfs_clean import (
    clean_taylor_plane,
    model_update_native_mtmfs,
    mtmfs_principal_residual_for_restoration,
)


class DeconvolverMtmfs(DeconvolverTaylorTerms):
    """MT-MFS CLEAN; its methods follow the contracts of :class:`DeconvolverTaylorTerms`."""

    name = "mtmfs"
    imaging_kinds = ("continuum",)
    label = "MT-MFS"
    n_taylor_terms_range = (2, 4)
    own_controls = (
        "scales",
        "small_scale_bias",
        "mask_threshold",
        "refinement_fraction",
        "refinement_threshold_per_cycle",
    )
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
        n_planes_at_once: int | None = None,
        kernels: str | dict | None = None,
        input_checked=False,
    ):
        """:meth:`DeconvolverTaylorTerms.deconvolve` by
        :func:`~astroviper.processing_functions.imaging.model_update.deconvolvers.mtmfs.mtmfs_clean.model_update_native_mtmfs`.

        The threads are those of the kernel's FFTs; the timing holds
        ``T_mtmfs`` too.

        Parameters
        ----------
        n_planes_at_once : int or None, optional
            Not used: the planes are cleaned one after the other, each with all
            threads.
        kernels : str, dict or None, optional
            Not used: no kernel of the MT-MFS model update has other
            implementations (see :mod:`astroviper._kernels`).
        """
        return model_update_native_mtmfs(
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
    def clean_plane(
        residual,
        psf,
        model,
        mask,
        max_iter,
        threshold,
        deconvolve_params,
        processing_function_threads=1,
        *,
        all_terms=False,
        update_residual=True,
        kernels: str | dict | None = None,
    ):
        """:meth:`DeconvolverTaylorTerms.clean_plane` by
        :func:`~astroviper.processing_functions.imaging.model_update.deconvolvers.mtmfs.mtmfs_clean.clean_taylor_plane`.

        Parameters
        ----------
        kernels : str, dict or None, optional
            Not used, as in :meth:`deconvolve`.
        """
        return clean_taylor_plane(
            residual,
            psf,
            model,
            mask,
            max_iter,
            threshold,
            deconvolve_params,
            processing_function_threads,
            all_terms=all_terms,
            update_residual=update_residual,
        )

    @staticmethod
    def prepare_restoration(residual_da, psf_da):
        """:meth:`DeconvolverTaylorTerms.prepare_restoration`: the principal solution of the Taylor residual.

        A copy, made by
        :func:`~astroviper.processing_functions.imaging.model_update.deconvolvers.mtmfs.mtmfs_clean.mtmfs_principal_residual_for_restoration`.
        """
        return mtmfs_principal_residual_for_restoration(residual_da, psf_da)
