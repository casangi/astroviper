"""The imager of a single-field cube."""

from astroviper.processing_functions.image_analysis.make_mask import (
    DEFAULT_PRIMARY_BEAM_LIMIT,
)
from astroviper.processing_functions.imaging.imager_cube_base import ImagerCube


class ImagerCubeSingleField(ImagerCube):
    """Single-field cube imaging; its methods follow the contracts of :class:`~astroviper.processing_functions.imaging.imager_cube_base.ImagerCube`."""

    name = "cube_single_field"
    field_layout = "single_field"

    @staticmethod
    def check_restoring_beam(image, restoring_beam):
        """Validate one target against the assembled cube PSF fits and weights."""
        from astroviper.processing_functions.imaging.imaging_conclude.restore import (
            check_cube_restoring_beam,
        )

        check_cube_restoring_beam(image, restoring_beam, "residual")

    @staticmethod
    def imaging_setup(
        ps_xdt,
        img_xds,
        image_params,
        imaging_weights_params,
        cycle_control_params,
        processing_set_data_group_name="corrected",
        single_precision_image=True,
        processing_function_threads=1,
        fft_backend="scipy",
        image_data_variables_keep=None,
        image_data_group_out_name="residual",
        psf_fitting_method="astroviper",
        gridding_kernel_params=None,
        primary_beam_params=None,
        *,
        restoring_beam=None,
        kernels: str | dict | None = None,
        input_checked: bool = False,
        gridder="anti_alias",
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_cube_base.ImagerCube.imaging_setup` by :func:`~astroviper.processing_functions.imaging.imaging_setup.imaging_setup.imaging_setup_single_field`, then the PSF of the exact PSF subtraction (none with ``cycle_control_params`` ``None``)."""
        import time

        import numpy as np

        from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
            imaging_setup_single_field,
        )
        from astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function import (
            make_subtraction_point_spread_function_single_field,
        )

        exact_psf_subtraction = (
            cycle_control_params is not None
            and cycle_control_params.get("exact_psf_subtraction", False)
        )
        # The polarization basis of the imaging weights, which the setup below
        # turns to Stokes on img_xds.
        correlation_coords = img_xds.polarization.values.copy()

        timing_df = imaging_setup_single_field(
            ps_xdt,
            img_xds,
            image_params,
            imaging_weights_params,
            processing_set_data_group_name=processing_set_data_group_name,
            single_precision_image=single_precision_image,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            image_data_variables_keep=image_data_variables_keep,
            image_data_group_out_name=image_data_group_out_name,
            psf_fitting_method=psf_fitting_method,
            gridding_kernel_params=gridding_kernel_params,
            primary_beam_params=primary_beam_params,
            restoring_beam=restoring_beam,
            kernels=kernels,
            input_checked=input_checked,
            gridder=gridder,
        )

        # exact_psf_subtraction: the PSF of twice the image size, made once and
        # used by the model updates only for the subtraction.
        setup_deconvolve_params = {}
        if exact_psf_subtraction and cycle_control_params["max_iter"] > 0:
            start = time.time()
            subtraction_psf_cube, _ = (
                make_subtraction_point_spread_function_single_field(
                    ps_xdt,
                    img_xds,
                    image_params,
                    correlation_coords,
                    ms_data_group_in_name=processing_set_data_group_name,
                    gridding_kernel_params=gridding_kernel_params,
                    processing_function_threads=processing_function_threads,
                    fft_backend=fft_backend,
                    complex_dtype=np.complex64
                    if single_precision_image
                    else np.complex128,
                    kernels=kernels,
                    gridder=gridder,
                )
            )
            timing_df["T_subtraction_psf"] = time.time() - start
            setup_deconvolve_params["subtraction_psf_cube"] = subtraction_psf_cube
        return timing_df, setup_deconvolve_params

    @staticmethod
    def residual_update(
        ps_xdt,
        img_xds,
        image_params,
        model_exists,
        processing_set_data_group_name="corrected",
        instrument_polarization_basis="linear",
        single_precision_image=True,
        processing_function_threads=1,
        fft_backend="scipy",
        image_data_variables_keep=None,
        image_data_group_in_name="model",
        image_data_group_out_name="residual",
        gridding_kernel_params=None,
        *,
        kernels: str | dict | None = None,
        input_checked: bool = False,
        gridder="anti_alias",
        observed_grid_cache=None,
    ):
        """Run one residual update (:meth:`~astroviper.processing_functions.imaging.imager_cube_base.ImagerCube.residual_update`).

        The method sequences the stage: the configuration check; the gridding
        kernel; with ``model_exists`` the model visibilities
        (:func:`~astroviper.processing_functions.imaging.residual_update.make_visibility_model.predict_model_visibilities_single_field`)
        and the residual visibilities
        (:func:`~astroviper.processing_functions.imaging.residual_update.calculate_residual_visibilities.calculate_residual_visibilities`),
        else only the turn to the correlation basis; the gridding
        (:func:`~astroviper.processing_functions.imaging.residual_update.make_undeconvolved_image.make_undeconvolved_image_single_field`);
        the normalization to the image (the gridder's ``uv_to_image``); the
        transform back to Stokes, with which the model returns to the
        dataset; and the timing frame.
        """
        if not input_checked:
            from astroviper.processing_functions.imaging.config_check import (
                CUBE_SINGLE_FIELD,
                check_residual_update,
            )

            check_residual_update(locals(), mode=CUBE_SINGLE_FIELD)

        import time

        import numpy as np
        import pandas as pd
        import toolviper.utils.logger as logger
        from toolviper.utils.memory_management import get_rss_gb

        from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
            transform_polarization_basis,
        )
        from astroviper.processing_functions.imaging.gridders.gridder_registry import (
            GRIDDERS,
        )
        from astroviper.processing_functions.imaging.residual_update.calculate_residual_visibilities import (
            calculate_residual_visibilities,
        )
        from astroviper.processing_functions.imaging.residual_update.make_undeconvolved_image import (
            make_undeconvolved_image_single_field,
        )
        from astroviper.processing_functions.imaging.residual_update.make_visibility_model import (
            predict_model_visibilities_single_field,
        )

        if image_data_variables_keep is None:
            image_data_variables_keep = []
        complex_dtype = np.complex64 if single_precision_image else np.complex128
        ps_data_group_name = processing_set_data_group_name

        start = time.time()
        fft_padding = image_params.get("fft_padding")
        gcf_xds = GRIDDERS[gridder].make_gcf_xds(gridding_kernel_params, fft_padding)
        T_gcf = time.time() - start

        # The degrid and residual visibility times stay zero on the first (dirty
        # image) cycle.
        T_fft_degrid = T_degrid = T_residual_vis = 0.0
        if model_exists:
            # Delete the SKY_RESIDUAL so the gridded residual image is rebuilt below.
            residual_data_group = img_xds.attrs["data_groups"][
                image_data_group_out_name
            ]
            img_xds.xr_img.delete_data_variables(variables=[residual_data_group["sky"]])

            # The model stays out of the dataset, in the Stokes basis, until the
            # dataset is back in that basis below.
            model, T_fft_degrid, T_transform_pol, T_degrid = (
                predict_model_visibilities_single_field(
                    ps_xdt,
                    img_xds,
                    image_params,
                    gcf_xds,
                    ms_data_group_in_name=ps_data_group_name,
                    image_data_group_in_name=image_data_group_in_name,
                    instrument_polarization_basis=instrument_polarization_basis,
                    processing_function_threads=processing_function_threads,
                    fft_backend=fft_backend,
                    fft_padding=fft_padding,
                    complex_dtype=complex_dtype,
                    gridder=gridder,
                    kernels=kernels,
                )
            )

            if observed_grid_cache is None:
                start = time.time()
                calculate_residual_visibilities(
                    ps_xdt,
                    ms_data_group_out_residual="residual",
                    ms_data_group_in_model="model",
                    ms_data_group_in_observed=ps_data_group_name,
                )
                T_residual_vis = time.time() - start
                ps_data_group_name = "residual"
            else:
                ps_data_group_name = "model"
                # The degridder has no observed data to propagate invalid values from.
                for name, mask in observed_grid_cache["invalid"].items():
                    ms = ps_xdt[name]
                    model_name = ms.attrs["data_groups"]["model"]["correlated_data"]
                    ms[model_name].values[mask] = np.nan
        else:
            # imaging_setup returns the dataset in the Stokes basis; the residual
            # is gridded in the correlation (instrument) basis.
            start = time.time()
            transform_polarization_basis(
                img_xds,
                new_polarization_basis=instrument_polarization_basis,
                overwrite=True,
            )
            T_transform_pol = time.time() - start

        # Only the visibility grid: the setup has made the PSF.
        start = time.time()
        make_undeconvolved_image_return_df = make_undeconvolved_image_single_field(
            ps_xdt,
            img_xds,
            image_params,
            gcf_xds,
            ms_data_group_in_name=ps_data_group_name,
            image_data_group_out_name=image_data_group_out_name,
            processing_function_threads=processing_function_threads,
            complex_dtype=complex_dtype,
            gridder=gridder,
            kernels=kernels,
        )
        if observed_grid_cache is not None:
            group = img_xds.attrs["data_groups"][image_data_group_out_name]
            grid = img_xds[group["visibility"]].values
            norm = img_xds[group["visibility_normalization"]].values
            if not model_exists:
                # The inverse transform may consume its input in place.
                observed_grid_cache.update(
                    grid=grid.copy(), norm=norm.copy(), invalid={}
                )
                for name, ms in ps_xdt.items():
                    observed = ms.attrs["data_groups"][ps_data_group_name][
                        "correlated_data"
                    ]
                    invalid = np.isnan(ms[observed].values)
                    if invalid.any():
                        observed_grid_cache["invalid"][name] = invalid
                    del ms[observed]
            else:
                # G W (Vobs - Vmodel) = G W Vobs - G W Vmodel. The sum
                # of weights is that of the accepted observations, not a difference.
                np.subtract(observed_grid_cache["grid"], grid, out=grid)
                norm[...] = observed_grid_cache["norm"]
            del grid
        T_grid = time.time() - start

        start = time.time()
        GRIDDERS[gridder].uv_to_image(
            img_xds,
            image_params=image_params,
            image_data_group_in_name=image_data_group_out_name,
            image_data_group_out_name=image_data_group_out_name,
            image_data_group_out_modified={
                "sky": "SKY_RESIDUAL",
            },
            overwrite=True,
            image_data_variables_keep=image_data_variables_keep,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            complex_dtype=complex_dtype,
            gcf_xds=gcf_xds,
            kernels=kernels,
        )
        T_fft_grid = time.time() - start
        logger.debug("Memory usage after residual update " + str(get_rss_gb()) + " GB")

        start = time.time()
        transform_polarization_basis(
            img_xds, new_polarization_basis="stokes", overwrite=True
        )
        if model_exists:
            img_xds[model.name] = model
        T_transform_pol += time.time() - start
        logger.debug(
            "Memory usage after transform polarization " + str(get_rss_gb()) + " GB"
        )

        return_df = pd.DataFrame(
            {
                "T_gcf": [T_gcf],
                "T_degrid": [T_degrid],
                "T_fft_degrid": [T_fft_degrid],
                "T_residual_vis": [T_residual_vis],
                "T_grid": [T_grid],
                "T_fft_grid": [T_fft_grid],
                "T_transform_pol": [T_transform_pol],
            }
        )
        # The fine-grained gridding timings (T_vis_mask, T_uv_sampling_grid, zero
        # as the setup makes that grid, and T_vis_grid).
        return_df = pd.concat([return_df, make_undeconvolved_image_return_df], axis=1)
        return return_df

    @staticmethod
    def auto_mask(
        img_xds,
        auto_mask_params,
        primary_beam_limit=DEFAULT_PRIMARY_BEAM_LIMIT,
        planes_stopped=None,
        threshold_reached=None,
        processing_function_threads=1,
        image_data_group_in_name="residual",
        image_data_group_out_name="residual",
        image_data_group_out_modified=None,
        fft_backend="scipy",
        *,
        input_checked: bool = False,
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_cube_base.ImagerCube.auto_mask` by :func:`~astroviper.processing_functions.image_analysis.make_auto_mask.make_auto_mask`."""
        from astroviper.processing_functions.image_analysis.make_auto_mask import (
            make_auto_mask,
        )

        return make_auto_mask(
            img_xds,
            auto_mask_params,
            primary_beam_limit=primary_beam_limit,
            planes_stopped=planes_stopped,
            threshold_reached=threshold_reached,
            processing_function_threads=processing_function_threads,
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_out_name,
            image_data_group_out_modified=image_data_group_out_modified,
            fft_backend=fft_backend,
            input_checked=input_checked,
        )

    @staticmethod
    def residual_imaging_dict(img_xds, image_data_group_in_name, cycle_control_params):
        """:meth:`~astroviper.processing_functions.imaging.imager_cube_base.ImagerCube.residual_imaging_dict` by :func:`~astroviper.processing_functions.imaging.utils.cycle_control.build_residual_imaging_dict`."""
        from astroviper.processing_functions.imaging.utils import (
            build_residual_imaging_dict,
        )

        return build_residual_imaging_dict(
            img_xds,
            image_data_group_in_name=image_data_group_in_name,
            cycle_control_params=cycle_control_params,
        )

    @staticmethod
    def model_update(
        img_xds,
        deconvolver,
        deconvolve_params,
        processing_function_threads=1,
        image_data_group_in_name="residual",
        image_data_group_out_name="model",
        *,
        static_xds=None,
        kernels: str | dict | None = None,
        input_checked: bool = False,
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_cube_base.ImagerCube.model_update` by :func:`~astroviper.processing_functions.imaging.model_update.model_update.model_update_cube_single_field`."""
        from astroviper.processing_functions.imaging.model_update.model_update import (
            model_update_cube_single_field,
        )

        return model_update_cube_single_field(
            img_xds,
            deconvolver,
            deconvolve_params,
            static_xds=static_xds,
            processing_function_threads=processing_function_threads,
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_out_name,
            kernels=kernels,
            input_checked=input_checked,
        )

    @staticmethod
    def imaging_conclude(
        img_xds,
        cycle_control_params,
        model_exists,
        restore,
        restoration_output,
        restoring_beam,
        image_data_variables_keep,
        processing_function_threads,
        fft_backend,
        *,
        defer_beam_fallback=False,
        input_checked: bool = False,
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_cube_base.ImagerCube.imaging_conclude`: the zero model and the restore."""
        primary_beam_limit = cycle_control_params.get(
            "primary_beam_limit", DEFAULT_PRIMARY_BEAM_LIMIT
        )
        if not input_checked and restore:
            from astroviper.processing_functions.imaging.config_check.predicates import (
                check_primary_beam_limit,
                check_restoration_output,
            )

            check_restoration_output(restoration_output)
            check_primary_beam_limit(
                primary_beam_limit,
                corrected_restore=restoration_output
                in ("primary_beam_corrected", "both"),
            )
        if not model_exists:
            # No model update ran. Make what one without components would have
            # left, so that every channel of a node task holds the same
            # variables: a zero model, as continuum imaging writes, and, when a
            # model update could run, the mask it would have made.
            import xarray as xr

            from astroviper.processing_functions.imaging.utils.clean_mask import (
                install_cube_clean_mask,
            )
            from astroviper.utils.data_group_tools import (
                create_data_groups_in_and_out,
                modify_data_groups_xds,
            )

            if img_xds.attrs["data_groups"]["residual"].get("mask") is not None or (
                cycle_control_params["max_iter"] > 0
                and cycle_control_params["max_cycles"] != 0
            ):
                install_cube_clean_mask(img_xds, "residual", primary_beam_limit)
            residual_group, model_group = create_data_groups_in_and_out(
                img_xds,
                data_group_in_name="residual",
                data_group_out_name="model",
                data_group_out_modified={"sky": "SKY_MODEL"},
                overwrite=True,
            )
            img_xds[model_group["sky"]] = xr.zeros_like(img_xds[residual_group["sky"]])
            modify_data_groups_xds(
                img_xds, "model", model_group, description="Created model."
            )

        from astroviper.processing_functions.imaging.imaging_conclude.finalize_image import (
            conclude_image,
        )

        return conclude_image(
            img_xds,
            restore=restore,
            restoration_output=restoration_output,
            primary_beam_limit=primary_beam_limit,
            restoring_beam=restoring_beam,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            defer_beam_fallback=defer_beam_fallback,
        )
