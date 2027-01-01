"""The imager of a continuum image of several pointings, by MVC with the beam of each antenna."""

from astroviper.processing_functions.imaging.imager_continuum_mvc_wide_field import (
    ImagerContinuumMvcWideField,
    check_setup_or_residual_update,
)
from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    MOSAIC_DATA_GROUP,
)


class ImagerContinuumMvcMosaic(ImagerContinuumMvcWideField):
    """Continuum imaging of several pointings in one image, with the beams of the antennas.

    All pointings share the tangent plane of the image. The gridder applies the beam of each
    antenna or pointing to its data, and the matrices of the weights and beams put them
    together: the sums over the image channels are those of
    :class:`~astroviper.processing_functions.imaging.imager_continuum_mvc_wide_field.ImagerContinuumMvcWideField`.
    What differs: the baselines about the tangent point
    (:func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_mosaic_data_group`);
    the point spread function, whose side lobes end where no pointing sees both places
    (:func:`~astroviper.processing_functions.imaging.imaging_setup.mosaic_beam.apply_beam_overlap`);
    and the functions of the regions, which have the round beam of the gridder at each pointing
    (:func:`~astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions.make_taylor_region_functions`).
    """

    name = "continuum_mvc_mosaic"
    field_layout = "mosaic"
    gridded_data_group_name = MOSAIC_DATA_GROUP

    @staticmethod
    def imaging_setup(
        ps_xdt,
        img_xds,
        image_params,
        imaging_weights_params,
        processing_set_data_group_name="corrected",
        single_precision_image=True,
        processing_function_threads=1,
        fft_backend="scipy",
        image_data_variables_keep=None,
        image_data_group_out_name="residual",
        make_primary_beam_taylor=True,
        gridding_kernel_params=None,
        *,
        kernels: str | dict | None = None,
        input_checked: bool = False,
        gridder="anti_alias",
        beam_models=None,
        beam_params=None,
        taylor_setup_sums_xds=None,
        psf_region_size=None,
        restoring_beam=None,
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.imaging_setup` for one image channel of a mosaic.

        First the data group ``tangent_plane``, in which the integrations whose beams do not
        reach the image have no weight, then the setup of one field with it. The point spread
        function is multiplied by the overlap of the beams, except with one phase centre: then
        it is that of the imager of one field. ``gridder`` must be one that applies a beam, and
        ``beam_models`` must be given.

        The tables of the gridder, ``gcf_xds``, also have
        ``LARGEST_POINTING_DISTANCE[frequency]`` (rad), the first minimum of the round beam: a
        channel uses an integration if an antenna points closer to the image than that. With it
        (:func:`~astroviper.processing_functions.imaging.config_check.mosaic.find_times_that_reach_image`)
        a part of the data gets the same integrations in a residual update.
        """
        if not input_checked:
            check_setup_or_residual_update(locals(), ImagerContinuumMvcMosaic.name)

        import time

        from astroviper.processing_functions.imaging.config_check.mosaic import (
            find_times_that_reach_image,
        )
        from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.mosaic_imaging_weights import (
            prepare_mosaic_imaging_weights,
        )
        from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
            add_mosaic_data_group,
        )

        start = time.time()
        reaches_image = find_times_that_reach_image(
            ps_xdt, img_xds, beam_models, beam_params, processing_function_threads
        )
        add_mosaic_data_group(
            ps_xdt, img_xds, reaches_image, processing_set_data_group_name
        )
        T_tangent_plane = time.time() - start
        start = time.time()
        prepare_mosaic_imaging_weights(
            ps_xdt,
            img_xds,
            image_params,
            imaging_weights_params,
            beam_models,
            beam_params,
            gridder,
            gridding_kernel_params,
            MOSAIC_DATA_GROUP,
            processing_function_threads,
            kernels=kernels,
        )
        T_weights = time.time() - start
        timing_df, setup_products = ImagerContinuumMvcWideField.imaging_setup(
            ps_xdt,
            img_xds,
            image_params,
            imaging_weights_params,
            processing_set_data_group_name=MOSAIC_DATA_GROUP,
            single_precision_image=single_precision_image,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            image_data_variables_keep=image_data_variables_keep,
            image_data_group_out_name=image_data_group_out_name,
            make_primary_beam_taylor=make_primary_beam_taylor,
            gridding_kernel_params=gridding_kernel_params,
            kernels=kernels,
            input_checked=True,
            gridder=gridder,
            beam_models=beam_models,
            beam_params=beam_params,
            taylor_setup_sums_xds=taylor_setup_sums_xds,
            psf_region_size=psf_region_size,
            restoring_beam=restoring_beam,
        )
        timing_df["T_wide_field_products"] += T_tangent_plane
        timing_df["T_weights"] += T_weights
        # A residual update can have a part of the data, and the same integrations of them.
        beam_radius = next(iter(reaches_image.values())).beam_radius.values
        setup_products["gcf_xds"]["LARGEST_POINTING_DISTANCE"] = (
            "frequency",
            beam_radius,
            {"units": "rad"},
        )
        return timing_df, setup_products

    @staticmethod
    def residual_update(
        ps_xdt,
        img_xds,
        model_uv_xds,
        image_params,
        is_first_cycle,
        model_xds=None,
        primary_beam_xds=None,
        processing_set_data_group_name="corrected",
        instrument_polarization_basis="linear",
        single_precision_image=True,
        processing_function_threads=1,
        fft_backend="scipy",
        image_data_variables_keep=None,
        visibility_memory_mode="recompute",
        observed_visibility_grid_xds=None,
        image_data_group_in_name="model",
        image_data_group_out_name="residual",
        gridding_kernel_params=None,
        *,
        kernels: str | dict | None = None,
        input_checked: bool = False,
        gridder="anti_alias",
        sky_xds=None,
        setup_products=None,
        visibility_prediction_params=None,
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.residual_update` for a mosaic: that of one field with the data group ``tangent_plane``. The data have it from :meth:`imaging_setup`, or, if they were read again, from :func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_mosaic_data_group` for the same ``processing_set_data_group_name``, which is not read here."""
        if not input_checked:
            check_setup_or_residual_update(locals(), ImagerContinuumMvcMosaic.name)

        return ImagerContinuumMvcWideField.residual_update(
            ps_xdt,
            img_xds,
            model_uv_xds,
            image_params,
            is_first_cycle,
            model_xds=model_xds,
            primary_beam_xds=primary_beam_xds,
            processing_set_data_group_name=MOSAIC_DATA_GROUP,
            instrument_polarization_basis=instrument_polarization_basis,
            single_precision_image=single_precision_image,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            image_data_variables_keep=image_data_variables_keep,
            visibility_memory_mode=visibility_memory_mode,
            observed_visibility_grid_xds=observed_visibility_grid_xds,
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_out_name,
            gridding_kernel_params=gridding_kernel_params,
            kernels=kernels,
            input_checked=True,
            gridder=gridder,
            sky_xds=sky_xds,
            setup_products=setup_products,
            visibility_prediction_params=visibility_prediction_params,
        )

    @staticmethod
    def combine(img_xds, config, static_xds, *, initialize_static_products):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.combine` as for one field. The image gets the name of this imager."""
        ImagerContinuumMvcWideField.combine(
            img_xds,
            config,
            static_xds,
            initialize_static_products=initialize_static_products,
        )
        if initialize_static_products:
            img_xds.attrs["imager"] = ImagerContinuumMvcMosaic.name

    @staticmethod
    def model_update(
        img_xds,
        deconvolver,
        deconvolve_params,
        processing_function_threads=1,
        image_data_group_in_name="residual",
        image_data_group_out_name="model",
        *,
        n_planes_at_once: int | None = None,
        kernels: str | dict | None = None,
        input_checked: bool = False,
        product_config=None,
        hessian_cache=None,
        setup_products=None,
        sky_xds=None,
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.model_update` as for one field: each region has the point spread functions of the pointings that see it."""
        if not input_checked:
            from astroviper.processing_functions.imaging.config_check import (
                CONTINUUM_MOSAIC,
                check_model_update,
            )

            check_model_update(
                {
                    "imager": ImagerContinuumMvcMosaic.name,
                    "deconvolver": deconvolver,
                    "deconvolve_params": deconvolve_params,
                    "image_params": {"n_taylor_terms": img_xds.sizes["taylor_term"]},
                    "n_planes_at_once": n_planes_at_once,
                    "setup_products": setup_products,
                    "kernels": kernels,
                },
                mode=CONTINUUM_MOSAIC,
            )
        return ImagerContinuumMvcWideField.model_update(
            img_xds,
            deconvolver,
            deconvolve_params,
            processing_function_threads=processing_function_threads,
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_out_name,
            n_planes_at_once=n_planes_at_once,
            kernels=kernels,
            input_checked=True,
            product_config=product_config,
            hessian_cache=hessian_cache,
            setup_products=setup_products,
            sky_xds=sky_xds,
        )

    @staticmethod
    def imaging_conclude(
        img_xds,
        image_data_group_in_residual_name="residual",
        image_data_group_in_model_name="model",
        image_data_group_out_restore_name="restored",
        processing_function_threads=1,
        primary_beam_limit=0.2,
        primary_beam_key="primary_beam",
        deconvolver="hogbom",
        restoration_output="apparent",
        restoring_beam=None,
        input_checked=False,
        fft_backend="scipy",
        *,
        setup_products=None,
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.imaging_conclude` as for one field."""
        if not input_checked:
            from astroviper.processing_functions.imaging.imaging_conclude.restore import (
                check_continuum_restore_configuration,
            )

            check_continuum_restore_configuration(
                {
                    **locals(),
                    "continuum_mode": ImagerContinuumMvcMosaic.continuum_mode,
                    "imager": ImagerContinuumMvcMosaic.name,
                },
                img_xds,
            )
        return ImagerContinuumMvcWideField.imaging_conclude(
            img_xds,
            image_data_group_in_residual_name=image_data_group_in_residual_name,
            image_data_group_in_model_name=image_data_group_in_model_name,
            image_data_group_out_restore_name=image_data_group_out_restore_name,
            processing_function_threads=processing_function_threads,
            primary_beam_limit=primary_beam_limit,
            primary_beam_key=primary_beam_key,
            deconvolver=deconvolver,
            restoration_output=restoration_output,
            restoring_beam=restoring_beam,
            input_checked=True,
            fft_backend=fft_backend,
            setup_products=setup_products,
        )
