"""The imager of a cube of several pointings."""

from astroviper.processing_functions.imaging.imager_cube_single_field import (
    ImagerCubeSingleField,
)

# The data group for the one image of all pointings: the setup makes it from the data
# group of the user, and the residual updates grid it.
_DATA_GROUP = "tangent_plane"


class ImagerCubeMosaic(ImagerCubeSingleField):
    """Cube imaging of several pointings in one image, with the beams of the antennas.

    All pointings share the tangent plane of the image. The gridder applies the beam of
    each antenna or pointing to its data, and the weight matrix puts them together. So the
    stages of one field also work for a mosaic. What differs: the baselines about the
    tangent point
    (:func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_tangent_plane_data_group`),
    and the PSF, whose side lobes end where no pointing sees both places
    (:func:`~astroviper.processing_functions.imaging.imaging_setup.mosaic_beam.apply_beam_overlap`).
    """

    name = "cube_mosaic"
    field_layout = "mosaic"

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
        kernels: str | dict | None = None,
        input_checked: bool = False,
        gridder="anti_alias",
        beam_models=None,
        beam_params=None,
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_cube_base.ImagerCube.imaging_setup` for a mosaic.

        First the data group ``tangent_plane``, then
        :func:`~astroviper.processing_functions.imaging.imaging_setup.imaging_setup.imaging_setup_single_field`
        with it, in which the PSF is multiplied by the overlap of the beams.
        ``gridder`` must be one that applies a beam, and ``beam_models`` must be given.
        ``cycle_control_params`` is not used: no PSF is exact for all sources of a mosaic.
        """
        if not input_checked:
            from astroviper.processing_functions.imaging.config_check import (
                CUBE_MOSAIC,
                check_model_update,
                check_residual_update,
            )

            config = dict(locals())
            if cycle_control_params is None:
                # A setup without imaging cycles.
                del config["cycle_control_params"]
            check_residual_update(config, mode=CUBE_MOSAIC)
            check_model_update(config, mode=CUBE_MOSAIC)

        import time

        from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
            imaging_setup_single_field,
        )
        from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
            add_tangent_plane_data_group,
        )

        start = time.time()
        add_tangent_plane_data_group(
            ps_xdt,
            img_xds,
            ms_data_group_in_name=processing_set_data_group_name,
            ms_data_group_out_name=_DATA_GROUP,
        )
        T_tangent_plane = time.time() - start

        timing_df, wide_field_products = imaging_setup_single_field(
            ps_xdt,
            img_xds,
            image_params,
            imaging_weights_params,
            processing_set_data_group_name=_DATA_GROUP,
            single_precision_image=single_precision_image,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            image_data_variables_keep=image_data_variables_keep,
            image_data_group_out_name=image_data_group_out_name,
            psf_fitting_method=psf_fitting_method,
            gridding_kernel_params=gridding_kernel_params,
            primary_beam_params=primary_beam_params,
            kernels=kernels,
            input_checked=True,
            gridder=gridder,
            beam_models=beam_models,
            beam_params=beam_params,
            psf_beam_overlap=True,
        )
        timing_df["T_wide_field_products"] += T_tangent_plane
        return timing_df, {"deconvolve_params": {}, **wide_field_products}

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
        setup_products=None,
        visibility_prediction_params=None,
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_cube_base.ImagerCube.residual_update` for a mosaic: that of one field with the data group ``tangent_plane`` that :meth:`imaging_setup` has made from ``processing_set_data_group_name``, which is not read again."""
        if not input_checked:
            from astroviper.processing_functions.imaging.config_check import (
                CUBE_MOSAIC,
                check_residual_update,
            )

            check_residual_update(locals(), mode=CUBE_MOSAIC)

        return ImagerCubeSingleField.residual_update(
            ps_xdt,
            img_xds,
            image_params,
            model_exists,
            processing_set_data_group_name=_DATA_GROUP,
            instrument_polarization_basis=instrument_polarization_basis,
            single_precision_image=single_precision_image,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            image_data_variables_keep=image_data_variables_keep,
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_out_name,
            gridding_kernel_params=gridding_kernel_params,
            kernels=kernels,
            input_checked=True,
            gridder=gridder,
            setup_products=setup_products,
            visibility_prediction_params=visibility_prediction_params,
        )
