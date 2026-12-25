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
    (:func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_tangent_plane_data_group`);
    the PSF, whose side lobes end where no pointing sees both places
    (:func:`~astroviper.processing_functions.imaging.imaging_setup.mosaic_beam.apply_beam_overlap`);
    and the model update, which cleans each region of the image with its own PSF
    (:func:`~astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions.make_region_point_spread_functions`).
    """

    name = "cube_mosaic"
    field_layout = "mosaic"
    gridded_data_group_name = _DATA_GROUP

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
        with it, in which the PSF is multiplied by the overlap of the beams. With one phase
        centre it is not: then the PSF is that of the imager of one field. In between the
        integrations whose beams do not reach the image in a channel lose their weight there
        (:func:`~astroviper.processing_functions.imaging.config_check.mosaic.find_times_that_reach_image`).
        ``gridder`` must be one that applies a beam, and ``beam_models`` must be given.

        Then, if model updates follow, the PSFs of the regions of ``psf_region_size``
        (``cycle_control_params``), in the time ``T_region_psf``. They go to the model
        updates as ``deconvolve_params["region_psf_xds"]``. The largest side lobe of all of
        them, ``MAX_SIDELOBE_ALL_REGIONS``, is for cycle control: one level for all regions
        of a plane. The automatic mask takes the side lobe of the PSF of the image. The
        attribute ``measurement_equation`` of the image gets the ``psf_region_size`` that
        was used and the number of regions with a PSF, ``n_psf_region``.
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

        import numpy as np
        import xarray as xr

        from astroviper.processing_functions.imaging.config_check.mosaic import (
            find_times_that_reach_image,
            psf_region_size,
        )
        from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
            imaging_setup_single_field,
        )
        from astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions import (
            make_region_point_spread_functions,
            region_margin,
        )
        from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
            add_tangent_plane_data_group,
        )
        from astroviper.processing_functions.imaging.utils.cycle_control import (
            complete_cycle_control_params,
        )
        from astroviper.processing_functions.imaging.utils.frequency_mapping import (
            get_frequency_map,
        )
        from astroviper.utils.data_group_tools import set_data_group_roles_xds

        start = time.time()
        add_tangent_plane_data_group(
            ps_xdt,
            img_xds,
            ms_data_group_in_name=processing_set_data_group_name,
            ms_data_group_out_name=_DATA_GROUP,
        )
        reaches_image = find_times_that_reach_image(
            ps_xdt, img_xds, beam_models, beam_params, processing_function_threads
        )
        for ms_name, reaches in reaches_image.items():
            if not reaches.all():
                ms_xdt = ps_xdt[ms_name]
                weight = ms_xdt[ms_xdt.attrs["data_groups"][_DATA_GROUP]["weight"]]
                is_used = reaches.values[:, get_frequency_map(img_xds, ms_xdt)]
                ms_xdt[weight.name] = weight.where(
                    xr.DataArray(is_used, dims=("time", "frequency"))
                )
        T_tangent_plane = time.time() - start

        controls = complete_cycle_control_params(
            cycle_control_params or {}, wide_field=True
        )
        # None without regions.
        region_size = psf_region_size(
            ps_xdt,
            img_xds,
            beam_models,
            beam_params,
            controls,
            processing_function_threads,
        )
        margin = 0.0 if region_size is None else region_margin(img_xds, region_size)

        phase_center = np.concatenate(
            [
                ms_xdt["observation_geometry_xds"].PHASE_CENTER_RA_DEC.values
                for ms_xdt in ps_xdt.values()
            ]
        )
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
            psf_beam_overlap=len(np.unique(phase_center, axis=0)) > 1,
            margin=margin,
        )
        timing_df["T_wide_field_products"] += T_tangent_plane

        deconvolve_params = {}
        if region_size is not None:
            start = time.time()
            region_psf_xds = make_region_point_spread_functions(
                ps_xdt,
                img_xds,
                image_params,
                wide_field_products,
                region_size,
                controls["primary_beam_limit"],
                _DATA_GROUP,
                processing_function_threads=processing_function_threads,
                fft_backend=fft_backend,
                complex_dtype=np.complex64 if single_precision_image else np.complex128,
                gridder=gridder,
                image_data_group_name=image_data_group_out_name,
                psf_fitting_method=psf_fitting_method,
                kernels=kernels,
            )
            img_xds.attrs.setdefault("measurement_equation", {}).update(
                psf_region_size=region_size,
                n_psf_region=region_psf_xds.sizes["region"],
            )
            largest = region_psf_xds.MAX_SIDELOBE_POINT_SPREAD_FUNCTION.max("region")
            # Only the values: the coordinates of the image have attributes of their own.
            img_xds["MAX_SIDELOBE_ALL_REGIONS"] = (
                ("time", "frequency", "polarization"),
                np.repeat(
                    largest.values[..., None], img_xds.sizes["polarization"], axis=-1
                ),
            )
            set_data_group_roles_xds(
                img_xds,
                image_data_group_out_name,
                {"max_sidelobe_all_regions": "MAX_SIDELOBE_ALL_REGIONS"},
            )
            deconvolve_params["region_psf_xds"] = region_psf_xds
            # Only the PSFs of the regions need it.
            del wide_field_products["normalization_with_margin_xds"]
            timing_df["T_region_psf"] = time.time() - start
        return timing_df, {
            "deconvolve_params": deconvolve_params,
            **wide_field_products,
        }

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
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_cube_base.ImagerCube.model_update` for a mosaic: with the ``region_psf_xds`` of :meth:`imaging_setup` in ``deconvolve_params`` region by region, by :func:`~astroviper.processing_functions.imaging.model_update.model_update_by_regions.model_update_by_regions`; without it with the PSF of the image."""
        if not input_checked:
            from astroviper.processing_functions.imaging.config_check import (
                CUBE_MOSAIC,
                check_model_update,
            )

            check_model_update(locals(), mode=CUBE_MOSAIC)

        return ImagerCubeSingleField.model_update(
            img_xds,
            deconvolver,
            deconvolve_params,
            processing_function_threads=processing_function_threads,
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_out_name,
            n_planes_at_once=n_planes_at_once,
            kernels=kernels,
            input_checked=True,
        )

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
