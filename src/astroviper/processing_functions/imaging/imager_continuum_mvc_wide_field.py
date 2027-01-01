"""The imager of single-field continuum imaging by MVC with the beam of each antenna."""

import copy
import time

import numpy as np

from astroviper.processing_functions.imaging.imager_continuum_base import (
    ImagerContinuum,
)
from astroviper.processing_functions.imaging.model_update.continuum_clean_mask import (
    make_auto_mask_taylor_terms,
)
from astroviper.processing_functions.imaging.model_update.continuum_residual_statistics import (
    build_continuum_residual_imaging_dict,
)
from astroviper.processing_functions.imaging.utils.taylor_planes import (
    WIDE_FIELD_TAYLOR_VARIABLE,
)


class ImagerContinuumMvcWideField(ImagerContinuum):
    """Single-field continuum imaging by MVC with the beam of each antenna; its methods follow the contracts of :class:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum`.

    It images one group of data channels after the other, in all Stokes parameters, and
    keeps only sums over them
    (:mod:`~astroviper.processing_functions.imaging.normalization.taylor_normalization`).
    The setup and the residual update take one image channel for each call. Q and U refer to
    the axis ``m`` of the image, until
    :func:`~astroviper.processing_functions.imaging.imaging_conclude_continuum_wide_field.imaging_conclude_continuum_wide_field`
    turns the finished images to north.
    """

    name = "continuum_mvc_wide_field"
    field_layout = "single_field"
    continuum_mode = "mvc"
    uses_beam_models = True
    uses_refinement_fraction = True
    noise_is_threshold = True
    map_task_model = "sky_xds"
    images_channels = True
    model_state_variables = ("SKY_MODEL", "PRIMARY_BEAM")
    approximate_hessian = False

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
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.imaging_setup` for one image channel and its data: its point spread function, the matrices of its weights and beams, its part of the primary beam, and what the functions of the regions need of its weights. ``img_xds`` keeps none of them."""
        if not input_checked:
            check_setup_or_residual_update(locals(), ImagerContinuumMvcWideField.name)

        from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_image import (
            keep_uv_grid,
        )
        from astroviper.processing_functions.imaging.gridders.gridder_registry import (
            GRIDDERS,
        )
        from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
            continuum_setup_timing,
            prepare_continuum_setup,
        )
        from astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function import (
            first_correlation,
            make_point_spread_function_single_field,
        )
        from astroviper.processing_functions.imaging.imaging_setup.mosaic_beam import (
            apply_beam_overlap,
        )
        from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
            has_several_phase_centers,
            is_on_tangent_plane,
        )
        from astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions import (
            make_region_weights,
        )
        from astroviper.processing_functions.imaging.imaging_setup.taylor_setup_sums import (
            add_taylor_setup_sums,
            make_taylor_setup_sums,
        )
        from astroviper.processing_functions.imaging.imaging_setup.wide_field_products import (
            make_antenna_responses,
            make_gridder_tables,
        )
        from astroviper.processing_functions.imaging.normalization.weight_matrix import (
            make_weight_sums,
        )
        from astroviper.processing_functions.imaging.utils import (
            leave_out_unusable_samples,
        )
        from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
            uv_grid_of_image,
        )

        n_taylor_terms = int(image_params["n_taylor_terms"])
        reference_frequency = float(image_params["reference_frequency"])
        image_frequencies = np.asarray(
            image_params.get("frequency_coords", img_xds.frequency.values), dtype=float
        )

        uv_grid = uv_grid_of_image(image_params, gridder, gridding_kernel_params)
        for ms_xdt in ps_xdt.values():
            leave_out_unusable_samples(ms_xdt, processing_set_data_group_name, uv_grid)
        T_weights, weights_were_calculated = prepare_continuum_setup(
            ps_xdt,
            img_xds,
            imaging_weights_params,
            ImagerContinuumMvcWideField.continuum_mode,
            n_taylor_terms,
            reference_frequency,
            processing_set_data_group_name=processing_set_data_group_name,
            image_data_group_out_name=image_data_group_out_name,
            processing_function_threads=processing_function_threads,
            kernels=kernels,
        )

        # All correlations have the same imaging weights.
        start = time.time()
        psf_xds = img_xds.isel(polarization=[0])
        psf_xds.attrs = copy.deepcopy(img_xds.attrs)
        point_spread_function_return_df = make_point_spread_function_single_field(
            first_correlation(ps_xdt, img_xds, processing_set_data_group_name),
            psf_xds,
            image_params,
            ms_data_group_in_name=processing_set_data_group_name,
            image_data_group_in_name=image_data_group_out_name,
            image_data_group_out_name=image_data_group_out_name,
            image_data_variables_keep=[],
            gridding_kernel_params=gridding_kernel_params,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            complex_dtype=np.complex64 if single_precision_image else np.complex128,
            gridder=gridder,
            kernels=kernels,
        )
        T_make_point_spread_function = time.time() - start

        start = time.time()
        antenna_responses = make_antenna_responses(
            ps_xdt, img_xds, beam_models, beam_params, processing_set_data_group_name
        )
        gridder_class = GRIDDERS[gridder]
        beam_of_gridder, products = {}, {}
        if gridder_class.applies_beam:
            gcf_xds, beam_of_gridder, tangent_plane = make_gridder_tables(
                ps_xdt,
                img_xds,
                antenna_responses,
                beam_models,
                beam_params,
                processing_set_data_group_name,
                gridder,
                processing_function_threads,
                gridding_kernel_params=gridding_kernel_params,
                fft_padding=image_params.get("fft_padding"),
                lowest_frequency=image_frequencies.min(),
            )
            for ms_name, geometry_xds in tangent_plane.items():
                ps_xdt[ms_name]["tangent_plane_geometry_xds"] = geometry_xds
            # The residual updates get parts of the data.
            keep_uv_grid(gcf_xds, ps_xdt, img_xds)
            products["gcf_xds"] = gcf_xds
            is_mosaic = is_on_tangent_plane(ps_xdt, processing_set_data_group_name)
            if is_mosaic and has_several_phase_centers(ps_xdt):
                apply_beam_overlap(psf_xds, gcf_xds, image_data_group_out_name)
        weight_sums_xds = make_weight_sums(
            ps_xdt,
            img_xds,
            antenna_responses,
            processing_set_data_group_name,
            processing_function_threads,
            **beam_of_gridder,
            raster_frequency=image_frequencies.max(),
            beam_frequency="image",
            kernels=kernels,
        )
        if taylor_setup_sums_xds is None:
            taylor_setup_sums_xds = make_taylor_setup_sums(
                weight_sums_xds,
                img_xds,
                image_frequencies,
                n_taylor_terms,
                reference_frequency,
                single_precision_image,
                n_power=gridder_class.n_power,
                applies_beam=gridder_class.applies_beam,
                taylor_variable=image_params.get(
                    "taylor_variable", WIDE_FIELD_TAYLOR_VARIABLE
                ),
                # A restoring_beam needs all orders, the fit of the clean beam only the first.
                n_psf_taylor_order=(
                    None if psf_region_size is None or restoring_beam is not None else 1
                ),
            )
        add_taylor_setup_sums(
            taylor_setup_sums_xds,
            weight_sums_xds,
            ps_xdt,
            psf_xds,
            antenna_responses,
            processing_set_data_group_name,
            image_data_group_name=image_data_group_out_name,
            processing_function_threads=processing_function_threads,
            beam_of_gridder=beam_of_gridder,
        )
        region_weights = None
        if psf_region_size is not None:
            region_weights = make_region_weights(
                ps_xdt, img_xds, processing_set_data_group_name, psf_region_size
            )
        T_wide_field_products = time.time() - start

        timing_df = continuum_setup_timing(
            T_weights,
            T_make_point_spread_function,
            0.0,
            n_taylor_terms,
            reference_frequency,
            weights_were_calculated,
            point_spread_function_return_df,
        )
        timing_df["T_wide_field_products"] = T_wide_field_products
        return timing_df, {
            "antenna_responses": antenna_responses,
            "taylor_setup_sums_xds": taylor_setup_sums_xds,
            "region_weights": region_weights,
            **products,
        }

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
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.residual_update` for data that belong to one image channel, or to a few. :func:`~astroviper.processing_functions.imaging.residual_update.predict_taylor_sky.predict_taylor_sky` predicts the visibilities of ``sky_xds``, for each channel of the data and through the beams of its antennas."""
        if not input_checked:
            check_setup_or_residual_update(locals(), ImagerContinuumMvcWideField.name)

        from astroviper.processing_functions.imaging.gridders.measurement_sets import (
            stokes_from_layers,
        )
        from astroviper.processing_functions.imaging.residual_update.calculate_residual_visibilities import (
            residual_visibilities_to_grid,
        )
        from astroviper.processing_functions.imaging.residual_update.chi_squared import (
            add_chi_squared,
        )
        from astroviper.processing_functions.imaging.residual_update.make_undeconvolved_image import (
            make_undeconvolved_image_single_field,
        )
        from astroviper.processing_functions.imaging.residual_update.predict_taylor_sky import (
            predict_taylor_sky,
        )
        from astroviper.processing_functions.imaging.residual_update.residual_update import (
            continuum_gridding_inputs,
            continuum_residual_update_timing,
        )
        from astroviper.processing_functions.imaging.residual_update.taylor_sky_sums import (
            add_sum_of_weights,
        )
        from astroviper.processing_functions.imaging.utils import (
            leave_out_unusable_samples,
        )
        from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
            uv_grid_of_image,
        )

        n_taylor_terms, _, complex_dtype, _, gcf_xds, T_gcf = continuum_gridding_inputs(
            image_params, single_precision_image, gridding_kernel_params, gridder
        )
        # The tables of a gridder with a beam.
        gcf_xds = (setup_products or {}).get("gcf_xds", gcf_xds)
        ps_data_group_name = processing_set_data_group_name
        uv_grid = uv_grid_of_image(image_params, gridder, gridding_kernel_params)
        for ms_xdt in ps_xdt.values():
            leave_out_unusable_samples(ms_xdt, ps_data_group_name, uv_grid)

        timing = {"T_degrid": 0.0}
        T_residual_vis = 0.0
        if sky_xds is not None:
            taylor_normalization_xds = setup_products["taylor_normalization_xds"]
            timing = predict_taylor_sky(
                ps_xdt,
                sky_xds,
                setup_products,
                taylor_normalization_xds.frequency.item(),
                ps_data_group_name,
                processing_function_threads,
                complex_dtype,
                taylor_variable=taylor_normalization_xds.attrs["taylor_variable"],
                visibility_prediction_params=visibility_prediction_params,
                fft_backend=fft_backend,
                kernels=kernels,
            )
            ps_data_group_name, T_residual_vis = residual_visibilities_to_grid(
                ps_xdt, ps_data_group_name, "recompute"
            )

        start = time.time()
        add_chi_squared(ps_xdt, img_xds, ps_data_group_name, image_data_group_out_name)
        add_sum_of_weights(
            ps_xdt, img_xds, ps_data_group_name, image_data_group_out_name
        )
        from_layers = stokes_from_layers(gridder, ps_xdt, img_xds)
        make_undeconvolved_image_return_df = make_undeconvolved_image_single_field(
            ps_xdt,
            img_xds,
            image_params,
            gcf_xds,
            ms_data_group_in_name=ps_data_group_name,
            image_data_group_out_name=image_data_group_out_name,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            complex_dtype=complex_dtype,
            gridder=gridder,
            to_stokes=from_layers,
            stokes_weights=img_xds.SUM_OF_WEIGHTS.values if from_layers else None,
            kernels=kernels,
        )
        timing_df = continuum_residual_update_timing(
            T_gcf,
            timing.pop("T_degrid"),
            T_residual_vis,
            time.time() - start,
            n_taylor_terms,
            is_first_cycle,
            make_undeconvolved_image_return_df,
        )
        for name, seconds in timing.items():
            timing_df[name] = seconds
        return timing_df

    @staticmethod
    def prepare_combine(
        img_xds,
        image_params,
        primary_beam_xds,
        single_precision_image,
        processing_function_threads,
        fft_backend,
        visibility_memory_mode,
        is_first_cycle,
        primary_beam_limit,
        imager_params,
        gridding_kernel_params,
        gridder,
        *,
        kernels: str | dict | None = None,
        taylor_sums_xds=None,
        setup_products=None,
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.prepare_combine`: the images of the correlations, added to the sums over the image channels."""
        from astroviper.processing_functions.imaging.gridders.gridder_base import (
            LayeredGridder,
        )
        from astroviper.processing_functions.imaging.gridders.gridder_registry import (
            GRIDDERS,
        )
        from astroviper.processing_functions.imaging.residual_update.taylor_sky_sums import (
            add_taylor_sky_sums,
        )
        from astroviper.processing_functions.imaging.utils.imaging_polarization import (
            is_four_correlation_basis,
        )

        start = time.time()
        # For a four-correlation image the output of the layers is real
        # only when the gridder has already added the weighted Stokes planes.
        in_stokes = (
            issubclass(GRIDDERS[gridder], LayeredGridder)
            and is_four_correlation_basis(img_xds.polarization.values)
            and not np.iscomplexobj(
                img_xds[img_xds.attrs["data_groups"]["residual"]["sky"]]
            )
        )
        if not in_stokes:
            GRIDDERS[gridder].uv_to_image(
                img_xds,
                image_params=image_params,
                image_data_group_in_name="residual",
                image_data_group_out_name="residual",
                image_data_group_out_modified={"sky": "SKY_RESIDUAL_MVC_CUBE"},
                overwrite=True,
                image_data_variables_keep=[],
                processing_function_threads=processing_function_threads,
                fft_backend=fft_backend,
                complex_dtype=np.complex64 if single_precision_image else np.complex128,
                gcf_xds=GRIDDERS[gridder].make_gcf_xds(
                    gridding_kernel_params, image_params.get("fft_padding")
                ),
                kernels=kernels,
            )
        add_taylor_sky_sums(
            taylor_sums_xds,
            img_xds,
            setup_products["taylor_normalization_xds"],
            "residual",
            processing_function_threads,
            in_stokes=in_stokes,
        )
        return time.time() - start

    @staticmethod
    def additive_variables(gridder, is_first_cycle, restore, imager_params):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.additive_variables`: those of the setup if ``is_first_cycle``, as it is a graph of its own, else those of a residual update."""
        from astroviper.processing_functions.imaging.imaging_setup.taylor_setup_sums import (
            TAYLOR_SETUP_SUMS,
        )
        from astroviper.processing_functions.imaging.residual_update.taylor_sky_sums import (
            TAYLOR_SUMS,
        )

        return TAYLOR_SETUP_SUMS if is_first_cycle else TAYLOR_SUMS

    @staticmethod
    def combine(img_xds, config, static_xds, *, initialize_static_products):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.combine`: with ``initialize_static_products`` the images that do not change, from the sums of the setup, else ``SKY_RESIDUAL`` from the sums of a residual update."""
        from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
            check_spectral_sampling,
        )
        from astroviper.processing_functions.imaging.imaging_setup.taylor_setup_sums import (
            make_taylor_setup_images,
        )
        from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
            describe_taylor_terms,
            make_taylor_residual,
        )

        taylor_normalization_xds = config["setup_products"]["taylor_normalization_xds"]
        image_data_group_name = config["image_data_group_in_name"]
        n_threads = config["processing_function_threads"]
        if not initialize_static_products:
            make_taylor_residual(
                img_xds, taylor_normalization_xds, image_data_group_name, n_threads
            )
            return

        check_spectral_sampling(
            taylor_normalization_xds.MEAN_FREQUENCY.values,
            img_xds.SUM_OF_WEIGHTS.sum(["time", "correlation"]).values,
            n_taylor_terms=taylor_normalization_xds.sizes["taylor_term"],
            reference_frequency=taylor_normalization_xds.frequency.item(),
        )
        warnings = make_taylor_setup_images(
            img_xds,
            taylor_normalization_xds,
            config["primary_beam_limit"],
            image_data_group_name,
            n_threads,
        )
        img_xds.attrs["imager"] = ImagerContinuumMvcWideField.name
        img_xds.attrs["taylor_terms"] = {
            **describe_taylor_terms(taylor_normalization_xds),
            "warnings": warnings,
        }

    @staticmethod
    def static_products(img_xds, config, static_image_variable_names):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.static_products`: also ``N_TAYLOR_TERMS``. :meth:`combine` has made all of them."""
        return static_image_variable_names, (
            *static_image_variable_names,
            "N_TAYLOR_TERMS",
        )

    @staticmethod
    def fit_primary_beam_taylor(input_data, input_params):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.fit_primary_beam_taylor`: no fit, as all terms have the same primary beam."""
        return None

    @staticmethod
    def auto_mask(
        img_xds,
        auto_mask_params,
        auto_mask_state=None,
        primary_beam_limit=0.0,
        threshold_reached=None,
        processing_function_threads=1,
        image_data_group_in_name="residual",
        image_data_group_out_name="residual",
        fft_backend="scipy",
        *,
        planes_without_model=None,
        input_checked: bool = False,
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.auto_mask` from all orthonormal Taylor terms, by :func:`~astroviper.processing_functions.imaging.model_update.continuum_clean_mask.make_auto_mask_taylor_terms`."""
        return make_auto_mask_taylor_terms(
            img_xds,
            auto_mask_params,
            auto_mask_state=auto_mask_state,
            primary_beam_limit=primary_beam_limit,
            threshold_reached=threshold_reached,
            processing_function_threads=processing_function_threads,
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_out_name,
            fft_backend=fft_backend,
            planes_without_model=planes_without_model,
            input_checked=input_checked,
        )

    @staticmethod
    def residual_imaging_dict(img_xds, image_data_group_in_name, cycle_control_params):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.residual_imaging_dict` of the size of all orthonormal Taylor terms."""
        return build_continuum_residual_imaging_dict(
            img_xds, image_data_group_in_name, cycle_control_params, all_terms=True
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
        n_planes_at_once: int | None = None,
        kernels: str | dict | None = None,
        input_checked: bool = False,
        product_config=None,
        hessian_cache=None,
        setup_products=None,
        sky_xds=None,
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.model_update` by :func:`~astroviper.processing_functions.imaging.model_update.update_taylor_sky.update_taylor_sky`.

        The model is ``sky_xds``, not a variable of ``img_xds``, so
        ``image_data_group_out_name`` is not used; nor are ``product_config`` and
        ``hessian_cache``, as nothing of the products has to be checked again. With
        ``regions_xds`` and ``read_region`` in ``setup_products`` each region has its own
        point spread functions.
        """
        from astroviper.processing_functions.imaging.model_update.update_taylor_sky import (
            update_taylor_sky,
        )

        if not input_checked:
            from astroviper.processing_functions.imaging.config_check import (
                CONTINUUM_SINGLE_FIELD,
                check_model_update,
            )

            check_model_update(
                {
                    "imager": ImagerContinuumMvcWideField.name,
                    "deconvolver": deconvolver,
                    "deconvolve_params": deconvolve_params,
                    "image_params": {"n_taylor_terms": img_xds.sizes["taylor_term"]},
                    "n_planes_at_once": n_planes_at_once,
                    "setup_products": setup_products,
                    "kernels": kernels,
                },
                mode=CONTINUUM_SINGLE_FIELD,
            )
        new_sky_xds, deconvolve_dict, return_df = update_taylor_sky(
            img_xds,
            sky_xds,
            setup_products["taylor_normalization_xds"],
            deconvolver,
            deconvolve_params,
            processing_function_threads=processing_function_threads,
            image_data_group_in_name=image_data_group_in_name,
            regions_xds=setup_products.get("regions_xds"),
            read_region=setup_products.get("read_region"),
            n_planes_at_once=n_planes_at_once,
            kernels=kernels,
        )
        return deconvolve_dict, return_df, new_sky_xds

    @staticmethod
    def install_model(img_xds, model_xds):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.install_model` from the sky model of :meth:`model_update`, by :func:`~astroviper.processing_functions.imaging.residual_update.predict_taylor_sky.install_taylor_sky`."""
        from astroviper.processing_functions.imaging.residual_update.predict_taylor_sky import (
            install_taylor_sky,
        )

        install_taylor_sky(img_xds, model_xds)

    @staticmethod
    def prepare_model_uv(model_xds, input_params, *, input_checked=False):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.prepare_model_uv`: none; the residual update predicts from the sky that :meth:`model_update` returns."""
        return None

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
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.imaging_conclude` with :func:`~astroviper.processing_functions.imaging.imaging_conclude.restore_taylor_sky.restore_taylor_sky`. Q and U still refer to the axis ``m``: :func:`~astroviper.processing_functions.imaging.imaging_conclude_continuum_wide_field.imaging_conclude_continuum_wide_field` calls this method and then turns all images to north."""
        from astroviper.processing_functions.imaging.imaging_conclude.restore import (
            check_continuum_restore_configuration,
        )
        from astroviper.processing_functions.imaging.imaging_conclude.restore_taylor_sky import (
            restore_taylor_sky,
        )

        if not input_checked:
            check_continuum_restore_configuration(
                {
                    **locals(),
                    "continuum_mode": ImagerContinuumMvcWideField.continuum_mode,
                    "imager": ImagerContinuumMvcWideField.name,
                },
                img_xds,
            )
        return restore_taylor_sky(
            img_xds,
            setup_products,
            image_data_group_in_residual_name=image_data_group_in_residual_name,
            image_data_group_in_model_name=image_data_group_in_model_name,
            image_data_group_out_restore_name=image_data_group_out_restore_name,
            processing_function_threads=processing_function_threads,
            primary_beam_limit=primary_beam_limit,
            restoration_output=restoration_output,
            restoring_beam=restoring_beam,
            fft_backend=fft_backend,
        )


def check_setup_or_residual_update(config, imager):
    """The checks of the setup and of the residual update of a continuum imager with beam
    models.

    Parameters
    ----------
    config : mapping
        The parameters of the method.
    imager : str
        Registry name of the imager.

    Raises
    ------
    NotImplementedError, TypeError, ValueError
        For parameters that the imager does not take.
    """
    from astroviper.processing_functions.imaging.config_check import (
        check_driver_workflow,
        check_model_update,
        check_residual_update,
    )
    from astroviper.processing_functions.imaging.imager_registry import (
        IMAGERS,
        imaging_mode,
    )

    mode = imaging_mode(imager)
    config = {
        **config,
        "continuum_mode": IMAGERS[imager].continuum_mode,
        "imager": imager,
    }
    check_residual_update(config, mode=mode)
    check_driver_workflow(config, mode=mode)
    check_model_update(
        {
            "imager": imager,
            "image_params": config["image_params"],
            "cycle_control_params": {"psf_region_size": config.get("psf_region_size")},
        },
        mode=mode,
    )
