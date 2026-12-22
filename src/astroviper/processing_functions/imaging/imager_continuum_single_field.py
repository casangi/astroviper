"""The imager of single-field continuum imaging by MFS."""

import numpy as np

from astroviper.processing_functions.imaging.imager_continuum_base import (
    ImagerContinuum,
)
from astroviper.processing_functions.imaging.imaging_conclude.restore_primary_beam_corrected import (
    restore_mfs_primary_beam_corrected,
)
from astroviper.processing_functions.imaging.primary_beam.primary_beam_taylor import (
    finalize_reference_primary_beam,
    fit_mfs_primary_beam_taylor,
)
from astroviper.processing_functions.imaging.residual_update.prepare_continuum_model import (
    prepare_model_uv_continuum_single_field,
)
from astroviper.processing_functions.imaging.weight_statistics import (
    mfs_channel_imaging_weight_sums,
)


class ImagerContinuumSingleField(ImagerContinuum):
    """Single-field continuum imaging by MFS; its methods follow the contracts of :class:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum`."""

    name = "continuum_single_field"
    field_layout = "single_field"
    continuum_mode = "mfs"
    map_task_model = "model_uv_xds"
    images_channels = False
    static_variables = ("PRIMARY_BEAM_REFERENCE",)
    model_state_variables = ("SKY_MODEL",)
    approximate_hessian = False
    caches = (("mfs_visibility_grid", "visibility_memory_mode"),)

    @staticmethod
    def imaging_setup(
        ps_xdt,
        img_xds,
        image_params,
        imaging_weights_params,
        processing_set_data_group_name="corrected",
        single_precision_image=True,
        processing_function_threads=1,
        fft_backend="pyfftw",
        image_data_variables_keep=None,
        image_data_group_out_name="residual",
        make_primary_beam_taylor=True,
        gridding_kernel_params=None,
        *,
        kernels: str | dict | None = None,
        input_checked: bool = False,
        gridder="anti_alias",
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.imaging_setup`: the Taylor PSFs and the primary beam at the reference frequency."""
        if not input_checked:
            from astroviper.processing_functions.imaging.config_check import (
                CONTINUUM_SINGLE_FIELD,
                check_residual_update,
            )

            check_residual_update(
                {
                    **locals(),
                    "continuum_mode": ImagerContinuumSingleField.continuum_mode,
                },
                mode=CONTINUUM_SINGLE_FIELD,
            )

        import time

        import pandas as pd

        from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
            continuum_setup_timing,
            convert_primary_beam_to_reference_frequency,
            prepare_continuum_setup,
        )
        from astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function import (
            make_point_spread_function_continuum_single_field,
        )

        if image_data_variables_keep is None:
            image_data_variables_keep = []

        if single_precision_image:
            float_dtype = np.float32
            complex_dtype = np.complex64
        else:
            float_dtype = np.float64
            complex_dtype = np.complex128

        n_taylor_terms = image_params["n_taylor_terms"]
        reference_frequency = image_params["reference_frequency"]

        T_weights, weights_were_calculated = prepare_continuum_setup(
            ps_xdt,
            img_xds,
            imaging_weights_params,
            ImagerContinuumSingleField.continuum_mode,
            n_taylor_terms,
            reference_frequency,
            processing_set_data_group_name=processing_set_data_group_name,
            image_data_group_out_name=image_data_group_out_name,
            processing_function_threads=processing_function_threads,
            kernels=kernels,
        )

        start = time.time()
        point_spread_function_return_df = (
            make_point_spread_function_continuum_single_field(
                ps_xdt,
                img_xds,
                image_params,
                n_taylor_terms=n_taylor_terms,
                reference_frequency=reference_frequency,
                ms_data_group_in_name=processing_set_data_group_name,
                image_data_group_in_name=image_data_group_out_name,
                image_data_group_out_name=image_data_group_out_name,
                image_data_variables_keep=image_data_variables_keep,
                gridding_kernel_params=gridding_kernel_params,
                processing_function_threads=processing_function_threads,
                fft_backend=fft_backend,
                complex_dtype=complex_dtype,
                input_checked=True,
                gridder=gridder,
                kernels=kernels,
            )
        )
        T_make_point_spread_function = time.time() - start

        start = time.time()
        channel_imaging_weight_sums = None
        if make_primary_beam_taylor:
            channel_imaging_weight_sums = mfs_channel_imaging_weight_sums(
                ps_xdt, img_xds, processing_set_data_group_name
            )
        convert_primary_beam_to_reference_frequency(
            img_xds,
            image_params=image_params,
            reference_frequency=reference_frequency,
            n_taylor_terms=n_taylor_terms,
            float_dtype=float_dtype,
            image_data_group_in_name=image_data_group_out_name,
            make_primary_beam_taylor=make_primary_beam_taylor,
            channel_imaging_weight_sums=channel_imaging_weight_sums,
        )
        primary_beam_return_df = pd.DataFrame({"T_primary_beam": [time.time() - start]})
        T_primary_beam = float(primary_beam_return_df["T_primary_beam"].iloc[0])
        return continuum_setup_timing(
            T_weights,
            T_make_point_spread_function,
            T_primary_beam,
            n_taylor_terms,
            reference_frequency,
            weights_were_calculated,
            point_spread_function_return_df,
        )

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
        fft_backend="pyfftw",
        image_data_variables_keep=None,
        visibility_memory_mode="recompute",
        observed_visibility_grid_xds=None,
        image_data_group_in_name="model",
        image_data_group_out_name="residual",
        last_residual_update=False,
        gridding_kernel_params=None,
        *,
        kernels: str | dict | None = None,
        input_checked: bool = False,
        gridder="anti_alias",
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.residual_update`: in a later cycle the model visibilities and the residual, then the Taylor grids."""
        if not input_checked:
            from astroviper.processing_functions.imaging.config_check import (
                CONTINUUM_SINGLE_FIELD,
                check_driver_workflow,
                check_residual_update,
            )

            config = {
                **locals(),
                "continuum_mode": ImagerContinuumSingleField.continuum_mode,
            }
            check_residual_update(config, mode=CONTINUUM_SINGLE_FIELD)
            check_driver_workflow(config, mode=CONTINUUM_SINGLE_FIELD)

        import time

        from astroviper.processing_functions.imaging.residual_update.calculate_residual_visibilities import (
            residual_visibilities_to_grid,
        )
        from astroviper.processing_functions.imaging.residual_update.make_visibility_model import (
            make_visibility_model_continuum_single_field,
        )
        from astroviper.processing_functions.imaging.residual_update.residual_update import (
            continuum_gridding_inputs,
            continuum_residual_update_timing,
        )

        (
            n_taylor_terms,
            reference_frequency,
            complex_dtype,
            fft_padding,
            gcf_xds,
            T_gcf,
        ) = continuum_gridding_inputs(
            image_params, single_precision_image, gridding_kernel_params, gridder
        )
        ps_data_group_name = processing_set_data_group_name

        T_degrid = 0.0
        T_residual_vis = 0.0

        # ------------------------------------------------------------
        # Later imaging cycles:
        # predict the current model and form residual visibilities.
        # ------------------------------------------------------------
        if not is_first_cycle:
            # delete an old residual if present
            residual_data_group = img_xds.attrs.get("data_groups", {}).get(
                image_data_group_out_name,
                {},
            )

            residual_sky_name = residual_data_group.get("sky")

            if residual_sky_name is not None and residual_sky_name in img_xds:
                img_xds.xr_img.delete_data_variables(variables=[residual_sky_name])

            degrid_start = time.time()

            make_visibility_model_continuum_single_field(
                ps_xdt,
                model_uv_xds,
                gcf_xds,
                n_taylor_terms=n_taylor_terms,
                reference_frequency=reference_frequency,
                ms_data_group_in_name=ps_data_group_name,
                ms_data_group_out_name="model",
                ms_data_group_out_modified={
                    "correlated_data": "VISIBILITY_MODEL",
                },
                image_data_group_in_name=image_data_group_in_name,
                processing_function_threads=processing_function_threads,
                fft_padding=fft_padding,
                input_checked=True,
                gridder=gridder,
                kernels=kernels,
            )

            T_degrid += time.time() - degrid_start

            # In the cached modes the globally reduced observed-data grid is
            # retained by the append node. Grid only the predicted model
            # contribution here; the append node forms observed minus model
            # after reduction.
            ps_data_group_name, T_residual_vis = residual_visibilities_to_grid(
                ps_xdt, ps_data_group_name, visibility_memory_mode
            )

        # ------------------------------------------------------------
        # Grid residual
        # ------------------------------------------------------------

        start = time.time()

        from astroviper.processing_functions.imaging.residual_update.make_undeconvolved_image import (
            make_undeconvolved_image_continuum_single_field,
        )

        make_undeconvolved_image_return_df = (
            make_undeconvolved_image_continuum_single_field(
                ps_xdt,
                img_xds,
                image_params,
                gcf_xds,
                n_taylor_terms=n_taylor_terms,
                reference_frequency=reference_frequency,
                ms_data_group_in_name=ps_data_group_name,
                image_data_group_out_name=image_data_group_out_name,
                processing_function_threads=processing_function_threads,
                complex_dtype=complex_dtype,
                input_checked=True,
                gridder=gridder,
                kernels=kernels,
            )
        )

        T_grid = time.time() - start
        return continuum_residual_update_timing(
            T_gcf,
            T_degrid,
            T_residual_vis,
            T_grid,
            n_taylor_terms,
            is_first_cycle,
            last_residual_update,
            make_undeconvolved_image_return_df,
        )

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
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.prepare_combine`: nothing to prepare; the reduction combines the Taylor grids."""
        return 0.0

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
    ):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.imaging_conclude`: the primary-beam corrected Taylor terms are divided by the primary-beam Taylor polynomial before they are restored."""
        from astroviper.processing_functions.imaging.imaging_conclude.restore import (
            _resolve_restoration_continuum_mode,
            check_continuum_restore_configuration,
            prepare_continuum_restoration,
            resolve_continuum_restoration_products,
            restore_taylor_terms,
            write_continuum_restoration,
        )

        if not input_checked:
            check_continuum_restore_configuration(
                {
                    **locals(),
                    "continuum_mode": ImagerContinuumSingleField.continuum_mode,
                },
                img_xds,
            )
        residual_name, model_name = resolve_continuum_restoration_products(
            img_xds, image_data_group_in_residual_name, image_data_group_in_model_name
        )
        # The image's metadata must name this imager's continuum mode.
        _resolve_restoration_continuum_mode(
            img_xds, img_xds[residual_name], ImagerContinuumSingleField.continuum_mode
        )
        prepared = prepare_continuum_restoration(
            img_xds,
            residual_name,
            model_name,
            image_data_group_in_residual_name,
            deconvolver,
        )
        if restoration_output in {"primary_beam_corrected", "both"}:
            (
                products,
                array_timing,
                corrected_spectral_residual,
                correction_primary_beam,
            ) = restore_mfs_primary_beam_corrected(
                img_xds,
                prepared,
                image_data_group_in_residual_name,
                primary_beam_limit,
                restoration_output,
                restoring_beam,
                processing_function_threads=processing_function_threads,
                fft_backend=fft_backend,
            )
        else:
            products, array_timing = restore_taylor_terms(
                prepared["residual_ordered"],
                prepared["model_ordered"],
                prepared["beam_taylor"],
                prepared["pixel_size"],
                processing_function_threads=processing_function_threads,
                primary_beam=None,
                primary_beam_limit=primary_beam_limit,
                restoration_output=restoration_output,
                restoring_beam=restoring_beam,
                fft_backend=fft_backend,
            )
            corrected_spectral_residual = correction_primary_beam = None
        timing_df = write_continuum_restoration(
            img_xds,
            prepared,
            products,
            array_timing,
            corrected_spectral_residual,
            correction_primary_beam,
            image_data_group_in_residual_name,
            image_data_group_out_restore_name,
            restoration_output,
            restoring_beam,
        )
        return timing_df

    @staticmethod
    def combine(img_xds, config, static_xds, *, initialize_static_products):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.combine`: the residual Taylor images of the reduced products, and in the first cycle the Taylor PSFs."""
        from astroviper.processing_functions.imaging.gridders.gridder_registry import (
            GRIDDERS,
        )
        from astroviper.processing_functions.imaging.utils.taylor_planes import (
            check_continuum_taylor_layout,
        )

        gridder = GRIDDERS[config["gridder"]]
        image_params = config["image_params"]
        image_data_group_name = config["image_data_group_in_name"]
        gcf_xds = gridder.make_gcf_xds(
            config["gridding_kernel_params"], image_params.get("fft_padding")
        )
        gridder.uv_to_image(
            img_xds,
            image_params=image_params,
            image_data_group_in_name=image_data_group_name,
            image_data_group_out_name=image_data_group_name,
            image_data_group_out_modified={
                "sky": "SKY_RESIDUAL",
            },
            overwrite=True,
            image_data_variables_keep=config["image_data_variables_keep"],
            processing_function_threads=config["processing_function_threads"],
            fft_backend=config["fft_backend"],
            complex_dtype=config["complex_dtype"],
            gcf_xds=gcf_xds,
            kernels=config["kernels"],
        )

        # ------------------------------------------------------------------
        # Direct MFS: the inverse-FFT result is already a Taylor stack.
        # Store validated scalar values as Python numbers for Zarr serialization.
        # ------------------------------------------------------------------
        residual = img_xds["SKY_RESIDUAL"]

        check_continuum_taylor_layout(
            residual,
            name="SKY_RESIDUAL",
            term_dimension="taylor_term",
            expected_count=config["n_taylor_terms"],
        )

        residual.attrs.update(
            {
                "description": "Continuum residual Taylor products.",
                "continuum_mode": "mfs",
                "n_taylor_terms": int(config["n_taylor_terms"]),
                "reference_frequency": float(config["reference_frequency"]),
                "placeholder": False,
            }
        )

        if initialize_static_products:
            gridder.uv_to_image(
                img_xds,
                image_params=image_params,
                image_data_group_in_name=image_data_group_name,
                image_data_group_out_name=image_data_group_name,
                image_data_group_out_modified={
                    "point_spread_function": "POINT_SPREAD_FUNCTION",
                },
                overwrite=True,
                image_data_variables_keep=config["image_data_variables_keep"],
                processing_function_threads=config["processing_function_threads"],
                fft_backend=config["fft_backend"],
                complex_dtype=config["complex_dtype"],
                gcf_xds=gcf_xds,
                kernels=config["kernels"],
            )

    @staticmethod
    def static_products(img_xds, config, static_image_variable_names):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.static_products`: the primary beam at the reference frequency, and the UV sampling when kept."""
        # Install the static PB evaluated at the Taylor reference frequency.
        finalize_reference_primary_beam(
            img_xds,
            reference_frequency=config["reference_frequency"],
            image_data_group_name=config["image_data_group_in_name"],
        )
        if "uv_sampling" in config["image_data_variables_keep"]:
            static_image_variable_names += ("UV_SAMPLING", "UV_SAMPLING_NORMALIZATION")
        static_variable_names = static_image_variable_names
        return static_image_variable_names, static_variable_names

    @staticmethod
    def fit_primary_beam_taylor(input_data, input_params):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.fit_primary_beam_taylor`: with ``make_primary_beam_taylor``, the fit of the reduced MFS contributions."""
        restoration_xds = None
        if input_params.get("make_primary_beam_taylor", False):
            restoration_xds = fit_mfs_primary_beam_taylor(
                input_data["image"],
                primary_beam_limit=input_params.get("primary_beam_limit", 0.2),
            ).to_dataset()
        return restoration_xds

    @staticmethod
    def prepare_model_uv(model_xds, input_params, *, input_checked=False):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.prepare_model_uv` by :func:`~astroviper.processing_functions.imaging.residual_update.prepare_continuum_model.prepare_model_uv_continuum_single_field`."""
        model_uv_xds = prepare_model_uv_continuum_single_field(
            model_xds,
            image_params=input_params["image_params"],
            instrument_polarization_basis=input_params.get(
                "instrument_polarization_basis",
                "linear",
            ),
            single_precision_image=input_params.get(
                "single_precision_image",
                True,
            ),
            processing_function_threads=input_params.get(
                "processing_function_threads",
                1,
            ),
            fft_backend=input_params.get("fft_backend", "pyfftw"),
            gridding_kernel_params=input_params.get("gridding_kernel_params"),
            kernels=input_params.get("kernels"),
            input_checked=input_checked or input_params.get("input_checked", False),
            gridder=input_params.get("gridder", "anti_alias"),
        )
        return model_uv_xds

    @staticmethod
    def additive_variables(gridder, is_first_cycle, restore, imager_params):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.additive_variables`: what the gridder accumulates, in the first cycle with its sampling and with ``restore`` the primary-beam fit sums."""
        from astroviper.processing_functions.imaging.gridders.gridder_registry import (
            GRIDDERS,
        )

        # The map tasks return what the gridder accumulates (the uv
        # grids, or the sums of the Taylor images and PSFs of the
        # direct Fourier transform) with its normalizations.
        return (
            tuple(GRIDDERS[gridder].grid_roles.values())
            + (
                tuple(GRIDDERS[gridder].grid_uv_sampling_roles.values())
                if is_first_cycle
                else ()
            )
            + (
                (
                    "MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR",
                    "MFS_PRIMARY_BEAM_FIT_MOMENTS",
                )
                if is_first_cycle and restore
                else ()
            )
        )
