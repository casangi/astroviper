"""The imager of single-field continuum imaging by MVC."""

import time

import numpy as np

from astroviper.processing_functions.imaging.imager_continuum_base import (
    ImagerContinuum,
)
from astroviper.processing_functions.imaging.imaging_conclude.restore_primary_beam_corrected import (
    restore_mvc_primary_beam_corrected,
)
from astroviper.processing_functions.imaging.primary_beam.primary_beam_taylor import (
    fit_mvc_primary_beam_taylor,
)
from astroviper.processing_functions.imaging.residual_update.mvc_taylor_normal_equations import (
    finalize_mvc_taylor_normal_equations,
    make_mvc_taylor_normal_equation_contributions,
)
from astroviper.processing_functions.imaging.residual_update.prepare_continuum_model import (
    prepare_model_uv_mvc_single_field,
)
from astroviper.utils.continuum_cache import (
    MVC_LOCAL_BEAM_ADDITIVE_VARIABLES,
    MVC_LOCAL_BEAM_STATIC_VARIABLES,
    MVC_OBSERVED_NORMALIZATION_CACHE,
    MVC_OBSERVED_VISIBILITY_CACHE,
)


def _model_update_approximation(imager_params):
    """The approximation of the MVC model update that ``imager_params`` asks for."""
    return (imager_params or {}).get(
        "mvc_model_update_approximation", "local_beam_moments"
    )


class ImagerContinuumMvcSingleField(ImagerContinuum):
    """Single-field continuum imaging by MVC; its methods follow the contracts of :class:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum`."""

    name = "continuum_mvc_single_field"
    field_layout = "single_field"
    continuum_mode = "mvc"
    map_task_model = "model_xds"
    images_channels = True
    static_variables = ()
    model_state_variables = ("SKY_MODEL", "PRIMARY_BEAM")
    own_params = ("mvc_model_update_approximation",)
    approximate_hessian = True
    caches = (
        ("wideband_primary_beam", "wideband_primary_beam_memory_mode"),
        ("mvc_visibility_grid", "visibility_memory_mode"),
    )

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
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.imaging_setup`: the channel PSFs and the channel primary beams."""
        if not input_checked:
            from astroviper.processing_functions.imaging.config_check import (
                CONTINUUM_SINGLE_FIELD,
                check_residual_update,
            )

            check_residual_update(
                {
                    **locals(),
                    "continuum_mode": ImagerContinuumMvcSingleField.continuum_mode,
                },
                mode=CONTINUUM_SINGLE_FIELD,
            )

        from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
            continuum_setup_timing,
            prepare_continuum_setup,
        )
        from astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function import (
            grid_point_spread_function_single_field,
        )
        from astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam import (
            make_continuum_primary_beam_single_field,
        )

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
            ImagerContinuumMvcSingleField.continuum_mode,
            n_taylor_terms,
            reference_frequency,
            processing_set_data_group_name=processing_set_data_group_name,
            image_data_group_out_name=image_data_group_out_name,
            processing_function_threads=processing_function_threads,
            kernels=kernels,
        )

        start = time.time()
        point_spread_function_return_df = grid_point_spread_function_single_field(
            ps_xdt,
            img_xds,
            image_params,
            ms_data_group_in_name=processing_set_data_group_name,
            image_data_group_in_name=image_data_group_out_name,
            image_data_group_out_name=image_data_group_out_name,
            gridding_kernel_params=gridding_kernel_params,
            processing_function_threads=processing_function_threads,
            complex_dtype=complex_dtype,
            gridder=gridder,
            kernels=kernels,
        )
        T_make_point_spread_function = time.time() - start

        primary_beam_return_df = make_continuum_primary_beam_single_field(
            img_xds,
            image_params,
            image_data_group_in_name=image_data_group_out_name,
            image_data_group_out_name=image_data_group_out_name,
            list_dish_diameters=image_params.get("list_dish_diameters"),
            list_blockage_diameters=image_params.get("list_blockage_diameters"),
            ipower=image_params.get("primary_beam_ipower", 2),
            float_dtype=float_dtype,
        )
        # MVC requires the full channel-dependent PB cube.
        primary_beam_name = img_xds.attrs["data_groups"][image_data_group_out_name][
            "primary_beam"
        ]

        img_xds[primary_beam_name].attrs.update(
            {
                "description": (
                    "Partition-local frequency-dependent primary beam used by MVC."
                ),
                "continuum_mode": "mvc",
            }
        )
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
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.residual_update`: in a later cycle the channel model visibilities and the residual, then the channel grids."""
        if not input_checked:
            from astroviper.processing_functions.imaging.config_check import (
                CONTINUUM_SINGLE_FIELD,
                check_driver_workflow,
                check_residual_update,
            )

            config = {
                **locals(),
                "continuum_mode": ImagerContinuumMvcSingleField.continuum_mode,
            }
            check_residual_update(config, mode=CONTINUUM_SINGLE_FIELD)
            check_driver_workflow(config, mode=CONTINUUM_SINGLE_FIELD)

        from astroviper.processing_functions.imaging.residual_update.calculate_residual_visibilities import (
            residual_visibilities_to_grid,
        )
        from astroviper.processing_functions.imaging.residual_update.make_undeconvolved_image import (
            make_undeconvolved_image_single_field,
        )
        from astroviper.processing_functions.imaging.residual_update.make_visibility_model import (
            make_visibility_model_single_field,
        )
        from astroviper.processing_functions.imaging.residual_update.residual_update import (
            continuum_gridding_inputs,
            continuum_residual_update_timing,
        )

        n_taylor_terms, _, complex_dtype, _, gcf_xds, T_gcf = continuum_gridding_inputs(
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
            if model_xds is None:
                raise ValueError(
                    "MVC requires the accumulated image-domain Taylor model."
                )

            if primary_beam_xds is None:
                raise ValueError(
                    "MVC requires the task-local frequency-dependent primary beam."
                )

            frequency_values = np.asarray(
                img_xds.coords["frequency"].values,
                dtype=np.float64,
            )

            degrid_start = time.time()
            local_model_uv_xds = prepare_model_uv_mvc_single_field(
                model_xds,
                primary_beam_xds,
                frequency_values,
                image_params,
                instrument_polarization_basis=(instrument_polarization_basis),
                single_precision_image=(single_precision_image),
                processing_function_threads=(processing_function_threads),
                fft_backend=fft_backend,
                image_data_group_in_name=image_data_group_in_name,
                image_data_group_out_name=image_data_group_in_name,
                gridding_kernel_params=gridding_kernel_params,
                gridder=gridder,
                input_checked=True,
                kernels=kernels,
            )

            make_visibility_model_single_field(
                ps_xdt,
                local_model_uv_xds,
                gcf_xds,
                ms_data_group_in_name=ps_data_group_name,
                ms_data_group_out_name="model",
                ms_data_group_out_modified={
                    "correlated_data": "VISIBILITY_MODEL",
                },
                image_data_group_in_name=(image_data_group_in_name),
                processing_function_threads=processing_function_threads,
                fft_padding=image_params.get("fft_padding"),
                gridder=gridder,
                kernels=kernels,
            )
            # MVC prepares its channel-dependent UV model locally immediately
            # before degridding, so report both prediction steps together.
            T_degrid += time.time() - degrid_start

            ps_data_group_name, T_residual_vis = residual_visibilities_to_grid(
                ps_xdt, ps_data_group_name, visibility_memory_mode
            )

        # ------------------------------------------------------------
        # Grid residual
        # ------------------------------------------------------------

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

        if not is_first_cycle and visibility_memory_mode != "recompute":
            if observed_visibility_grid_xds is None:
                raise ValueError(
                    "Cached-grid MVC cycles require a task-local observed "
                    "visibility grid."
                )
            from astroviper.processing_functions.imaging.residual_update.make_residual_visibility_grid import (
                form_residual_grid_from_cache,
            )

            form_residual_grid_from_cache(
                observed_visibility_grid_xds,
                img_xds,
                image_data_group_in_observed=image_data_group_out_name,
                image_data_group_in_model=image_data_group_out_name,
                grid_kind="MVC",
            )
            img_xds.attrs["continuum_mode"] = "mvc"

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
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.prepare_combine`: the channel residual and first-cycle PSF images, the map task's Taylor normal-equation contributions, and in a cached first cycle the observed grid."""
        from astroviper.processing_functions.imaging.gridders.gridder_registry import (
            GRIDDERS,
        )

        mvc_observed_grid_xds = None
        if is_first_cycle and visibility_memory_mode != "recompute":
            residual_group = img_xds.attrs["data_groups"]["residual"]
            visibility_name = residual_group["visibility"]
            normalization_name = residual_group["visibility_normalization"]
            mvc_observed_grid_xds = img_xds[[visibility_name, normalization_name]].copy(
                deep=True
            )
            mvc_observed_grid_xds.attrs = img_xds.attrs.copy()
            mvc_observed_grid_xds.attrs["visibility_grid_source"] = "observed_data"

        start = time.time()
        images = {"sky": "SKY_RESIDUAL_MVC_CUBE"}
        if is_first_cycle:
            images["point_spread_function"] = "POINT_SPREAD_FUNCTION_MVC_CUBE"
        gcf_xds = GRIDDERS[gridder].make_gcf_xds(
            gridding_kernel_params, image_params.get("fft_padding")
        )
        for role, name in images.items():
            GRIDDERS[gridder].uv_to_image(
                img_xds,
                image_params=image_params,
                image_data_group_in_name="residual",
                image_data_group_out_name="residual",
                image_data_group_out_modified={role: name},
                overwrite=True,
                image_data_variables_keep=[],
                processing_function_threads=processing_function_threads,
                fft_backend=fft_backend,
                complex_dtype=(
                    np.complex64 if single_precision_image else np.complex128
                ),
                gcf_xds=gcf_xds,
                kernels=kernels,
            )

        residual_group = img_xds.attrs["data_groups"]["residual"]
        primary_beam_name = residual_group.get("primary_beam")
        if primary_beam_name is not None and primary_beam_name in img_xds:
            primary_beam = img_xds[primary_beam_name]
        elif primary_beam_xds is not None:
            primary_beam_name = primary_beam_xds.attrs.get(
                "primary_beam_name",
                "PRIMARY_BEAM",
            )
            primary_beam = primary_beam_xds[primary_beam_name]
        else:
            raise RuntimeError(
                "MVC map-local Taylor construction requires its channel primary beam."
            )

        contributions = make_mvc_taylor_normal_equation_contributions(
            img_xds[residual_group["sky"]],
            img_xds[residual_group["point_spread_function"]]
            if is_first_cycle
            else None,
            primary_beam,
            img_xds[residual_group["visibility_normalization"]],
            img_xds[residual_group["uv_sampling_normalization"]]
            if is_first_cycle
            else None,
            n_taylor_terms=image_params.get("n_taylor_terms", 2),
            reference_frequency=image_params["reference_frequency"],
            primary_beam_limit=primary_beam_limit,
            mvc_model_update_approximation=_model_update_approximation(imager_params),
            include_local_beam_static=is_first_cycle,
            input_checked=True,
        )
        for variable_name, data_array in contributions.data_vars.items():
            img_xds[variable_name] = data_array
        img_xds.attrs.update(contributions.attrs)

        if mvc_observed_grid_xds is not None:
            residual_group = mvc_observed_grid_xds.attrs["data_groups"]["residual"]
            img_xds[MVC_OBSERVED_VISIBILITY_CACHE] = mvc_observed_grid_xds[
                residual_group["visibility"]
            ]
            img_xds[MVC_OBSERVED_NORMALIZATION_CACHE] = mvc_observed_grid_xds[
                residual_group["visibility_normalization"]
            ]

        T_local_ifft = time.time() - start
        return T_local_ifft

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
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.imaging_conclude`: the primary-beam corrected Taylor terms are restored, then divided by the common primary beam."""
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
                    "continuum_mode": ImagerContinuumMvcSingleField.continuum_mode,
                },
                img_xds,
            )
        residual_name, model_name = resolve_continuum_restoration_products(
            img_xds, image_data_group_in_residual_name, image_data_group_in_model_name
        )
        # The image's metadata must name this imager's continuum mode.
        _resolve_restoration_continuum_mode(
            img_xds,
            img_xds[residual_name],
            ImagerContinuumMvcSingleField.continuum_mode,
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
            ) = restore_mvc_primary_beam_corrected(
                img_xds,
                prepared,
                image_data_group_in_residual_name,
                primary_beam_limit,
                primary_beam_key,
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
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.combine`: the global normalization of the reduced Taylor contributions, and the effective primary beam."""
        n_taylor_terms = config["n_taylor_terms"]
        image_data_group_name = config["image_data_group_in_name"]
        local_beam_moments = (
            _model_update_approximation(config["imager_params"]) == "local_beam_moments"
        )
        if initialize_static_products and local_beam_moments:
            # Counts must remain additive through every reduce level. Once the
            # global reduction is complete, later cycles only need count >= N.
            img_xds["MVC_RESIDUAL_BEAM_SUPPORTED"] = (
                img_xds["MVC_RESIDUAL_BEAM_CHANNEL_COUNT"] >= n_taylor_terms
            )
            img_xds["MVC_RESIDUAL_BEAM_SUPPORTED"].attrs = {
                "n_taylor_terms": n_taylor_terms,
                "description": "At least n_taylor_terms positive-weight channels above the PB cutoff.",
            }
            del img_xds["MVC_RESIDUAL_BEAM_CHANNEL_COUNT"]
        effective_primary_beam = None
        if not initialize_static_products:
            static_primary_beam = static_xds["PRIMARY_BEAM"]
            effective_primary_beam = static_primary_beam.isel(
                frequency=0,
                drop=True,
            ).transpose("time", "polarization", "l", "m")

            if local_beam_moments:
                missing = [
                    name
                    for name in MVC_LOCAL_BEAM_STATIC_VARIABLES
                    if name not in static_xds
                ]
                if missing:
                    raise KeyError(
                        f"The cached MVC local-beam state is missing {missing}."
                    )
                for name in MVC_LOCAL_BEAM_STATIC_VARIABLES:
                    # Reattach shallow views of the first-cycle global moments;
                    # finalization reads but does not modify their backing arrays.
                    img_xds[name] = static_xds[name].copy(deep=False)

        (
            residual_taylor,
            psf_taylor,
            effective_primary_beam,
        ) = finalize_mvc_taylor_normal_equations(
            img_xds,
            effective_primary_beam=effective_primary_beam,
        )

        img_xds["SKY_RESIDUAL"] = residual_taylor
        img_xds.attrs["data_groups"][image_data_group_name]["sky"] = "SKY_RESIDUAL"

        if initialize_static_products:
            if psf_taylor is None:
                raise RuntimeError(
                    "The first MVC reduction did not contain Taylor PSF contributions."
                )
            img_xds["POINT_SPREAD_FUNCTION"] = psf_taylor
            img_xds.attrs["data_groups"][image_data_group_name][
                "point_spread_function"
            ] = "POINT_SPREAD_FUNCTION"

        # ----------------------------------------------------------
        # Construct the effective PB used only by the model update.
        # ----------------------------------------------------------

        contribution_variables = [
            name for name in img_xds.data_vars if name.startswith("MVC_")
        ]
        if initialize_static_products:
            contribution_variables = [
                name
                for name in contribution_variables
                if name not in MVC_LOCAL_BEAM_STATIC_VARIABLES
            ]
        for name in contribution_variables:
            if name in img_xds:
                del img_xds[name]

        # ----------------------------------------------------------
        # Recreate the weighted common PB as a singleton-frequency image.
        # ----------------------------------------------------------

        if "time" in effective_primary_beam.dims:
            frequency_axis = effective_primary_beam.dims.index("time") + 1
        else:
            frequency_axis = 0

        effective_primary_beam = effective_primary_beam.expand_dims(
            frequency=np.asarray(
                [config["reference_frequency"]],
                dtype=np.float64,
            ),
            axis=frequency_axis,
        )

        effective_primary_beam.attrs.update(
            {
                "description": "Effective MVC primary beam",
                "type": "primary_beam",
                "continuum_mode": "mvc",
                "primary_beam_usage": "common_taylor_convention",
                "method": "airy_disk",
            }
        )

        if "frequency" in img_xds.dims:
            frequency_users = [
                variable_name
                for variable_name, variable in img_xds.data_vars.items()
                if "frequency" in variable.dims
            ]
            if frequency_users:
                raise ValueError(
                    "Cannot install the effective MVC primary beam while "
                    f"variables still use the chunk frequency: {frequency_users}."
                )
            for name in [
                n for n, v in img_xds.variables.items() if "frequency" in v.dims
            ]:
                del img_xds[name]

        img_xds["PRIMARY_BEAM"] = effective_primary_beam

        residual_group = img_xds.attrs.setdefault(
            "data_groups",
            {},
        ).setdefault(
            image_data_group_name,
            {},
        )

        residual_group["primary_beam"] = "PRIMARY_BEAM"

    @staticmethod
    def static_products(img_xds, config, static_image_variable_names):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.static_products`: the checks of the effective primary beam, and the local-beam moments when kept."""
        # MVC already constructed PRIMARY_BEAM immediately after the
        # frequency-cube-to-Taylor conversion.
        if "PRIMARY_BEAM" not in img_xds:
            raise RuntimeError("MVC image preparation did not construct PRIMARY_BEAM.")

        primary_beam = img_xds["PRIMARY_BEAM"]

        expected_dims = (
            "time",
            "frequency",
            "polarization",
            "l",
            "m",
        )

        if primary_beam.dims != expected_dims:
            raise ValueError(
                "MVC PRIMARY_BEAM has unexpected dimensions: "
                f"{primary_beam.dims}; expected {expected_dims}."
            )

        if primary_beam.sizes["frequency"] != 1:
            raise ValueError(
                "MVC PRIMARY_BEAM must have exactly one effective frequency plane."
            )

        static_variable_names = static_image_variable_names
        if _model_update_approximation(config["imager_params"]) == "local_beam_moments":
            static_variable_names += MVC_LOCAL_BEAM_STATIC_VARIABLES
        return static_image_variable_names, static_variable_names

    @staticmethod
    def fit_primary_beam_taylor(input_data, input_params):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.fit_primary_beam_taylor`: the fit of the reduced MVC contributions."""
        restoration_xds = fit_mvc_primary_beam_taylor(input_data["image"]).to_dataset()
        return restoration_xds

    @staticmethod
    def prepare_model_uv(model_xds, input_params, *, input_checked=False):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.prepare_model_uv`: none; the residual update predicts from the image-domain model."""
        model_uv_xds = None
        return model_uv_xds

    @staticmethod
    def additive_variables(gridder, is_first_cycle, restore, imager_params):
        """:meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.additive_variables`: the residual Taylor sums, in the first cycle with the local-beam moments of ``"local_beam_moments"`` and the PSF and primary-beam sums."""
        mvc_residual_additive_variables = (
            "MVC_RESIDUAL_TAYLOR_NUMERATOR",
            "MVC_RESIDUAL_WEIGHT_SUM",
        )
        if (
            is_first_cycle
            and _model_update_approximation(imager_params) == "local_beam_moments"
        ):
            mvc_residual_additive_variables += MVC_LOCAL_BEAM_ADDITIVE_VARIABLES
        if is_first_cycle:
            return mvc_residual_additive_variables + (
                "MVC_PSF_TAYLOR_NUMERATOR",
                "MVC_PSF_WEIGHT_SUM",
                "MVC_PRIMARY_BEAM_WEIGHTED_SUM",
                "MVC_PRIMARY_BEAM_TAYLOR_NUMERATOR",
                "MVC_PRIMARY_BEAM_FIT_WEIGHT_MOMENTS",
            )
        else:
            return mvc_residual_additive_variables
