"""Fast-resolve model update for a single continuum Taylor plane."""

from astroviper.processing_functions.imaging.model_update.continuum_clean_mask import (
    continuum_clean_support,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_base import (
    DeconvolverTaylorTerms,
)


class DeconvolverResolve(DeconvolverTaylorTerms):
    """Positive posterior sky model inferred from a refreshed continuum residual."""

    name = "resolve"
    label = "Resolve"
    imaging_kinds = ("continuum",)
    peak_residual_can_rise = True
    returns_state = True
    prefers_same_worker = True
    supports_acceleration = False
    active_stokes = "I"
    retained_products = ("SKY_POSTERIOR_MEAN", "SKY_POSTERIOR_STD")
    retained_attributes = ("resolve_deconvolution",)
    options_parameter = "resolve_deconvolver_params"

    @staticmethod
    def prepare_restoration(residual_da, psf_da):
        """Restore with the refreshed Taylor-zero residual."""
        return residual_da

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
        """Infer the Stokes I posterior and install its mean as the total model.

        Parameters
        ----------
        kernels : str, dict or None, optional
            Resolve supplies its own operators and does not select AstroViper kernels.
        """
        import time
        from dataclasses import fields, replace

        import numpy as np
        import pandas as pd
        import xarray as xr

        from astroviper.processing_functions.imaging.utils.cycle_control import (
            IMAGING_CONTINUE,
            MODEL_UPDATE_CONVERGED,
            MODEL_UPDATE_MAX_ITER_PER_CYCLE,
            MODEL_UPDATE_THRESHOLD_PER_CYCLE,
            StopCode,
        )
        from astroviper.processing_functions.imaging.utils.imaging_dict import (
            add_to_imaging_dict,
        )
        from astroviper.processing_functions.imaging.utils.taylor_planes import (
            plane_zero,
        )
        from astroviper.utils.data_group_tools import modify_data_groups_xds

        residual_data_group = img_xds.attrs["data_groups"][image_data_group_in_name]
        residual = img_xds[residual_name]
        psf = img_xds[psf_name]
        deconvolver_state = deconvolve_params.get("deconvolver_state")
        if residual.sizes.get("time", 1) != 1:
            raise NotImplementedError(
                "The initial Resolve continuum backend supports one time plane."
            )
        if residual.sizes["taylor_term"] != 1 or psf.sizes["psf_taylor_order"] != 1:
            raise NotImplementedError(
                "The initial Resolve continuum backend requires nterms=1; "
                "coupled MT-MFS Taylor terms are not yet implemented."
            )
        polarization_values = [
            str(value) for value in residual.coords["polarization"].values
        ]
        if "I" not in polarization_values:
            raise NotImplementedError(
                "The initial Resolve continuum backend requires a Stokes I plane."
            )
        polarization_index = polarization_values.index("I")

        try:
            from jubik.instruments.resolve import (
                ResolveDeconvolver,
                ResolveDeconvolverConfig,
            )
        except ImportError as exc:
            raise ImportError(
                "deconvolver='resolve' requires a J-UBIK installation with "
                "jubik.instruments.resolve.ResolveDeconvolver."
            ) from exc

        def _plane(data_array, plane_dimension):
            indexers = {plane_dimension: 0}
            if "time" in data_array.dims:
                indexers["time"] = 0
            if "polarization" in data_array.dims:
                indexers["polarization"] = polarization_index
            plane = data_array.isel(indexers, drop=True)
            if plane.ndim != 2:
                raise ValueError(
                    f"Resolve deconvolution requires a 2-D plane; "
                    f"{data_array.name} produced dimensions {plane.dims}."
                )
            return np.asarray(plane.values.real, dtype=np.float64), plane.dims

        residual_plane, spatial_dims = _plane(residual, "taylor_term")
        psf_plane, psf_spatial_dims = _plane(psf, "psf_taylor_order")
        if psf_spatial_dims != spatial_dims or psf_plane.shape != residual_plane.shape:
            raise ValueError("Resolve residual and PSF spatial layouts do not match.")

        previous_plane = (
            _plane(img_xds["SKY_MODEL"], "taylor_term")[0].copy()
            if "SKY_MODEL" in img_xds
            else np.zeros_like(residual_plane)
        )

        # MFS uses the fitted effective gain; MVC's working sky carries the
        # common beam. The residual and PSF likelihood stay in measurement units.
        beam_name = (
            "PRIMARY_BEAM_TAYLOR"
            if "PRIMARY_BEAM_TAYLOR" in img_xds
            and img_xds.PRIMARY_BEAM_TAYLOR.attrs.get("continuum_mode") == "mfs"
            else residual_data_group.get("primary_beam")
        )
        gain = np.ones_like(residual_plane)
        if beam_name is not None:
            gain = np.asarray(
                plane_zero(img_xds[beam_name])
                .broadcast_like(plane_zero(residual))
                .isel(time=0, polarization=polarization_index)
                .transpose(*spatial_dims)
            )
        valid_gain = np.isfinite(gain) & (
            gain > deconvolve_params.get("primary_beam_limit", 0.0)
        )
        gain = np.where(valid_gain, gain, 0.0)
        previous_flat = np.divide(
            previous_plane, gain, out=np.zeros_like(previous_plane), where=valid_gain
        )

        support = continuum_clean_support(
            img_xds, image_data_group_in_name, deconvolve_params
        )
        mask = (
            valid_gain
            if support is None
            else valid_gain & support[0, polarization_index]
        )

        shape = (1, 1, residual.sizes["polarization"])
        index = (0, 0, polarization_index)
        threshold = float(
            np.broadcast_to(deconvolve_params.get("threshold_per_cycle", 0.0), shape)[
                index
            ]
        )
        remaining = int(
            np.broadcast_to(
                deconvolve_params.get("max_iter_per_cycle_updated", -1), shape
            )[index]
        )
        peak = float(
            np.max(
                np.abs(residual_plane),
                where=True if mask is None else mask,
                initial=0.0,
            )
        )
        if remaining == 0 or not np.any(mask) or (threshold > 0 and peak <= threshold):
            if "SKY_MODEL" not in img_xds:
                img_xds["SKY_MODEL"] = xr.zeros_like(residual)
            modify_data_groups_xds(
                img_xds,
                data_group_out_name=image_data_group_out_name,
                data_group_out={**residual_data_group, "sky": "SKY_MODEL"},
                description="Accumulated Resolve posterior mean.",
            )
            reason = (
                MODEL_UPDATE_MAX_ITER_PER_CYCLE
                if remaining == 0
                else MODEL_UPDATE_THRESHOLD_PER_CYCLE
            )
            stats = {}
            add_to_imaging_dict(
                stats,
                {
                    "iter_done": 0,
                    "peakres": peak,
                    "start_peakres": peak,
                    "model_flux": float(previous_plane.sum()),
                    "start_model_flux": float(previous_plane.sum()),
                    "threshold_per_cycle": threshold,
                    "stop_code": StopCode(IMAGING_CONTINUE, reason),
                },
                time=0,
                pol=polarization_index,
                chan=0,
            )
            return stats, pd.DataFrame({"T_resolve": [0.0]}), deconvolver_state

        resolve_options = dict(deconvolve_params.get("resolve", {}))
        normalization_name = residual_data_group.get("visibility_normalization")
        frozen_noise_scale = (
            None
            if deconvolver_state is None
            else getattr(deconvolver_state, "noise_covariance_scale", None)
        )
        if (
            "noise_covariance_scale" not in resolve_options
            and frozen_noise_scale is not None
        ):
            # The positive covariance kernel is fitted on the first exact major
            # cycle. Preserve its automatically derived normalization so tiny
            # reduction-order differences in later visibility normalizations do
            # not invalidate the fitted convolution-operator cache.
            resolve_options["noise_covariance_scale"] = float(frozen_noise_scale)
        elif (
            "noise_covariance_scale" not in resolve_options
            and normalization_name is not None
            and normalization_name in img_xds
        ):
            normalization = plane_zero(img_xds[normalization_name])
            normalization_indexers = {"time": 0} if "time" in normalization.dims else {}
            if "polarization" in normalization.dims:
                normalization_indexers["polarization"] = min(
                    polarization_index, normalization.sizes["polarization"] - 1
                )
            weight_sum = float(
                np.asarray(
                    normalization.isel(normalization_indexers, drop=True).values
                ).real
            )
            if np.isfinite(weight_sum) and weight_sum > 0:
                resolve_options["noise_covariance_scale"] = 1.0 / weight_sum
        if "noise_covariance_scale" not in resolve_options:
            raise ValueError(
                "Resolve requires a positive image-noise normalization. Supply "
                "resolve_deconvolver_params['noise_covariance_scale'] explicitly "
                "or register a visibility_normalization variable in the residual "
                "image data group."
            )
        unknown = set(resolve_options) - {
            field.name for field in fields(ResolveDeconvolverConfig)
        }
        if unknown:
            raise ValueError(f"Unknown Resolve deconvolver options: {sorted(unknown)}")
        if deconvolver_state is None and resolve_options.get("prior_mean") is None:
            positive = mask & (residual_plane > 0)
            if positive.any():
                resolve_options["prior_mean"] = float(
                    np.median(residual_plane[positive] / gain[positive])
                )
        config = ResolveDeconvolverConfig(**resolve_options)
        if remaining >= 0:
            config = replace(
                config, n_vi_iterations=min(config.n_vi_iterations, remaining)
            )

        pixel_size = []
        for dimension in spatial_dims:
            coordinate = residual.coords.get(dimension)
            if coordinate is not None and coordinate.size > 1:
                pixel_size.append(float(abs(np.diff(coordinate.values).mean())))
            else:
                pixel_size.append(1.0)

        start = time.time()
        cache_before = ResolveDeconvolver.convolution_cache_info()

        class FlatSkyResolve(ResolveDeconvolver):
            def _apply_response(self, intrinsic_increment):
                # Apply the same measurement operator in the likelihood,
                # convergence diagnostics and the in-place residual update.
                return super()._apply_response(gain * intrinsic_increment)

        engine = FlatSkyResolve.from_psf(
            psf_plane,
            pixel_size=tuple(pixel_size),
            mask=mask,
            config=config,
        )
        cache_after = ResolveDeconvolver.convolution_cache_info()
        operator_cache_hit = cache_after.hits > cache_before.hits
        result = engine.update(
            residual_plane,
            previous_mean=previous_flat,
            state=deconvolver_state,
        )

        if "SKY_MODEL" not in img_xds:
            img_xds["SKY_MODEL"] = xr.zeros_like(img_xds["SKY_RESIDUAL"])
        img_xds["SKY_MODEL"].data[:, 0, polarization_index, ...] = (
            gain * result.posterior_mean
        )[np.newaxis, ...]

        residual.data[0, 0, polarization_index] -= np.asarray(
            engine._apply_response(result.model_increment)
        )

        modify_data_groups_xds(
            img_xds,
            data_group_out_name=image_data_group_out_name,
            data_group_out={**residual_data_group, "sky": "SKY_MODEL"},
            description="Resolve posterior-mean model increment.",
        )

        if "SKY_POSTERIOR_STD" not in img_xds:
            img_xds["SKY_POSTERIOR_STD"] = xr.zeros_like(img_xds["SKY_RESIDUAL"])
        img_xds["SKY_POSTERIOR_STD"].data[:, 0, polarization_index, ...] = np.where(
            valid_gain, result.posterior_std, 0.0
        )[np.newaxis, ...]
        if "SKY_POSTERIOR_MEAN" not in img_xds:
            img_xds["SKY_POSTERIOR_MEAN"] = xr.zeros_like(img_xds["SKY_RESIDUAL"])
        img_xds["SKY_POSTERIOR_MEAN"].data[:, 0, polarization_index, ...] = (
            result.posterior_mean[np.newaxis, ...]
        )

        for name in DeconvolverResolve.retained_products:
            img_xds[name].attrs["sky_convention"] = "flat_sky"

        img_xds.attrs["resolve_deconvolution"] = {
            "posterior_sky_convention": "flat_sky",
            "backend": "resolve",
            "algorithm": "fast-resolve-image-likelihood",
            "scope": "Taylor term 0, Stokes I, one time plane",
            "mask_policy": "freeze model increment outside mask",
            "positivity": "exponentiated Gaussian-process total intensity",
            "operator_key": result.state.operator_key,
            "major_cycle": int(result.state.major_cycle),
            "prior": {
                "mean": float(result.state.prior_mean),
                "correlation_length_pixels": float(
                    config.prior_correlation_length_pixels
                ),
                "spectral_slope": float(config.prior_spectral_slope),
                "log_stddev": float(config.prior_log_stddev),
            },
            "noise_regularization_epsilon": float(config.epsilon),
            "noise_covariance_scale": float(config.noise_covariance_scale),
            "noise_kernel": engine.noise_kernel_diagnostics,
            "operator_cache_hit": operator_cache_hit,
            "diagnostics": result.diagnostics,
        }

        # A variational solve is a single model update. Test its resulting residual
        # against the per-cycle target; the next visibility refresh verifies depth.
        if result.diagnostics["converged"]:
            reason = MODEL_UPDATE_CONVERGED
        elif threshold > 0 and result.diagnostics["peak_residual_after"] <= threshold:
            reason = MODEL_UPDATE_THRESHOLD_PER_CYCLE
        else:
            reason = MODEL_UPDATE_MAX_ITER_PER_CYCLE
        deconvolve_dict = {}
        max_sidelobe = float(np.max(np.abs(img_xds[max_sidelobe_name].values)))
        add_to_imaging_dict(
            deconvolve_dict,
            {
                "iter_done": config.n_vi_iterations,
                "peakres": result.diagnostics["peak_residual_after"],
                "peakres_nomask": result.diagnostics["peak_residual_after"],
                "start_peakres": result.diagnostics["peak_residual_before"],
                "start_peakres_nomask": result.diagnostics["peak_residual_before"],
                "model_flux": float(np.sum(gain * result.posterior_mean)),
                "start_model_flux": float(np.sum(previous_plane)),
                "max_psf_sidelobe": max_sidelobe,
                "niter": config.n_vi_iterations,
                "threshold": float(
                    np.broadcast_to(
                        deconvolve_params.get("threshold", 0.0),
                        (residual.sizes["polarization"],),
                    )[polarization_index]
                ),
                "stop_code": StopCode(IMAGING_CONTINUE, reason),
                "threshold_per_cycle": threshold,
                "converged": result.diagnostics["converged"],
                "relative_posterior_change": result.diagnostics[
                    "relative_posterior_change"
                ],
                "stokes": "I",
                "frequency": float(img_xds.attrs.get("reference_frequency", 0.0)),
                "time": residual.coords["time"].values[0],
                "masksum": int(np.sum(mask)) if mask is not None else mask,
            },
            time=0,
            pol=polarization_index,
            chan=0,
        )
        return_df = pd.DataFrame(
            {
                "T_resolve": [time.time() - start],
                "resolve_major_cycle": [result.state.major_cycle],
                "resolve_operator_cache_hit": [operator_cache_hit],
            }
        )
        return deconvolve_dict, return_df, result.state
