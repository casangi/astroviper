"""Public flat-sky image products shared by cube, MFS, and MVC workflows."""

import copy
import time

import numpy as np
import xarray as xr

from astroviper.utils.data_group_tools import modify_data_groups_xds

POLYNOMIAL = "frequency_polynomial"
MOMENT = "frequency_polynomial_moment"
_POLYNOMIAL_PRODUCTS = (
    "SKY",
    "FLAG",
    "PRIMARY_BEAM",
    "POINT_SPREAD_FUNCTION",
    "VISIBILITY_NORMALIZATION",
)


def _role(image, group, role):
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        resolve_restoration_product,
    )

    return resolve_restoration_product(image, group, role)


def _divide_by_beam(image, beam, limit, outside):
    """Divide into a new image using only one spatial plane of scratch."""

    from astroviper.processing_functions.image_analysis.make_mask import (
        primary_beam_support,
    )

    def divide_planes(values, beams):
        beams = np.broadcast_to(beams, values.shape)
        divided = np.empty_like(values)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for index in np.ndindex(values.shape[:-2]):
                response, target = beams[index], divided[index]
                np.divide(values[index], response, out=target)
                inside = primary_beam_support(response, limit)
                inside &= np.isfinite(target)
                np.copyto(target, outside, where=~inside)
        return divided

    # Put l and m last even for transposed input. Xarray aligns the beam by
    # name and runs the same plane loop within each block of a lazy image.
    divided = xr.apply_ufunc(
        divide_planes,
        image.transpose(..., "l", "m"),
        beam,
        dask="parallelized",
        output_dtypes=[image.dtype],
    ).transpose(*image.dims)
    divided.attrs = dict(image.attrs)
    return divided


def multiply_taylor_polynomials(image, beam):
    """Multiply coefficient stacks, retaining exactly the image's Taylor orders.

    Parameters
    ----------
    image, beam : xarray.DataArray
        Full image stacks with a common polynomial axis and matching time,
        polarization and spatial coordinates. The beam supplies at least as
        many coefficients as the image.

    Returns
    -------
    xarray.DataArray
        Coefficients of the product polynomial, truncated at the image order.
    """
    axis = POLYNOMIAL if POLYNOMIAL in image.dims else "taylor_term"
    if axis not in beam.dims or beam.sizes[axis] < image.sizes[axis]:
        raise ValueError("PRIMARY_BEAM must supply every image polynomial order")
    for dim in image.dims:
        if dim != axis and not image.coords[dim].equals(beam.coords[dim]):
            raise ValueError(
                f"PRIMARY_BEAM coordinate {dim!r} does not match the image"
            )
    planes = []
    for order in range(image.sizes[axis]):
        plane = xr.zeros_like(image.isel({axis: 0}, drop=True))
        for beam_order in range(order + 1):
            plane = plane + beam.isel({axis: beam_order}, drop=True) * image.isel(
                {axis: order - beam_order}, drop=True
            )
        planes.append(plane)
    result = (
        xr.concat(planes, dim=image[axis]).transpose(*image.dims).astype(image.dtype)
    )
    result.attrs = dict(image.attrs)
    return result


def prepare_cube_sky(out, model, residual, group, beam_key, limit, apparent_inputs):
    """Remove the channel beam after retaining any requested apparent planes."""
    beam = out[_role(out, group, beam_key)]
    if apparent_inputs is not None:
        apparent_inputs.update(model=model, residual=residual)
    return _divide_by_beam(model, beam, limit, 0.0), _divide_by_beam(
        residual, beam, limit, np.nan
    )


def prepare_mfs_sky(out, model, residual, group, beam_key, limit, apparent_inputs):
    """Divide the apparent Taylor series by the fitted physical beam series."""
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        divide_taylor_polynomials,
    )

    polynomial = _beam_polynomial(out, group)
    if apparent_inputs is not None:
        apparent_inputs.update(model=model, residual=residual)
    return (
        divide_taylor_polynomials(model, polynomial, limit, outside_value=0.0),
        divide_taylor_polynomials(residual, polynomial, limit),
    )


def prepare_mvc_sky(out, model, residual, group, beam_key, limit, apparent_inputs):
    """Remove the common beam and reconstruct any apparent sky with the physical beam."""
    beam = out[_role(out, group, beam_key)]
    out["COMMON_PRIMARY_BEAM"] = beam.copy(deep=False)
    if "frequency" in beam.dims:
        if beam.sizes["frequency"] != 1:
            raise ValueError("MVC finalization requires one common primary beam")
        beam = beam.squeeze("frequency", drop=True)
    if apparent_inputs is not None:
        polynomial = _beam_polynomial(out, group)
        apparent_inputs["model"] = multiply_taylor_polynomials(
            _divide_by_beam(model, beam, 0.0, 0.0), polynomial
        )
        apparent_inputs["residual"] = multiply_taylor_polynomials(
            _divide_by_beam(residual, beam, 0.0, np.nan), polynomial
        )
    return _divide_by_beam(model, beam, limit, 0.0), _divide_by_beam(
        residual, beam, limit, np.nan
    )


def _beam_polynomial(image, group):
    name = image.attrs["data_groups"][group].get(
        "primary_beam_taylor", "PRIMARY_BEAM_TAYLOR"
    )
    if name not in image:
        raise KeyError(
            f"Continuum finalization requires fitted PRIMARY_BEAM_TAYLOR coefficients; variable {name!r} is missing"
        )
    return image[name]


def finalize_image_products(
    img_xds,
    *,
    prepare_sky=prepare_cube_sky,
    deconvolver="hogbom",
    primary_beam_limit=0.2,
    image_data_group_in_residual_name="residual",
    image_data_group_in_model_name="model",
    apparent_inputs=None,
    primary_beam_key="primary_beam",
):
    """Convert internal image solutions to the common public flat-sky basis.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Internal cube or continuum products, with model and residual groups.
    prepare_sky : callable, optional
        Beam correction selected by the imager. Defaults to channel-wise division.
    deconvolver : str, optional
        MT-MFS residual right-hand sides are converted to principal residuals
        before primary-beam correction.
    primary_beam_limit : float, optional
        Positive finite primary-beam response required for valid sky pixels.
    image_data_group_in_residual_name, image_data_group_in_model_name : str, optional
        Input product groups. Their public sky roles are updated in the result.
    apparent_inputs : dict or None, optional
        Empty temporary mapping supplied only when flat-noise restoration is
        requested. Receives apparent model and principal residual arrays before
        cutoff masking; restore_finalized_image consumes and clears the mapping.
        These arrays are never attached to the public dataset.

    Returns
    -------
    xarray.Dataset
        Flat-sky model and coefficient-space residual. Continuum PRIMARY_BEAM
        contains Taylor coefficients; MVC also retains COMMON_PRIMARY_BEAM.
        The input and its cycle-control residual are not modified.
    """
    if img_xds.attrs.get("public_image_convention") == "flat_sky":
        return img_xds
    from astroviper.processing_functions.imaging.config_check.predicates import (
        check_primary_beam_limit,
    )

    check_primary_beam_limit(primary_beam_limit)
    out = img_xds.copy(deep=False)
    out.attrs = copy.deepcopy(img_xds.attrs)
    residual_group = image_data_group_in_residual_name
    model_group = image_data_group_in_model_name
    model_name = _role(out, model_group, "sky")
    residual_name = _role(out, residual_group, "sky")
    model, residual = out[model_name], out[residual_name]
    continuum = prepare_sky is not prepare_cube_sky
    axis = "taylor_term" if continuum else "frequency"
    expected = ("time", axis, "polarization", "l", "m")
    for name, value in ((model_name, model), (residual_name, residual)):
        if axis not in value.dims:
            raise ValueError(f"{name!r} must contain a {axis!r} dimension")
        if value.sizes[axis] == 0:
            raise ValueError(f"{name!r} contains no Taylor terms")
        if set(value.dims) != set(expected):
            raise ValueError(f"{name!r} is missing restoration dimensions {expected}")
    if model.shape != residual.shape or model.dims != residual.dims:
        raise ValueError("Model and residual must have identical dimensions and shape")
    xr.align(model, residual, join="exact", copy=False)
    if continuum:
        from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
            DECONVOLVERS,
        )

        implementation = DECONVOLVERS[deconvolver]
        psf = None
        if (
            implementation.model_basis == "taylor_terms"
            or "point_spread_function" in out.attrs["data_groups"][residual_group]
        ):
            psf = out[_role(out, residual_group, "point_spread_function")]
        if psf is not None and any(
            psf.sizes.get(dim, 1) == 0
            for dim in ("psf_taylor_order", "taylor_term", "frequency")
        ):
            raise ValueError("PSF contains no Taylor-order planes")
        residual = implementation.prepare_restoration(residual, psf)
    if apparent_inputs:
        raise ValueError("apparent_inputs must be empty before finalization")
    model, residual = prepare_sky(
        out,
        model,
        residual,
        residual_group,
        primary_beam_key,
        primary_beam_limit,
        apparent_inputs,
    )
    for name, value in ((model_name, model), (residual_name, residual)):
        value.attrs = {
            **value.attrs,
            "sky_convention": "flat_sky",
            "primary_beam_convention": "flat_sky",
        }
        value.attrs["description"] = (
            "Intrinsic flat-sky model coefficients."
            if name == model_name
            else "Flat-sky coefficient-space residual added during restoration."
        )
        out[name] = value
    out[residual_name].attrs["residual_representation"] = "coefficient_space"
    if continuum:
        # Remove the channel/common beam before installing the polynomial beam.
        polynomial_beam = _beam_polynomial(out, residual_group)
        out = out.drop_vars(["PRIMARY_BEAM", polynomial_beam.name], errors="ignore")
        out["PRIMARY_BEAM"] = polynomial_beam
        for name, group in list(out.attrs["data_groups"].items()):
            group = dict(group)
            group.pop("primary_beam_taylor", None)
            if "primary_beam" in group or name in (residual_group, model_group):
                group["primary_beam"] = "PRIMARY_BEAM"
            modify_data_groups_xds(
                out, name, group, description="Finalized flat-sky image products."
            )
    if continuum and "frequency" not in out.coords:
        out = out.assign_coords(frequency=[float(out.attrs["reference_frequency"])])
    out.attrs["public_image_convention"] = "flat_sky"
    out.attrs["public_residual_representation"] = "coefficient_space"
    out.attrs["primary_beam_limit"] = float(primary_beam_limit)
    for coordinate in img_xds.coords:
        if coordinate in out.coords:
            out[coordinate].attrs = copy.deepcopy(img_xds[coordinate].attrs)
    return out


def _restoring_beams(
    image, residual_group, reference, beam_fit_params_key, beam_polarization_index
):
    group = image.attrs["data_groups"][residual_group]
    name = group.get("beam_fit_params_sky", group.get(beam_fit_params_key))
    if name is None:
        name = _role(image, residual_group, beam_fit_params_key)
    if name not in image:
        raise KeyError(f"Registered residual beam-fit variable {name!r} is missing")
    beam = image[name]
    missing = {"time", "polarization"} - set(beam.dims)
    if missing:
        raise ValueError(
            f"Beam variable {name!r}: Missing dimensions {sorted(missing)}"
        )
    param = "beam_params_label" if "beam_params_label" in beam.dims else "beam_params"
    axis = next(
        d for d in reference.dims if d not in ("time", "polarization", "l", "m")
    )
    for dim in ("frequency", "taylor_term", "psf_taylor_order", POLYNOMIAL, MOMENT):
        if dim in beam.dims:
            if axis == "frequency" and dim == axis:
                continue
            beam = beam.isel({dim: 0}, drop=True)
    beam = beam.isel(polarization=beam_polarization_index, drop=True).expand_dims(
        polarization=reference.polarization
    )
    if axis not in beam.dims:
        beam = beam.expand_dims({axis: reference[axis]}, axis=1)
    beam = beam.broadcast_like(reference.isel(l=0, m=0, drop=True)).transpose(
        "time", axis, "polarization", param
    )
    return beam, param, axis


def restore_finalized_image(
    img_xds,
    *,
    restoration_output="primary_beam_corrected",
    restoring_beam=None,
    processing_function_threads=1,
    beam_fit_params_key="beam_fit_params_point_spread_function",
    beam_polarization_index=0,
    image_data_group_in_residual_name="residual",
    image_data_group_in_model_name="model",
    image_data_group_out_restore_name="restored",
    apparent_inputs=None,
    defer_beam_fallback=False,
    consume_cube_inputs=False,
    cube_owner=None,
    fft_backend="scipy",
):
    """Restore requested public flat-sky and flat-noise products.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Finalized flat-sky model and residual, plus primary and clean beams.
    restoration_output : {"apparent", "primary_beam_corrected", "both"}, optional
        Requested flat-noise, flat-sky, or both restored products.
    restoring_beam : array_like or None, optional
        Optional target clean beam. The reported residual is taken to this
        beam too, preserving restored = convolved model + reported residual.
    processing_function_threads : int, optional
        Threads supplied to the restoration backend.
    beam_fit_params_key : str, optional
        Residual-group beam-fit role, used unless a transformed residual already
        registers its own beam_fit_params_sky role.
    beam_polarization_index : int, optional
        Polarization whose clean beam is applied to every polarization.
    image_data_group_in_residual_name, image_data_group_in_model_name : str, optional
        Groups containing the finalized inputs.
    image_data_group_out_restore_name : str, optional
        Group for the requested restored image. With both, a separate
        primary_beam_corrected_restored group registers the flat-sky product.
    apparent_inputs : dict or None, optional
        Temporary apparent inputs from finalize_image_products. Entries are
        consumed during restoration and are not retained in the result. When
        absent, apparent inputs are reconstructed on the valid flat-sky domain.
    defer_beam_fallback : bool, optional
        Preserve missing native beam markers for distributed cube assembly.
        The driver must fill them after every channel has been written.
    consume_cube_inputs : bool, optional
        For the cube imaging workflow, reuse the temporary apparent model as
        the apparent restored image and convert the finalized residual to a
        target beam in place. The caller must own those two buffers; standalone
        restoration leaves its inputs unchanged by default.
    cube_owner : xarray.Dataset or None, optional
        Imager-owned dataset from which the flat-sky cube was finalized.
        With consumable cube inputs, install the validated flat-sky variables
        there before convolution so the old apparent buffers can be released.

    Returns
    -------
    tuple
        Updated dataset and a one-row restoration timing dataframe.
    """
    import pandas as pd

    from astroviper.processing_functions import fft
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        _correcting_transforms,
        _cube_planes_without_data,
        _residual_to_beam,
        _restored_beam_variable,
        restore_image_arrays,
    )
    from astroviper.utils.io.planes_without_fit import (
        NO_FIT_BEAM,
        fill_planes_without_fit,
    )

    fft.check_fft_backend(fft_backend)
    if img_xds.attrs.get("public_image_convention") != "flat_sky":
        raise ValueError("Restoration requires finalized flat-sky image products")
    if restoration_output not in ("apparent", "primary_beam_corrected", "both"):
        raise ValueError("Unsupported restoration_output")
    if restoring_beam is not None:
        from astroviper.processing_functions.imaging.config_check.predicates import (
            check_restoring_beam,
            check_restoring_beam_within_image,
        )

        if restoration_output in ("primary_beam_corrected", "both"):
            from astroviper.processing_functions.imaging.config_check.predicates import (
                check_restoring_beam_primary_beam_limit,
            )

            check_restoring_beam_primary_beam_limit(img_xds.attrs["primary_beam_limit"])
        check_restoring_beam(restoring_beam)
        check_restoring_beam_within_image(
            restoring_beam,
            [img_xds.sizes["l"], img_xds.sizes["m"]],
            [
                img_xds.l.values[1] - img_xds.l.values[0],
                img_xds.m.values[1] - img_xds.m.values[0],
            ],
        )
    start = time.time()
    out = img_xds.copy(deep=False)
    out.attrs = copy.deepcopy(img_xds.attrs)
    rg, mg = image_data_group_in_residual_name, image_data_group_in_model_name
    mn, rn = _role(out, mg, "sky"), _role(out, rg, "sky")
    reference = out[rn]
    beam, param, axis = _restoring_beams(
        out, rg, reference, beam_fit_params_key, beam_polarization_index
    )
    if consume_cube_inputs and axis != "frequency":
        raise ValueError("consume_cube_inputs is only supported for frequency cubes")
    dims = ("time", axis, "polarization", "l", "m")
    model, residual = out[mn].transpose(*dims), reference.transpose(*dims)
    pixel = abs(float(out.l.values[1] - out.l.values[0]))
    workers = processing_function_threads
    empty_planes = None
    plane_coordinate = None
    if restoring_beam is not None:
        if axis == "frequency":
            empty_planes = _cube_planes_without_data(out, rg)
            plane_coordinate = ("frequency in Hz", out.frequency.values.tolist())
        transforms = _correcting_transforms(
            beam.values[:, :, 0],
            restoring_beam,
            pixel,
            plane_coordinate,
            empty_planes=empty_planes,
        )
    if cube_owner is not None:
        if not consume_cube_inputs:
            raise ValueError("cube_owner requires consumable cube inputs")
        # The apparent inputs now own the old buffers for as long as needed.
        # Keeping them on the imager too pins the residual through both FFTs.
        cube_owner.update(img_xds)
        cube_owner.attrs = img_xds.attrs.copy()
    restored_names = []
    if restoration_output in ("primary_beam_corrected", "both"):
        restored_names.append("SKY_PRIMARY_BEAM_CORRECTED_RESTORED")
    if restoration_output in ("apparent", "both"):
        restored_names.append("SKY_RESTORED")
    # Finish flat-noise restoration first in the cube imager: its temporary
    # model can become the output, and its residual is released before the
    # flat-sky output and convolution scratch are allocated.
    order = reversed(restored_names) if consume_cube_inputs else restored_names
    for name in order:
        is_apparent = name == "SKY_RESTORED"
        consume_model = False
        if not is_apparent:
            model_input, residual_input = model, residual
        elif apparent_inputs:
            model_input = apparent_inputs.pop("model").transpose(*dims)
            residual_input = apparent_inputs.pop("residual").transpose(*dims)
            consume_model = consume_cube_inputs
        else:
            primary_beam = out[_role(out, rg, "primary_beam")]
            if axis == "frequency":
                model_input, residual_input = (
                    model * primary_beam,
                    residual * primary_beam,
                )
            else:
                model_input = multiply_taylor_polynomials(model, primary_beam)
                residual_input = multiply_taylor_polynomials(residual, primary_beam)
        products, _ = restore_image_arrays(
            residual_input.values,
            model_input.values,
            beam.values,
            pixel,
            processing_function_threads=processing_function_threads,
            output="apparent",
            consume_model=consume_model,
            fft_backend=fft_backend,
            restoring_beam=restoring_beam,
            plane_coordinate=plane_coordinate,
            empty_planes=empty_planes,
        )
        if "apparent" not in products:
            raise RuntimeError(
                "Restoration backend did not return the requested apparent product"
            )
        out[name] = residual.copy(data=products["apparent"])
        out[name].attrs = {
            **reference.attrs,
            "sky_convention": "flat_sky"
            if name.startswith("SKY_PRIMARY")
            else "flat_noise",
        }
        out[name].attrs.pop("residual_representation", None)
        out[name].attrs["primary_beam_convention"] = out[name].attrs["sky_convention"]
        out[name].attrs["description"] = (
            "Restored flat-sky image."
            if name == "SKY_PRIMARY_BEAM_CORRECTED_RESTORED"
            else "Restored flat-noise apparent-sky image."
        )
        del model_input, residual_input, products

    restored_beams = beam.values[:, :, :1]
    if restoring_beam is not None:
        restored_beams = restoring_beam
    elif not defer_beam_fallback:
        restored_beams = fill_planes_without_fit(
            restored_beams, no_fit_beam=NO_FIT_BEAM
        )
    # Beam-fit parameters are frequency/reference-frequency quantities, not Taylor coefficients.
    beam_for_metadata = (
        beam.rename({param: "beam_params_label"})
        if param != "beam_params_label"
        else beam
    )
    if axis != "frequency":
        beam_for_metadata = beam_for_metadata.isel({axis: 0}, drop=True).expand_dims(
            frequency=out.frequency.values, axis=1
        )
    if axis != "frequency" and restoring_beam is None:
        restored_beams = restored_beams[:, :1]
    out["BEAM_FIT_PARAMS_SKY_RESTORED"] = _restored_beam_variable(
        beam_for_metadata, restored_beams
    )
    if restoring_beam is not None:
        # The cube imager owns the freshly finalized residual; replace one
        # plane at a time instead of allocating another full residual cube.
        converted = residual if consume_cube_inputs else residual.copy(deep=True)
        for (ti, pi), (covariance, ratio) in transforms.items():
            for pol in range(residual.sizes["polarization"]):
                converted.values[ti, pi, pol] = _residual_to_beam(
                    residual.values[ti, pi, pol],
                    covariance,
                    ratio,
                    workers,
                    fft_backend,
                )
        out[rn] = converted
        out["BEAM_FIT_PARAMS_SKY_RESIDUAL"] = out.BEAM_FIT_PARAMS_SKY_RESTORED
        group = dict(out.attrs["data_groups"][rg])
        group["beam_fit_params_sky"] = "BEAM_FIT_PARAMS_SKY_RESIDUAL"
        modify_data_groups_xds(
            out,
            rg,
            group,
            description="Residual expressed at the requested restoring beam.",
        )
    shared = {
        k: v
        for k, v in out.attrs["data_groups"][rg].items()
        if k not in ("sky", "date", "description", "beam_fit_params_sky")
    }
    for name in restored_names:
        is_corrected = name == "SKY_PRIMARY_BEAM_CORRECTED_RESTORED"
        group_name = (
            "primary_beam_corrected_restored"
            if is_corrected and restoration_output == "both"
            else image_data_group_out_restore_name
        )
        group = {
            **shared,
            "sky": name,
            "beam_fit_params_sky": "BEAM_FIT_PARAMS_SKY_RESTORED",
        }
        modify_data_groups_xds(
            out,
            group_name,
            group,
            description="Restored flat-sky image."
            if is_corrected
            else "Restored flat-noise image.",
        )
    for coordinate in img_xds.coords:
        if coordinate in out.coords:
            out[coordinate].attrs = copy.deepcopy(img_xds[coordinate].attrs)
    return out, pd.DataFrame({"T_restore": [time.time() - start]})


def public_continuum_layout(img_xds):
    """Expose continuum coefficients and moments in the XRADIO image schema.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Finalized continuum image with internal Taylor coordinate names.

    Returns
    -------
    xarray.Dataset
        Public polynomial layout with reference-frequency metadata and no padding.
    """
    out = img_xds
    if "beam_params" in out.dims and "beam_params_label" in out.dims:
        out = out.copy(deep=False)
        for name in list(out.data_vars):
            if "beam_params" in out[name].dims:
                value = out[name].rename(beam_params="beam_params_label")
                out = out.drop_vars(name)
                out[name] = value
        out = out.drop_vars("beam_params", errors="ignore")
    out = out.rename(
        {
            old: new
            for old, new in (
                ("taylor_term", POLYNOMIAL),
                ("psf_taylor_order", MOMENT),
                ("beam_params", "beam_params_label"),
            )
            if old in out.dims
        }
    )
    out.attrs = copy.deepcopy(img_xds.attrs)
    if out.sizes.get("frequency") != 1:
        raise ValueError(
            "Public continuum products require one reference-frequency coordinate"
        )
    reference = float(out.attrs.get("reference_frequency", out.frequency.values[0]))
    spectral = dict(out.frequency.attrs)
    if (
        "UV_SAMPLING_NORMALIZATION" in out
        and MOMENT in out.UV_SAMPLING_NORMALIZATION.dims
    ):
        # All MFS PSF orders share one normalization at the reference frequency.
        normalization = out.UV_SAMPLING_NORMALIZATION.isel({MOMENT: 0}, drop=True)
        out["UV_SAMPLING_NORMALIZATION"] = normalization.expand_dims(
            frequency=out.frequency, axis=1
        ).assign_attrs(type="uv_sampling_normalization")
    for name in list(out.data_vars):
        if name.startswith("BEAM_FIT_PARAMS_"):
            value = out[name]
            for axis in (POLYNOMIAL, MOMENT):
                if axis in value.dims:
                    value = value.isel({axis: 0}, drop=True)
            if "frequency" not in value.dims:
                value = value.expand_dims(frequency=out.frequency, axis=1)
            out[name] = value
    out.frequency.attrs = spectral

    reference_measure = copy.deepcopy(spectral.get("reference_frequency", {}))
    if not isinstance(reference_measure, dict):
        reference_measure = {}
    reference_measure.setdefault(
        "attrs", {"type": "spectral_coord", "units": "Hz", "observer": "lsrk"}
    )
    reference_measure["data"] = reference
    reference_measure.setdefault("dims", [])
    out.frequency.attrs["reference_frequency"] = copy.deepcopy(reference_measure)
    bandwidth = out.attrs.get(
        "continuum_bandwidth", spectral.get("channel_width", {"data": 0.0})
    )
    if isinstance(bandwidth, dict):
        bandwidth = bandwidth.get("data", 0.0)
    attrs = {
        "polynomial_type": "taylor",
        "reference_frequency": reference_measure,
        "channel_width": {
            "data": float(bandwidth),
            "dims": [],
            "attrs": {"type": "quantity", "units": "Hz"},
        },
    }
    for axis in (POLYNOMIAL, MOMENT):
        if axis in out.dims:
            if axis in img_xds.coords and not np.array_equal(
                img_xds[axis].values, np.arange(out.sizes[axis])
            ):
                raise ValueError(
                    "Public polynomial orders must start at zero and increase by one"
                )
            out = out.assign_coords({axis: np.arange(out.sizes[axis], dtype=np.int64)})
            out[axis].attrs = copy.deepcopy(attrs)

    # XRADIO selects the array schema by type, not just by dimension names.
    # Keep the product names and data-group roles, including versioned names.
    for name, value in out.data_vars.items():
        if POLYNOMIAL not in value.dims and MOMENT not in value.dims:
            continue
        for product in _POLYNOMIAL_PRODUCTS:
            if name == product or name.startswith(f"{product}_"):
                value.attrs = {**value.attrs, "type": f"{product.lower()}_polynomial"}
                break

    from xradio.image.schema import IMAGE_SCHEMA_VERSION

    out.attrs["schema_version"] = IMAGE_SCHEMA_VERSION
    return out


def conclude_image(
    img_xds,
    *,
    continuum_mode=None,
    prepare_sky=prepare_cube_sky,
    restore=True,
    restoration_output="primary_beam_corrected",
    primary_beam_limit=0.2,
    primary_beam_key="primary_beam",
    deconvolver="hogbom",
    restoring_beam=None,
    processing_function_threads=1,
    fft_backend="scipy",
    image_data_group_in_residual_name="residual",
    image_data_group_in_model_name="model",
    image_data_group_out_restore_name="restored",
    defer_beam_fallback=False,
):
    """Finalize the imager-owned dataset in place and return its optional restore timing."""
    apparent_inputs = (
        {} if restore and restoration_output in ("apparent", "both") else None
    )
    if continuum_mode is not None:
        from astroviper.processing_functions.imaging.imaging_conclude.restore import (
            resolve_restoration_continuum_mode,
        )

        name = _role(img_xds, image_data_group_in_residual_name, "sky")
        resolve_restoration_continuum_mode(img_xds, img_xds[name], continuum_mode)
        if restore:
            _role(img_xds, image_data_group_in_residual_name, "point_spread_function")
            if restoring_beam is not None:
                from astroviper.processing_functions.imaging.imaging_conclude.restore import (
                    _correcting_transforms,
                )

                native_beam, _, _ = _restoring_beams(
                    img_xds,
                    image_data_group_in_residual_name,
                    img_xds[name],
                    "beam_fit_params_point_spread_function",
                    0,
                )
                _correcting_transforms(
                    native_beam.values[:, :, 0],
                    restoring_beam,
                    abs(float(img_xds.l.values[1] - img_xds.l.values[0])),
                )

    result = finalize_image_products(
        img_xds,
        prepare_sky=prepare_sky,
        deconvolver=deconvolver,
        primary_beam_limit=primary_beam_limit,
        primary_beam_key=primary_beam_key,
        image_data_group_in_residual_name=image_data_group_in_residual_name,
        image_data_group_in_model_name=image_data_group_in_model_name,
        apparent_inputs=apparent_inputs,
    )
    timing = None
    if restore:
        consume_cube_inputs = continuum_mode is None and result is not img_xds
        result, timing = restore_finalized_image(
            result,
            restoration_output=restoration_output,
            restoring_beam=restoring_beam,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            image_data_group_in_residual_name=image_data_group_in_residual_name,
            image_data_group_in_model_name=image_data_group_in_model_name,
            image_data_group_out_restore_name=image_data_group_out_restore_name,
            apparent_inputs=apparent_inputs,
            defer_beam_fallback=defer_beam_fallback,
            consume_cube_inputs=consume_cube_inputs,
            cube_owner=img_xds if consume_cube_inputs else None,
        )
    if continuum_mode is not None:
        result = public_continuum_layout(result)

    # Remove internal Taylor coordinates and beam variables replaced by the public layout.
    for name in img_xds.variables.keys() - result.variables.keys():
        del img_xds[name]
    img_xds.update(result)
    img_xds.attrs = result.attrs
    return timing
