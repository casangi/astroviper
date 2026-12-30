"""User-supplied image masks and effective cube CLEAN support."""


def positive_mask_for_stop_test(image, group_name):
    """Use AutoCleaner's positive mask support before entering the iteration block."""
    name = image.attrs["data_groups"][group_name].get("mask")
    if name is None or image[name].dtype == bool:
        return image
    return image.assign({name: image[name] > 0})


def cube_clean_mask(img_xds, group_name, limit):
    """Intersect a cube's CLEAN mask with the beam used for flat-sky output."""
    import numpy as np
    from xarray import DataArray

    from astroviper.processing_functions.image_analysis.make_mask import (
        primary_beam_support,
    )

    group = img_xds.attrs["data_groups"][group_name]
    mask = img_xds.get(group.get("mask"))
    beam = img_xds.get(group.get("primary_beam"))
    if beam is None:
        return mask
    sky = img_xds[group["sky"]]
    response = beam.broadcast_like(sky).transpose(*sky.dims).values
    if mask is not None:
        selected = mask.broadcast_like(sky).transpose(*sky.dims).values
    result = np.empty(sky.shape, dtype=bool if mask is None else mask.dtype)
    for index in np.ndindex(sky.shape[:-2]):
        inside = primary_beam_support(response[index], limit)
        if mask is None:
            result[index] = inside
        else:
            # Standalone model updates also accept floating masks. Preserve
            # their values inside the beam for the selected deconvolver.
            result[index] = selected[index]
            result[index][~inside] = 0
    attrs = (
        {"type": "mask", "description": "Cube CLEAN support."}
        if mask is None
        else mask.attrs
    )
    return DataArray(result, dims=sky.dims, coords=sky.coords, attrs=attrs)


def install_cube_clean_mask(img_xds, group_name, limit):
    """Register the effective mask for deconvolution and publication."""
    from astroviper.utils.data_group_tools import modify_data_groups_xds

    group = img_xds.attrs["data_groups"][group_name]
    mask = cube_clean_mask(img_xds, group_name, limit)
    if mask is None:
        raise KeyError("Cube CLEAN requires a primary beam or a mask.")
    name = group.get("mask") or "MASK"
    img_xds[name] = mask
    if not group.get("mask"):
        modify_data_groups_xds(
            img_xds,
            group_name,
            {**group, "mask": name},
            description="Cube CLEAN mask restricted to the primary beam.",
        )


def install_clean_mask(
    img_xds, clean_mask, image_data_group_name="residual", *, preserve_weights=False
):
    """Install a 2-D CLEAN mask on every residual plane of an image.

    The mask is written to ``MASK`` with the dimensions of ``SKY_RESIDUAL`` and
    registered as the ``mask`` of ``image_data_group_name``, where it restricts the pixels eligible for CLEAN.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image with ``SKY_RESIDUAL`` ending in ``(l, m)``. Modified in place.
    clean_mask : numpy.ndarray or None
        A ``(l, m)`` mask plane (see
        :func:`~astroviper.distributed_applications.imaging.driver_steps.load_clean_mask`); ``None`` is a no-op.
    image_data_group_name : str, optional
        Data group that gets the mask. Default ``"residual"``.

    preserve_weights : bool
        Keep numeric pixel weights for Autocorr-CLEAN.

    Raises
    ------
    KeyError
        If ``SKY_RESIDUAL`` or the data group is missing.
    ValueError
        If ``SKY_RESIDUAL`` does not end in ``(l, m)``, the mask has another
        shape, or the mask contains non-finite values.
    """
    if clean_mask is None:
        return

    import numpy as np
    import xarray as xr

    from astroviper.utils.data_group_tools import modify_data_groups_xds

    if "SKY_RESIDUAL" not in img_xds:
        raise KeyError("The image does not contain 'SKY_RESIDUAL'.")

    residual = img_xds["SKY_RESIDUAL"]
    if residual.dims[-2:] != ("l", "m"):
        raise ValueError("SKY_RESIDUAL must end in the ('l', 'm') dimensions.")

    # Validate before Boolean conversion: bool(NaN) would select the pixel
    # and erase the invalid value before later product checks can see it.
    mask_plane = np.asarray(clean_mask)
    if not np.all(np.isfinite(mask_plane)):
        raise ValueError("The clean mask contains non-finite values.")
    if mask_plane.dtype != bool:
        mask_plane = mask_plane.astype(
            residual.dtype if preserve_weights else bool, copy=False
        )
    expected_shape = (residual.sizes["l"], residual.sizes["m"])
    if mask_plane.shape != expected_shape:
        raise ValueError(
            f"The clean mask has shape {mask_plane.shape}; expected {expected_shape}."
        )

    expanded = mask_plane.reshape((1,) * (residual.ndim - 2) + mask_plane.shape)
    mask_values = np.broadcast_to(expanded, residual.shape).copy()
    img_xds["MASK"] = xr.DataArray(
        mask_values,
        dims=residual.dims,
        coords={dimension: residual.coords[dimension] for dimension in residual.dims},
        attrs={"description": "User-supplied deconvolution mask.", "type": "mask"},
    )

    data_groups = img_xds.attrs.get("data_groups", {})
    if image_data_group_name not in data_groups:
        raise KeyError(
            f"The image does not contain image data group {image_data_group_name!r}."
        )
    residual_group = dict(data_groups[image_data_group_name])
    residual_group["mask"] = "MASK"
    modify_data_groups_xds(
        img_xds,
        data_group_out_name=image_data_group_name,
        data_group_out=residual_group,
        description="User-supplied deconvolution mask installed.",
    )
