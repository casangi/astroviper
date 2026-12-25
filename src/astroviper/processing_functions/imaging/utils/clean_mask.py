"""User-supplied CLEAN masks of the imaging applications."""


def install_clean_mask(
    img_xds,
    clean_mask,
    image_data_group_name="residual",
    smallest_primary_beam=None,
):
    """Install a 2-D CLEAN mask on every residual plane of an image.

    The mask is written to ``MASK`` with the dimensions of ``SKY_RESIDUAL`` and
    registered as the ``mask`` of ``image_data_group_name``, where cube imaging
    cleans it in place of the primary-beam mask and continuum imaging within it.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image with ``SKY_RESIDUAL`` ending in ``(l, m)``. Modified in place.
    clean_mask : numpy.ndarray or None
        Bool ``(l, m)`` plane (see
        :func:`~astroviper.distributed_applications.imaging.driver_steps.load_clean_mask`); ``None`` is a no-op.
    image_data_group_name : str, optional
        Data group that gets the mask. Default ``"residual"``.
    smallest_primary_beam : float, optional
        The mask of a plane has no pixel where its ``PRIMARY_BEAM`` is below this value.
        ``None`` (default): the mask is installed as it is.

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
    mask_plane = np.asarray(mask_plane, dtype=bool)
    expected_shape = (residual.sizes["l"], residual.sizes["m"])
    if mask_plane.shape != expected_shape:
        raise ValueError(
            f"The clean mask has shape {mask_plane.shape}; expected {expected_shape}."
        )

    expanded = mask_plane.reshape((1,) * (residual.ndim - 2) + mask_plane.shape)
    mask_values = np.broadcast_to(expanded, residual.shape).copy()
    if smallest_primary_beam is not None:
        primary_beam = img_xds["PRIMARY_BEAM"].transpose(*residual.dims)
        mask_values &= primary_beam.values >= smallest_primary_beam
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
