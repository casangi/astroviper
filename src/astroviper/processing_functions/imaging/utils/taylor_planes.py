"""The Taylor axes of the continuum images: their layout, and Taylor order zero as an image cube."""

import numpy as np
import xarray as xr

#: The axes of which a continuum product keeps plane 0 in Taylor order zero.
PLANE_DIMENSIONS = ("taylor_term", "psf_taylor_order", "frequency")


def check_continuum_taylor_layout(product, *, name, term_dimension, expected_count):
    """Check the dimensions and Taylor count of an actual continuum product.

    Parameters
    ----------
    product : xarray.DataArray
        Residual/model Taylor stack or PSF Taylor-order stack. Pixel values are
        neither loaded nor modified; axis order may differ between producers.
    name : str
        Product name included in diagnostics.
    term_dimension : {"taylor_term", "psf_taylor_order"}
        Spectral basis axis of the supplied product.
    expected_count : int
        Exact count required by the configuration or a corresponding residual.

    Raises
    ------
    ValueError
        If the product has missing, extra, or empty dimensions, or an unexpected
        Taylor count.
    """
    # --- Full image layout ---
    # Every producer must retain time, polarization, and both spatial axes,
    # including singleton axes. Validation must not transpose or copy pixels.
    dimensions = ("time", term_dimension, "polarization", "l", "m")
    if set(product.dims) != set(dimensions) or any(
        product.sizes[dim] < 1 for dim in product.dims
    ):
        raise ValueError(f"{name} must have nonempty dimensions {dimensions}.")

    # --- Exact Taylor count ---
    # Residuals use the configured term count. PSFs contain all pairwise Taylor
    # orders, so their caller supplies 2 * residual_terms - 1.
    count = product.sizes[term_dimension]
    if count != expected_count:
        raise ValueError(
            f"{name} has {count} {term_dimension} planes; expected exactly {expected_count}."
        )


def continuum_frequency_coord(img_xds):
    """Return the canonical singleton frequency coordinate for Taylor products.

    The frequency is the ``reference_frequency`` of the ``continuum_imaging``
    attribute of ``img_xds``; without it, the ``reference_frequency`` attribute
    of ``img_xds``; without that, the first value of its ``frequency``
    coordinate when that dimension is not empty; otherwise 0.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image dataset.

    Returns
    -------
    numpy.ndarray
        The frequency as a float64 array of shape ``(1,)``.
    """
    continuum_metadata = img_xds.attrs.get("continuum_imaging", {})
    reference_frequency = continuum_metadata.get("reference_frequency")
    if reference_frequency is None:
        reference_frequency = img_xds.attrs.get("reference_frequency")
    if reference_frequency is None and img_xds.sizes.get("frequency", 0) > 0:
        reference_frequency = np.asarray(img_xds.frequency.values).reshape(-1)[0]
    if reference_frequency is None:
        reference_frequency = 0.0
    return np.asarray([float(reference_frequency)], dtype=np.float64)


def plane_zero(data_array):
    """Taylor order zero of a continuum product, without its plane axis.

    Parameters
    ----------
    data_array : xarray.DataArray
        A product with at most one plane axis of each of
        :data:`PLANE_DIMENSIONS`.

    Returns
    -------
    xarray.DataArray
        A view of plane 0 of each of these axes, which are dropped.
    """
    planes = {dim: 0 for dim in PLANE_DIMENSIONS if dim in data_array.dims}
    return data_array.isel(planes, drop=True)


def plane_zero_cube(img_xds, roles):
    """Taylor order zero of a continuum image as an image cube of one channel.

    The functions of the image cubes work on the result. Its variables are
    views: a function that changes their values in place changes ``img_xds``.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image; not changed itself.
    roles : dict of str to sequence of str
        For each data group the roles whose variables the cube holds. A role
        that the group does not have is left out.

    Returns
    -------
    xarray.Dataset
        The variables with a ``frequency`` axis of length 1 after ``time``, at
        the frequency of :func:`continuum_frequency_coord`, and the data groups
        with these roles.
    """
    frequency = continuum_frequency_coord(img_xds)
    variables = {}
    data_groups = {}
    for group_name, group_roles in roles.items():
        group = img_xds.attrs["data_groups"][group_name]
        data_groups[group_name] = {
            role: group[role] for role in group_roles if group.get(role) is not None
        }
        for name in data_groups[group_name].values():
            plane = plane_zero(img_xds[name])
            axis = plane.get_axis_num("time") + 1 if "time" in plane.dims else 0
            variables[name] = xr.DataArray(
                np.expand_dims(plane.data, axis),
                dims=(*plane.dims[:axis], "frequency", *plane.dims[axis:]),
                coords={**plane.coords, "frequency": frequency},
                attrs=plane.attrs,
            )
    return xr.Dataset(variables, attrs={"data_groups": data_groups})
