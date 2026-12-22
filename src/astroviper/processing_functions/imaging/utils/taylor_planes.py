"""The Taylor axes of the continuum images: their layout and their views as one frequency plane."""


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
    import numpy as np

    continuum_metadata = img_xds.attrs.get("continuum_imaging", {})
    reference_frequency = continuum_metadata.get("reference_frequency")
    if reference_frequency is None:
        reference_frequency = img_xds.attrs.get("reference_frequency")
    if reference_frequency is None and img_xds.sizes.get("frequency", 0) > 0:
        reference_frequency = np.asarray(img_xds.frequency.values).reshape(-1)[0]
    if reference_frequency is None:
        reference_frequency = 0.0
    return np.asarray([float(reference_frequency)], dtype=np.float64)


def continuum_plane_to_frequency(img_xds, data_array, plane_dimension):
    """Project plane zero of a Taylor axis onto one canonical frequency plane.

    Plane 0 of ``plane_dimension`` is selected and that dimension dropped. A
    remaining ``frequency`` dimension, of length 1, takes the frequency of
    :func:`continuum_frequency_coord` as its coordinate; without one, a
    ``frequency`` dimension with that coordinate is inserted after ``time``, or
    first when there is no ``time`` dimension.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image dataset that gives the frequency.
    data_array : xarray.DataArray
        Product with the dimension ``plane_dimension``.
    plane_dimension : str
        Dimension of ``data_array`` whose plane 0 is kept, such as
        ``"taylor_term"``, ``"psf_taylor_order"`` or ``"frequency"``.

    Returns
    -------
    xarray.DataArray
        Plane 0 of ``data_array`` on one ``frequency`` plane.
    """
    frequency_coord = continuum_frequency_coord(img_xds)
    plane = data_array.isel({plane_dimension: 0}, drop=True)
    if "frequency" in plane.dims:
        if plane.sizes["frequency"] != 1:
            plane = plane.isel(frequency=0, drop=False)
        return plane.assign_coords(frequency=frequency_coord)
    axis = plane.dims.index("time") + 1 if "time" in plane.dims else 0
    return plane.expand_dims(frequency=frequency_coord, axis=axis)
