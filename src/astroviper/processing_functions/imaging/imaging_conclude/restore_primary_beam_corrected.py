"""Restoration of continuum Taylor terms with a correction for the primary beam."""

import numpy as np


def restore_mvc_primary_beam_corrected(
    img_xds,
    prepared,
    image_data_group_in_residual_name,
    primary_beam_limit,
    primary_beam_key,
    restoration_output,
    restoring_beam,
    *,
    processing_function_threads,
    fft_backend,
):
    """The primary-beam corrected restore of MVC: the Taylor terms restored
    and divided by the common primary beam.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The image restored, which holds the common primary beam.
    prepared : dict
        The arrays of
        :func:`~astroviper.processing_functions.imaging.imaging_conclude.restore.prepare_continuum_restoration`.
    image_data_group_in_residual_name : str
        The data group of the residual, which names the primary beam.
    primary_beam_limit : float
        The primary-beam level below which the division gives no value.
    primary_beam_key : str
        The data-group role of the primary beam.
    restoration_output : {"primary_beam_corrected", "both"}
        The restored images; with ``"both"`` also the apparent one.
    restoring_beam : sequence of float or None
        The target beam, or ``None``.
    processing_function_threads : int
        Threads of the restore's FFTs.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library of the restore.

    Returns
    -------
    products : dict of str to numpy.ndarray
        ``"primary_beam_corrected"`` and, with ``"both"``, ``"apparent"``.
    array_timing : dict
        The seconds of each product.
    corrected_spectral_residual : xarray.DataArray
        The corrected residual, in the order of the residual to restore.
    correction_primary_beam : xarray.DataArray
        The common primary beam of every Taylor term, in the order
        ``image_dims``.
    """
    image_dims = prepared["image_dims"]
    residual_ordered = prepared["residual_ordered"]
    model_ordered = prepared["model_ordered"]
    taylor_coord = prepared["taylor_coord"]
    beam_taylor = prepared["beam_taylor"]
    pixel_size = prepared["pixel_size"]
    restoration_residual_da = prepared["restoration_residual_da"]
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        repeat_for_taylor,
        resolve_restoration_product,
        restore_taylor_terms,
    )

    primary_beam_name = resolve_restoration_product(
        img_xds, image_data_group_in_residual_name, primary_beam_key
    )
    primary_beam_plane = img_xds[primary_beam_name]
    for plane_dimension in ("frequency", "taylor_term"):
        if plane_dimension in primary_beam_plane.dims:
            if primary_beam_plane.sizes[plane_dimension] != 1:
                raise ValueError(
                    "MVC restoration requires one common primary-beam "
                    f"plane along {plane_dimension!r}."
                )
            primary_beam_plane = primary_beam_plane.isel(
                {plane_dimension: 0}, drop=True
            )
    common_primary_beam_taylor = repeat_for_taylor(
        primary_beam_plane, taylor_coord
    ).transpose(*image_dims)

    products, array_timing = restore_taylor_terms(
        residual_ordered,
        model_ordered,
        beam_taylor,
        pixel_size,
        processing_function_threads=processing_function_threads,
        primary_beam=common_primary_beam_taylor,
        primary_beam_limit=primary_beam_limit,
        restoration_output=restoration_output,
        restoring_beam=restoring_beam,
        fft_backend=fft_backend,
    )
    primary_beam_inside = (
        np.isfinite(common_primary_beam_taylor)
        & (common_primary_beam_taylor > 0.0)
        & (common_primary_beam_taylor >= primary_beam_limit)
    )
    spectral_residual_da = (
        (residual_ordered / common_primary_beam_taylor)
        .where(primary_beam_inside)
        .transpose(*restoration_residual_da.dims)
    )
    return products, array_timing, spectral_residual_da, common_primary_beam_taylor


def restore_mfs_primary_beam_corrected(
    img_xds,
    prepared,
    image_data_group_in_residual_name,
    primary_beam_limit,
    restoration_output,
    restoring_beam,
    *,
    processing_function_threads,
    fft_backend,
):
    """The primary-beam corrected restore of MFS: the Taylor terms divided by
    the primary-beam Taylor polynomial, then restored.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The image restored, which holds ``PRIMARY_BEAM_TAYLOR``.
    prepared : dict
        The arrays of
        :func:`~astroviper.processing_functions.imaging.imaging_conclude.restore.prepare_continuum_restoration`.
    image_data_group_in_residual_name : str
        The data group of the residual, which names the primary-beam Taylor
        polynomial.
    primary_beam_limit : float
        The primary-beam level below which the division gives no value.
    restoration_output : {"primary_beam_corrected", "both"}
        The restored images; with ``"both"`` also the apparent one.
    restoring_beam : sequence of float or None
        The target beam, or ``None``.
    processing_function_threads : int
        Threads of the restore's FFTs.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        FFT library of the restore.

    Returns
    -------
    products : dict of str to numpy.ndarray
        ``"primary_beam_corrected"`` and, with ``"both"``, ``"apparent"``.
    array_timing : dict
        The seconds of each product.
    corrected_spectral_residual : xarray.DataArray
        The divided residual, in the order of the residual to restore.
    correction_primary_beam : xarray.DataArray
        The primary-beam Taylor polynomial, in the order ``image_dims``.
    """
    image_dims = prepared["image_dims"]
    residual_ordered = prepared["residual_ordered"]
    model_ordered = prepared["model_ordered"]
    beam_taylor = prepared["beam_taylor"]
    pixel_size = prepared["pixel_size"]
    restoration_residual_da = prepared["restoration_residual_da"]
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        divide_taylor_polynomials,
        require_backend_product,
        resolve_restoration_product,
        restore_image_arrays,
    )

    primary_beam_taylor_name = resolve_restoration_product(
        img_xds,
        image_data_group_in_residual_name,
        "primary_beam_taylor",
        fallback="PRIMARY_BEAM_TAYLOR",
    )
    mfs_primary_beam_taylor = img_xds[primary_beam_taylor_name].transpose(*image_dims)
    intrinsic_model_da = divide_taylor_polynomials(
        model_ordered,
        mfs_primary_beam_taylor,
        primary_beam_limit,
        outside_value=0.0,
    )
    intrinsic_residual_da = divide_taylor_polynomials(
        residual_ordered,
        mfs_primary_beam_taylor,
        primary_beam_limit,
    )

    products = {}
    array_timing = {"apparent": 0.0, "primary_beam_corrected": 0.0}
    if restoration_output in {"apparent", "both"}:
        apparent_products, apparent_timing = restore_image_arrays(
            residual_ordered.values,
            model_ordered.values,
            beam_taylor.values,
            pixel_size,
            processing_function_threads=processing_function_threads,
            output="apparent",
            restoring_beam=restoring_beam,
            fft_backend=fft_backend,
        )
        products["apparent"] = require_backend_product(
            apparent_products,
            "apparent",
        )
        array_timing["apparent"] = apparent_timing["apparent"]

    # With a target the divided residual terms, NaN outside the cutoff, are
    # convolved after the division, as the divided model terms are.
    corrected_products, corrected_timing = restore_image_arrays(
        intrinsic_residual_da.values,
        intrinsic_model_da.values,
        beam_taylor.values,
        pixel_size,
        processing_function_threads=processing_function_threads,
        output="apparent",
        restoring_beam=restoring_beam,
        fft_backend=fft_backend,
    )
    products["primary_beam_corrected"] = require_backend_product(
        corrected_products,
        "apparent",
    )
    array_timing["primary_beam_corrected"] = corrected_timing["apparent"]
    return (
        products,
        array_timing,
        intrinsic_residual_da.transpose(*restoration_residual_da.dims),
        mfs_primary_beam_taylor,
    )
