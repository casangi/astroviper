"""From visibilities to an image in Stokes parameters, with flat noise if there are beams."""


def make_residual_image(
    ps_xdt,
    img_xds,
    image_params,
    gcf_xds,
    ms_data_group_in_name,
    normalization_xds=None,
    image_data_group_out_name="residual",
    image_data_variables_keep=None,
    processing_function_threads=1,
    fft_backend="scipy",
    complex_dtype=None,
    gridder="anti_alias",
    *,
    kernels: str | dict | None = None,
):
    """Grid visibilities, and turn the grid into the image that a model update cleans.

    These are the last steps of each residual update. The setup of a mosaic uses them for
    the image of a source, so that its PSF has what the residual image has. Only the
    cross-hands of the source are left out there.

    A gridder with layers in w finishes the images of the correlations one by one. If there are
    four, each goes into its Stokes planes at once
    (:mod:`~astroviper.processing_functions.imaging.utils.stokes_planes`), and one complex
    image is in memory at a time. Then ``T_grid`` has the time of all steps up to the flat
    noise.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}``. Their autocorrelations are dropped in place.
    img_xds : xarray.Dataset
        Image in the correlations of the data. Changed in place: the data group gets
        ``SKY_RESIDUAL`` in the role ``sky``, and the image is in Stokes parameters after
        it. A gridder with a beam also takes an image that does not have ``l = m = 0`` in
        its middle.
    image_params : dict
        ``image_size`` and ``fft_padding`` for the gridder.
    gcf_xds : xarray.Dataset or None
        The gridding convolution functions of the gridder.
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is gridded.
    normalization_xds : xarray.Dataset, optional
        From
        :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_normalization`,
        with a raster that covers the image. With it the image has flat noise, and says so
        in its attribute ``sky_convention``. Its Q and U refer to its axis ``m``: this is
        the attribute ``linear_polarization_axis``. ``None`` (default): the image of the
        gridder.
    image_data_group_out_name : str, optional
        Data group of the image, which must exist.
    image_data_variables_keep : list of str, optional
        Variables that the gridder does not delete, as the imagers take them.
    processing_function_threads : int, optional
    fft_backend : str, optional
    complex_dtype : numpy.dtype, optional
        Precision of the grid and of the image, ``complex128`` by default.
    gridder : str, optional
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    pandas.DataFrame
        One row of times in seconds: ``T_grid``, ``T_fft_grid``, ``T_transform_pol``, with
        ``normalization_xds`` ``T_flat_noise``, and the parts of ``T_grid`` from
        :func:`~astroviper.processing_functions.imaging.residual_update.make_undeconvolved_image.make_undeconvolved_image_single_field`.
    """
    import time

    import numpy as np
    import pandas as pd

    from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
        transform_polarization_basis,
    )
    from astroviper.processing_functions.imaging.gridders.gridder_base import (
        LayeredGridder,
    )
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.normalization.weight_matrix import (
        apply_flat_noise_matrix,
    )
    from astroviper.processing_functions.imaging.residual_update.make_undeconvolved_image import (
        make_undeconvolved_image_single_field,
    )
    from astroviper.processing_functions.imaging.utils.imaging_polarization import (
        is_four_correlation_basis,
    )
    from astroviper.utils.io.image_store import SKY_CONVENTIONS

    if complex_dtype is None:
        complex_dtype = np.complex128
    # The images of four correlations are complex. They go into their Stokes planes one by
    # one, so that they are not in memory together: with layers in w while the visibilities
    # are gridded, but not if Measurement Sets with other correlations follow, because an
    # image is not complete then; from a uv grid after its transform.
    has_four = is_four_correlation_basis(img_xds.polarization.values)
    from_layers = (
        has_four
        and issubclass(GRIDDERS[gridder], LayeredGridder)
        and len({tuple(ms_xds.polarization.values) for ms_xds in ps_xdt.values()}) == 1
    )
    from_uv_grid = has_four and "visibility" in GRIDDERS[gridder].grid_roles

    # Only the visibility grid, no grid of the weights.
    start = time.time()
    gridding_df = make_undeconvolved_image_single_field(
        ps_xdt,
        img_xds,
        image_params,
        gcf_xds,
        ms_data_group_in_name=ms_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        complex_dtype=complex_dtype,
        gridder=gridder,
        to_stokes=from_layers,
        kernels=kernels,
    )
    timing = {"T_grid": time.time() - start}

    start = time.time()
    if not from_layers:
        GRIDDERS[gridder].uv_to_image(
            img_xds,
            image_params=image_params,
            image_data_group_in_name=image_data_group_out_name,
            image_data_group_out_name=image_data_group_out_name,
            image_data_group_out_modified={"sky": "SKY_RESIDUAL"},
            overwrite=True,
            image_data_variables_keep=image_data_variables_keep or [],
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            complex_dtype=complex_dtype,
            gcf_xds=gcf_xds,
            to_stokes=from_uv_grid,
            kernels=kernels,
        )
    timing["T_fft_grid"] = time.time() - start

    start = time.time()
    residual_name = img_xds.attrs["data_groups"][image_data_group_out_name]["sky"]
    to_stokes = from_layers or from_uv_grid
    if to_stokes:
        # Only the labels and the other variables change their basis.
        residual = img_xds[residual_name].variable
        del img_xds[residual_name]
    transform_polarization_basis(
        img_xds,
        new_polarization_basis="stokes",
        overwrite=True,
        processing_function_threads=processing_function_threads,
    )
    if to_stokes:
        img_xds[residual_name] = residual
    timing["T_transform_pol"] = time.time() - start

    if normalization_xds is not None:
        start = time.time()
        apply_flat_noise_matrix(
            img_xds,
            normalization_xds,
            image_data_group_name=image_data_group_out_name,
            processing_function_threads=processing_function_threads,
        )
        # The model is made like the residual image and takes the attributes over.
        img_xds[residual_name].attrs.update(
            sky_convention=SKY_CONVENTIONS["sky_residual"], linear_polarization_axis="m"
        )
        timing["T_flat_noise"] = time.time() - start

    return pd.concat([pd.DataFrame([timing]), gridding_df], axis=1)
