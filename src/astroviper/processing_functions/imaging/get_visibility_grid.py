import numpy as np
import xarray as xr


def get_visibility_grid_single_field(
    ms_xds: xr.Dataset,
    gcf_xds: xr.Dataset,
    img_xds: xr.Dataset,
    ms_data_group_in_name: str = "base",
    ms_data_group_out_name: str = "model",
    ms_data_group_out_modified: dict | None = None,
    image_data_group_in_name: str = "model",
    overwrite: bool = True,
    chan_mode: str = "cube",
    fft_padding: float = 1.2,
    processing_function_threads: int = 1,
    gridder: str = "anti_alias",
):
    """Degrid a UV-domain model onto measurement-set visibility coordinates.

    Samples a model UV grid stored in ``img_xds`` at each visibility's
    ``(u, v)`` coordinate using a separable 1-D convolutional gridding kernel
    (``gcf_xds``), and writes the resulting predicted visibilities into
    ``ms_xds`` under the data variable named by
    ``ms_data_group_out_modified["correlated_data"]`` (default
    ``"VISIBILITY_MODEL"``).  A corresponding output data group is registered
    on ``ms_xds`` via
    :func:`~astroviper.utils.data_group_tools.modify_data_groups_xds`.

    This function is the inverse of
    :func:`~astroviper.processing_functions.imaging.residual_update.make_visibility_grid.add_visibility_grid_single_field`:
    it predicts visibilities *from* a UV-plane model rather than gridding
    observed visibilities onto a UV plane.  It uses the separable C++ anti-aliasing degridder (the standard gridder in CASA), so its ``gcf_xds``
    needs only the anti-alias term. Cube and continuum callers share that numerical
    primitive without sharing their spectral-model preparation APIs.

    Parameters
    ----------
    ms_xds : xr.Dataset
        Measurement set dataset.  Must contain the data variables referenced
        by ``ms_data_group_in_name`` (``correlated_data`` and ``uvw``) and a
        ``frequency`` coordinate.  On the first call the output visibility
        data variable is created on ``ms_xds`` as a ``complex128`` array shaped
        like the input ``correlated_data``.
    gcf_xds : xr.Dataset
        The ``gcf_xds`` of the gridding kernel, from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
        or from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
        for a bare table of CASA's prolate spheroidal kernel of support 7.
    img_xds : xr.Dataset
        Image dataset holding the model UV grid.  Must expose an image data
        group under ``image_data_group_in_name`` whose ``"visibility"`` role
        names a data variable shaped ``(time, frequency, polarization, u, v)``,
        the same ``(u, v)`` axis order used by the C++
        ``anti_alias_grid`` kernel (the role is the ``degrid_role`` of the
        gridder: ``"sky"``, a model image ``(time, frequency, polarization,
        l, m)``, for ``"direct_fourier_transform"``).
        Cell size and image dimensions are read directly from ``img_xds`` via
        ``img_xds.xr_img.get_lm_cell_size()`` and ``img_xds.sizes``.
    ms_data_group_in_name : str, default ``"base"``
        Key of the MS input data group in ``ms_xds.attrs["data_groups"]``.
        Must provide the ``"correlated_data"`` and ``"uvw"`` role keys.
    ms_data_group_out_name : str, default ``"model"``
        Key under which the output data group is registered in
        ``ms_xds.attrs["data_groups"]``.
    ms_data_group_out_modified : dict, default ``{"correlated_data": "VISIBILITY_MODEL"}``
        Mapping of role keys to the data-variable names written into
        ``ms_xds``.  ``"correlated_data"`` stores the complex predicted
        visibilities.
    image_data_group_in_name : str, default ``"model"``
        Key of the image input data group in ``img_xds.attrs["data_groups"]``
        whose ``"visibility"`` role names the model UV grid.
    overwrite : bool, default ``True``
        If ``True``, an existing output data group or output data variable is
        silently overwritten.  Defaults to ``True`` because this function is
        typically called once per imaging cycle.
    chan_mode : str, default ``"cube"``
        Channel mapping mode.  ``"cube"`` maps each visibility channel to the
        image channel nearest in frequency (see
        :func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.map_visibility_frequencies_to_image`);
        ``"continuum"`` sources every visibility channel from image channel 0.
    fft_padding : float, default ``1.2``
        Padding factor applied to the image size when computing the UV-grid
        dimensions.
    processing_function_threads : int, default ``1``
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels.
    gridder : str, default ``"anti_alias"``
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` or ``"direct_fourier_transform"``, which uses neither
        ``gcf_xds`` nor ``fft_padding``.

    Returns
    -------
    None
        Modifies ``ms_xds`` in place (output data variable and ``data_groups``
        attribute); no return value.

    Raises
    ------
    ValueError
        If, in ``"cube"`` mode, a visibility channel lies more than half an
        image channel width from every image channel, or if the grid's
        polarization axis does not match ``ms_xds``.

    Notes
    -----
    - Flags must be applied by the caller before invoking this function.  The
      underlying degridder has no flag argument and only skips samples whose
      ``vis_data`` value is ``NaN``. Newly
      allocated output arrays are zero-initialised (not ``NaN``), so every
      visibility whose ``uvw`` is finite and whose support falls inside the
      grid will receive a prediction.
    - Time mapping is not currently implemented: every visibility time index
      is mapped to image time index 0.
    - The C++ degridder runs one thread for a ``processing_function_threads``
      below 1, as for ``1`` (serial).

    See Also
    --------
    astroviper.processing_functions.imaging.residual_update.make_visibility_grid.add_visibility_grid_single_field :
        Forward (gridding) counterpart.
    degrid_visibility_grid_single_field :
        Shared anti-aliasing gridder numerical primitive.
    """
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )

    if ms_data_group_out_modified is None:
        ms_data_group_out_modified = {
            "correlated_data": "VISIBILITY_MODEL",
        }
    model_name = img_xds.attrs["data_groups"][image_data_group_in_name][
        GRIDDERS[gridder].degrid_role
    ]
    model = img_xds[model_name]
    if GRIDDERS[gridder].degrid_role == "sky":
        # A model image may be stored in any dimension order.
        model = model.transpose("time", "frequency", "polarization", "l", "m")

    n_chan = ms_xds.sizes["frequency"]
    if chan_mode == "cube":
        from astroviper.processing_functions.imaging.utils.frequency_mapping import (
            get_frequency_boundaries,
            map_visibility_frequencies_to_image,
        )

        frequency_map = map_visibility_frequencies_to_image(
            ms_xds.frequency.values,
            img_xds.frequency.values,
            full_image_frequencies=img_xds.frequency.attrs.get(
                "full_image_frequencies"
            ),
            frequency_boundaries=get_frequency_boundaries(img_xds, ms_xds),
        )
    else:  # continuum
        frequency_map = (np.zeros(n_chan)).astype(int)

    GRIDDERS[gridder].degrid(
        ms_xds,
        img_xds,
        gcf_xds,
        model.values,
        frequency_map,
        ms_data_group_in_name=ms_data_group_in_name,
        ms_data_group_out_name=ms_data_group_out_name,
        ms_data_group_out_modified=ms_data_group_out_modified,
        overwrite=overwrite,
        fft_padding=fft_padding,
        processing_function_threads=processing_function_threads,
        description="Degridded visibilities from img_xds "
        + image_data_group_in_name
        + " to ms_xds "
        + ms_data_group_out_name
        + " with get_visibility_grid_single_field.",
    )
