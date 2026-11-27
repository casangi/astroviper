"""Taylor-weighted visibility gridding for MT-MFS continuum imaging."""

import copy

import numpy as np
import xarray as xr


def add_visibility_grid_continuum_single_field(
    ms_xds: xr.Dataset,
    gcf_xds: xr.Dataset,
    img_xds: xr.Dataset,
    n_taylor_terms: int,
    reference_frequency: float,
    ms_data_group_in_name: str = "base",
    image_data_group_in_name: str = "residual",
    image_data_group_out_name: str = "residual",
    image_data_group_out_modified: dict | None = None,
    overwrite: bool = True,
    fft_padding: float = 1.2,
    processing_function_threads: int = 1,
    complex_dtype=None,
    *,
    input_checked: bool = False,
    gridder: str = "anti_alias",
):
    """Grid visibilities into MT-MFS residual Taylor uv grids.

    For each Taylor order ``t`` this function grids the visibility data using
    the effective imaging weight

    ``weight_imaging * x**t``

    where

    ``x = (frequency - reference_frequency) / reference_frequency``.

    The generated arrays have dimensions

    ``VISIBILITY(time, taylor_term, polarization, u, v)``

    and

    ``VISIBILITY_NORMALIZATION(time, taylor_term, polarization)``.

    Repeated calls accumulate contributions from multiple measurement sets into
    the same image dataset.

    Parameters
    ----------
    ms_xds : xr.Dataset
        Measurement-set dataset containing correlated data, UVW coordinates,
        imaging weights, and a frequency coordinate.
    gcf_xds : xr.Dataset
        The ``gcf_xds`` of the gridding kernel, from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
        or from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
        for a bare table of CASA's prolate spheroidal kernel of support 7;
        its table, support and oversampling go to the C++
        ``anti_alias_grid`` kernel.
    img_xds : xr.Dataset
        Image dataset that receives the Taylor uv grids.
    n_taylor_terms : int
        Number of residual Taylor terms.
    reference_frequency : float
        Common MT-MFS reference frequency in Hz.
    ms_data_group_in_name : str, optional
        Input measurement-set data group.
    image_data_group_in_name : str, optional
        Existing image data group used as the input group.
    image_data_group_out_name : str, optional
        Image data group under which the Taylor grids are registered.
    image_data_group_out_modified : dict, optional
        Output role-to-variable mapping. Default the ``grid_roles`` of the
        gridder.
    overwrite : bool, optional
        Passed to the data-group helper.
    fft_padding : float, optional
        FFT padding factor.
    processing_function_threads : int, optional
        Number of threads used by the C++ gridder.
    complex_dtype : numpy dtype, optional
        Complex precision of the visibility grid.

    input_checked : bool, optional
        Skip shared configuration checks after validation by an upper layer.
        Existing data/product checks always run.
    gridder : str, optional
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default) or ``"direct_fourier_transform"``,
        which accumulates into the residual Taylor images themselves and uses
        neither ``gcf_xds`` nor ``fft_padding``.

    Returns
    -------
    None
        ``img_xds`` is modified in place.

    Raises
    ------
    ValueError
        As :func:`~astroviper.processing_functions.imaging.residual_update.make_visibility_grid.add_visibility_grid_single_field`.
    RuntimeError
        As :func:`~astroviper.processing_functions.imaging.residual_update.make_visibility_grid.add_visibility_grid_single_field`.
    """

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)

    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )
    from astroviper.utils.data_group_tools import (
        create_data_groups_in_and_out,
        modify_data_groups_xds,
    )

    # Read input
    n_taylor_terms = int(n_taylor_terms)
    reference_frequency = float(reference_frequency)

    if complex_dtype is None:
        complex_dtype = np.complex128

    # Prepare image data group
    if image_data_group_out_modified is None:
        image_data_group_out_modified = dict(GRIDDERS[gridder].grid_roles)
    image_data_group_out_modified = copy.deepcopy(image_data_group_out_modified)

    ms_data_group_in = ms_xds.attrs["data_groups"][ms_data_group_in_name]

    _, image_data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified=image_data_group_out_modified,
        overwrite=overwrite,
    )

    # Find dimensions
    weight_imaging = ms_xds[ms_data_group_in["weight_imaging"]].values

    if weight_imaging.ndim != 4:
        raise ValueError(
            "The imaging-weight array must have dimensions "
            "(time, baseline, frequency, polarization); received shape "
            f"{weight_imaging.shape}."
        )

    n_chan = weight_imaging.shape[2]
    n_imag_time = 1
    n_imag_pol = weight_imaging.shape[3]

    # Each gridder invocation writes all input channels into one output plane.
    frequency_map = np.zeros(n_chan, dtype=int)

    grid_role, normalization_role = GRIDDERS[gridder].grid_roles
    # The gridder accumulates into a uv grid or into the residual image.
    into_image = grid_role == "sky"

    if not into_image:
        n_uv = padded_grid_size(
            [img_xds.sizes["l"], img_xds.sizes["m"]],
            fft_padding,
        )

    # sanity check on naming of axes
    if "taylor_term" not in img_xds.coords:
        img_xds.coords["taylor_term"] = np.arange(
            n_taylor_terms,
            dtype=np.int32,
        )
    elif img_xds.sizes["taylor_term"] != n_taylor_terms:
        if into_image:
            raise ValueError(
                "Existing taylor_term coordinate has length "
                f"{img_xds.sizes['taylor_term']}, but {n_taylor_terms} planes "
                "were requested."
            )
        raise ValueError(
            "Existing taylor_term coordinate has length "
            f"{img_xds.sizes['taylor_term']}, but n_taylor_terms={n_taylor_terms}."
        )

    visibility_name = image_data_group_out[grid_role]
    normalization_name = image_data_group_out[normalization_role]

    expected_normalization_shape = (
        n_imag_time,
        n_taylor_terms,
        n_imag_pol,
    )

    # Prepare empty grids with the correct layout
    if visibility_name not in img_xds:
        coords = {
            dim: img_xds.coords[dim]
            for dim in ("time", "taylor_term", "polarization", "u", "v")
            if dim in img_xds.coords
        }
        grid_values, grid_dims, grid_type = GRIDDERS[gridder].new_grid(
            img_xds,
            (n_imag_time, n_taylor_terms, n_imag_pol),
            uv_sampling=False,
            fft_padding=fft_padding,
            complex_dtype=complex_dtype,
        )
        img_xds[visibility_name] = xr.DataArray(
            grid_values,
            dims=[
                "time",
                "taylor_term",
                "polarization",
                *grid_dims,
            ],
            coords=coords,
        )
        if grid_type is not None:
            img_xds[visibility_name].attrs["type"] = grid_type

        normalization_coords = {
            dim: img_xds.coords[dim]
            for dim in ("time", "taylor_term", "polarization")
            if dim in img_xds.coords
        }
        img_xds[normalization_name] = xr.DataArray(
            np.zeros(expected_normalization_shape, dtype=np.double),
            dims=["time", "taylor_term", "polarization"],
            coords=normalization_coords,
        )

        modify_data_groups_xds(
            img_xds,
            image_data_group_out_name,
            image_data_group_out,
            description=(
                "Added Taylor-weighted gridded visibilities to img_xds "
                "with add_visibility_grid_continuum_single_field."
            ),
        )
    elif into_image:
        image_dims = ("time", "taylor_term", "polarization", "l", "m")
        image_shape = tuple(
            n_taylor_terms if dim == "taylor_term" else img_xds.sizes[dim]
            for dim in image_dims
        )
        if (
            img_xds[visibility_name].dims != image_dims
            or img_xds[visibility_name].shape != image_shape
            or img_xds[normalization_name].shape != image_shape[:3]
        ):
            raise ValueError(
                f"Existing {visibility_name} has dimensions "
                f"{img_xds[visibility_name].dims} and shape "
                f"{img_xds[visibility_name].shape}; expected {image_dims} and "
                f"{image_shape}."
            )
    else:
        expected_grid_shape = (
            n_imag_time,
            n_taylor_terms,
            n_imag_pol,
            n_uv[0],
            n_uv[1],
        )
        if img_xds[visibility_name].shape != expected_grid_shape:
            raise ValueError(
                f"Existing {visibility_name} has shape "
                f"{img_xds[visibility_name].shape}; expected "
                f"{expected_grid_shape}."
            )
        if img_xds[normalization_name].shape != expected_normalization_shape:
            raise ValueError(
                f"Existing {normalization_name} has shape "
                f"{img_xds[normalization_name].shape}; expected "
                f"{expected_normalization_shape}."
            )

    # extract grid and frequencies
    grid = img_xds[visibility_name].values
    normalization = img_xds[normalization_name].values

    frequency_coord = np.asarray(ms_xds.frequency.values)

    if frequency_coord.shape[0] != n_chan:
        raise ValueError(
            "The frequency coordinate length does not match the imaging-weight "
            f"channel axis: {frequency_coord.shape[0]} != {n_chan}."
        )

    # Taylor weighting related to reference frequency
    x = (
        frequency_coord.astype(np.float64, copy=False) - reference_frequency
    ) / reference_frequency

    # Common zeroth-order normalization.
    zeroth_normalization = np.zeros(
        (n_imag_time, 1, n_imag_pol),
        dtype=np.double,
    )

    # Gridding per Taylor term
    for taylor_term in range(n_taylor_terms):
        # taylor weight
        taylor_factor = x**taylor_term

        taylor_imaging_weight = np.ascontiguousarray(
            weight_imaging * taylor_factor[None, None, :, None]
        )

        grid_view = grid[:, taylor_term : taylor_term + 1, :, :, :]

        # to be overwritten by zero-order normalization
        temporary_normalization = np.zeros(
            (n_imag_time, 1, n_imag_pol),
            dtype=np.double,
        )

        # gridding functionality
        GRIDDERS[gridder].grid(
            ms_xds,
            img_xds,
            gcf_xds,
            weights=taylor_imaging_weight,
            frequency_map=frequency_map,
            grid=grid_view,
            normalization=temporary_normalization,
            ms_data_group_in_name=ms_data_group_in_name,
            fft_padding=fft_padding,
            processing_function_threads=processing_function_threads,
        )

        #
        # Keep only the ordinary sum of imaging weights.
        #
        if taylor_term == 0:
            zeroth_normalization += temporary_normalization

    #
    # Every residual Taylor image is normalized by the same
    # zeroth-order sum of imaging weights.
    #
    # Repeated calls add separate processing-set children to the same Taylor
    # grid, so their normalization sums must be accumulated in the same way.
    normalization[...] += zeroth_normalization

    # Format output
    if not into_image:
        img_xds[visibility_name].attrs.update(
            {
                "description": "MT-MFS Taylor-weighted visibility uv grids.",
                "n_taylor_terms": n_taylor_terms,
                "reference_frequency": reference_frequency,
            }
        )
        img_xds[normalization_name].attrs.update(
            {
                "description": (
                    "Normalization sums for MT-MFS Taylor-weighted visibility uv grids."
                ),
                "n_taylor_terms": n_taylor_terms,
                "reference_frequency": reference_frequency,
            }
        )
