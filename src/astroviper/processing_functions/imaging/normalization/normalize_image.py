import numpy as np
import xarray as xr

from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)

ifft_pair = {
    "uv_sampling": "point_spread_function",
    "visibility": "sky",
}
normalization_key = {
    "uv_sampling": "uv_sampling_normalization",
    "visibility": "visibility_normalization",
}
fft_pair = {
    "point_spread_function": "uv_sampling",
    "sky": "visibility",
}


def _require_gridding_kernel(gridding_kernel, function_name):
    """Refuse a missing gridding kernel: the image correction is its transform."""
    if gridding_kernel is None:
        raise ValueError(
            f"{function_name} needs gcf_xds, the gcf_xds of the kernel the "
            "visibilities are gridded or degridded with: the image is divided by "
            "its correction, and there is no default kernel "
            "(make_gridding_kernel(gridding_kernel_params, fft_padding) makes it, "
            "as_gridding_kernel(cgk_1D) that of a bare kernel table)"
        )


def _write_image(plane, kernel_l, kernel_m, scale, image, processing_function_threads):
    """Write a transformed plane over the correction of the kernel, times ``scale``.

    ``image`` is an array, or what :meth:`~astroviper.processing_functions.imaging.utils.stokes_planes.StokesPlanes.correlation`
    returns. Of a real image only the real part is calculated: NumPy divides a complex number
    by a real one k as a multiplication by 1 / k, so the real part is multiplied by the
    reciprocals.
    """
    from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks

    is_array = isinstance(image, np.ndarray)
    kernel_l = kernel_l[:, None]
    inverse_l, inverse_m = 1.0 / kernel_l, 1.0 / kernel_m

    def write(rows):
        pixels = plane[rows]
        out = image[rows] if is_array else np.empty(pixels.shape, image.dtype)
        # In-place ops below keep the precision of the image (the float64 kernel and scale
        # are broadcast without upcasting it).
        if image.dtype.kind == "c":
            np.divide(pixels, kernel_l[rows], out=out)
            out /= kernel_m
        else:
            np.multiply(pixels.real, inverse_l[rows], out=out)
            out *= inverse_m
        out *= scale
        if not is_array:
            image.add(rows, out)

    for_row_blocks(write, plane.shape, processing_function_threads)


# @profile(precision=1)
def ifft_norm_img_xds(
    img_xds,
    image_params,
    image_data_group_in_name="single_field",
    image_data_group_out_name="single_field",
    image_data_group_out_modified=None,
    overwrite=True,
    image_data_variables_keep=None,
    processing_function_threads=1,
    fft_backend="scipy",
    complex_dtype=np.complex128,
    gcf_xds=None,
    *,
    to_stokes=False,
    kernels: str | dict | None = None,
):
    """Normalize and inverse-Fourier-transform gridded UV data to sky images.

    For each data variable present in ``data_group_in`` (``"aperture"``,
    ``"uv_sampling"``, ``"visibility"``), the function:

    1. Retrieves the gridded UV array from ``img_xds``.
    2. Applies a 2-D inverse FFT (UV → lm) independently on each
       ``(time, plane, polarization)`` slice so that only one 2-D plane
       is in memory during the transform.
    3. Divides in-place by the gridding kernel's correction function along
       each image axis (``gcf_xds``).
    4. Crops the zero-padded margins to the requested ``image_size``.
    5. Normalises by the corresponding grid-weight sum, replacing zero weights
       with 1 to avoid division by zero.
    6. Stores the result back into ``img_xds`` under the name given by
       ``data_group_out``.
    7. Frees the raw UV grid from ``img_xds`` and from memory unless the
       variable is listed in ``image_data_variables_keep``.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Dataset containing gridded UV arrays and their normalisation scalars.
        Changed in place: the sky, PSF and primary-beam arrays are added as
        new data variables with dimensions ``(time, plane, polarization, l,
        m)``, preserving the input plane dimension. They are real, except the
        sky in a four-correlation basis (``XX, XY, YX, YY`` or ``RR, RL, LR,
        LL``), which is complex without ``to_stokes``.
        Grid arrays must have dimensions
        ``(time, plane, polarization, u, v)``, where the plane dimension can
        be ``frequency`` or a continuum Taylor axis. Normalisation scalars
        must use the same ``(time, plane, polarization)`` dimensions.
    image_params : dict
        Imaging configuration.  Must contain:

        ``"image_size"`` : array-like of int, shape (2,)
            Pixel dimensions ``[n_l, n_m]`` of the *unpadded* output image.
    image_data_group_in_name : str, optional
        Name of the input image data group (default ``"single_field"``), which
        maps a logical data-variable role to the corresponding variable name
        in ``img_xds``.  Supported roles for grids: ``"aperture"``,
        ``"uv_sampling"``, ``"visibility"``.  Also maps normalisation roles to
        their variable names: ``"aperture_normalization"``,
        ``"uv_sampling_normalization"``, ``"visibility_normalization"``.

        Example::

            {
                "visibility": "VISIBILITY",
                "uv_sampling": "UV_SAMPLING",
                "visibility_normalization": "VISIBILITY_NORMALIZATION",
                "uv_sampling_normalization": "UV_SAMPLING_NORMALIZATION",
            }

    image_data_group_out_name : str, optional
        Name of the output image data group (default ``"single_field"``).
    image_data_group_out_modified : dict, optional
        Maps a logical output role to the target variable name in ``img_xds``.
        Roles consumed: ``"sky"``, ``"point_spread_function"``,
        ``"primary_beam"``.  Defaults to ``{"sky": "SKY_RESIDUAL",
        "point_spread_function": "POINT_SPREAD_FUNCTION"}``.
    overwrite : bool, optional
        If ``True`` (default), an existing output data group or output data
        variables are overwritten; if ``False``, they must not exist yet.
    image_data_variables_keep : list of str
        Logical data-variable roles (``"aperture"``, ``"uv_sampling"``,
        ``"visibility"``) whose raw UV grid should be retained in ``img_xds``
        after the FFT.  Any role *not* in this list has its grid replaced with
        an empty array and freed from memory.  Pass an empty list to free all
        grids (lowest peak memory); pass all roles to keep all grids
        (useful for diagnostics).

    processing_function_threads : int, optional
        Number of threads passed to the FFT backend for each 2-D transform.
        Default is ``1``. Inside a Dask worker it is the count that the
        distributed application passes down, having resolved ``0`` to the
        CPUs per Dask worker thread (see
        :func:`~astroviper.utils.data_partitioning.resolve_processing_function_threads`).
    fft_backend : {"numpy", "scipy", "pyfftw"}, optional
        FFT library to use.  Default is ``"scipy"``.
    complex_dtype : numpy dtype, optional
        Complex precision of the inverse FFT (default ``numpy.complex128``).
        The images are ``float32`` for ``complex64`` and ``float64``
        otherwise, except a sky kept complex (see Returns), which takes this
        dtype.
    gcf_xds : xarray.Dataset
        The ``gcf_xds`` of the kernel the grids were made with (from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
        or
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
        for a bare kernel table). Required: there is no default kernel.
    to_stokes : bool, optional
        Whether the sky gets the planes I, Q, U and V in place of the four complex
        images of the correlations, which are then not in memory together. The
        polarization labels of ``img_xds`` do not change. Default ``False``.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If ``gcf_xds`` is not given, or ``to_stokes`` without the four correlations
        (before ``img_xds`` is changed).

    Notes
    -----
    Peak memory is dominated by the raw UV grid
    (``time × frequency × polarization × u × v × 16`` bytes for complex128).
    When the grid is not in ``image_data_variables_keep`` (the common case)
    each plane is transformed in place (``overwrite_input=True``); keeping the
    grid adds one extra 2-D complex plane per iteration for the defensive
    copy, ≈ 1.15 GB for a 12 000 × 12 000 complex128 grid.
    """
    _require_gridding_kernel(gcf_xds, "ifft_norm_img_xds")
    from astroviper.processing_functions.imaging.normalization.fourier_transform import (
        ifft_uv_to_lm,
        remove_padding,
    )
    from astroviper.processing_functions.imaging.utils.imaging_polarization import (
        is_four_correlation_basis,
    )
    from astroviper.processing_functions.imaging.utils.stokes_planes import StokesPlanes

    # The sky in a four-correlation basis is complex: a cross hand is not conjugate
    # symmetric on its own, and its real and imaginary parts carry two Stokes parameters.
    # They are separated here, or later by transform_polarization_basis.
    correlations = img_xds.polarization.values.tolist()
    complex_sky = is_four_correlation_basis(correlations)
    if to_stokes and not complex_sky:
        raise ValueError(
            f"to_stokes needs four correlations; the image has {correlations}"
        )
    uv_to_lm = ifft_uv_to_lm
    if kernels is not None:
        from astroviper._kernels import resolve

        uv_to_lm = resolve(kernels, "fft", "ifft_uv_to_lm")
    if image_data_group_out_modified is None:
        image_data_group_out_modified = {
            "sky": "SKY_RESIDUAL",
            "point_spread_function": "POINT_SPREAD_FUNCTION",
        }
    if image_data_variables_keep is None:
        image_data_variables_keep = []

    _image_params = image_params  # no mutation below; deep copy not needed

    data_group_in, data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified=image_data_group_out_modified,
        overwrite=overwrite,
    )

    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        correction_1D,
    )

    kernel_image_1D_l = correction_1D(gcf_xds, img_xds.sizes["u"])
    kernel_image_1D_m = correction_1D(gcf_xds, img_xds.sizes["v"])

    for data_variable in image_data_group_out_modified:
        data_variable_out = fft_pair[
            data_variable
        ]  # Maps the input data variable to the corresponding output data variable (e.g. "uv_sampling" to "point_spread_function", "visibility" to "sky")
        if data_variable_out not in data_group_in:
            continue

        grid_var_name = data_group_in[data_variable_out]
        grid_da = img_xds[grid_var_name]

        if grid_da.dims[-2:] != ("u", "v"):
            raise ValueError(
                f"{grid_var_name} must end in dimensions ('u', 'v'); "
                f"received {grid_da.dims}."
            )

        plane_dims = [
            dim for dim in grid_da.dims[:-2] if dim not in {"time", "polarization"}
        ]
        if len(plane_dims) != 1:
            raise ValueError(
                f"Could not identify one plane dimension in {grid_var_name}; "
                f"received {grid_da.dims}."
            )

        plane_dim = plane_dims[0]
        grid_da = grid_da.transpose("time", plane_dim, "polarization", "u", "v")
        raw_grid = grid_da.values

        normalization_name = data_group_in[normalization_key[data_variable_out]]
        normalization = (
            img_xds[normalization_name]
            .transpose("time", plane_dim, "polarization")
            .values.copy()
        )
        normalization[normalization == 0] = 1

        n_time, n_planes, n_pol = raw_grid.shape[:3]
        image_size = np.asarray(_image_params["image_size"])
        padded_image_shape = raw_grid.shape[-2:]
        flux_scale = padded_image_shape[0] * padded_image_shape[1]

        # Process one 2-D plane at a time to keep FFT temporaries small.
        # At 12 000 × 12 000 this limits the extra allocation to ≈ 1.15 GB
        # instead of allocating the full (time, freq, pol, u, v) array.
        #
        # The sky/PSF image inherits the precision of the gridded UV data: a
        # complex64 grid yields a float32 image (half the memory), complex128 a
        # float64 image. The grid is fed to the iFFT at ``complex_dtype`` via
        # ``np.asarray(..., dtype=complex_dtype)`` — a no-op (no copy) when the
        # grid is already that dtype, which is the case for the cube imager.
        float_out_dtype = (
            np.float32 if np.dtype(complex_dtype) == np.complex64 else np.float64
        )
        is_mixed = to_stokes and data_variable == "sky"
        keep_complex = complex_sky and data_variable == "sky" and not is_mixed
        out_dtype = np.dtype(complex_dtype) if keep_complex else float_out_dtype
        out_name = data_group_out[ifft_pair[data_variable_out]]
        output_dims = (
            "time",
            plane_dim,
            "polarization",
            "l",
            "m",
        )
        output_shape = (
            n_time,
            n_planes,
            n_pol,
            image_size[0],
            image_size[1],
        )

        if out_name in img_xds:
            existing = img_xds[out_name]
            if existing.dims != output_dims or existing.shape != output_shape:
                del img_xds[out_name]

        if out_name not in img_xds or img_xds[out_name].dtype != out_dtype:
            output_coords = {
                dim: img_xds.coords[dim] for dim in output_dims if dim in img_xds.coords
            }
            img_xds[out_name] = xr.DataArray(
                np.zeros(output_shape, dtype=out_dtype),
                dims=output_dims,
                coords=output_coords,
            )
        elif is_mixed:
            img_xds[out_name].values[...] = 0

        out_arr = img_xds[out_name].values
        stokes = None
        if is_mixed:
            stokes = StokesPlanes(out_arr, correlations, complex_dtype)
        img_xds[out_name].attrs["type"] = data_variable

        # Each grid plane is read exactly once and the grid variable is
        # deleted right after this loop unless explicitly kept, so the iFFT
        # may destroy the plane in place and skip its defensive copy
        # (≈ 1.5 GB per plane at 13 500² complex64).
        grid_discarded = data_variable_out not in image_data_variables_keep

        # Only the unpadded centre of each plane is kept.
        crop_l, crop_m = _centre_slices(padded_image_shape, image_size)
        for index in np.ndindex(n_time, n_planes, n_pol):
            plane = uv_to_lm(
                np.asarray(raw_grid[index], dtype=complex_dtype),
                processing_function_threads=processing_function_threads,
                fft_backend=fft_backend,
                overwrite_input=grid_discarded,
            )
            _write_image(
                remove_padding(plane, image_size),
                kernel_image_1D_l[crop_l],
                kernel_image_1D_m[crop_m],
                flux_scale / normalization[index],
                out_arr[index] if stokes is None else stokes.correlation(index),
                processing_function_threads,
            )

        if data_variable_out not in image_data_variables_keep:
            # Release the large grid from the dataset and from the names here, which
            # show parts of it.
            img_xds.xr_img.delete_data_variables(variables=[grid_var_name])
            grid_da = raw_grid = plane = None

        modify_data_groups_xds(
            img_xds,
            image_data_group_out_name,
            data_group_out,
            description="Transformed from aperture uv plane to sky lm plane.",
        )


# @profile(precision=1)
def fft_norm_img_xds(
    img_xds,
    image_params,
    image_data_group_in_name="model",
    image_data_group_out_name="model",
    image_data_group_out_modified=None,
    overwrite=True,
    image_data_variables_keep=None,
    processing_function_threads=1,
    fft_backend="scipy",
    data_variables_to_process=None,
    complex_dtype=np.complex128,
    gcf_xds=None,
    new_polarization_basis=None,
    plane_dim="frequency",
    *,
    kernels: str | dict | None = None,
):
    """Forward-transform a model sky image into a model UV grid.

    One FFT is done per plane of ``plane_dim``: per frequency channel of a cube,
    per Taylor term of a continuum model.

    Options are data_variables_to_process = ["primary_beam", "point_spread_function", "sky"]

    With ``new_polarization_basis`` (``"linear"`` or ``"circular"``) the
    Stokes planes of the image are combined into the correlations of that
    basis as they are padded, as
    :func:`~astroviper.processing_functions.image_analysis.transform_polarization_basis.transform_polarization_basis`
    combines them, so the grid holds those correlations while the image is
    left in Stokes. The polarization coordinate, which the grid shares with
    the image, is not changed: turning the dataset to that basis relabels it
    (that transform leaves uv grids as they are).

    The image is divided by the gridding kernel's correction function before
    the transform (``gcf_xds``, the ``gcf_xds`` of the kernel the model
    visibilities are degridded with). The kernel is required: without it a
    ValueError is raised before ``img_xds`` is changed.

    ``complex_dtype`` sets the precision of the output model UV grid
    (``complex64`` for a single-precision image, ``complex128`` otherwise). The
    model visibilities degridded from this grid stay double precision regardless
    (the degridder widens each grid cell to ``complex128`` for the
    accumulation), so only the image-domain grid is affected here.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset containing the sky model with dimensions
        ``(time, plane_dim, polarization, l, m)``. Changed in place: the model
        UV grid is added with dimensions ``(time, plane_dim, polarization, u,
        v)``.
    image_params : dict
        Imaging parameters. Must contain ``fft_padding``.
    image_data_group_in_name : str, optional
        Input image data group containing the sky model.
    image_data_group_out_name : str, optional
        Output image data group receiving the model UV grid.
    image_data_group_out_modified : dict, optional
        Output data-group variable mapping. Defaults to
        ``{"visibility": "VISIBILITY_MODEL"}``.
    overwrite : bool, optional
        Allow overwriting an existing output variable. Buffers with incompatible
        dimensions, shape or dtype are replaced.
    image_data_variables_keep : list of str, optional
        Logical input variables to retain after the FFT.
    processing_function_threads : int, optional
        Number of FFT threads.
    fft_backend : {"numpy", "scipy", "pyfftw"}, optional
        FFT backend.
    data_variables_to_process : list of str, optional
        Logical variables to transform. Defaults to ``["sky"]``.
    complex_dtype : numpy dtype, optional
        Complex precision of the UV grid.
    gcf_xds : xarray.Dataset
        The ``gcf_xds`` of the kernel the model visibilities are degridded
        with (from
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,
        or
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`
        for a bare kernel table). Required: there is no default kernel.
    new_polarization_basis : {"linear", "circular"}, optional
        The basis whose correlations the Stokes planes of the image are
        combined into as they are padded; ``None`` (default) transforms the
        planes as they are.
    plane_dim : {"frequency", "taylor_term"}, optional
        The plane dimension of the image.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    _require_gridding_kernel(gcf_xds, "fft_norm_img_xds")
    if plane_dim not in ("frequency", "taylor_term"):
        raise ValueError(
            f"plane_dim must be 'frequency' or 'taylor_term'; received {plane_dim!r}."
        )
    from astroviper.processing_functions.imaging.normalization.fourier_transform import (
        add_padding,
        fft_lm_to_uv,
    )

    lm_to_uv = fft_lm_to_uv
    if kernels is not None:
        from astroviper._kernels import resolve

        lm_to_uv = resolve(kernels, "fft", "fft_lm_to_uv")
    if image_data_group_out_modified is None:
        image_data_group_out_modified = {
            "visibility": "VISIBILITY_MODEL",
        }

    if image_data_variables_keep is None:
        image_data_variables_keep = []

    if data_variables_to_process is None:
        data_variables_to_process = ["sky"]

    data_group_in, data_group_out = create_data_groups_in_and_out(
        img_xds,
        data_group_in_name=image_data_group_in_name,
        data_group_out_name=image_data_group_out_name,
        data_group_out_modified=image_data_group_out_modified,
        overwrite=overwrite,
    )

    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        correction_1D,
    )
    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )

    n_uv = padded_grid_size(
        [img_xds.sizes["l"], img_xds.sizes["m"]],
        image_params["fft_padding"],
    )

    for data_variable in data_variables_to_process:
        if data_variable not in data_group_in:
            continue

        image_var_name = data_group_in[data_variable]

        if image_var_name not in img_xds:
            raise KeyError(
                f"Input image variable {image_var_name!r} is not present in img_xds."
            )

        image_da = img_xds[image_var_name]

        required_dims = {
            "time",
            plane_dim,
            "polarization",
            "l",
            "m",
        }

        missing_dims = required_dims.difference(image_da.dims)

        if missing_dims:
            raise ValueError(
                f"{image_var_name!r} is missing dimensions "
                f"{sorted(missing_dims)}. Received {image_da.dims}."
            )

        image_da = image_da.transpose(
            "time",
            plane_dim,
            "polarization",
            "l",
            "m",
        )

        raw_image = image_da.values
        matrix = None
        if new_polarization_basis is not None:
            from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
                get_transformation_matrix,
            )

            labels = list(image_da.polarization.values)
            matrix, in_labels, _ = get_transformation_matrix(
                labels, new_polarization_basis
            )
            # the planes in the order of the matrix's columns
            in_planes = [labels.index(label) for label in in_labels]

        n_time = image_da.sizes["time"]
        n_planes = image_da.sizes[plane_dim]
        n_pol = image_da.sizes["polarization"]

        output_dims = (
            "time",
            plane_dim,
            "polarization",
            "u",
            "v",
        )

        output_shape = (
            n_time,
            n_planes,
            n_pol,
            n_uv[0],
            n_uv[1],
        )

        out_name = data_group_out[fft_pair[data_variable]]

        if out_name in img_xds:
            existing = img_xds[out_name]

            if (
                existing.dims != output_dims
                or existing.shape != output_shape
                or existing.dtype != np.dtype(complex_dtype)
            ):
                if not overwrite:
                    raise ValueError(
                        f"Existing {out_name!r} has dimensions "
                        f"{existing.dims}, shape {existing.shape}, and dtype {existing.dtype}; "
                        f"expected {output_dims}, {output_shape}, and {np.dtype(complex_dtype)}."
                    )

                del img_xds[out_name]

        if out_name not in img_xds:
            output_coords = {}

            for dim in ("time", plane_dim, "polarization"):
                if dim in image_da.coords:
                    output_coords[dim] = image_da.coords[dim]
                elif dim in img_xds.coords:
                    output_coords[dim] = img_xds.coords[dim]

            # Preserve only this transform's plane axis (frequency or Taylor).
            img_xds[out_name] = xr.DataArray(
                np.empty(
                    output_shape,
                    dtype=complex_dtype,
                ),
                dims=output_dims,
                coords=output_coords,
            )

        out_arr = img_xds[out_name].values
        img_xds[out_name].attrs["type"] = data_variable

        kernel_image_1D_l = correction_1D(gcf_xds, n_uv[0])
        kernel_image_1D_m = correction_1D(gcf_xds, n_uv[1])

        # Work in each output plane: no separate padded workspace or defensive
        # FFT copy. In-place division preserves complex64 even with float64 kernels.
        # The padded borders are zero, so only the image (the centre the model
        # is placed in) is divided by the kernel correction.
        crop_l, crop_m = _centre_slices(n_uv, raw_image.shape[-2:])
        kernel_crop_l = kernel_image_1D_l[crop_l, None]
        kernel_crop_m = kernel_image_1D_m[None, crop_m]
        for t in range(n_time):
            for plane_index in range(n_planes):
                for pol in range(n_pol):
                    plane = out_arr[t, plane_index, pol]
                    if matrix is None:
                        add_padding(raw_image[t, plane_index, pol], plane)
                    else:
                        _add_padding_combined(
                            [raw_image[t, plane_index, j] for j in in_planes],
                            matrix[pol],
                            plane,
                        )
                    centre = plane[crop_l, crop_m]
                    centre /= kernel_crop_l
                    centre /= kernel_crop_m
                    transformed = lm_to_uv(
                        plane,
                        processing_function_threads=processing_function_threads,
                        fft_backend=fft_backend,
                        complex_dtype=complex_dtype,
                        overwrite_input=True,
                    )
                    # The result is in the memory of the plane where the library can do
                    # it. To assign it to itself takes one more plane, and time.
                    if not np.may_share_memory(transformed, plane):
                        plane[...] = transformed

        if data_variable not in image_data_variables_keep:
            img_xds.xr_img.delete_data_variables(variables=[image_var_name])
            del raw_image

        modify_data_groups_xds(
            img_xds,
            image_data_group_out_name,
            data_group_out,
            description=(
                "Transformed continuum Taylor model from lm plane to aperture uv plane."
                if plane_dim == "taylor_term"
                else "Transformed from lm plane to aperture uv plane."
            ),
        )


def _centre_slices(padded_size, image_size):
    """The slices of the last two axes that
    :func:`~astroviper.processing_functions.imaging.normalization.fourier_transform.remove_padding`
    keeps (and
    :func:`~astroviper.processing_functions.imaging.normalization.fourier_transform.add_padding`
    fills) for an image of ``image_size`` in a padded plane of ``padded_size``."""
    return tuple(
        slice(n_pad // 2 - n // 2, n_pad // 2 - n // 2 + n)
        for n_pad, n in zip(padded_size, image_size, strict=True)
    )


def _add_padding_combined(planes, coefficients, dst):
    """:func:`~astroviper.processing_functions.imaging.normalization.fourier_transform.add_padding`
    of the combination of ``planes`` (2-D arrays of one shape) with
    ``coefficients``, each 0, 1, -1, 1j or -1j: the planes are added to the
    centre of ``dst`` in place, without temporaries, in their order."""
    dst[...] = 0
    centre = dst[_centre_slices(dst.shape[-2:], planes[0].shape)]
    for plane, coefficient in zip(planes, coefficients, strict=True):
        if coefficient == 0:
            continue
        part, sign = (
            (centre.real, coefficient.real)
            if coefficient.imag == 0
            else (centre.imag, coefficient.imag)
        )
        if sign == 1:
            part += plane
        elif sign == -1:
            part -= plane
        else:
            raise ValueError(f"Coefficient {coefficient} is not 0, 1, -1, 1j or -1j.")
    return dst
