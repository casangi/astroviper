"""Exact direct Fourier transform imaging and prediction for single-field imaging.

The gridder ``"direct_fourier_transform"``
replaces the gridding, the FFT and the image plane correction of the residual
update and of the point spread function by exact sums over the visibilities
and the image pixels, made by
:class:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.gridder_direct_fourier_transform.GridderDirectFourierTransform`
with the threaded C++ kernels of
:mod:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform_cpp`.
The image grid is the image itself: there is no padding (``fft_padding`` is
not used), no FFT and no correction.

Convention. A sample of baseline coordinates ``u, v, w`` in wavelengths
(``UVW * frequency / c``) and a pixel of direction cosines ``l, m`` (the
image's ``l`` and ``m`` coordinates), with ``n = sqrt(1 - l**2 - m**2)``, have
the phase ``2 pi (u l + v m + w (n - 1))``, the phase of the measurement
equation of :func:`~astroviper.distributed_applications.simulation.simulate_processing_set.simulate_processing_set`
(and its C++ visibility kernel), and

* prediction: ``V = sum over the pixels of M exp(+i phase) / n``, with ``M``
  the model of a pixel, its brightness (the primary beam included) times
  ``dl dm``;
* imaging: ``I = n sum over the samples of W V exp(-i phase) / sum of W``,
  with ``W`` the imaging weights: the point spread function (the image of
  unit visibilities) is 1 at the phase centre.

A point source of apparent flux density ``S`` has the visibility
``S exp(+i phase)`` in the simulator, so its value in the image and in the
model is ``n S``, and the residual of this model is zero to rounding. Q and U of
the image have the axes of the phase centre, carried to the source; those of
the simulator refer to north at the source.

The w term is exact (no small field or w projection approximation); with
``w = 0`` and ``n = 1`` these are the two dimensional transforms the gridder
and the degridder approximate, with the same signs. The two dimensional
gridder applies neither ``n`` nor ``1 / n``: even without a w term its image
of a point source differs from this one by about ``(1 / n - 1)`` times the
flux besides the kernel's error, so a comparison of the two resolves the
kernel's error only where ``1 - n`` is far below it.

The samples, the weights, the correlations, the frequency mapping and the
output variables are those of the gridder path; unlike the gridder, no
sample is dropped for lying beyond the uv grid, as there is none, or for a
zero visibility, and a sample whose ``w`` alone is not finite is dropped.
The normalization (``VISIBILITY_NORMALIZATION``,
``UV_SAMPLING_NORMALIZATION``) is the sum of
the imaging weights of the samples imaged, per image plane, where the
gridder's is that sum times the kernel's stencil sums. No uv grid is made,
so the image data groups get no ``visibility`` or ``uv_sampling`` role.

Continuum (MT-MFS) imaging uses the same transforms for every Taylor term,
with ``x = (nu - nu_ref) / nu_ref`` the channel's offset from the reference
frequency: Taylor term ``t`` of the residual is the image of the visibilities
with the weights ``W x**t``, order ``k`` of the point spread function the
image of the weights ``W x**k``, every plane normalised by the sum of ``W``
(order zero) once the map tasks' sums are added, and the model visibilities
are ``sum over t of x**t`` times the prediction of Taylor term ``t`` of the
model, the equations of the gridder path with exact transforms.
"""

import numpy as np
import xarray as xr

from astroviper.utils.data_group_tools import modify_data_groups_xds


def image_direction_cosines(img_xds):
    """The direction cosines of the image rows and columns.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset with ``l`` and ``m`` coordinates (radians of the SIN
        projection, i.e. direction cosines).

    Returns
    -------
    l, m : numpy.ndarray
        C-contiguous float64 arrays of ``img_xds.sizes["l"]`` and
        ``img_xds.sizes["m"]`` values.
    """
    return (
        np.ascontiguousarray(img_xds.l.values, dtype=np.float64),
        np.ascontiguousarray(img_xds.m.values, dtype=np.float64),
    )


def image_layout(img_xds, leading_shape, uv_sampling, complex_dtype):
    """The layout of the images that a gridder accumulates into.

    The body of :meth:`~astroviper.processing_functions.imaging.gridders.gridder_base.Gridder.grid_layout`
    of the gridders without a uv grid, whose parameters and return values it has.
    """
    from astroviper.processing_functions.imaging.utils.imaging_polarization import (
        is_four_correlation_basis,
    )

    # The sky in a four-correlation basis is complex (a cross hand is not
    # conjugate symmetric on its own), as the anti-alias gridder makes it.
    float_dtype = np.float32 if np.dtype(complex_dtype) == np.complex64 else np.float64
    image_dtype = (
        np.dtype(complex_dtype)
        if not uv_sampling and is_four_correlation_basis(img_xds.polarization.values)
        else float_dtype
    )
    return (
        (*leading_shape, img_xds.sizes["l"], img_xds.sizes["m"]),
        np.dtype(image_dtype),
        ("l", "m"),
        "point_spread_function" if uv_sampling else "sky",
    )


def model_visibilities(
    ms_xds, ms_data_group_in, ms_data_group_out, ms_data_group_out_name, description
):
    """The output model visibilities of a prediction, made (zero) when absent.

    The output data group is registered at every call
    (:func:`~astroviper.utils.data_group_tools.modify_data_groups_xds`).

    Parameters
    ----------
    ms_xds : xarray.Dataset
        Measurement set, modified in place: it gets the output variable when
        absent and the output data group.
    ms_data_group_in : dict
        Input data group. An absent output variable takes the shape and the
        dimensions of the variable of its ``correlated_data`` role, or of its
        ``weight_imaging`` role when ``ms_xds`` has no variable of the former.
    ms_data_group_out : dict
        Output data group; its ``correlated_data`` role names the model
        visibilities.
    ms_data_group_out_name : str
        Name under which ``ms_data_group_out`` is registered.
    description : str
        Description of the registered output data group.

    Returns
    -------
    xarray.DataArray
        The variable of the ``correlated_data`` role of ``ms_data_group_out``:
        complex128 zeros when it was absent.
    """
    # The model visibilities are double precision, as the degridder's.
    output_name = ms_data_group_out["correlated_data"]
    if output_name not in ms_xds:
        template_name = ms_data_group_in["correlated_data"]
        if template_name not in ms_xds:
            template_name = ms_data_group_in.get("weight_imaging")
        template = ms_xds[template_name]
        ms_xds[output_name] = xr.DataArray(
            np.zeros(template.shape, dtype=np.complex128), dims=template.dims
        )
    modify_data_groups_xds(
        ms_xds,
        ms_data_group_out_name,
        ms_data_group_out,
        description=description,
    )
    return ms_xds[output_name]


def normalize_dft_image(
    img_xds,
    image_data_group_name="residual",
    uv_sampling=False,
    processing_function_threads=1,
):
    """Divide an accumulated direct Fourier transform image by its normalization.

    Every image plane is divided by its sum of imaging weights (a plane
    without weights by 1), in place, as
    :func:`~astroviper.processing_functions.imaging.normalization.normalize_image.ifft_norm_img_xds`
    normalises the gridded image.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image dataset holding the image and normalization that
        :class:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.gridder_direct_fourier_transform.GridderDirectFourierTransform`
        accumulated. Modified in place (a read-only image is replaced by its
        normalised copy).
    image_data_group_name : str, optional
        The image data group of the image. Default ``"residual"``.
    uv_sampling : bool, optional
        ``True`` normalises the point spread function
        (``point_spread_function`` and ``uv_sampling_normalization`` roles),
        ``False`` the sky (``sky`` and ``visibility_normalization``). Default
        ``False``.
    processing_function_threads : int, optional
        Threads that share the rows of a plane. The bits do not depend on them.

    Returns
    -------
    None
    """
    from astroviper.processing_functions.imaging.utils.row_blocks import (
        for_row_blocks,
    )

    image_role, normalization_role = (
        ("point_spread_function", "uv_sampling_normalization")
        if uv_sampling
        else ("sky", "visibility_normalization")
    )
    data_group = img_xds.attrs["data_groups"][image_data_group_name]
    image_name = data_group[image_role]
    image = img_xds[image_name].values
    if not image.flags.writeable:
        # e.g. the sum of continuum map tasks received from another process
        image = image.copy()
        img_xds[image_name] = img_xds[image_name].copy(data=image)
    normalization = img_xds[data_group[normalization_role]].values.copy()
    normalization[normalization == 0] = 1
    for index in np.ndindex(normalization.shape):
        plane, divisor = image[index], normalization[index]

        def divide(rows, plane=plane, divisor=divisor):
            np.divide(plane[rows], divisor, out=plane[rows])

        for_row_blocks(divide, plane.shape, processing_function_threads)


def register_model_images(
    img_xds,
    plane_dim,
    image_data_group_in_name,
    image_data_group_out_name,
    data_variables_to_process,
    new_polarization_basis,
):
    """Name the model images that a gridder predicts from, without a transform.

    The body of :meth:`~astroviper.processing_functions.imaging.gridders.gridder_base.Gridder.image_to_uv`
    of the gridders without a uv grid, whose parameters it takes. With a
    ``new_polarization_basis`` the images of the roles of
    ``data_variables_to_process`` are replaced in ``img_xds`` by new images in
    that basis. An output data group of another name than the input group is
    registered with these images.

    Raises
    ------
    ValueError
        If ``plane_dim`` is not ``"frequency"`` or ``"taylor_term"``.
    """
    if plane_dim not in ("frequency", "taylor_term"):
        raise ValueError(
            f"plane_dim must be 'frequency' or 'taylor_term'; received {plane_dim!r}."
        )
    data_group_in = img_xds.attrs["data_groups"][image_data_group_in_name]
    roles = data_variables_to_process or ["sky"]
    if new_polarization_basis is not None:
        from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
            transform_polarization_basis,
        )

        for role in roles:
            name = data_group_in[role]
            converted = transform_polarization_basis(
                img_xds[[name]], new_polarization_basis, overwrite=False
            )[name]
            img_xds[name] = (converted.dims, converted.values, converted.attrs)
    if image_data_group_out_name != image_data_group_in_name:
        modify_data_groups_xds(
            img_xds,
            image_data_group_out_name,
            {role: data_group_in[role] for role in roles},
            description="Model images that a gridder predicts from.",
        )
