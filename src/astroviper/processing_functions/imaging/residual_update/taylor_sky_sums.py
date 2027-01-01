"""The sums over the channels of a continuum image that a residual update makes.

An image channel ``j`` is a group of channels of the data. Its residual image is made and
added to the sums before the next one is made::

    b_t += x_j^t g_j Re(T^-1 I_W_j)        t = 0 ... n - 1

``I_W_j`` is the image of the correlations that a gridder makes, times the sum of its imaging
weights, ``T^-1`` takes correlations to Stokes parameters, and the Taylor variable ``x_j`` and
the factor ``g_j`` are those of
:mod:`~astroviper.processing_functions.imaging.normalization.taylor_normalization`. So a task
keeps one image for each Taylor term and Stokes parameter, however many channels it has, and
the sums of all tasks can be added.
:func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_residual`
makes the residual image from them.
"""

import copy

import numpy as np

from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
    select_transform_matrix,
)
from astroviper.processing_functions.imaging.normalization.weight_matrix import (
    splines_at_pixels,
)
from astroviper.processing_functions.imaging.residual_update.chi_squared import (
    SUMS_OF_SQUARES,
    valid_samples_in_blocks,
)
from astroviper.processing_functions.imaging.utils import taylor_planes
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.processing_functions.imaging.utils.plane_mapping import (
    get_polarization_map,
)
from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks
from astroviper.utils.data_group_tools import set_data_group_roles_xds

#: The variables of a continuum map task that can be added over the tasks.
TAYLOR_SUMS = ("TAYLOR_SKY_SUM", *SUMS_OF_SQUARES.values())


def make_taylor_sums(img_xds, taylor_normalization_xds, single_precision_image=True):
    """The sums of a continuum map task before its first residual image.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image of any channel, with one time. Only its coordinates and attributes count.
    taylor_normalization_xds : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`.
    single_precision_image : bool, optional
        Type of the images: float32 (default) or float64.

    Returns
    -------
    xarray.Dataset
        Zeros with the names :data:`TAYLOR_SUMS`: ``TAYLOR_SKY_SUM`` ``(time, taylor_term,
        polarization, l, m)`` for the Taylor terms and the Stokes parameters of
        ``taylor_normalization_xds``, and for each of its image channels ``CHI_SQUARED``,
        ``CHI_SQUARED_IMAGING`` and ``N_VALID`` ``(time, image_channel)`` float64, with the
        roles that
        :func:`~astroviper.processing_functions.imaging.residual_update.chi_squared.add_chi_squared`
        gives them in the data group ``"residual"``.
    """
    sums_xds = img_xds.drop_dims(["frequency", "polarization"], errors="ignore")
    sums_xds.attrs = copy.deepcopy(img_xds.attrs) | {"data_groups": {}}
    sums_xds = sums_xds.assign_coords(
        {
            name: taylor_normalization_xds[name].values
            for name in ("taylor_term", "polarization", "image_channel")
        }
    )
    of_image = (
        ("time", "taylor_term", "polarization", "l", "m"),
        np.float32 if single_precision_image else np.float64,
    )
    of_channels = ("time", "image_channel"), np.float64
    for name in TAYLOR_SUMS:
        dims, dtype = of_image if name == "TAYLOR_SKY_SUM" else of_channels
        sums_xds[name] = (dims, np.zeros([sums_xds.sizes[dim] for dim in dims], dtype))
    set_data_group_roles_xds(sums_xds, "residual", SUMS_OF_SQUARES)
    return sums_xds


def add_sum_of_weights(
    ps_xdt, img_xds, ms_data_group_in_name, image_data_group_out_name="residual"
):
    """Write into an image the sum of the imaging weights of its data.

    The normalization that a gridder divides its image by is not this sum: it has the sums
    of the values of its convolution function in it, about 1 or 11 for each sample,
    depending on the function.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}``.
    img_xds : xarray.Dataset
        Image of the correlations, with one time. Changed in place: the data group gets
        ``SUM_OF_WEIGHTS`` ``(time, frequency, polarization)`` float64 in the role
        ``sum_of_weights``, over the samples of
        :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_weight_sums`.
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is imaged.
    image_data_group_out_name : str, optional
    """
    sums = np.zeros((img_xds.sizes["frequency"], img_xds.sizes["polarization"]))
    for ms_xdt in ps_xdt.values():
        data_group = ms_xdt.attrs["data_groups"][ms_data_group_in_name]
        weight_imaging = (
            ms_xdt[data_group["weight_imaging"]]
            .transpose("time", "baseline_id", "frequency", "polarization")
            .values
        )
        plane = np.ix_(
            get_frequency_map(img_xds, ms_xdt), get_polarization_map(img_xds, ms_xdt)
        )
        for times, valid in valid_samples_in_blocks(ms_xdt, ms_data_group_in_name):
            of_planes = np.sum(
                weight_imaging[times], axis=(0, 1), where=valid, dtype=np.float64
            )
            np.add.at(sums, plane, of_planes)
    img_xds["SUM_OF_WEIGHTS"] = (("time", "frequency", "polarization"), sums[None])
    set_data_group_roles_xds(
        img_xds, image_data_group_out_name, {"sum_of_weights": "SUM_OF_WEIGHTS"}
    )


def add_taylor_sky_sums(
    taylor_sums_xds,
    img_xds,
    taylor_normalization_xds,
    image_data_group_name="residual",
    processing_function_threads=1,
    *,
    in_stokes=False,
):
    """Add the residual images of some image channels to the sums over all channels.

    Parameters
    ----------
    taylor_sums_xds : xarray.Dataset
        From :func:`make_taylor_sums`. Changed in place: the values of its variables.
    img_xds : xarray.Dataset
        Images of the correlations, as ``uv_to_image`` of a gridder leaves them, with one
        time and with frequencies that ``taylor_normalization_xds`` has. The data group has
        the roles ``sky``, ``sum_of_weights`` and those of
        :func:`~astroviper.processing_functions.imaging.residual_update.chi_squared.add_chi_squared`.
    taylor_normalization_xds : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`.
    image_data_group_name : str, optional
        Data group of ``img_xds``.
    processing_function_threads : int, optional
        Number of threads, each of which adds another block of rows. A count
        below 1 runs one thread.
    in_stokes : bool, optional
        The images already contain Stokes I, Q, U and V weighted for the
        Taylor sums. Their coordinate still lists the input correlations.

    Raises
    ------
    ValueError
        If ``taylor_normalization_xds`` does not have a frequency of the image, if the
        Stokes parameters are not those of the correlations, or if the image is larger than
        the raster.
    """
    image_channel = channels_of_image(img_xds, taylor_normalization_xds)
    to_stokes, correlations, stokes = select_transform_matrix(
        frozenset(img_xds.polarization.values.tolist()), "stokes"
    )
    sums = taylor_sums_xds.TAYLOR_SKY_SUM.transpose("time", "taylor_term", ...)
    if sums.polarization.values.tolist() != stokes:
        raise ValueError(
            f"TAYLOR_SKY_SUM must have the Stokes parameters {stokes} of the correlations "
            f"{correlations}, got {sums.polarization.values.tolist()}."
        )
    data_group = img_xds.attrs["data_groups"][image_data_group_name]
    planes = ("time", "frequency", "polarization")
    image = img_xds[data_group["sky"]].transpose(*planes, "l", "m")
    if not in_stokes:
        of_correlation = [
            img_xds.polarization.values.tolist().index(label) for label in correlations
        ]
        weight = img_xds[data_group["sum_of_weights"]].transpose(*planes).values
        # To an image that is not divided by its weights, [time, channel, stokes, correlation].
        factor = to_stokes * weight[:, :, None, of_correlation]
        if not np.iscomplexobj(image):
            factor = factor.real
    x = taylor_normalization_xds.TAYLOR_VARIABLE.values[image_channel]
    l_splines, along_m = splines_at_pixels(
        taylor_normalization_xds.CHANNEL_BEAM.isel(image_channel=image_channel),
        img_xds.l.values,
        img_xds.m.values,
        sums.dtype,
    )
    sums, image = sums.values, image.values

    def add(rows):
        splines = l_splines[rows]
        for channel, beam in enumerate(along_m):
            beam = splines @ beam
            for time, parameter in np.ndindex(len(image), len(stokes)):
                if in_stokes:
                    plane = image[time, channel, parameter, rows] * beam
                else:
                    plane = np.zeros_like(beam)
                    for correlation, value in zip(
                        of_correlation, factor[time, channel, parameter], strict=True
                    ):
                        if value != 0:
                            part = image[time, channel, correlation, rows]
                            plane += (value.item() * part).real
                    plane *= beam
                taylor_planes.add_times_powers(
                    sums[time, :, parameter, rows], plane, x[channel]
                )

    for_row_blocks(add, image.shape[-2:], processing_function_threads)
    for role, name in SUMS_OF_SQUARES.items():
        values = img_xds[data_group[role]].transpose("time", "frequency").values
        np.add.at(
            taylor_sums_xds[name].transpose("time", "image_channel").values,
            (slice(None), image_channel),
            values,
        )


def channels_of_image(img_xds, taylor_normalization_xds):
    """The numbers of the channels of an image in the continuum image that they belong to.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image with some of the image channels.
    taylor_normalization_xds : xarray.Dataset
        With the frequencies of all image channels as ``image_channel``.

    Returns
    -------
    numpy.ndarray, [n_frequency] int64

    Raises
    ------
    ValueError
        If a frequency of the image is not one of them.
    """
    frequency = img_xds.frequency.values
    all_channels = taylor_normalization_xds.image_channel.values
    is_channel = frequency[:, None] == all_channels
    if not is_channel.any(axis=1).all():
        raise ValueError(
            f"img_xds must have frequencies of the image channels {all_channels} Hz, got "
            f"{frequency} Hz."
        )
    return is_channel.argmax(axis=1)
