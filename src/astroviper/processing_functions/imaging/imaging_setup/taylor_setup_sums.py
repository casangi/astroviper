"""The sums over the channels of a continuum image that its setup makes, and what follows from
them: the point spread functions, the primary beam and the number of useful Taylor terms.

An image channel ``j`` is a group of channels of the data, with the sum of imaging weights
``W_j``, the point spread function ``B_j`` and the Taylor variable ``x_j`` of
:mod:`~astroviper.processing_functions.imaging.normalization.taylor_normalization`. The setup
of a map task adds its image channels to::

    POINT_SPREAD_FUNCTION_SUM[k] = sum_j x_j^k W_j B_j       k = 0 ... 2 n - 2
    CUT_RESPONSE_SUM             = sum_j R_j p_j

``R_j`` is the
:func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.channel_response`
and ``p_j`` the part of it that is left with the ends of the beams
(:func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.cut_primary_beam`),
and to the sums of :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_weight_sums`.
All of them can be added over the tasks. Then the primary beam of the image is that of beams
without ends times ``sum_j R_j p_j / sum_j R_j``. Where the ends take more than a small part of
the response, the Taylor terms are not good, and ``N_TAYLOR_TERMS`` tells it.
"""

import copy

import numpy as np
import toolviper.utils.logger as logger

from astroviper.processing_functions.imaging.config_check.wide_field import (
    warning_of_beam_ends,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    channel_response,
    count_taylor_terms,
    limit_terms_at_beam_ends,
    mean_channel_frequency,
)
from astroviper.processing_functions.imaging.normalization.weight_matrix import (
    cut_primary_beam,
    effective_primary_beam,
    splines_at_pixels,
)
from astroviper.processing_functions.imaging.utils import taylor_planes
from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks
from astroviper.utils.data_group_tools import set_data_group_roles_xds

#: The variables of ``make_weight_sums``.
WEIGHT_SUMS = (
    "WEIGHT_MATRIX_SUM",
    "NOISE_MATRIX_SUM",
    "SUM_OF_WEIGHTS",
    "FREQUENCY_SUM",
)
#: The variables of the setup of a map task that can be added over the tasks.
TAYLOR_SETUP_SUMS = ("POINT_SPREAD_FUNCTION_SUM", "CUT_RESPONSE_SUM", *WEIGHT_SUMS)


def make_taylor_setup_sums(
    weight_sums_xds,
    img_xds,
    image_frequencies,
    n_taylor_terms,
    reference_frequency,
    single_precision_image=True,
    n_power=0,
    applies_beam=False,
    taylor_variable=taylor_planes.WIDE_FIELD_TAYLOR_VARIABLE,
    n_psf_taylor_order=None,
):
    """The sums of the setup of a continuum map task before its first image channel.

    Parameters
    ----------
    weight_sums_xds : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_weight_sums`,
        for any image channel. Only its coordinates count.
    img_xds : xarray.Dataset
        Image of any channel, with one time. Only its coordinates and attributes count.
    image_frequencies : array_like, [n_channel], Hz
        All image channels of the continuum image, not only those of the task.
    n_taylor_terms : int
    reference_frequency : float, Hz
    single_precision_image : bool, optional
        Type of the images: float32 (default) or float64.
    n_power : int, optional
        The constant ``n_power`` of the gridder. The sums do not depend on it, but the
        normalization that is made of them does.
    applies_beam : bool, optional
        The constant ``applies_beam`` of the gridder: True if it multiplies the images by
        the beams.
    taylor_variable : {"frequency", "log_frequency"}, optional
        See
        :func:`~astroviper.processing_functions.imaging.utils.taylor_planes.taylor_variable`.
    n_psf_taylor_order : int or None, optional
        Orders of the point spread function. ``None``: the ``2 n_taylor_terms - 1`` of a model
        update with one set of them for the whole image. One that has the functions of each
        region needs only the first, for the clean beam and the automatic mask.

    Returns
    -------
    xarray.Dataset
        Zeros with the names :data:`TAYLOR_SETUP_SUMS`: ``POINT_SPREAD_FUNCTION_SUM``
        ``(time, psf_taylor_order, l, m)``, ``CUT_RESPONSE_SUM`` ``(time, l, m)`` and the
        variables of ``weight_sums_xds``, with all image channels as ``frequency``. The
        attribute ``taylor_terms`` has the ``reference_frequency``, the
        ``n_taylor_terms``, the ``n_power``, the ``applies_beam`` and the
        ``taylor_variable`` of the call, for
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`.
        Only sums with the same ones can be added. The attribute ``beam_ends`` has the
        radius, in rad at 1 GHz, of each beam model that ends, by its number.
    """
    if n_psf_taylor_order is None:
        n_psf_taylor_order = 2 * n_taylor_terms - 1
    sums_xds = img_xds.drop_dims(["frequency", "polarization"], errors="ignore")
    # Both have the same time, but only that of the image has its attributes.
    sums_xds = sums_xds.assign_coords(
        weight_sums_xds.drop_dims("frequency").drop_vars("time").coords
    ).assign_coords(
        frequency=np.asarray(image_frequencies, dtype=np.float64),
        psf_taylor_order=np.arange(n_psf_taylor_order),
    )
    sums_xds.attrs = copy.deepcopy(img_xds.attrs) | {
        "data_groups": {},
        "beam_ends": {},
        "taylor_terms": {
            "reference_frequency": reference_frequency,
            "n_taylor_terms": n_taylor_terms,
            "n_power": n_power,
            "applies_beam": applies_beam,
            "taylor_variable": taylor_variable,
        },
    }
    float_dtype = np.float32 if single_precision_image else np.float64
    for name, dims, dtype in (
        (
            "POINT_SPREAD_FUNCTION_SUM",
            ("time", "psf_taylor_order", "l", "m"),
            float_dtype,
        ),
        ("CUT_RESPONSE_SUM", ("time", "l", "m"), float_dtype),
        *(
            (name, weight_sums_xds[name].dims, weight_sums_xds[name].dtype)
            for name in WEIGHT_SUMS
        ),
    ):
        sums_xds[name] = (dims, np.zeros([sums_xds.sizes[dim] for dim in dims], dtype))
    return sums_xds


def add_taylor_setup_sums(
    taylor_setup_sums_xds,
    weight_sums_xds,
    ps_xdt,
    img_xds,
    antenna_responses,
    ms_data_group_in_name,
    image_data_group_name="residual",
    processing_function_threads=1,
    beam_of_gridder=None,
):
    """Add an image channel to the sums of the setup.

    Parameters
    ----------
    taylor_setup_sums_xds : xarray.Dataset
        From :func:`make_taylor_setup_sums`. Changed in place: the values of its variables.
    weight_sums_xds : xarray.Dataset
        From
        :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_weight_sums`
        for the image channel of ``img_xds``, on the raster of the whole band. A channel
        without data adds nothing.
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with all data of this image channel.
    img_xds : xarray.Dataset
        Image with one time and one frequency. The data group has the role
        ``point_spread_function``, equal in all polarization planes.
    antenna_responses : dict
        From
        :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_antenna_responses`.
    ms_data_group_in_name : str
        Data group of the Measurement Sets that is imaged.
    image_data_group_name : str, optional
        Data group of ``img_xds``.
    processing_function_threads : int, optional
    beam_of_gridder : dict, optional
        For a gridder that applies a beam: this beam, as
        :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_gridder_tables`
        returns it and ``weight_sums_xds`` has it.

    Raises
    ------
    ValueError
        If the sums do not have the frequency of the image, or another raster.
    """
    channel = np.flatnonzero(
        taylor_setup_sums_xds.frequency.values == img_xds.frequency.item()
    )
    if channel.size != 1 or not all(
        np.array_equal(weight_sums_xds[axis], taylor_setup_sums_xds[axis])
        for axis in ("l_raster", "m_raster")
    ):
        raise ValueError(
            "The sums of the setup must have the image channel and the raster of "
            f"weight_sums_xds, {img_xds.frequency.item()} Hz and "
            f"{dict(weight_sums_xds.sizes)}, got "
            f"{taylor_setup_sums_xds.frequency.values} Hz and "
            f"{dict(taylor_setup_sums_xds.sizes)}."
        )
    if not weight_sums_xds.SUM_OF_WEIGHTS.values.any():
        return
    for name in WEIGHT_SUMS:
        sums = taylor_setup_sums_xds[name].transpose("frequency", ...).values
        sums[channel] += weight_sums_xds[name].transpose("frequency", ...).values

    # How the channel sees the sky, up to the ends of the beams.
    terms = taylor_setup_sums_xds.attrs["taylor_terms"]
    response = _at_pixels(
        channel_response(weight_sums_xds, terms["applies_beam"]), img_xds
    )
    cut_primary_beam(
        response,
        ps_xdt,
        img_xds,
        antenna_responses,
        ms_data_group_in_name,
        processing_function_threads,
        **(beam_of_gridder or {}),
    )
    taylor_setup_sums_xds.CUT_RESPONSE_SUM.values[0] += response[0]
    # All tasks have the same list of beam models.
    for antenna_response in antenna_responses.values():
        for number, model in enumerate(antenna_response["beam_models"]):
            if np.isfinite(model["max_rad_1GHz"]):
                end = float(model["max_rad_1GHz"])
                taylor_setup_sums_xds.attrs["beam_ends"][str(number)] = end

    x = taylor_planes.taylor_variable(
        mean_channel_frequency(weight_sums_xds),
        terms["reference_frequency"],
        terms["taylor_variable"],
    ).item()
    # All correlations have the same imaging weights.
    weight = weight_sums_xds.SUM_OF_WEIGHTS.values[0, 0, 0].item()
    point_spread_function = img_xds.attrs["data_groups"][image_data_group_name][
        "point_spread_function"
    ]
    planes = ("time", "frequency", "polarization", "l", "m")
    image = img_xds[point_spread_function].transpose(*planes).values[0, 0, 0]
    sums = taylor_setup_sums_xds.POINT_SPREAD_FUNCTION_SUM.values[0]

    def add(rows):
        taylor_planes.add_times_powers(sums[:, rows], weight * image[rows], x)

    for_row_blocks(add, image.shape, processing_function_threads)


def make_taylor_setup_images(
    img_xds,
    taylor_normalization_xds,
    primary_beam_limit,
    image_data_group_name="residual",
    processing_function_threads=1,
):
    """Make the images that the imaging cycles do not change, from the sums over all channels.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The sums :data:`TAYLOR_SETUP_SUMS` of all map tasks. Changed in place: they are
        deleted, and the data group gets three images. Each of them is one array for all
        Stokes parameters, which can only be read:

        - ``POINT_SPREAD_FUNCTION`` ``(time, psf_taylor_order, polarization, l, m)``,
        - ``PRIMARY_BEAM`` ``(time, frequency, polarization, l, m)`` at the reference
          frequency, up to the ends of the beams,
        - ``N_TAYLOR_TERMS`` ``(time, polarization, l, m)`` uint8, from
          :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.count_taylor_terms`
          and, for the ends of the beams,
          :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.limit_terms_at_beam_ends`.
    taylor_normalization_xds : xarray.Dataset
        Made of the same sums by
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`.
    primary_beam_limit : float
        ``N_TAYLOR_TERMS`` is 0 where the primary beam is smaller.
    image_data_group_name : str, optional
    processing_function_threads : int, optional

    Returns
    -------
    list of str
        Warnings for the record of the image, which are also logged: that
        ``N_TAYLOR_TERMS`` is smaller because beam models end.

    Raises
    ------
    ValueError
        If a correlation has no weight in the whole band.
    """
    weight = taylor_normalization_xds.SUM_OF_WEIGHTS.values
    if not np.all(weight > 0):
        raise ValueError(
            "Each correlation must have data in the band, got the sums of weights "
            f"{weight.tolist()} of {taylor_normalization_xds.correlation.values.tolist()}."
        )
    weight_sums_xds = img_xds[list(WEIGHT_SUMS)]
    response = channel_response(
        weight_sums_xds, img_xds.attrs["taylor_terms"]["applies_beam"]
    )
    (response,) = _at_pixels(response.sum("image_channel").expand_dims("time"), img_xds)
    part = np.zeros_like(response)
    np.divide(
        img_xds.CUT_RESPONSE_SUM.values[0], response, out=part, where=response > 0
    )
    point_spread_function = img_xds.POINT_SPREAD_FUNCTION_SUM.values
    point_spread_function /= weight[0, 0].item()

    # Only the images and what belongs to them stay.
    sums = (*TAYLOR_SETUP_SUMS, "raster_step", "n_margin_nodes")
    others = set(weight_sums_xds.dims) - {"time"}
    for name in [
        name
        for name, variable in img_xds.variables.items()
        if name in sums or others & set(variable.dims)
    ]:
        del img_xds[name]
    for name in ("frequency", "polarization"):
        img_xds.coords[name] = taylor_normalization_xds[name].values
    primary_beam = effective_primary_beam(taylor_normalization_xds, img_xds)
    # Beside a null of the beams the splines can swing.
    primary_beam *= np.clip(part, 0.0, 1.0, out=part)
    n_terms = count_taylor_terms(
        taylor_normalization_xds,
        img_xds,
        primary_beam[0],
        primary_beam_limit,
        processing_function_threads,
    )
    n_pixel = limit_terms_at_beam_ends(
        n_terms, part, taylor_normalization_xds.sizes["taylor_term"]
    )
    roles = {}
    for name, dims, image, attrs in (
        (
            "POINT_SPREAD_FUNCTION",
            ("time", "psf_taylor_order"),
            point_spread_function,
            {},
        ),
        ("PRIMARY_BEAM", ("time", "frequency"), primary_beam[None], _PRIMARY_BEAM),
        ("N_TAYLOR_TERMS", ("time",), n_terms[None], {}),
    ):
        n_polarization = img_xds.sizes["polarization"]
        image = np.broadcast_to(
            image[..., None, :, :],
            (*image.shape[:-2], n_polarization, *image.shape[-2:]),
        )
        img_xds[name] = ((*dims, "polarization", "l", "m"), image, attrs)
        roles[name.lower()] = name
    set_data_group_roles_xds(img_xds, image_data_group_name, roles)
    ends = img_xds.attrs.pop("beam_ends", {})
    if n_pixel == 0:
        return []
    warning = warning_of_beam_ends(
        n_pixel, ends, taylor_normalization_xds.MEAN_FREQUENCY.values.max()
    )
    logger.warning(warning)
    return [warning]


# As a cube with beam models describes its primary beam.
_PRIMARY_BEAM = {"type": "primary_beam", "method": "weight_matrix"}


def _at_pixels(on_raster, img_xds):
    """Splines through the nodes of a raster at the pixels, ``[..., n_l, n_m]`` float32."""
    l_splines, along_m = splines_at_pixels(
        on_raster, img_xds.l.values, img_xds.m.values, np.float32
    )
    return np.stack([l_splines @ values for values in along_m])
