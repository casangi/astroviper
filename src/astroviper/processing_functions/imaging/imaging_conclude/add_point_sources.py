"""The listed point sources of the sky model in the restored images."""

import numpy as np

from astroviper.processing_functions.image_analysis.gaussian_math import (
    gaussian_2d,
    sigma_from_fwhm,
)
from astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north import (
    turn_linear_polarization,
)
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    image_reference_direction,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    has_point_source_list,
    point_sources_in_image,
    point_sources_of_channel,
)
from astroviper.utils.io.planes_without_fit import planes_with_fit

# Half the width of a restored source, in widths (FWHM) of the restoring beam: the beam is
# below 1e-16 of its peak from there on.
_BEAM_REACH = 3.7


def add_point_sources(
    img_xds,
    image_names,
    beams,
    image_data_group_in_name="residual",
    image_data_group_model_name="model",
):
    """Add the listed point sources of the sky model to restored images.

    Each source is the restoring beam at its exact place, with a peak that depends on the
    image: ``S P`` in one that is the sky times the primary beam (``sky_convention``
    ``"flat_noise"``), and ``S`` in one that is the sky itself (``"flat_sky"``). ``S`` is
    the flux density of the list, and ``P`` the primary beam at the place of the source, not
    at the next pixel. This is what the restore of a pixel with this source would give.

    The restore keeps the angle of a source from the axis ``m`` of the image over the whole
    beam. In a finished image Q and U are relative to north, which has another angle from
    this axis at each pixel. There the sources are turned as the images were
    (:func:`~astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north.turn_polarization_to_north`).

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image in Stokes parameters. Changed in place: the restored images. Pixels that are
        NaN, where the primary beam is too weak, stay NaN.
    image_names : sequence of str
        Variables of the restored images. One can be there twice.
    beams : numpy.ndarray, [time, frequency, 3]
        ``[major, minor, pa]`` (rad) of the restoring beam of each channel. The sources of a
        channel without one are left out.
    image_data_group_in_name, image_data_group_model_name : str, optional
        Data groups of the residual image, with the primary beam, and of the sky model.
        Without a list nothing changes, and a source outside of the image is left out.
    """
    if not has_point_source_list(img_xds, image_data_group_model_name):
        return
    dims = ("time", "frequency", "polarization", "l", "m")
    images = [
        (
            img_xds[name].transpose(*dims).values,
            img_xds[name].attrs["sky_convention"] == "flat_noise",
        )
        for name in sorted(set(image_names))
    ]
    residual_name = img_xds.attrs["data_groups"][image_data_group_in_name]["sky"]
    is_finished = "linear_polarization_axis" not in img_xds[residual_name].attrs
    for channel in zip(*np.nonzero(planes_with_fit(beams)), strict=True):
        for rows, columns, source, p in restored_point_sources(
            img_xds,
            channel,
            beams[channel],
            is_finished,
            image_data_group_in_name,
            image_data_group_model_name,
        ):
            for image, is_flat_noise in images:
                image[channel][:, rows, columns] += (
                    p * source if is_flat_noise else source
                )


def restored_point_sources(
    img_xds,
    channel,
    beam,
    is_finished=True,
    image_data_group_in_name="residual",
    image_data_group_model_name="model",
):
    """What the listed point sources of a channel are in its restored image that is the sky
    itself (:func:`add_point_sources`), one after the other.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image in Stokes parameters, with a list and a primary beam. Only these are read.
    channel : tuple of int
        The numbers of its time and of its frequency.
    beam : array_like, [3]
        ``[major, minor, pa]`` (rad) of its restoring beam.
    is_finished : bool, optional
        Whether Q and U of the image are relative to north at each pixel, not to its axis
        ``m``.
    image_data_group_in_name, image_data_group_model_name : str, optional
        Data groups with the primary beam and with the list.

    Yields
    ------
    rows, columns : slice
        The pixels of the source along ``l`` and ``m``.
    source : numpy.ndarray, [n_polarization, n_row, n_column], Jy/beam
        Its brightness there. A source outside of the image is left out.
    primary_beam : float
        At the exact place of the source. The image that is the sky times the primary beam
        has the source times this number.
    """
    sources = point_sources_of_channel(img_xds, channel, image_data_group_model_name)
    in_image = point_sources_in_image(
        sources, img_xds, channel, image_data_group_in_name
    )
    reference_direction, _ = image_reference_direction(img_xds)
    stokes = img_xds.polarization.values.tolist()
    l, m = img_xds.l.values, img_xds.m.values  # noqa: E741
    major, minor, angle = beam
    for place, flux, p in zip(*in_image, strict=True):
        if np.isnan(p):
            continue
        rows, columns = (
            _pixels_near(axis, at, _BEAM_REACH * major)
            for axis, at in zip((l, m), place, strict=True)
        )
        of_beam = gaussian_2d(
            l[rows, None],
            m[None, columns],
            1.0,
            *place,
            *sigma_from_fwhm([major, minor]),
            # From the axis l to the axis m, and the position angle is the other way.
            np.pi / 2.0 - angle,
        )
        source = np.multiply.outer(flux, of_beam)
        if is_finished:
            turn_linear_polarization(
                [source], stokes, l[rows], m[columns], reference_direction
            )
        yield rows, columns, source, p


def _pixels_near(axis, place, distance):
    """The slice of the pixels of an axis that are at most ``distance`` from ``place``."""
    near = np.flatnonzero(np.abs(axis - place) <= distance)
    return slice(near[0], near[-1] + 1) if near.size else slice(0, 0)
