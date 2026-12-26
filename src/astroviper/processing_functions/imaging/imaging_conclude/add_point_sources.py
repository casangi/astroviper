"""The listed point sources of the sky model in the restored images."""

import numpy as np

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    sin_project,
)
from astroviper.processing_functions.image_analysis.gaussian_math import (
    gaussian_2d,
    sigma_from_fwhm,
)
from astroviper.processing_functions.image_analysis.image_values_at import (
    image_values_at,
)
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    STOKES,
    image_reference_direction,
    stokes_labels,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    point_sources_of_channel,
    turn_point_source_flux,
)
from astroviper.utils.io.planes_without_fit import planes_with_fit

# Half the width of a restored source, in widths (FWHM) of the restoring beam: the beam is
# below 1e-16 of its peak from there on.
_BEAM_REACH = 3.7


def add_point_sources(
    img_xds,
    restoring_beam=None,
    image_data_group_name="restored",
    image_data_group_model_name="model",
):
    """Add the listed point sources of the sky model to the restored images.

    Each source is the restoring beam at its exact place, with a peak that depends on the
    image: ``S P`` in one that is the sky times the primary beam (``sky_convention``
    ``"flat_noise"``), and ``S`` in one that is the sky itself (``"flat_sky"``). ``S`` is
    the flux density of the list, and ``P`` the primary beam at the place of the source, not
    at the next pixel. This is what the restore of a pixel with this source would give.

    To be called after the restore and before the images are turned to north
    (:func:`~astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north.turn_polarization_to_north`):
    the restore, too, keeps the angle of a source from the axis ``m`` over the whole beam.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image in Stokes parameters, with Q and U relative to its axis ``m``. Changed in
        place: the restored images. Pixels that are NaN, where the primary beam is too
        weak, stay NaN.
    restoring_beam : list of float, optional
        The target ``[major, minor, pa]`` (rad) of the restore, if it had one. Without a
        target a channel whose PSF has no fit has no clean beam, and its sources are left
        out.
    image_data_group_name : str, optional
        Data group of the restored images, the roles ``sky`` and
        ``sky_primary_beam_corrected``, of the primary beam, of the beams of the restore,
        ``beam_fit_params_sky``, and of the fits of the PSF,
        ``beam_fit_params_point_spread_function``.
    image_data_group_model_name : str, optional
        Data group of the sky model. Without a list nothing changes, and a source outside of
        the image is left out.
    """
    restored_group = img_xds.attrs["data_groups"][image_data_group_name]
    dims = ("time", "frequency", "polarization", "l", "m")
    # One image can have both roles.
    names = {
        restored_group[role]
        for role in ("sky", "sky_primary_beam_corrected")
        if role in restored_group
    }
    images = [
        (
            img_xds[name].transpose(*dims).values,
            img_xds[name].attrs["sky_convention"] == "flat_noise",
        )
        for name in sorted(names)
    ]
    beams, fits = (
        img_xds[restored_group[role]]
        .transpose("time", "frequency", "polarization", ...)
        .values
        for role in ("beam_fit_params_sky", "beam_fit_params_point_spread_function")
    )
    has_model = planes_with_fit(beams if restoring_beam is not None else fits)
    # The primary beam is the same in all polarization planes.
    primary_beam = img_xds[restored_group["primary_beam"]].isel(polarization=0)
    primary_beam = primary_beam.transpose("time", "frequency", "l", "m").values
    l, m = img_xds.l.values, img_xds.m.values  # noqa: E741
    planes = [
        STOKES.index(label) for label in stokes_labels(img_xds.polarization.values)
    ]
    center, _ = image_reference_direction(img_xds)
    for channel in np.ndindex(beams.shape[:2]):
        sources = point_sources_of_channel(
            img_xds, channel, image_data_group_model_name
        )
        places = sin_project(center, sources.ra_dec)
        beam_of_sources = image_values_at(primary_beam[channel], l, m, places)
        fluxes = turn_point_source_flux(sources, center, to_north=False)[:, planes]
        for place, flux, p in zip(places, fluxes, beam_of_sources, strict=True):
            if np.isnan(p):
                continue
            for polarization in np.flatnonzero(has_model[channel]):
                major, minor, angle = beams[channel][polarization]
                rows, columns = (
                    _pixels_near(axis, at, _BEAM_REACH * major)
                    for axis, at in zip((l, m), place, strict=True)
                )
                source = gaussian_2d(
                    l[rows, None],
                    m[None, columns],
                    flux[polarization],
                    *place,
                    *sigma_from_fwhm([major, minor]),
                    # From the axis l to the axis m, and the position angle is the other way.
                    np.pi / 2.0 - angle,
                )
                for image, is_flat_noise in images:
                    image[channel][polarization, rows, columns] += (
                        p * source if is_flat_noise else source
                    )


def _pixels_near(axis, place, distance):
    """The slice of the pixels of an axis that are at most ``distance`` from ``place``."""
    near = np.flatnonzero(np.abs(axis - place) <= distance)
    return slice(near[0], near[-1] + 1) if near.size else slice(0, 0)
