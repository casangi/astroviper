"""What the user of a cube with beam models should know of its image planes.

:func:`add_wide_field_record` writes it into the convergence record of the planes when their
cycles have ended, and :func:`wide_field_warnings` makes of the record of all planes of a run
one warning of each kind.
"""

import numpy as np

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    inverse_sin_project,
)
from astroviper.processing_functions.imaging.config_check.wide_field import (
    SMALLEST_PRIMARY_BEAM_LIMIT,
)
from astroviper.processing_functions.imaging.find_continuum_ultra.numerics import (
    ranges_of_channels,
)
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    image_reference_direction,
)

# A residual that is stronger than this times the noise is not noise.
_SOURCE_TO_NOISE = 10.0

# A warning lists at most this many ranges of channels.
_MOST_RANGES = 10


def add_wide_field_record(
    imaging_dict, img_xds, normalization_xds, clean_mask, cycle_control_params
):
    """Add single values to the convergence record of each image plane.

    - ``sensitivity``: the noise (Jy/beam) of the residual image that the weights give. It
      is infinite for a plane without a valid sample.
    - ``clean_mask_pixels_left_out``: the number of pixels of ``clean_mask`` that are not
      cleaned, because the beams are too weak there. Only with a clean mask.
    - ``uncleaned_residual`` (Jy/beam), ``uncleaned_ra`` and ``uncleaned_dec`` (rad), and
      ``uncleaned_primary_beam``: the strongest residual of the plane, its place and the
      primary beam there. Only if ``PRIMARY_BEAM`` is below ``primary_beam_limit`` there and
      the residual is above 10 times the noise: this is a source that the cycles cannot
      clean. Not with a clean mask, which says itself what is cleaned, and not for a run
      without model updates.

    Parameters
    ----------
    imaging_dict : dict
        The convergence record of the planes of ``img_xds``, which ends with the stop test
        after the last residual update. Changed in place.
    img_xds : xarray.Dataset
        The image, with ``SKY_RESIDUAL``, ``PRIMARY_BEAM`` and ``MASK``.
    normalization_xds : xarray.Dataset
        From :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_normalization`.
    clean_mask : numpy.ndarray or None
        Bool ``(l, m)`` plane, the clean mask of the user.
    cycle_control_params : dict
        With the defaults.
    """
    can_clean = (
        cycle_control_params["max_iter"] != 0
        and cycle_control_params["max_cycles"] != 0
    )
    for key, fields in imaging_dict.items():
        sensitivity = float(
            normalization_xds.SENSITIVITY.isel(frequency=key.chan, polarization=key.pol)
        )
        fields["sensitivity"] = sensitivity
        plane_xds = img_xds.isel(
            time=key.time, frequency=key.chan, polarization=key.pol
        )
        if clean_mask is not None:
            fields["clean_mask_pixels_left_out"] = int(
                np.count_nonzero(clean_mask) - np.count_nonzero(plane_xds.MASK)
            )
            continue
        in_mask, in_plane = fields["peakres"][-1], fields["peakres_nomask"][-1]
        if can_clean and in_plane > max(in_mask, _SOURCE_TO_NOISE * sensitivity):
            peak = plane_xds.isel(np.abs(plane_xds.SKY_RESIDUAL).argmax(("l", "m")))
            if peak.PRIMARY_BEAM < cycle_control_params["primary_beam_limit"]:
                center, _ = image_reference_direction(img_xds)
                ra, dec = inverse_sin_project(center, [peak.l, peak.m])
                fields["stokes"] = str(peak.polarization.values)
                fields["uncleaned_residual"] = float(peak.SKY_RESIDUAL)
                fields["uncleaned_ra"] = float(ra)
                fields["uncleaned_dec"] = float(dec)
                fields["uncleaned_primary_beam"] = float(peak.PRIMARY_BEAM)


def wide_field_warnings(imaging_dict, primary_beam_limit):
    """The warnings that the record of :func:`add_wide_field_record` gives reason for.

    Parameters
    ----------
    imaging_dict : dict
        The convergence record of the image planes of a run.
    primary_beam_limit : float
        That of ``cycle_control_params``.

    Returns
    -------
    list of str
        At most one text of each kind: channels without a valid sample, pixels of the clean
        mask that are left out, and sources that the cycles cannot clean.
    """
    messages = []
    empty = sorted(
        {
            key.chan
            for key, fields in imaging_dict.items()
            if np.isinf(fields["sensitivity"])
        }
    )
    if empty:
        ranges = [
            f"{start}" if stop == start + 1 else f"{start} to {stop - 1}"
            for start, stop in ranges_of_channels(np.array(empty))
        ]
        if len(ranges) > _MOST_RANGES:
            ranges[_MOST_RANGES:] = [f"and {len(ranges) - _MOST_RANGES} more ranges"]
        n_channel = len({key.chan for key in imaging_dict})
        messages.append(
            f"{len(empty)} of {n_channel} image channels have no valid sample and no "
            f"image: {', '.join(ranges)}. With beam_models a sample counts only if none "
            "of its correlations is flagged and each one has a finite visibility and a "
            "positive weight. If only the cross hands are flagged, image I and Q (linear "
            "feeds) or I and V (circular feeds)."
        )
    left_out = {
        key: fields["clean_mask_pixels_left_out"]
        for key, fields in imaging_dict.items()
        if fields.get("clean_mask_pixels_left_out") and key.chan not in empty
    }
    if left_out:
        most = max(left_out, key=left_out.get)
        messages.append(
            f"{left_out[most]} pixels of clean_mask are not cleaned in image channel "
            f"{most.chan}, which has the most of them: PRIMARY_BEAM is below "
            f"{SMALLEST_PRIMARY_BEAM_LIMIT} there."
        )
    uncleaned = {
        key: fields
        for key, fields in imaging_dict.items()
        if "uncleaned_residual" in fields
    }
    if uncleaned:
        strongest = max(
            uncleaned, key=lambda key: abs(uncleaned[key]["uncleaned_residual"])
        )
        fields = uncleaned[strongest]
        messages.append(
            f"In {len(uncleaned)} of {len(imaging_dict)} image planes the strongest "
            "residual is a source that is not cleaned, because PRIMARY_BEAM is below "
            f"primary_beam_limit={primary_beam_limit} there. Its sidelobes stay in the "
            "image and can make false sources. The strongest one has "
            f"{fields['uncleaned_residual']:.3g} Jy/beam in Stokes {fields['stokes']} of "
            f"image channel {strongest.chan}, near ra_dec=[{fields['uncleaned_ra']:.8f}, "
            f"{fields['uncleaned_dec']:.8f}] rad, where PRIMARY_BEAM is "
            f"{fields['uncleaned_primary_beam']:.2g}. Use a smaller primary_beam_limit, or "
            "give the source in sky_components."
        )
    return messages
