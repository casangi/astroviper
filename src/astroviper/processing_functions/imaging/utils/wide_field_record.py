"""What the user of an image with beam models should know of its image planes.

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
from astroviper.processing_functions.imaging.utils.cycle_control import (
    IMAGING_THRESHOLD,
    IMAGING_ZERO_MASK,
)
from astroviper.processing_functions.imaging.utils.imaging_dict import Key
from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    image_reference_direction,
)

# A residual that is stronger than this times the noise is not noise. Only for Stokes I, whose
# noise is the same everywhere: near the first null of the beams a gridder without a beam makes
# that of Q, U and V many times larger. A polarized source is in Stokes I, too.
_SOURCE_TO_NOISE = 10.0
# The peak of a source moves by at most so many pixels while the others are cleaned.
_SAME_PLACE = 2

# A warning lists at most this many ranges of channels.
_MOST_RANGES = 10

# A channel whose last residual is above this times the smallest one that it had got worse.
_LARGER_RESIDUAL = 2.0
# A warning names at most this many channels.
_MOST_NAMED = 5


def strongest_residuals_below(img_xds, primary_beam_limit):
    """The strongest residual of Stokes I where ``PRIMARY_BEAM`` is below the limit.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The image, with ``SKY_RESIDUAL`` and ``PRIMARY_BEAM``.
    primary_beam_limit : float

    Returns
    -------
    dict
        For the :class:`~astroviper.processing_functions.imaging.utils.imaging_dict.Key` of
        each plane of Stokes I the residual (Jy/beam) and its pixel ``(l, m)``.
    """
    dims = ("time", "polarization", "frequency", "l", "m")
    residual = img_xds.SKY_RESIDUAL.transpose(*dims)
    primary_beam = img_xds.PRIMARY_BEAM.transpose(*dims)
    strongest = {}
    for plane in np.ndindex(residual.shape[:3]):
        if residual.polarization.values[plane[1]] != "I":
            continue
        strongest[Key(*plane)] = _strongest_below(
            residual[plane].values, primary_beam[plane].values, primary_beam_limit
        )
    return strongest


def _strongest_below(residual, beam, limit):
    of_plane = np.where(beam < limit, residual, 0.0)
    pixel = np.unravel_index(np.abs(of_plane).argmax(), of_plane.shape)
    return float(of_plane[pixel]), pixel


def add_wide_field_record(
    imaging_dict,
    img_xds,
    normalization_xds,
    clean_mask,
    cycle_control_params,
    first_residuals,
):
    """Add single values to the convergence record of each image plane.

    - ``n_psf_region``: the number of the regions of a mosaic that have a PSF of their own.
      Only with regions.
    - ``sensitivity``: the noise (Jy/beam) of the residual image that the weights give. It
      is infinite for a plane without a valid sample.
    - ``clean_mask_pixels_left_out``: the number of pixels of ``clean_mask`` that are not
      cleaned, because the beams are too weak there. Only with a clean mask.
    - ``uncleaned_residual`` (Jy/beam), ``uncleaned_ra`` and ``uncleaned_dec`` (rad), and
      ``uncleaned_primary_beam``: the strongest residual of a plane of Stokes I after the
      last model update, its place and the primary beam there. Only if ``PRIMARY_BEAM`` is
      below ``primary_beam_limit`` there and the residual is above 10 times the noise: this
      is a source that the cycles cannot clean. Not with a clean mask, which says itself what
      is cleaned, and not for a run without model updates.
    - ``uncleaned_is_first_residual`` (bool): ``uncleaned_residual`` is the residual before
      the first model update. This one stands there if it is larger and was the strongest one
      below the limit at the same place then: with each model update false sources in the
      sidelobes of the source take over a larger part of its flux.

    Parameters
    ----------
    imaging_dict : dict
        The convergence record of the planes of ``img_xds``, which ends with the stop test
        after the last residual update. Changed in place.
    img_xds : xarray.Dataset
        The image, with ``SKY_RESIDUAL``, ``PRIMARY_BEAM`` and ``MASK``, and the attribute
        ``measurement_equation``.
    normalization_xds : xarray.Dataset
        From :func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.make_normalization`.
    clean_mask : numpy.ndarray or None
        Bool ``(l, m)`` plane, the clean mask of the user.
    cycle_control_params : dict
        With the defaults.
    first_residuals : dict
        From :func:`strongest_residuals_below`, before the first model update.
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
        if "n_psf_region" in img_xds.attrs["measurement_equation"]:
            fields["n_psf_region"] = img_xds.attrs["measurement_equation"][
                "n_psf_region"
            ]
        plane_xds = img_xds.isel(
            time=key.time, frequency=key.chan, polarization=key.pol
        )
        if clean_mask is not None:
            fields["clean_mask_pixels_left_out"] = int(
                np.count_nonzero(clean_mask) - np.count_nonzero(plane_xds.MASK)
            )
            continue
        in_mask, in_plane = fields["peakres"][-1], fields["peakres_nomask"][-1]
        if can_clean and key in first_residuals and in_plane > in_mask:
            _record_uncleaned_source(
                fields,
                plane_xds.SKY_RESIDUAL,
                plane_xds.PRIMARY_BEAM,
                img_xds,
                first_residuals[key],
                sensitivity,
                cycle_control_params["primary_beam_limit"],
            )


def _record_uncleaned_source(fields, plane, beam, img_xds, first, sensitivity, limit):
    pixel = np.abs(plane).argmax(("l", "m"))
    peak = plane.isel(pixel)
    response = float(beam.isel(pixel))
    residual, is_first = float(peak), False
    first_residual, (i_l, i_m) = first
    distance = max(abs(i_l - int(pixel["l"])), abs(i_m - int(pixel["m"])))
    if distance <= _SAME_PLACE and abs(first_residual) > abs(residual):
        residual, is_first = first_residual, True
    if response < limit and abs(residual) > _SOURCE_TO_NOISE * sensitivity:
        center, _ = image_reference_direction(img_xds)
        ra, dec = inverse_sin_project(center, [peak.l, peak.m])
        fields["uncleaned_residual"] = residual
        fields["uncleaned_is_first_residual"] = is_first
        fields["uncleaned_ra"] = float(ra)
        fields["uncleaned_dec"] = float(dec)
        fields["uncleaned_primary_beam"] = response


def continuum_beam_record(
    img_xds, group_name, normalization, controls, auto_mask, first, final=None
):
    """Check the clean mask and the peak outside it for a continuum image.

    At the first residual update return the largest residual below the limit
    and its place. At the last one write the record into ``final``, the
    statistics of the stop test. The strength of a source is the size of
    its orthonormal terms, as in the stop test.
    """
    from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
        size_of_terms,
    )
    from astroviper.processing_functions.imaging.utils.taylor_planes import plane_zero

    group = img_xds.attrs["data_groups"][group_name]
    limit = controls["primary_beam_limit"]
    beam = plane_zero(img_xds[group["primary_beam"]]).isel(time=0)
    if not auto_mask and "mask" in group:
        if final is not None:
            mask = plane_zero(img_xds[group["mask"]]).isel(time=0)
            for key, fields in final.items():
                selected = mask.isel(polarization=key.pol).values > 0.5
                response = beam.isel(polarization=key.pol).values
                fields["clean_mask_pixels_left_out"] = int(
                    np.count_nonzero(selected & (response < limit))
                )
        return None
    labels = img_xds.polarization.values.tolist()
    if "I" not in labels or controls["max_cycles"] == 0 or controls["max_iter"] == 0:
        return None
    pol = labels.index("I")
    key = Key(0, pol, 0)
    if final is not None:
        fields = final[key]
        if first is None or fields["peakres_nomask"][-1] <= fields["peakres"][-1]:
            return None
    of_i = img_xds[group["sky"]].isel(time=0, polarization=pol)
    size = size_of_terms(of_i.transpose("taylor_term", "l", "m").values)
    response = beam.isel(polarization=pol)
    if final is None:
        return _strongest_below(size, response.values, limit)
    _record_uncleaned_source(
        fields,
        response.copy(data=size),
        response,
        img_xds,
        first,
        float(normalization.LARGEST_ORTHONORMAL_NOISE.max()),
        limit,
    )
    return None


def wide_field_warnings(imaging_dict, primary_beam_limit, frequency):
    """The warnings that the record of :func:`add_wide_field_record` gives reason for.

    Parameters
    ----------
    imaging_dict : dict
        The convergence record of the image planes of a run.
    primary_beam_limit : float
        That of ``cycle_control_params``.
    frequency : numpy.ndarray, [n_channel], Hz
        Of all image channels of the run.

    Returns
    -------
    list of str
        At most one text of each kind: channels that got their best sky model back, windows
        of a mosaic in which the deconvolver diverged, channels that end with a larger
        residual than they had before, channels without a valid sample, pixels of the clean
        mask that are left out, and sources that the cycles cannot clean.
    """
    messages = _divergence_warnings(imaging_dict)
    empty = sorted(
        {
            key.chan
            for key, fields in imaging_dict.items()
            if np.isinf(fields["sensitivity"])
        }
    )
    if empty:
        ranges = [
            f"{start} ({_in_ghz(frequency[start])})"
            if stop == start + 1
            else f"{start} to {stop - 1} ({_in_ghz(*frequency[[start, stop - 1]])})"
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
    return messages + beam_warnings(imaging_dict, primary_beam_limit, empty)


def beam_warnings(imaging_dict, primary_beam_limit, empty=(), *, continuum=False):
    """Warnings of mask pixels and bright sources outside the cleanable area."""
    messages = []
    left_out = {
        key: fields["clean_mask_pixels_left_out"]
        for key, fields in imaging_dict.items()
        if fields.get("clean_mask_pixels_left_out") and key.chan not in empty
    }
    if left_out and continuum:
        messages.append(
            f"{max(left_out.values())} pixels of clean_mask are not cleaned because "
            f"PRIMARY_BEAM is below primary_beam_limit={primary_beam_limit} there."
        )
    elif left_out:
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
        residual = f"{fields['uncleaned_residual']:.3g} Jy/beam in the residual image"
        if fields["uncleaned_is_first_residual"]:
            residual = f"had {residual} before the first model update"
        else:
            residual = (
                f"has {residual} after the last model update (false sources in its "
                "sidelobes can have taken a part of it)"
            )
        advice = (
            "Use a smaller primary_beam_limit, or give the source in sky_components."
        )
        if fields["uncleaned_primary_beam"] < SMALLEST_PRIMARY_BEAM_LIMIT:
            advice = "Give the source in sky_components."
        n_channel = len({key.chan for key in imaging_dict})
        where = f"In {len(uncleaned)} of {n_channel} image channels the"
        channel = f"in image channel {strongest.chan}, "
        if continuum:
            where, channel = "The", ""
        messages.append(
            f"{where} strongest residual of "
            "Stokes I is a source that is not cleaned, because PRIMARY_BEAM is below "
            f"primary_beam_limit={primary_beam_limit} there. Its sidelobes stay in the "
            f"image and can make false sources. The strongest one {residual}, "
            f"{channel}near ra_dec=[{fields['uncleaned_ra']:.8f}, "
            f"{fields['uncleaned_dec']:.8f}] rad, where PRIMARY_BEAM is "
            f"{fields['uncleaned_primary_beam']:.2g}. {advice}"
        )
    return messages


def _in_ghz(*frequency):
    return " to ".join(f"{value / 1e9:.9g}" for value in frequency) + " GHz"


def _divergence_warnings(imaging_dict):
    """At most one text on each of these:

    - the channels that got their best sky model back,
    - the windows of a mosaic in which the deconvolver diverged. This does no harm in a plane
      that comes down to its threshold all the same,
    - the channels that end with a larger residual than they had before. In a run that
      converges the peak can grow from one residual image to the next while the sky model
      gets better, so this text needs a larger chi squared, too.
    """
    n_updates, n_windows, peaks, chi_squared = {}, {}, {}, {}
    for key, fields in sorted(imaging_dict.items()):
        if "n_model_updates_kept" in fields:
            n_updates[key.chan] = fields["n_model_updates_kept"]
        n_diverged = sum(fields.get("n_diverged_windows", []))
        if n_diverged and fields["stop_code"].imaging not in (
            IMAGING_THRESHOLD,
            IMAGING_ZERO_MASK,
        ):
            n_windows[key.chan] = n_windows.get(key.chan, 0) + n_diverged
        # After each residual update, for each polarization.
        peaks.setdefault(key.chan, []).append(
            [*fields.get("start_peakres_nomask", []), fields["peakres_nomask"][-1]]
        )
        chi_squared[key.chan] = fields["chi_squared"]
    messages = []
    if n_updates:
        texts = [f"channel {c} after {n} model updates" for c, n in n_updates.items()]
        messages.append(
            f"{len(texts)} of {len(peaks)} image channels do not have their last sky "
            "model, because the residual visibilities had got larger. They have the best "
            f"one that they had: {_joined(texts)}."
        )
    if n_windows:
        texts = [
            f"{n} window{'s' * (n > 1)} in channel {c}" for c, n in n_windows.items()
        ]
        messages.append(
            "The deconvolver has diverged in windows of the mosaic, in planes that end "
            f"above their threshold: {_joined(texts)}, all model updates together. Only "
            "the components up to the smallest residual of such a window are in the sky "
            "model. With a larger psf_sidelobe_factor or min_psf_fraction a model update "
            "ends before that."
        )
    texts = []
    for channel, of_planes in peaks.items():
        peak = np.abs(of_planes).max(axis=0)
        fits_worse = chi_squared[channel][-1] > min(chi_squared[channel])
        if fits_worse and peak[-1] > _LARGER_RESIDUAL * peak.min():
            texts.append(
                f"channel {channel} with {peak[-1]:.3g} Jy/beam, after {peak.argmin()} "
                f"model updates it was {peak.min():.3g}"
            )
    if texts:
        messages.append(
            f"{len(texts)} of {len(peaks)} image channels end with a largest residual that "
            f"is more than {_LARGER_RESIDUAL:g} times the smallest one that they had: "
            f"{_joined(texts)}. Model updates that clean less deep (a larger "
            "min_psf_fraction), or fewer cycles, can give a better image."
        )
    return messages


def _joined(texts):
    """The first texts, and how many more there are."""
    named = texts[:_MOST_NAMED]
    if len(named) < len(texts):
        named.append(f"and {len(texts) - len(named)} more")
    return "; ".join(named)
