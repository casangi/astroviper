"""What a report says about the effects of measured data: the rows of its table "Corrections".

The effects are those of :mod:`~astroviper.processing_functions.visibility_prediction.data_effects`.
:func:`data_effect_rows` tells for each one whether the prediction has it, and how much it changes
the image of a source if it does not, from a few numbers of the observation.
"""

import numpy as np
from scipy.constants import speed_of_light as SPEED_OF_LIGHT
from scipy.special import erf

from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    EARTH_ROTATION_RATE,
)
from astroviper.processing_functions.visibility_prediction.data_effects import (
    DATA_EFFECTS,
    resolve_data_effects,
)

# The effects in words.
_NAMES = {
    "aberration": "Motion of the Earth (aberration)",
    "channel_width": "Mean over a channel",
    "hanning_smoothing": "Smoothing of the channels (Hanning)",
    "integration_time": "Mean over an integration",
    "beam_motion": "Motion of the antennas in an integration",
}
# The velocity of the Earth, over that of light.
_ABERRATION = 1e-4
# Mean square of the baselines along one direction, over the square of the longest one.
_MEAN_SQUARE = 1.0 / 12.0


def data_effect_rows(
    data_effects,
    frequency,
    channel_width,
    integration_time,
    longest_baseline,
    distance,
    beam_width,
    pointing_motion,
):
    """One row for each effect that measured data can have.

    Parameters
    ----------
    data_effects : list of str or None
        The effects that the prediction has, as the attribute ``measurement_equation`` of the
        image names them.
    frequency : float, Hz
    channel_width : float, Hz, or None
        That of the channels whose means the visibilities are, or which were smoothed. ``None``
        if it is not known, as for ``integration_time`` and ``pointing_motion``.
    integration_time : float, s, or None
    longest_baseline : float, m, or None
        Of the data, as the source sees it. ``None`` if the data are not there any more: then
        the rows tell the states alone, and ``distance`` and ``beam_width`` do not count.
    distance : float, rad
        Distance of a source from the phase centre, for which the rows tell the sizes. For one
        field this is the reach of the beams in the image. In a mosaic it is 0.42 of
        ``beam_width``, the rms distance of a source from the pointings, with the squares of
        their beams as the weight.
    beam_width : float, rad
        Width of the beam of an antenna at half power.
    pointing_motion : float, rad, or None
        How far the antennas move over the sky in an integration.

    Returns
    -------
    list of dict
        In the order of
        :data:`~astroviper.processing_functions.visibility_prediction.data_effects.DATA_EFFECTS`:

        - ``name``: the effect, in words,
        - ``state``: ``"corrected"``, ``"not corrected"``, or ``"does not apply"`` for the mean
          over a channel if the smoothing of the channels is corrected, and the reverse,
        - ``flux_error``: how much the effect changes the flux density of the source if it is not
          corrected,
        - ``residual``: how much of the source it leaves at most in the residual image. Both are
          parts of the flux density, or ``None`` if they are not known or the effect does not
          apply.
        - ``text``: what happens, with these numbers, or why the effect does not apply; empty if
          the data are not known.

    Notes
    -----
    ``flux_error`` is right to a factor of two or three. The source is at the distance ``r``, and
    the longest baseline ``L`` gives it the phase ``x = L r frequency / c`` (turns). In the
    direction of the source the baselines have a Gaussian distribution with the mean square
    ``L^2 / 12``, as in the configurations of the VLA. In arrays with a dense core this is up to
    three times smaller, and so are the effects.

    - Aberration: the array sees the source up to ``1e-4 r`` from its place, which gives phase
      errors of ``p = 2 pi 1e-4 x / sqrt(12)`` rad (rms). In the image of epochs with opposite
      velocities the source loses ``1 - exp(-p^2 / 2)``. A source of the model at the right place
      leaves ``p exp(-1/2)`` in the image of one epoch, and in a mosaic of several epochs a tenth
      to a third of this.
    - Mean over the channel, in which the phase on the longest baseline changes by
      ``y = x channel_width / frequency`` turns: this baseline loses ``1 - sinc(y)``, and the
      source ``1 - sqrt(pi) erf(q / 2) / q`` with ``q = pi y / sqrt(6)``, which is
      ``pi^2 y^2 / 72`` for a small ``y``. The loss grows with the baseline, and so ``2 / e`` of it
      stays when the source is cleaned.
    - Smoothing of the channels, with the same ``y``: the longest baseline loses
      ``sin^2(pi y)``, from ``y = 1/2`` on all, and the source
      ``(1 - exp(-pi^2 y^2 / 6)) / 2``, six times as much as in the mean for a small ``y``. That
      nothing is left on baselines with more than half a turn adds 4 % to this at ``y = 1``, and
      70 % at ``y = 5``.
    - Mean over the integration ``T``: the same with ``y = x W T``, ``W`` the rate of the Earth.
      This is for the direction in which the source moves fastest through the fringes.
    - Motion of the antennas by ``d``: the mean of a Gaussian beam of the width ``b`` over this
      way. It changes the power by ``a / 24 (d / b)^2`` times 1 or ``a (r / b)^2 - 1``, whichever
      is larger, with ``a = 8 ln 2``. The image of a source has all of it. Only what differs
      between the pointings stays in the residual image, mostly less than a fifth.
    """
    corrected = resolve_data_effects(data_effects)
    sizes = dict.fromkeys(DATA_EFFECTS, ("", (None, None)))
    if longest_baseline is not None:
        sizes = _sizes_of_effects(
            frequency,
            channel_width,
            integration_time,
            longest_baseline,
            distance,
            beam_width,
            pointing_motion,
        )
    only_for = {
        "channel_width": " This is only for channels that are means over their width. Those of "
        "the VLA and of ALMA that nobody averaged, also not the correlator, have no such loss, "
        "or that of smoothed channels.",
        "hanning_smoothing": " This is only for channels that were smoothed, as those of the VLA "
        "in its pipeline, and not averaged after it.",
    }
    # A correction of one of these two is for channels that do not have the other one.
    does_not_apply = {}
    if "hanning_smoothing" in corrected:
        does_not_apply["channel_width"] = (
            "The prediction is for smoothed channels, which are not means over their width."
        )
    if "channel_width" in corrected:
        does_not_apply["hanning_smoothing"] = (
            "The prediction is for channels that are means over their width, not for smoothed ones."
        )
    rows = []
    for effect in DATA_EFFECTS:
        text, (flux_error, residual) = sizes[effect]
        is_corrected = effect in corrected
        state = "corrected" if is_corrected else "not corrected"
        if flux_error:
            would, leave = (
                ("Without the correction it would change", "leave")
                if is_corrected
                else ("It changes", "leaves")
            )
            text += (
                f" {would} the flux density of this source by about {_part(flux_error)} and "
                f"{leave} up to {_part(residual)} of it in the residual image."
            )
        if text:
            text += only_for.get(effect, "")
        if effect in does_not_apply:
            state, text = "does not apply", does_not_apply[effect]
            flux_error = residual = None
        rows.append(
            {
                "name": _NAMES[effect],
                "state": state,
                "flux_error": flux_error,
                "residual": residual,
                "text": text,
            }
        )
    return rows


def _sizes_of_effects(
    frequency,
    channel_width,
    integration_time,
    longest_baseline,
    distance,
    beam_width,
    pointing_motion,
):
    """What each effect does with the arguments of :func:`data_effect_rows`, ``{effect: (text,
    (flux_error, residual))}``."""
    turns = longest_baseline * distance * frequency / SPEED_OF_LIGHT
    place = f"a source {_angle(distance)} from the phase centre"

    phase_error = 2.0 * np.pi * _ABERRATION * turns * np.sqrt(_MEAN_SQUARE)
    in_channel = in_time = of_beam = None
    if channel_width is not None:
        in_channel = turns * channel_width / frequency
    if integration_time is not None:
        in_time = turns * EARTH_ROTATION_RATE * integration_time
    if pointing_motion is not None:
        curvature = 8.0 * np.log(2.0)
        of_beam = curvature / 24.0 * (pointing_motion / beam_width) ** 2
        of_beam *= max(1.0, curvature * (distance / beam_width) ** 2 - 1.0)
        of_beam = min(of_beam, 1.0)

    return {
        "aberration": (
            f"The array sees {place} up to {_angle(_ABERRATION * distance)} from its place, "
            "and each epoch sees it at another one.",
            (-np.expm1(-0.5 * phase_error**2), min(phase_error * np.exp(-0.5), 1.0)),
        ),
        "channel_width": (
            "The width of the channels is not known."
            if in_channel is None
            else f"The mean over {_with_unit(channel_width, 'Hz')} takes "
            f"{_taken(1.0 - np.sinc(min(in_channel, 1.0)))} of {place} on the longest baseline "
            f"({_with_unit(longest_baseline, 'm')}).",
            _loss(in_channel),
        ),
        "hanning_smoothing": (
            "The width of the channels is not known."
            if in_channel is None
            else f"A visibility has a quarter of that of each neighbouring channel, "
            f"{_with_unit(channel_width, 'Hz')} away. This takes "
            f"{_taken(np.sin(np.pi * min(in_channel, 0.5)) ** 2)} of "
            f"{place} on the longest baseline ({_with_unit(longest_baseline, 'm')}).",
            _loss(in_channel, smoothed=True),
        ),
        "integration_time": (
            "The length of the integrations is not known."
            if in_time is None
            else f"In {integration_time:.3g} s the Earth turns the baselines. This takes up to "
            f"{_taken(1.0 - np.sinc(min(in_time, 1.0)))} of {place} on the longest one "
            f"({_with_unit(longest_baseline, 'm')}).",
            _loss(in_time),
        ),
        "beam_motion": (
            "The motion of the antennas is not known."
            if of_beam is None
            else "The antennas do not move over the sky."
            if of_beam == 0.0
            else f"The antennas move by {_angle(pointing_motion)} over the sky in an "
            f"integration, and {place} through their beams.",
            (of_beam, of_beam),
        ),
    }


def _loss(turns, smoothed=False):
    """The part of a source that is lost, and what of it stays in the residual image, for the
    change of the phase on the longest baseline over which the visibilities are means, or from
    one of the ``smoothed`` channels to the next."""
    if turns is None:
        return None, None
    q = np.sqrt(2.0 * _MEAN_SQUARE) * np.pi * turns
    if smoothed:
        loss = -0.5 * np.expm1(-(q**2))
    else:
        loss = 1.0 - np.sqrt(np.pi) * erf(0.5 * q) / q if q > 0.0 else 0.0
    return loss, 2.0 / np.e * loss


def _angle(value):
    """An angle (rad) in arcmin, or below one of them in arcsec."""
    arcmin = np.degrees(value) * 60.0
    return f"{arcmin:.3g} arcmin" if arcmin >= 1.0 else f"{60.0 * arcmin:.2g} arcsec"


def _with_unit(value, unit):
    """A value with the prefix that suits it."""
    for factor, prefix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if value >= factor:
            return f"{value / factor:.3g} {prefix}{unit}"
    return f"{value:.3g} {unit}"


def _taken(value):
    """The part of a source that is lost: all of it, or a number with one digit."""
    return "all" if value >= 0.95 else _part(value)


def _part(value):
    """A part of 1 with one digit, as 3e-4."""
    if value == 0.0 or value >= 0.095:
        return f"{value:.1g}"
    digit, exponent = f"{value:.0e}".split("e")
    return f"{digit}e{int(exponent)}"
