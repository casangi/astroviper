"""The effects of measured data that a prediction of visibilities can have.

The parameter ``data_effects`` of the imagers and of the simulator names them:

* ``"aberration"``: the array moves with the Earth and sees the distances of the sources from
  the phase centre up to 1e-4 longer or shorter;
* ``"channel_width"``: a visibility is the mean over its channel, as in averaged channels;
* ``"hanning_smoothing"``: it has 1/4, 1/2 and 1/4 of three neighbouring channels, as in data
  of the VLA after its pipeline;
* ``"integration_time"``: it is the mean over its integration, in which the Earth turns;
* ``"beam_motion"``: the antennas move over the sky within an integration.

:func:`check_data_effects` checks before a run whether the data have what they need.
:func:`add_data_effects` puts it into the ``observation_geometry_xds`` of the Measurement Sets
before the first prediction, and :func:`measurement_effects` gives it to
:func:`~astroviper.processing_functions.visibility_prediction.antenna_response.make_antenna_response`.
The equations are in
:mod:`~astroviper.processing_functions.visibility_prediction.point_source_visibilities`.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    calculate_earth_rotation,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    sky_frames,
)
from astroviper.processing_functions.coordinates.observation_geometry import (
    add_array_motion,
    baseline_antennas,
    calculate_pointing_motion,
    check_frequency_observer,
    effective_integration_times,
    interval_width,
    scale_uvw_by_aberration,
)

# The names, each with the variable of the geometry that tells whether it has the effect.
_VARIABLE_OF_EFFECT = {
    "aberration": "ARRAY_VELOCITY",
    "channel_width": "CHANNEL_WIDTH",
    "hanning_smoothing": "HANNING_SMOOTHING",
    "integration_time": "UVW_ROTATION",
    "beam_motion": "POINTING_MOTION",
}
DATA_EFFECTS = tuple(_VARIABLE_OF_EFFECT)
# Those that depend on the width of the channels. Data can have one of them.
_OF_THE_CHANNELS = ("channel_width", "hanning_smoothing")
# Those that depend on the length of each integration.
_IN_AN_INTEGRATION = ("integration_time", "beam_motion")


def needs_integration_times(data_effects):
    """Whether an effect depends on the length of each integration, so that a Measurement Set
    needs its ``EFFECTIVE_INTEGRATION_TIME``, if it has this variable.

    Parameters
    ----------
    data_effects : list of str or None
        As for :func:`resolve_data_effects`.

    Returns
    -------
    bool
    """
    return any(name in _IN_AN_INTEGRATION for name in data_effects or ())


def resolve_data_effects(data_effects):
    """The names in ``data_effects``, in the order of :data:`DATA_EFFECTS`.

    Parameters
    ----------
    data_effects : list of str or None
        ``None`` for no effect.

    Returns
    -------
    list of str
        A new list, with each name once.

    Raises
    ------
    TypeError
        If ``data_effects`` is not a list.
    ValueError
        For an unknown name, and for channels that are averaged and smoothed.
    """
    if data_effects is None:
        return []
    if not isinstance(data_effects, list):
        raise TypeError(
            f"data_effects must be a list of names or None, got {data_effects!r}."
        )
    unknown = [name for name in data_effects if name not in DATA_EFFECTS]
    if unknown:
        raise ValueError(
            f"data_effects has the unknown names {unknown}; allowed are "
            f"{list(DATA_EFFECTS)}."
        )
    if all(name in data_effects for name in _OF_THE_CHANNELS):
        raise ValueError(
            "data_effects can have 'channel_width' or 'hanning_smoothing', not both. Channels "
            "that were smoothed and then averaged need the width before the average, which the "
            "data do not tell. 'channel_width' alone has 44 % of their whole loss after an "
            "average of 2 channels, 76 % after one of 4 and 93 % after one of 8."
        )
    return [name for name in DATA_EFFECTS if name in data_effects]


def add_data_effects(ps_xdt, ms_data_group_in_name, data_effects):
    """Give Measurement Sets what the prediction needs for the effects.

    Call it once, after
    :func:`~astroviper.processing_functions.coordinates.observation_geometry.add_observation_geometry`
    and before any integration is left out or any baseline is read.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}`` with an ``observation_geometry_xds``, which is
        changed in place. ``"aberration"`` scales the baselines and adds ``ARRAY_VELOCITY``
        and ``FREQUENCY_FACTOR``
        (:func:`~astroviper.processing_functions.coordinates.observation_geometry.scale_uvw_by_aberration`),
        ``"channel_width"`` adds ``CHANNEL_WIDTH`` (Hz), ``"hanning_smoothing"`` this and
        ``HANNING_SMOOTHING`` (true), ``"integration_time"``
        ``UVW_ROTATION[time, uvw_label]``, the rotation (rad) of the baselines in an
        integration along the axes of u, v and w, and ``"beam_motion"``
        ``POINTING_MOTION[time, sky_dir_label]``, the way (rad) of the antennas in it
        (:func:`~astroviper.processing_functions.coordinates.observation_geometry.calculate_pointing_motion`),
        NaN where it is not known. Each integration has its own length
        (:func:`~astroviper.processing_functions.coordinates.observation_geometry.effective_integration_times`).
    ms_data_group_in_name : str
        Data group of the baselines and of the flags.
    data_effects : list of str or None
        As for :func:`resolve_data_effects`.

    Raises
    ------
    TypeError, ValueError
        As for :func:`resolve_data_effects`, and with the names of the effect and of the
        Measurement Set for data without the metadata that an effect needs: the width of a
        channel or the length of an integration in the attributes of ``frequency`` or
        ``time``, the observer of the frequencies for the aberration, and a pointing table
        for the motion of the beams. Also as for
        :func:`~astroviper.processing_functions.coordinates.observation_geometry.scale_uvw_by_aberration`.
        Then nothing is changed.
    """
    data_effects = resolve_data_effects(data_effects)
    variables = _variables_of_effects(
        ps_xdt,
        data_effects,
        lambda ms_xdt: effective_integration_times(ms_xdt, ms_data_group_in_name),
    )
    if "aberration" in data_effects:
        scale_uvw_by_aberration(ps_xdt, ms_data_group_in_name)
    for ms_name, of_geometry in variables.items():
        ps_xdt[ms_name]["observation_geometry_xds"].update(of_geometry)


def check_data_effects(ps_xdt, ms_data_group_in_name, data_effects):
    """Check before a run whether Measurement Sets have what the effects need.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        As for :func:`add_data_effects`. The geometry gets the same variables, but the
        baselines stay without the scale of the aberration. Of the data only the baselines of
        at most three integrations of a Measurement Set are read. So all of its integrations
        have the length that the attribute ``integration_time`` of ``time`` tells.
    ms_data_group_in_name, data_effects
        As for :func:`add_data_effects`.

    Raises
    ------
    TypeError, ValueError
        As for :func:`add_data_effects`, and for the motion of the beams if no integration of
        all these Measurement Sets follows another one without a gap. The data of one task can
        be so in a run that has others. Then nothing is changed.
    """
    data_effects = resolve_data_effects(data_effects)
    variables = _variables_of_effects(
        ps_xdt,
        data_effects,
        lambda ms_xdt: interval_width(ms_xdt.time, "integration_time"),
    )
    if "beam_motion" in data_effects and all(
        np.isnan(of_geometry["POINTING_MOTION"].values).all()
        for of_geometry in variables.values()
    ):
        raise ValueError(
            f"data_effects = {data_effects}, but the motion of the beams within an "
            "integration is not known: no integration follows another one of its "
            "Measurement Set without a gap. Leave 'beam_motion' out."
        )
    if "aberration" in data_effects:
        add_array_motion(ps_xdt, ms_data_group_in_name)
    for ms_name, of_geometry in variables.items():
        ps_xdt[ms_name]["observation_geometry_xds"].update(of_geometry)


def _variables_of_effects(ps_xdt, data_effects, integration_time):
    """``{ms_name: {name: variable}}`` what the geometries get for the effects other than the
    aberration, after a check of the metadata. The function ``integration_time`` gives the
    length (s) of the integrations of a Measurement Set."""
    if not data_effects:
        return {}
    variables = {}
    for ms_name, ms_xdt in ps_xdt.items():
        _check_metadata(ms_name, ms_xdt, data_effects)
        variables[ms_name] = of_geometry = {}
        geometry_xds = ms_xdt["observation_geometry_xds"].dataset
        if any(name in _OF_THE_CHANNELS for name in data_effects):
            width = interval_width(ms_xdt.frequency, "channel_width")
            of_geometry["CHANNEL_WIDTH"] = xr.Variable((), width, {"units": "Hz"})
        if "hanning_smoothing" in data_effects:
            of_geometry["HANNING_SMOOTHING"] = xr.Variable((), True)
        if not needs_integration_times(data_effects):
            continue
        length = integration_time(ms_xdt)
        if "integration_time" in data_effects:
            rotation = uvw_rotation(
                ms_xdt.time.values, geometry_xds.PHASE_CENTER_RA_DEC.values, length
            )
            of_geometry["UVW_ROTATION"] = xr.Variable(
                ("time", "uvw_label"), rotation, {"units": "rad"}
            )
        if "beam_motion" in data_effects:
            pointing = geometry_xds.POINTING_RA_DEC.values
            motion = calculate_pointing_motion(
                ms_xdt.time.values,
                pointing[:, np.unique(baseline_antennas(ms_xdt))],
                length,
                interval_width(ms_xdt.time, "integration_time"),
            )
            of_geometry["POINTING_MOTION"] = xr.Variable(
                ("time", "sky_dir_label"), motion, {"units": "rad"}
            )
    return variables


def _check_metadata(ms_name, ms_xdt, data_effects):
    """Refuse effects for which a Measurement Set does not have the metadata."""
    reasons = []
    if "aberration" in data_effects:
        try:
            check_frequency_observer(ms_xdt.frequency.attrs.get("observer"))
        except ValueError as error:
            reasons.append(str(error))
    for coordinate, width, effects in (
        ("frequency", "channel_width", _OF_THE_CHANNELS),
        ("time", "integration_time", _IN_AN_INTEGRATION),
    ):
        needed = [name for name in effects if name in data_effects]
        if needed and not interval_width(ms_xdt[coordinate], width) > 0.0:
            reasons.append(
                f"{needed} need the attribute {width!r} of {coordinate!r}, which is "
                f"{ms_xdt[coordinate].attrs.get(width)}."
            )
    if "beam_motion" in data_effects:
        pointing = ms_xdt["observation_geometry_xds"].attrs["pointing"]
        if pointing != "pointing_table":
            reasons.append(
                "['beam_motion'] needs the directions of the antennas: pointing must be "
                f"'pointing_table', got {pointing!r}."
            )
    if reasons:
        raise ValueError(
            f"The Measurement Set {ms_name!r} does not fit data_effects = {data_effects}. "
            f"{' '.join(reasons)}"
        )


def uvw_rotation(time, phase_center_ra_dec, integration_time):
    """How far the baselines turn about their phase centres while a visibility is measured.

    Parameters
    ----------
    time : np.ndarray, [n_time]
        UTC times (unix seconds or ISO strings).
    phase_center_ra_dec : np.ndarray, [n_time | 1, 2], rad
    integration_time : float or np.ndarray, [n_time], s

    Returns
    -------
    np.ndarray, [n_time, 3], rad
        The rotation ``r`` along the axes of u, v and w: the baselines change by
        ``r x (u, v, w)`` in an integration. With the pole of date at the declination 90
        degrees it is ``W T (0, cos(dec), sin(dec))``, ``W`` the rate of the Earth.
    """
    toward, east, north = np.moveaxis(sky_frames(phase_center_ra_dec), -2, 0)
    turn = np.reshape(integration_time, (-1, 1)) * calculate_earth_rotation(time)
    return np.stack(
        [np.sum(turn * axis, axis=-1) for axis in (east, north, toward)], axis=-1
    )


def effects_of_geometry(geometry_xds):
    """The names of the effects that :func:`add_data_effects` gave a geometry.

    Parameters
    ----------
    geometry_xds : xarray.Dataset
        The ``observation_geometry_xds`` of a Measurement Set.

    Returns
    -------
    list of str
        In the order of :data:`DATA_EFFECTS`.
    """
    names = [
        name
        for name, variable in _VARIABLE_OF_EFFECT.items()
        if variable in geometry_xds
    ]
    if "hanning_smoothing" in names:  # which needs the width, too
        names.remove("channel_width")
    return names


def measurement_effects(geometry_xds):
    """The effects of a geometry, as
    :func:`~astroviper.processing_functions.visibility_prediction.antenna_response.make_antenna_response`
    takes them.

    Parameters
    ----------
    geometry_xds : xarray.Dataset
        The ``observation_geometry_xds`` of a Measurement Set, or some of its times.

    Returns
    -------
    dict
        The parameter ``measurement_effects``. Empty without effects. Where the motion of
        the antennas is not known it is 0, and antennas that never move have none.
    """
    effects = {
        name: geometry_xds[name.upper()].values
        for name in (
            "array_velocity",
            "frequency_factor",
            "channel_width",
            "hanning_smoothing",
            "uvw_rotation",
            "pointing_motion",
        )
        if name.upper() in geometry_xds
    }
    if "pointing_motion" in effects:
        motion = np.nan_to_num(effects.pop("pointing_motion"))
        if motion.any():
            effects["pointing_motion"] = motion
    return effects
