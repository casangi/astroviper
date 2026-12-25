"""Geometry of an observation: where the array and each antenna look at each time."""

from __future__ import annotations

import numpy as np
import xarray as xr

from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    antenna_receptor_angles,
    azimuth_axis_positions,
    calculate_zenith_directions,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    directional_cosines,
)
from astroviper.processing_functions.coordinates.direction_frame_conversion import (
    convert_direction_frame,
)
from astroviper.processing_functions.coordinates.observatories import (
    default_parallactic_angle_site,
    observatory_position,
)
from astroviper.utils.param_docs import shares_param_docs

_DIRECTION_FRAMES = ("icrs", "fk5")
_POINTING_FRAMES = (*_DIRECTION_FRAMES, "altaz")
_POINTINGS = ("pointing_table", "phase_center")
_MOUNTS = ("ALT-AZ", "EQUATORIAL")

# XRADIO's converter calls the components of the pointing "az" and "alt" in every
# frame: the attribute "frame" tells what they are.
_DIRECTION_LABELS = (["ra", "dec"], ["az", "alt"])

# Larger than the rounding of a time in seconds since 1858 or 1970 (s).
_TIME_ROUNDING = 1e-6


@shares_param_docs
def calculate_observation_geometry(
    ms_xdt: xr.DataTree,
    ms_data_group_in_name: str,
    direction_frame: str,
    pointing: str = "pointing_table",
    parallactic_angle_site: str | None = None,
) -> dict[str, np.ndarray]:
    """Phase centre, pointing, zenith and receptor angle of the antennas of an MSv4.

    These are the arguments of
    :func:`~astroviper.processing_functions.simulation.calculate_visibilities.calculate_visibilities`
    that describe the observation.

    Parameters
    ----------
    ms_xdt : xr.DataTree
        One Measurement Set v4 with the sub-datasets ``antenna_xds``, the field
        and source dataset of the data group and, for the pointing table,
        ``pointing_xds``. The loaders keep them with ``load_sub_datasets=True``.
        A Measurement Set v2 has its ``pointing_xds`` only if it was opened with
        ``msv2_open_options={"with_pointing": True}``.
    ms_data_group_in_name : str
        Data group whose ``field_and_source`` names the dataset of the phase
        centres.
    direction_frame : {"icrs", "fk5"}
        Frame of the directions that are returned, that of the image. Directions
        in the other frame are converted.
    pointing : {"pointing_table", "phase_center"}
        ``"pointing_table"``: each antenna points where ``pointing_xds`` tells.
        ``"phase_center"``: every antenna points at the phase centre.
    parallactic_angle_site : {"antenna", "array"}, optional
        Place whose vertical is the azimuth axis of the antennas, for their
        parallactic angles and elevations: ``"antenna"``, each antenna stands on
        its own horizon, or ``"array"``, all mounts are parallel to the vertical at
        the reference position of the array, so that all antennas have one
        parallactic angle.  ``None`` (default) is ``"array"`` for the VLA and the
        ATCA, which are built so, and ``"antenna"`` for all other telescopes.  The
        axis of an equatorial mount is that of the Earth.

    Returns
    -------
    dict of np.ndarray
        - ``phase_center_ra_dec``, [n_time, 2], rad: right ascension and
          declination of the phase centre of the field that is observed.
        - ``pointing_ra_dec``, [n_time, n_antenna, 2], rad: direction in which
          each antenna points.
        - ``zenith_direction``, [n_time, n_antenna, 3]: unit vector along the
          azimuth axis of each antenna
          (:func:`~astroviper.processing_functions.coordinates.calculate_parallactic_angles.calculate_zenith_directions`).
        - ``antenna_receptor_angle``, [n_antenna], rad: angle of the receptors of
          the correlations of the data
          (:func:`~astroviper.processing_functions.coordinates.calculate_parallactic_angles.antenna_receptor_angles`).
        - ``antenna1``, ``antenna2``, [n_baseline]: numbers of the antennas of
          each baseline.

        Floats are float64, numbers int64. The antennas are those of
        ``antenna_xds``, in its order.

    Raises
    ------
    KeyError
        If ``ms_xdt`` does not have a dataset or a coordinate that is needed, or
        no phase centres.
    ValueError
        If ``direction_frame``, ``pointing`` or ``parallactic_angle_site`` is not
        one of the choices.

        For the pointing table: if there is none, if it has no
        ``POINTING_BEAM``, or if it has no sample of an antenna near the time of
        some data.

        For the times and directions: if a phase centre depends on time inside
        a field (an ephemeris), if a time is not in unix seconds, UTC, or if a
        direction is not a right ascension and declination in rad, in ICRS or
        FK5 (for the pointing table also an azimuth and elevation), or has a
        dimension that is not expected, for example that of a polynomial.

        For the fields and antennas: if a table does not have a name that the
        data have, or has it more than once, if a phase centre or a position is
        not finite, if a mount is not ``ALT-AZ`` or ``EQUATORIAL``, or if the
        receptors do not fit the correlations.

    See Also
    --------
    astroviper.processing_functions.coordinates.direction_frame_conversion.interpolate_pointing_to_spectral_times :
        The pointing of one antenna without missing samples, with cubic splines.

    Notes
    -----
    The pointing table has its own times. A sample at the time of the data is
    taken as it is. Between two samples of an antenna the unit vectors are
    interpolated linearly. Before its first and after its last sample an antenna
    points in the direction of this sample. The nearest sample may be at most two
    typical (median) steps of this antenna away. A sample with a NaN is missing.

    The table may be in azimuth and elevation (frame ``altaz``): the azimuth from
    north through east, without refraction, over the horizons that
    ``parallactic_angle_site`` tells, also for an equatorial mount.

    The arrays hold every antenna of ``antenna_xds``. One without a baseline in
    the data needs no pointing and gets the phase centre, but its position and
    mount must be known.
    """
    if direction_frame not in _DIRECTION_FRAMES:
        raise ValueError(
            f"direction_frame must be 'icrs' or 'fk5', got {direction_frame!r}."
        )
    if pointing not in _POINTINGS:
        raise ValueError(
            f"pointing must be 'pointing_table' or 'phase_center', got {pointing!r}."
        )
    data_groups = ms_xdt.attrs.get("data_groups", {})
    if "field_and_source" not in data_groups.get(ms_data_group_in_name, {}):
        raise KeyError(
            f"The data group {ms_data_group_in_name!r} does not name a field_and_source "
            f"dataset; the data groups are {data_groups}."
        )
    field_dataset_name = data_groups[ms_data_group_in_name]["field_and_source"]
    ms_xds = ms_xdt.dataset
    missing = [
        name
        for name in ("antenna_xds", field_dataset_name)
        if name not in ms_xdt.children
    ] + [
        name
        for name in (
            "time",
            "field_name",
            "baseline_antenna1_name",
            "baseline_antenna2_name",
            "polarization",
        )
        if name not in ms_xds.coords
    ]
    if missing:
        raise KeyError(
            f"The Measurement Set has no {missing}; the loaders keep the sub-datasets "
            "and field_name with load_sub_datasets=True."
        )
    _check_time(ms_xds.time, "time")
    time = ms_xds.time.values
    antenna_xds = ms_xdt["antenna_xds"].dataset
    antenna_name = antenna_xds.antenna_name
    antenna1, antenna2 = (
        _positions_of_names(ms_xds[name], antenna_name, "antenna_xds.antenna_name")
        for name in ("baseline_antenna1_name", "baseline_antenna2_name")
    )

    axis_position, horizon_position = _positions_of_verticals(
        antenna_xds, parallactic_angle_site
    )
    phase_center_ra_dec = _phase_centers(
        ms_xds.field_name, ms_xdt[field_dataset_name].dataset, direction_frame
    )
    pointing_ra_dec = np.repeat(phase_center_ra_dec[:, None], antenna_name.size, axis=1)
    if pointing == "pointing_table":
        if "pointing_xds" not in ms_xdt.children:
            raise ValueError(
                "The data were loaded without a pointing table (pointing_xds). If they "
                "are a Measurement Set v2 that has one, open it with "
                "msv2_open_options={'with_pointing': True}. "
                "pointing='phase_center' lets every antenna point at the phase centre."
            )
        observing = np.unique([antenna1, antenna2])
        pointing_ra_dec[:, observing] = _antenna_pointings(
            time,
            antenna_name.values[observing],
            ms_xdt["pointing_xds"].dataset,
            horizon_position[observing],
            direction_frame,
        )

    return {
        "phase_center_ra_dec": phase_center_ra_dec,
        "pointing_ra_dec": pointing_ra_dec,
        "zenith_direction": calculate_zenith_directions(
            time, axis_position, direction_frame
        ),
        "antenna_receptor_angle": antenna_receptor_angles(
            antenna_xds, ms_xds.polarization.values.tolist()
        ),
        "antenna1": antenna1,
        "antenna2": antenna2,
    }


def _check_time(time, name):
    """Refuse the times ``time`` (xr.DataArray) that are not unix seconds, UTC."""
    needed = {"units": "s", "scale": "utc", "format": "unix"}
    found = {key: time.attrs.get(key) for key in needed}
    if found != needed:
        raise ValueError(f"The attributes of {name} must be {needed}, got {found}.")


def _positions_of_names(wanted, names, where):
    """``[n_wanted]`` int64 positions of the names ``wanted`` in ``names``, the
    coordinate ``where`` (both xr.DataArray)."""
    wanted_names, names = wanted.values.tolist(), names.values.tolist()
    positions = {name: position for position, name in enumerate(names)}
    if len(positions) < len(names):
        raise ValueError(f"{where} has a name more than once: {names}.")
    unknown = sorted(set(wanted_names) - set(positions))
    if unknown:
        raise ValueError(f"{wanted.name} has {unknown}, which {where} does not have.")
    return np.array([positions[name] for name in wanted_names], np.int64)


def _read_angles(direction, label_dimension, name, frames=_DIRECTION_FRAMES):
    """``[..., 2]`` angles (rad) of a direction variable and their frame, one of
    ``frames``: right ascension and declination, or azimuth and elevation (altaz)."""
    units, frame = direction.attrs.get("units"), direction.attrs.get("frame")
    if frame not in frames:
        raise ValueError(
            f"{name} must be in the frame {' or '.join(frames)}, got {frame!r}."
        )
    labels = direction[label_dimension].values.tolist()
    if units != "rad" or labels not in _DIRECTION_LABELS:
        raise ValueError(
            f"{name} must have the labels {' or '.join(map(str, _DIRECTION_LABELS))} "
            f"and the unit 'rad', got {labels} in {units!r}."
        )
    angles = direction.transpose(..., label_dimension).values
    return angles.astype(np.float64, copy=False), frame


def _convert_azimuth_elevation(azimuth_elevation, time, position, direction_frame):
    """``[n_time, n_antenna, 2]`` right ascension and declination (rad) at ``time`` of
    directions over the horizons at ``position`` ([n_antenna, 3], ITRF, m)."""
    import astropy.units as u
    from astropy.coordinates import EarthLocation
    from astropy.time import Time

    n_time, n_antenna, _ = azimuth_elevation.shape
    ra, dec, _ = convert_direction_frame(
        *azimuth_elevation.reshape(-1, 2).T,
        in_frame="ALTAZ",
        out_frame="ICRS",
        times=Time(np.repeat(time, n_antenna), format="unix", scale="utc"),
        location=EarthLocation.from_geocentric(
            *np.tile(position, (n_time, 1)).T, unit=u.m
        ),
        interpolate=True,
    )
    ra_dec = np.stack([ra, dec], axis=-1).reshape(azimuth_elevation.shape)
    return _convert_ra_dec(ra_dec, "icrs", direction_frame)


def _convert_ra_dec(ra_dec, frame, direction_frame):
    """Directions ``[..., 2]`` (rad) of ``frame`` in ``direction_frame``."""
    if frame == direction_frame:
        return ra_dec
    from astropy.coordinates import SkyCoord

    converted = SkyCoord(
        ra_dec[..., 0], ra_dec[..., 1], unit="rad", frame=frame
    ).transform_to(direction_frame)
    return np.stack([converted.ra.rad, converted.dec.rad], axis=-1)


def _phase_centers(field_name, field_xds, direction_frame):
    """``[n_time, 2]`` phase centre (rad) of the field of each time.

    ``field_name`` is the coordinate of the main dataset, on ``time``, and
    ``field_xds`` the field and source dataset.
    """
    name = "FIELD_PHASE_CENTER_DIRECTION"
    if name not in field_xds:
        raise KeyError(f"The field and source dataset has no {name}.")
    direction = field_xds[name]
    if set(direction.dims) != {"field_name", "sky_dir_label"}:
        raise ValueError(
            "The phase centre of a field must be one direction. That of an "
            f"ephemeris depends on time, which is not supported: {name} has the "
            f"dimensions {direction.dims}."
        )
    ra_dec, frame = _read_angles(direction, "sky_dir_label", name)
    field = _positions_of_names(
        field_name, field_xds.field_name, f"field_name of {name}"
    )
    ra_dec = ra_dec[field]
    if not np.isfinite(ra_dec).all():
        unknown = np.unique(field_name.values[~np.isfinite(ra_dec).all(axis=-1)])
        raise ValueError(f"{name} is not finite for the fields {unknown.tolist()}.")
    return _convert_ra_dec(ra_dec, frame, direction_frame)


def _positions_of_verticals(antenna_xds, parallactic_angle_site):
    """Positions ``[n_antenna, 3]`` (ITRF, m) whose verticals are the azimuth axes of
    the antennas, and those whose horizons their pointing table refers to. They differ
    for an equatorial mount."""
    mount = antenna_xds["mount"].values
    unknown = sorted(set(mount.tolist()) - set(_MOUNTS))
    if unknown:
        raise ValueError(
            "The orientation of an antenna is known for the mounts ALT-AZ and "
            f"EQUATORIAL only; antenna_xds.mount has {unknown}."
        )
    antenna_position = antenna_xds["ANTENNA_POSITION"].transpose("antenna_name", ...)
    antenna_position = antenna_position.values.astype(np.float64)
    not_finite = ~np.isfinite(antenna_position).all(axis=-1)
    if not_finite.any():
        raise ValueError(
            "antenna_xds.ANTENNA_POSITION is not finite for the antennas "
            f"{antenna_xds.antenna_name.values[not_finite].tolist()}."
        )
    telescope_name = str(antenna_xds.attrs.get("overall_telescope_name", "unknown"))
    if parallactic_angle_site is None:
        parallactic_angle_site = default_parallactic_angle_site(telescope_name)
    site_position = observatory_position(telescope_name, antenna_position)
    return tuple(
        azimuth_axis_positions(
            antenna_position, site_position, parallactic_angle_site, kind
        )
        for kind in (mount, "ALT-AZ")
    )


def _antenna_pointings(
    time, antenna_name, pointing_xds, horizon_position, direction_frame
):
    """``[n_time, n_antenna, 2]`` directions (rad) of the antennas ``antenna_name`` at
    ``time`` ([n_time], unix seconds), from the pointing table. Azimuth and elevation
    are over the horizons at ``horizon_position`` ([n_antenna, 3], ITRF, m)."""
    if "POINTING_BEAM" not in pointing_xds:
        raise ValueError(
            "The pointing table (pointing_xds) has no POINTING_BEAM. "
            "pointing='phase_center' lets every antenna point at the phase centre."
        )
    beam = pointing_xds["POINTING_BEAM"]
    time_dimension = "time" if "time" in beam.dims else "time_pointing"
    if set(beam.dims) != {time_dimension, "antenna_name", "local_sky_dir_label"}:
        raise ValueError(
            "pointing_xds.POINTING_BEAM must have the dimensions time or "
            "time_pointing, antenna_name and local_sky_dir_label, got "
            f"{beam.dims}."
        )
    _check_time(beam[time_dimension], f"pointing_xds.{time_dimension}")
    # An antenna that the table does not have gets NaN: it has no sample.
    beam = beam.reindex(antenna_name=antenna_name, copy=False)
    beam = beam.transpose(time_dimension, ...)
    samples, frame = _read_angles(
        beam, "local_sky_dir_label", "pointing_xds.POINTING_BEAM", _POINTING_FRAMES
    )
    angles = _interpolate_directions(time, beam[time_dimension].values, samples)
    without_direction = ~np.isfinite(angles).all(axis=(0, 2))
    if without_direction.any():
        raise ValueError(
            "The pointing table (pointing_xds) has no sample within two of its steps "
            "of some times of the data for the antennas "
            f"{antenna_name[without_direction].tolist()}. "
            "pointing='phase_center' lets every antenna point at the phase centre."
        )
    if frame == "altaz":
        return _convert_azimuth_elevation(
            angles, time, horizon_position, direction_frame
        )
    return _convert_ra_dec(angles, frame, direction_frame)


def _interpolate_directions(time, sample_time, sample_angles):
    """Directions of the antennas at ``time`` from samples at other times.

    Parameters
    ----------
    time : np.ndarray, [n_time], s
    sample_time : np.ndarray, [n_sample], s
    sample_angles : np.ndarray, [n_sample, n_antenna, 2], rad
        Longitude and latitude in any frame. A sample with a NaN, also in its
        time, is missing.

    Returns
    -------
    np.ndarray, [n_time, n_antenna, 2], rad
        NaN where an antenna has no sample within two of its typical steps.
    """
    angles = np.full((time.size, sample_angles.shape[1], 2), np.nan)
    for antenna, samples in enumerate(np.moveaxis(sample_angles, 1, 0)):
        has_sample = np.isfinite(samples).all(axis=-1) & np.isfinite(sample_time)
        if not has_sample.any():
            continue
        times, directions = sample_time[has_sample], samples[has_sample]
        order = np.argsort(times, kind="stable")
        times, directions = times[order], directions[order]

        # The samples before and after each time. They are the same one at an
        # equal time and outside the samples.
        after = np.searchsorted(times, time)
        before = np.clip(after - 1, 0, times.size - 1)
        after = np.clip(after, 0, times.size - 1)
        before = np.where(times[after] == time, after, before)
        angles[:, antenna] = directions[before]
        distance = np.minimum(np.abs(time - times[before]), np.abs(times[after] - time))

        between = before != after
        before, after = before[between], after[between]
        weight = (time[between] - times[before]) / (times[after] - times[before])
        weight = weight[:, None]
        x, y, z = (
            (1.0 - weight) * directional_cosines(directions[before])
            + weight * directional_cosines(directions[after])
        ).T
        angles[between, antenna, 0] = np.mod(np.arctan2(x, -y), 2.0 * np.pi)
        angles[between, antenna, 1] = np.arctan2(z, np.hypot(x, y))

        # The median does not see the gaps of the table.
        steps = np.diff(times)
        steps = steps[steps > 0]
        typical_step = np.median(steps) if steps.size else 0.0
        angles[distance > 2 * typical_step + _TIME_ROUNDING, antenna] = np.nan
    return angles
