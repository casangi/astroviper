"""Geometry of an observation: where the array and each antenna look at each time."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import xarray as xr

from astroviper.processing_functions.antenna_beams.beam_checks import (
    beam_model_of_antennas,
)
from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    DIRECTION_FRAMES,
    aberration_scale,
    antenna_receptor_angles,
    azimuth_axis_positions,
    calculate_antenna_velocities,
    calculate_zenith_directions,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    directional_cosines,
    sin_project,
)
from astroviper.processing_functions.coordinates.direction_frame_conversion import (
    convert_direction_frame,
)
from astroviper.processing_functions.coordinates.observatories import (
    default_parallactic_angle_site,
    observatory_position,
)
from astroviper.utils.data_tree import move_into_tree
from astroviper.utils.param_docs import shares_param_docs

_POINTING_FRAMES = (*DIRECTION_FRAMES, "altaz")
_POINTINGS = ("pointing_table", "phase_center")
_MOUNTS = ("ALT-AZ", "EQUATORIAL")
# Observers of the frequencies, as XRADIO names them: the array, and those at rest in a frame.
_FREQUENCY_OBSERVERS = ("TOPO", "BARY", "lsrk", "lsrd")

# XRADIO's converter calls the components of the pointing "az" and "alt" in every
# frame: the attribute "frame" tells what they are.
_DIRECTION_LABELS = (["ra", "dec"], ["az", "alt"])

# Larger than the rounding of a time in seconds since 1858 or 1970 (s).
_TIME_ROUNDING = 1e-6
# No sample is missing between two that are not more than this number of steps of the table
# apart. A sample is the middle of its step, and holds a little longer than this step.
_LARGEST_STEP = 1.5
_SAMPLE_HOLDS_FOR = 0.6

# A pointing table is read in blocks of this many angles, 16 MB, and the directions are
# converted in blocks of this many: the conversion has 60 numbers for each of them.
_ANGLES_PER_BLOCK = 2**21
_DIRECTIONS_PER_BLOCK = 2**15

# Two integrations follow each other without a gap if their times are not more than this
# multiple of the integration time apart. An antenna needs longer to go to another pointing.
_NO_GAP = 1.01

# The lengths of the baselines tell whether they have the scale of the apparent sky already, if
# it is this far from 1. They follow the positions of the antennas to about 2e-6.
_VISIBLE_SCALE = 1e-5
# The motion of the Earth gives 1.1e-4 at most. Lengths that differ by more than this have
# another reason: the antennas are not where the data tell.
_LARGEST_SCALE = 3e-4


@shares_param_docs
def calculate_observation_geometry(
    ms_xdt: xr.DataTree,
    ms_data_group_in_name: str,
    direction_frame: str,
    pointing: str = "pointing_table",
    parallactic_angle_site: str | None = None,
) -> dict[str, np.ndarray]:
    """Phase centre, pointing, zenith and receptor angle of the antennas of an MSv4.

    They describe the observation for
    :func:`~astroviper.processing_functions.visibility_prediction.antenna_response.make_antenna_response`
    and
    :func:`~astroviper.processing_functions.visibility_prediction.point_source_visibilities.add_point_source_visibilities`,
    which have arguments with these names.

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
          each antenna points, NaN where the pointing table does not tell it.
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

        For the pointing table: if there is none, or if it has no
        ``POINTING_BEAM``.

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
    interpolated linearly, if no sample is missing between them: they are at most
    1.5 steps of the table apart. The step of the table is the lower quartile of the
    steps of an antenna, the smallest one of all antennas. A sample with a NaN is
    missing.

    An antenna of a mosaic moves between two integrations: between the neighbours of
    a missing sample there can be directions in which it never pointed. So missing
    samples are interpolated only between two samples that are at most one integration
    (the attribute ``integration_time`` of ``time``) apart. Beside longer gaps, before
    the first sample and after the last one, the nearest sample is taken if it is at
    most 0.6 steps away. At all other times the antenna has no direction (NaN), and an
    imager gives its data no weight.

    The table may be in azimuth and elevation (frame ``altaz``): the azimuth from
    north through east, without refraction, over the horizons that
    ``parallactic_angle_site`` tells, also for an equatorial mount.

    The arrays hold every antenna of ``antenna_xds``. One without a baseline in
    the data needs no pointing and gets the phase centre, but its position and
    mount must be known.

    A table that is not in memory is read in blocks. If ``pointing_xds`` is only a part of
    the table (:func:`pointing_samples_of_times`), its attribute ``sample_step`` tells the
    step of the whole one.
    """
    geometry, _ = _geometry_and_sample_step(
        ms_xdt, ms_data_group_in_name, direction_frame, pointing, parallactic_angle_site
    )
    return geometry


def _geometry_and_sample_step(
    ms_xdt, ms_data_group_in_name, direction_frame, pointing, parallactic_angle_site
):
    """The dict of :func:`calculate_observation_geometry` and the step (s) of the pointing
    table, 0 without one."""
    if direction_frame not in DIRECTION_FRAMES:
        raise ValueError(
            f"direction_frame must be 'icrs' or 'fk5', got {direction_frame!r}."
        )
    if pointing not in _POINTINGS:
        raise ValueError(
            f"pointing must be 'pointing_table' or 'phase_center', got {pointing!r}."
        )
    field_dataset_name = _field_dataset_name(ms_xdt, ms_data_group_in_name)
    ms_xds = ms_xdt.dataset
    _check_time(ms_xds.time, "time")
    time = ms_xds.time.values
    antenna_xds = ms_xdt["antenna_xds"].dataset
    antenna_name = antenna_xds.antenna_name
    antenna1, antenna2 = baseline_antennas(ms_xdt)

    axis_position, horizon_position = _positions_of_verticals(
        antenna_xds, parallactic_angle_site
    )
    phase_center_ra_dec = _phase_centers(
        ms_xds.field_name, ms_xdt[field_dataset_name].dataset, direction_frame
    )
    pointing_ra_dec = np.repeat(phase_center_ra_dec[:, None], antenna_name.size, axis=1)
    sample_step = 0.0
    if pointing == "pointing_table":
        if "pointing_xds" not in ms_xdt.children:
            raise ValueError(
                "The data have no pointing table (pointing_xds), or an empty one. With "
                "pointing='phase_center' every antenna points at the phase centre. A "
                "Measurement Set v2 that has the table must be opened with "
                "msv2_open_options={'with_pointing': True}."
            )
        observing = np.unique([antenna1, antenna2])
        pointing_ra_dec[:, observing], sample_step = _antenna_pointings(
            time,
            interval_width(ms_xds.time, "integration_time"),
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
    }, sample_step


def pointing_samples_of_times(
    pointing_xds: xr.Dataset,
    time: xr.DataArray,
    times: Sequence[Sequence[slice]],
    sample_step: float,
) -> list[list[slice]] | None:
    """The parts of a pointing table that tell the directions at some times of the data.

    Parameters
    ----------
    pointing_xds : xr.Dataset
        The pointing table of a Measurement Set v4. Only its times are read.
    time : xr.DataArray, [n_time]
        ``time`` of the Measurement Set.
    times : sequence of sequence of slice
        For each task its parts of ``time``, from
        :func:`~astroviper.utils.index_slices.slices_of_places`.
    sample_step : float, s
        The step of the whole table, from :func:`add_observation_geometry`.

    Returns
    -------
    list of list of slice, or None
        For each task its parts of the samples, ascending also if ``time`` does not ascend.
        With them and the attribute ``sample_step`` the directions at its times are the same
        numbers as with the whole table. ``None`` for a table whose times do not ascend.
    """
    # A sub-dataset of a DataTree has the times of the data, too.
    dims = pointing_xds.POINTING_BEAM.dims
    sample_time = pointing_xds["time" if "time" in dims else "time_pointing"].values
    # Not for a time that is NaN, too.
    if not np.all(np.diff(sample_time) >= 0):
        return None
    integration_time = interval_width(time, "integration_time")
    reach = max(_limits_of_samples(sample_step, integration_time))
    first = np.searchsorted(sample_time, time.values - reach)
    stop = np.searchsorted(sample_time, time.values + reach, side="right")
    samples = []
    for of_task in times:
        parts = []
        for begin, end in sorted(
            (int(first[part].min()), int(stop[part].max())) for part in of_task
        ):
            if parts and begin <= parts[-1].stop:
                before = parts.pop()
                begin, end = before.start, max(end, before.stop)
            parts.append(slice(begin, end))
        samples.append(parts)
    return samples


def baseline_antennas(ms_xdt: xr.DataTree) -> tuple[np.ndarray, np.ndarray]:
    """Numbers of the two antennas of each baseline, from their names.

    So they are right for any selection of the baselines.

    Parameters
    ----------
    ms_xdt : xr.DataTree
        One Measurement Set v4 with the sub-dataset ``antenna_xds``.

    Returns
    -------
    antenna1, antenna2 : np.ndarray, [n_baseline] int64
        Positions on the axis ``antenna_name`` of ``antenna_xds``, which is also that
        of :func:`calculate_observation_geometry` and
        :func:`add_observation_geometry`.

    Raises
    ------
    ValueError
        If ``antenna_xds`` does not have a name, or has it more than once.
    """
    antenna_name = ms_xdt["antenna_xds"].dataset.antenna_name
    antenna1, antenna2 = (
        _positions_of_names(ms_xdt[name], antenna_name, "antenna_xds.antenna_name")
        for name in ("baseline_antenna1_name", "baseline_antenna2_name")
    )
    return antenna1, antenna2


def baselines_with_direction(ms_xdt: xr.DataTree) -> np.ndarray:
    """Whether the direction of both antennas of a baseline is known.

    Parameters
    ----------
    ms_xdt : xr.DataTree
        One Measurement Set v4 with ``antenna_xds`` and the ``observation_geometry_xds`` of
        :func:`add_observation_geometry`.

    Returns
    -------
    np.ndarray, [n_time, n_baseline] bool

    Raises
    ------
    KeyError
        If the Measurement Set has no ``observation_geometry_xds``.
    """
    if "observation_geometry_xds" not in ms_xdt.children:
        raise KeyError(
            "The Measurement Set has no observation_geometry_xds: call "
            "add_observation_geometry first."
        )
    pointing = ms_xdt["observation_geometry_xds"].POINTING_RA_DEC.values
    has_direction = np.isfinite(pointing).all(axis=-1)
    antenna1, antenna2 = baseline_antennas(ms_xdt)
    return has_direction[:, antenna1] & has_direction[:, antenna2]


def phase_center_frame(ms_xdt: xr.DataTree, ms_data_group_in_name: str) -> str:
    """Frame of the phase centres of an MSv4, that of an image around them.

    Parameters
    ----------
    ms_xdt : xr.DataTree
        One Measurement Set v4 with ``antenna_xds`` and the field and source dataset
        of the data group.
    ms_data_group_in_name : str
        Data group whose ``field_and_source`` names the dataset of the phase centres.

    Returns
    -------
    {"icrs", "fk5"}

    Raises
    ------
    KeyError
        If ``ms_xdt`` does not have a dataset or a coordinate that
        :func:`calculate_observation_geometry` needs, or no phase centres.
    ValueError
        If the phase centres are in another frame.
    """
    field_xdt = ms_xdt[_field_dataset_name(ms_xdt, ms_data_group_in_name)]
    name = "FIELD_PHASE_CENTER_DIRECTION"
    return _read_angles(field_xdt[name], "sky_dir_label", name)[1]


def phase_centers(
    ms_xdt: xr.DataTree, ms_data_group_in_name: str, direction_frame: str
) -> np.ndarray:
    """The phase centre of each time of an MSv4, without its other data.

    Parameters
    ----------
    ms_xdt : xr.DataTree
        As for :func:`phase_center_frame`.
    ms_data_group_in_name : str
        Data group whose ``field_and_source`` names the dataset of the phase centres.
    direction_frame : {"icrs", "fk5"}
        Frame of the answer.

    Returns
    -------
    np.ndarray, [n_time, 2], rad
        Right ascension and declination.

    Raises
    ------
    KeyError, ValueError
        As for :func:`phase_center_frame`, and for a phase centre that depends on the time
        or is not finite.
    """
    field_xdt = ms_xdt[_field_dataset_name(ms_xdt, ms_data_group_in_name)]
    return _phase_centers(ms_xdt.field_name, field_xdt, direction_frame)


def add_observation_geometry(
    ps_xdt: xr.DataTree | dict[str, xr.DataTree],
    ms_data_group_in_name: str,
    direction_frame: str,
    n_beam_model: int,
    beam_model_map: Sequence[int] | Mapping[str, int] | None = None,
    pointing: str = "pointing_table",
    parallactic_angle_site: str | None = None,
) -> dict[str, float]:
    """Keep the geometry of the observation and the beam model of each antenna with the data.

    Each Measurement Set gets the sub-dataset ``observation_geometry_xds`` and loses
    ``pointing_xds``, which can be larger than the visibilities. No variable of the
    sub-dataset has an axis of the frequencies or the baselines: it stays right when
    channels are selected and autocorrelations are dropped. :func:`baseline_antennas`
    gives the antennas of the baselines that are left.

    Parameters
    ----------
    ps_xdt : xr.DataTree or dict of xr.DataTree
        Measurement Sets v4 by name, with the sub-datasets that
        :func:`calculate_observation_geometry` needs. Changed in place, but not a
        Measurement Set that has ``observation_geometry_xds`` already.
    ms_data_group_in_name, direction_frame, pointing, parallactic_angle_site
        As for :func:`calculate_observation_geometry`.
    n_beam_model : int
        Number of beam models.
    beam_model_map : sequence of int, [n_antenna], or dict, or None
        The number of the beam model of each antenna of ``antenna_xds``, as for
        :func:`~astroviper.processing_functions.antenna_beams.beam_checks.beam_model_of_antennas`.
        Measurement Sets with different antennas, or with another order of them, need
        a dict.

    Returns
    -------
    dict of float, s
        The step of the pointing table of each Measurement Set that gets its geometry now, 0
        without a table (:func:`calculate_observation_geometry`, Notes).

    Raises
    ------
    KeyError, ValueError
        As for :func:`calculate_observation_geometry`, for an antenna without a beam
        model, for a ``beam_model_map`` that must be a dict and is not, and if a
        Measurement Set has an ``observation_geometry_xds`` with other settings. Then
        nothing is changed.

    Notes
    -----
    ``observation_geometry_xds`` holds the results of
    :func:`calculate_observation_geometry` as the variables

    - ``PHASE_CENTER_RA_DEC[time, sky_dir_label]``, rad,
    - ``POINTING_RA_DEC[time, antenna_name, sky_dir_label]``, rad; NaN where the direction
      of an antenna is not known (:func:`baselines_with_direction`),
    - ``ZENITH_DIRECTION[time, antenna_name, cartesian_pos_label]``,
    - ``ANTENNA_RECEPTOR_ANGLE[antenna_name]``, rad,

    and ``BEAM_MODEL_MAP[antenna_name]``. In a mosaic :func:`drop_times_outside_image`
    adds ``REACHES_IMAGE[time, image_frequency]``, and
    :func:`~astroviper.processing_functions.visibility_prediction.data_effects.add_data_effects`
    adds what the prediction needs for the effects of measured data. The attributes are the settings:
    ``frame``, ``field_and_source`` (the dataset of the phase centres), ``pointing``
    and ``parallactic_angle_site``, for ``None`` the one of the telescope.
    """
    antennas = {
        tuple(ms_xdt["antenna_xds"].antenna_name.values.tolist())
        for ms_xdt in ps_xdt.values()
        if "antenna_xds" in ms_xdt.children
    }
    if len(antennas) > 1 and not isinstance(beam_model_map, Mapping | None):
        raise ValueError(
            "The Measurement Sets have different antennas or another order of them: "
            "beam_model_map must be a dict {antenna name: number of the beam model}, "
            f"got {beam_model_map}."
        )
    geometry_xds, sample_step = {}, {}
    for ms_name, ms_xdt in ps_xdt.items():
        try:
            made = _make_geometry_xds(
                ms_xdt,
                ms_data_group_in_name,
                direction_frame,
                n_beam_model,
                beam_model_map,
                pointing,
                parallactic_angle_site,
            )
        except (KeyError, ValueError) as error:
            error.add_note(f"This is about the Measurement Set {ms_name!r}.")
            raise
        if made is not None:
            geometry_xds[ms_name], sample_step[ms_name] = made
    for ms_name, xds in geometry_xds.items():
        ms_xdt = ps_xdt[ms_name]
        ms_xdt["observation_geometry_xds"] = xr.DataTree(xds)
        if "pointing_xds" in ms_xdt.children:
            del ms_xdt["pointing_xds"]
    return sample_step


def drop_times_outside_image(
    ps_xdt: xr.DataTree | dict[str, xr.DataTree],
    reaches_image: Mapping[str, xr.DataArray],
) -> int:
    """Leave out the integrations of a mosaic whose beams do not reach the image.

    Parameters
    ----------
    ps_xdt : xr.DataTree or dict of xr.DataTree
        Measurement Sets v4 by name, with the ``observation_geometry_xds`` of
        :func:`add_observation_geometry`. Changed in place: a time in which no beam reaches
        the image in any of the channels is taken out, of the sub-datasets, too. A
        Measurement Set without a time that is left goes out.
    reaches_image : dict of xr.DataArray, [time, image_frequency] bool
        For each Measurement Set whether a beam reaches the image, from
        :func:`~astroviper.processing_functions.imaging.config_check.mosaic.find_times_that_reach_image`.
        It is kept in ``observation_geometry_xds`` as the variable ``REACHES_IMAGE``. So the
        integrations of a channel stay the same when the data that are left are a part of
        the observation.

    Returns
    -------
    int
        Number of the times that were taken out, over all Measurement Sets.
    """
    n_dropped = 0
    for ms_name, reaches in reaches_image.items():
        times = np.flatnonzero(reaches.any("image_frequency"))
        n_dropped += reaches.sizes["time"] - times.size
        if not times.size:
            del ps_xdt[ms_name]
            continue
        geometry_xdt = ps_xdt[ms_name]["observation_geometry_xds"]
        if "REACHES_IMAGE" not in geometry_xdt:
            # Mosaic setup needs the full observation's beam radius
            # even when a task reads only some of its integrations.
            geometry_xdt["REACHES_IMAGE"] = reaches
        if times.size < reaches.sizes["time"]:
            move_into_tree(ps_xdt, ms_name, ps_xdt[ms_name].isel(time=times))
    return n_dropped


def scale_uvw_by_aberration(
    ps_xdt: xr.DataTree | dict[str, xr.DataTree], ms_data_group_in_name: str
) -> None:
    """Give the baselines the scale of the sky that the moving array sees.

    The motion of the Earth displaces the sources (aberration of light) and changes the
    distances between them by up to 1e-4. The baselines of measured data are the vectors
    between the antennas, turned to the axes of the phase centre, without this scale. With
    it they give the phases of sources at the places of a catalogue. Call this function
    before any other one reads the baselines.

    Parameters
    ----------
    ps_xdt : xr.DataTree or dict of xr.DataTree
        Measurement Sets v4 by name, with ``antenna_xds`` and the
        ``observation_geometry_xds`` of :func:`add_observation_geometry`. Changed in place:
        the baselines are a new array in the memory, with a factor for each time, and the
        geometry gets what :func:`add_array_motion` tells. The attribute ``scaled_uvw`` of
        its ``ARRAY_VELOCITY`` is the name of the baselines that have the scale: they do not
        get it a second time.
    ms_data_group_in_name : str
        Data group of the baselines (its role ``uvw``).

    Raises
    ------
    KeyError, ValueError
        As for :func:`add_array_motion`. Then nothing is changed.

    Notes
    -----
    An observer with the velocity ``b``, in units of the speed of light, sees a source of the
    direction ``s`` at ``(s / gamma + (1 + gamma b . s / (1 + gamma)) b) / (1 + b . s)``. The
    correlator follows the phase centre ``s0`` at its apparent place. Let ``(l, m, n)`` be
    the direction cosines of the source about ``s0``, and ``(l', m', n')`` those of the
    apparent directions, along the same axes after they were carried to the apparent phase
    centre on the great circle. With ``b = (b1, b2, b3)`` along the axes of ``s0`` they are::

        l' = D(s) (l + b1 (1 - n) / (1 + b3))      D(s) = 1 / (gamma (1 + b . s))
        m' = D(s) (m + b2 (1 - n) / (1 + b3))      D0 = D(s0)
        1 - n' = D(s) D0 (1 - n)

    and the phase is ``2 pi (u l' + v m' + w (n' - 1)) frequency / c``, with the baselines as
    the data have them and the frequency that the array measures. Near the phase centre
    ``l' = D0 l``, ``m' = D0 m`` and ``1 - n' = D0^2 (1 - n)``. So the factors are ``D0`` for
    ``u`` and ``v``, and ``D0^2`` for ``w``, times ``FREQUENCY_FACTOR``. They leave out a shift
    of the source by ``D0 ((l^2 + m^2) / 2 (b1, b2) - (b1 l + b2 m) (l, m))``. For a velocity of
    1e-4 this is at most 0.09 mas at 10 arcmin from the phase centre, and 0.28 mas at 18
    arcmin. The gridders use these baselines. The exact prediction takes ``D0`` out of them
    again and uses the apparent directions, for the beams of the antennas as well
    (:mod:`~astroviper.processing_functions.visibility_prediction.point_source_visibilities`).

    The baselines in data of the VLA and of ALMA have no scale, and follow these axes within a
    few arcsec.
    """
    add_array_motion(ps_xdt, ms_data_group_in_name)
    for ms_xdt in ps_xdt.values():
        name = ms_xdt.attrs["data_groups"][ms_data_group_in_name]["uvw"]
        geometry_xdt = ms_xdt["observation_geometry_xds"]
        velocity = geometry_xdt.ARRAY_VELOCITY.variable
        if velocity.attrs.get("scaled_uvw") == name:
            continue
        scale = apparent_uvw_scale(
            velocity.values,
            geometry_xdt.PHASE_CENTER_RA_DEC.values,
            geometry_xdt.FREQUENCY_FACTOR.values,
        )
        uvw = ms_xdt[name]
        scaled = uvw.variable * xr.Variable(("time", "uvw_label"), scale)
        ms_xdt[name] = uvw.copy(data=scaled.transpose(*uvw.dims).data)
        geometry_xdt["ARRAY_VELOCITY"] = xr.Variable(
            velocity.dims, velocity.values, {**velocity.attrs, "scaled_uvw": name}
        )


def add_array_motion(
    ps_xdt: xr.DataTree | dict[str, xr.DataTree], ms_data_group_in_name: str
) -> None:
    """Keep the velocity of the array with the data, and check that the baselines do not have
    the scale of :func:`scale_uvw_by_aberration` from another program.

    Parameters
    ----------
    ps_xdt : xr.DataTree or dict of xr.DataTree
        As for :func:`scale_uvw_by_aberration`. The geometry gets the results of
        :func:`array_motion`: ``ARRAY_VELOCITY[time, cartesian_pos_label]``, the velocity of
        the array, and ``FREQUENCY_FACTOR[time]``. A Measurement Set that has these variables
        already stays as it is. The baselines are not changed, and only those of at most three
        integrations are read.
    ms_data_group_in_name : str
        Data group of the baselines (its role ``uvw``).

    Raises
    ------
    KeyError
        If a Measurement Set has no ``observation_geometry_xds``. Then nothing is changed.
    ValueError
        If the times are not in unix seconds, UTC, if the attribute ``observer`` of
        ``frequency`` is not ``"TOPO"``, ``"BARY"``, ``"lsrk"`` or ``"lsrd"``, or if the
        baselines have the scale already. This is so if it differs from 1 by more than 1e-5,
        and their lengths are nearer to it than to the distances between the antennas. Then
        nothing is changed.
    """
    motions = {}
    for ms_name, ms_xdt in ps_xdt.items():
        try:
            motions[ms_name] = _motion_of_array(ms_xdt, ms_data_group_in_name)
        except (KeyError, ValueError) as error:
            error.add_note(f"This is about the Measurement Set {ms_name!r}.")
            raise
    for ms_name, motion in motions.items():
        if motion is None:
            continue
        velocity, frequency_factor = motion
        geometry_xdt = ps_xdt[ms_name]["observation_geometry_xds"]
        geometry_xdt["ARRAY_VELOCITY"] = xr.Variable(
            ("time", "cartesian_pos_label"),
            velocity,
            {"units": "speed of light", "frame": "icrs"},
        )
        geometry_xdt["FREQUENCY_FACTOR"] = xr.Variable("time", frequency_factor)


def array_motion(
    time: np.ndarray,
    site_position: np.ndarray,
    phase_center_ra_dec: np.ndarray,
    frequency_observer: str,
) -> tuple[np.ndarray, np.ndarray]:
    """The velocity of an array, and the frequencies that it measures.

    Parameters
    ----------
    time : np.ndarray, [n_time]
        UTC times (unix seconds or ISO strings).
    site_position : np.ndarray, [3], m
        ITRF geocentric position of the array.
    phase_center_ra_dec : np.ndarray, [n_time | 1, 2], rad
        In ICRS or FK5, whose axes are the same to 1e-7 rad.
    frequency_observer : {"TOPO", "BARY", "lsrk", "lsrd"}
        The observer of the frequencies of the data (:func:`check_frequency_observer`).

    Returns
    -------
    velocity : np.ndarray, [n_time, 3]
        Against the barycentre of the solar system, in units of the speed of light, along the
        axes of ICRS.
    frequency_factor : np.ndarray, [n_time]
        The frequency that the array measures, over that of the data. It is 1 for the array
        itself (TOPO). Frequencies that were converted to those of an observer at rest are
        ``D0 / Dr`` times as large as the measured ones, with ``D0`` the
        :func:`~astroviper.processing_functions.coordinates.calculate_parallactic_angles.aberration_scale`
        of the array at the phase centre, and ``Dr`` that of the velocity of this observer: 0
        for the barycentre (BARY), and 20 or 17 km/s for the local standards of rest (lsrk,
        lsrd). Then the factor is ``Dr / D0``.
    """
    velocity = calculate_antenna_velocities(time, np.asarray(site_position)[None])[:, 0]
    if frequency_observer == "TOPO":
        return velocity, np.ones(len(velocity))
    of_observer, of_array = (
        aberration_scale(b, phase_center_ra_dec)
        for b in (_velocity_at_rest(frequency_observer), velocity)
    )
    return velocity, of_observer / of_array


def apparent_uvw_scale(
    velocity: np.ndarray,
    phase_center_ra_dec: np.ndarray,
    frequency_factor: np.ndarray | float = 1.0,
) -> np.ndarray:
    """The factors of :func:`scale_uvw_by_aberration` for ``u``, ``v`` and ``w``.

    Parameters
    ----------
    velocity : np.ndarray, [n_time, 3]
    frequency_factor : np.ndarray, [n_time]
        Both from :func:`array_motion`.
    phase_center_ra_dec : np.ndarray, [n_time | 1, 2], rad

    Returns
    -------
    np.ndarray, [n_time, 3]
        ``D0``, ``D0`` and ``D0^2``, times ``frequency_factor``.
    """
    of_array = aberration_scale(velocity, phase_center_ra_dec)
    of_u = frequency_factor * of_array
    return np.stack([of_u, of_u, of_u * of_array], axis=-1)


def interval_width(coordinate: xr.DataArray, name: str) -> float:
    """The length of an integration, or the width of a channel.

    Parameters
    ----------
    coordinate : xr.DataArray
        ``time`` or ``frequency`` of a Measurement Set v4.
    name : {"integration_time", "channel_width"}
        The attribute of ``coordinate`` with this quantity.

    Returns
    -------
    float, s or Hz
        One number for all integrations or channels, 0 if the attribute does not tell it.
    """
    quantity = coordinate.attrs.get(name) or {"data": 0.0}
    return abs(float(np.nan_to_num(np.max(quantity["data"]))))


def effective_integration_times(
    ms_xdt: xr.DataTree, ms_data_group_in_name: str
) -> np.ndarray:
    """How long each integration of an MSv4 is, without the time for which data are missing.

    Parameters
    ----------
    ms_xdt : xr.DataTree
        One Measurement Set v4.
    ms_data_group_in_name : str
        Data group of the flags (its role ``flag``).

    Returns
    -------
    np.ndarray, [n_time], s
        The median of ``EFFECTIVE_INTEGRATION_TIME`` over the samples of an integration that
        are not flagged. Without this variable, or without such a sample, it is the attribute
        ``integration_time`` of ``time`` (:func:`interval_width`).
    """
    nominal = interval_width(ms_xdt.time, "integration_time")
    if "EFFECTIVE_INTEGRATION_TIME" not in ms_xdt.data_vars:
        return np.full(ms_xdt.sizes["time"], nominal)
    length = ms_xdt["EFFECTIVE_INTEGRATION_TIME"].transpose("time", "baseline_id", ...)
    is_flagged = ms_xdt[ms_xdt.attrs["data_groups"][ms_data_group_in_name]["flag"]]
    other_dims = [dim for dim in is_flagged.dims if dim not in length.dims]
    is_flagged = is_flagged.all(other_dims)
    counts = ((length > 0.0) & ~is_flagged).transpose(*length.dims)
    length = np.ma.masked_array(length.values, ~counts.values)
    of_time = np.ma.median(length.reshape(len(length), -1), axis=1)
    return np.ma.filled(of_time, nominal)


def calculate_pointing_motion(
    time: np.ndarray,
    pointing_ra_dec: np.ndarray,
    integration_time: float | np.ndarray,
    nominal_integration_time: float = 0.0,
) -> np.ndarray:
    """The way of the antennas over the sky within an integration.

    Parameters
    ----------
    time : np.ndarray, [n_time], s
        In increasing order.
    pointing_ra_dec : np.ndarray, [n_time, n_antenna, 2], rad
        Directions in which the antennas point, NaN where they are not known.
    integration_time : float or np.ndarray, [n_time], s
        Length of the integrations.
    nominal_integration_time : float, s, optional
        Their length with the time for which data are missing, if this is longer. It tells
        whether there is a gap between two integrations.

    Returns
    -------
    np.ndarray, [n_time, 2], rad
        To the east and to the north, the median over the antennas. NaN where it is not
        known: for an integration without a neighbour, and without a direction.

    Notes
    -----
    The way of an antenna is the mean of the steps from the integration before and to the one
    after, if these follow without a gap. Where one of the steps is less than half as long as
    the other one, the antenna starts or stops there, and the shorter one counts. A step over
    a gap does not count, because an antenna that goes to another pointing between two
    integrations takes time for this.

    The prediction moves the antennas on a great circle. In a scan along a parallel of
    declination their mean direction in an integration is ``way**2 * tan(dec) / 24`` beside it.
    For 1.5 arcmin in an integration at 3 GHz this changes a source at the half power point of
    a VLA antenna by 1e-6 at the declination 12 degrees, and by 9e-6 at 60 degrees.
    """
    length = np.broadcast_to(np.asarray(integration_time, np.float64), np.shape(time))
    nominal = np.maximum(length, nominal_integration_time)
    without_gap = _NO_GAP * 0.5 * (nominal[1:] + nominal[:-1]) + _TIME_ROUNDING
    interval = np.diff(time)
    interval[~((interval > 0) & (interval <= without_gap))] = np.nan
    # The steps from the integration before and to the one after, along the axes of this one.
    steps = np.full((2, *pointing_ra_dec.shape), np.nan)
    before, after = pointing_ra_dec[:-1], pointing_ra_dec[1:]
    steps[0, 1:] = -(length[1:] / interval)[:, None, None] * sin_project(after, before)
    steps[1, :-1] = (length[:-1] / interval)[:, None, None] * sin_project(before, after)
    distance = np.linalg.norm(steps, axis=-1)
    counts = 0.5 * distance <= np.fmin(distance[0], distance[1])
    n_steps = counts.sum(axis=0)[..., None]
    way = np.sum(steps, axis=0, where=counts[..., None]) / np.maximum(n_steps, 1)
    unknown = np.broadcast_to(n_steps == 0, way.shape)
    return np.ma.median(np.ma.masked_array(way, unknown), axis=1).filled(np.nan)


def check_frequency_observer(observer: str | None) -> str:
    """The observer of the frequencies of an MSv4, whose velocity must be known for the
    aberration (:func:`array_motion`).

    Parameters
    ----------
    observer : str or None
        The attribute ``observer`` of ``frequency``, ``None`` if there is none.

    Returns
    -------
    {"TOPO", "BARY", "lsrk", "lsrd"}
        ``observer``.

    Raises
    ------
    ValueError
        For another one.
    """
    if observer not in _FREQUENCY_OBSERVERS:
        raise ValueError(
            "The aberration needs the observer of the frequencies: the attribute observer "
            f"of frequency must be one of {_FREQUENCY_OBSERVERS}, got {observer!r}."
        )
    return observer


def _motion_of_array(ms_xdt, ms_data_group_in_name):
    """The velocity and the frequency factor of an MSv4 for :func:`add_array_motion`;
    ``None`` if its geometry has them already."""
    if "observation_geometry_xds" not in ms_xdt.children:
        raise KeyError(
            "The Measurement Set has no observation_geometry_xds: call "
            "add_observation_geometry first."
        )
    geometry_xds = ms_xdt["observation_geometry_xds"].dataset
    if "ARRAY_VELOCITY" in geometry_xds:
        return None
    observer = check_frequency_observer(ms_xdt.frequency.attrs.get("observer"))
    _check_time(ms_xdt.time, "time")
    antenna_xds = ms_xdt["antenna_xds"].dataset
    position = antenna_xds.ANTENNA_POSITION.transpose("antenna_name", ...).values
    phase_center = geometry_xds.PHASE_CENTER_RA_DEC.values
    velocity, frequency_factor = array_motion(
        ms_xdt.time.values,
        observatory_position(_telescope_name(antenna_xds), position),
        phase_center,
        observer,
    )
    uvw = ms_xdt[ms_xdt.attrs["data_groups"][ms_data_group_in_name]["uvw"]]
    _refuse_scaled_baselines(
        uvw.transpose("time", "baseline_id", ...),
        position,
        baseline_antennas(ms_xdt),
        aberration_scale(velocity, phase_center),
    )
    return velocity, frequency_factor


def _refuse_scaled_baselines(uvw, antenna_position, antennas, scale):
    """Refuse baselines ``uvw[time, baseline_id, uvw_label]`` (m) that have the scale of the
    apparent sky already.

    The longest quarter of the baselines of at most three integrations is compared with the
    distances between the ``antenna_position`` (``[n_antenna, 3]``, m) of the two
    ``antennas``. ``scale`` is ``[n_time]``. Without distances, or with other ones than
    those of the data, nothing can be told.
    """
    length = np.linalg.norm(np.subtract(*antenna_position[np.stack(antennas)]), axis=-1)
    known = np.flatnonzero(length > 0)
    longest = known[np.argsort(length[known])[-max(1, known.size // 4) :]]
    times = np.flatnonzero(np.abs(scale - 1.0) > _VISIBLE_SCALE)
    if not (longest.size and times.size):
        return
    times = times[np.unique([0, times.size // 2, times.size - 1])]
    of_data = np.linalg.norm(uvw[times, longest].values, axis=-1) / length[longest]
    has_data = np.isfinite(of_data).any(axis=1)
    if not has_data.any():
        return
    ratio, scale = np.nanmedian(of_data[has_data], axis=1), scale[times[has_data]]
    is_comparable = np.abs(ratio - 1.0).max() < _LARGEST_SCALE
    if is_comparable and np.median((ratio - 1.0) / (scale - 1.0)) > 0.5:
        raise ValueError(
            "The baselines have the scale of the aberration already: their lengths differ from "
            f"the distances between the antennas by {ratio[0] - 1.0:+.2e} of these, and the "
            f"scale would change them by {scale[0] - 1.0:+.2e}. Leave 'aberration' out of "
            "data_effects."
        )


def _velocity_at_rest(observer):
    """``[3]`` velocity against the barycentre, in units of the speed of light, along the
    axes of ICRS, of an observer at rest in the frame ``observer`` of frequencies."""
    import astropy.units as u
    from astropy.constants import c
    from astropy.coordinates import (
        ICRS,
        CartesianDifferential,
        CartesianRepresentation,
    )

    from astroviper.processing_functions.visibility_manipulation.ms_spectral_frame_conversion import (
        frame_from_str,
    )

    at_rest = CartesianRepresentation(
        np.zeros(3) * u.m,
        differentials=CartesianDifferential(np.zeros(3) * u.m / u.s),
    )
    in_icrs = frame_from_str(observer)(at_rest).transform_to(ICRS()).cartesian
    return (in_icrs.differentials["s"].d_xyz / c).to_value(u.dimensionless_unscaled)


def _make_geometry_xds(
    ms_xdt,
    ms_data_group_in_name,
    direction_frame,
    n_beam_model,
    beam_model_map,
    pointing,
    parallactic_angle_site,
):
    """The dataset of :func:`add_observation_geometry` for an MSv4 and the step of its
    pointing table, or ``None`` if the MSv4 has the dataset with the same settings."""
    field_dataset_name = _field_dataset_name(ms_xdt, ms_data_group_in_name)
    antenna_xds = ms_xdt["antenna_xds"].dataset
    antenna_name = antenna_xds.antenna_name.values
    beam_model = beam_model_of_antennas(beam_model_map, antenna_name, n_beam_model)
    settings = {
        "frame": direction_frame,
        "field_and_source": field_dataset_name,
        "pointing": pointing,
        "parallactic_angle_site": _resolve_parallactic_angle_site(
            antenna_xds, parallactic_angle_site
        ),
    }
    if "observation_geometry_xds" in ms_xdt.children:
        xds = ms_xdt["observation_geometry_xds"].dataset
        present = {**xds.attrs, "beam_model_map": xds.BEAM_MODEL_MAP.values.tolist()}
        wanted = {**settings, "beam_model_map": beam_model.tolist()}
        if present != wanted:
            raise ValueError(
                "The Measurement Set has an observation_geometry_xds with other "
                f"settings: {present}, not {wanted}."
            )
        return None
    geometry, sample_step = _geometry_and_sample_step(
        ms_xdt, ms_data_group_in_name, direction_frame, pointing, parallactic_angle_site
    )
    ra_dec = {"type": "sky_coord", "units": "rad", "frame": direction_frame}
    geometry_xds = xr.Dataset(
        {
            "PHASE_CENTER_RA_DEC": (
                ("time", "sky_dir_label"),
                geometry["phase_center_ra_dec"],
                ra_dec,
            ),
            "POINTING_RA_DEC": (
                ("time", "antenna_name", "sky_dir_label"),
                geometry["pointing_ra_dec"],
                ra_dec,
            ),
            "ZENITH_DIRECTION": (
                ("time", "antenna_name", "cartesian_pos_label"),
                geometry["zenith_direction"],
                {"frame": direction_frame},
            ),
            "ANTENNA_RECEPTOR_ANGLE": (
                "antenna_name",
                geometry["antenna_receptor_angle"],
                {"units": "rad"},
            ),
            "BEAM_MODEL_MAP": ("antenna_name", beam_model),
        },
        coords={
            "antenna_name": antenna_name,
            "sky_dir_label": ["ra", "dec"],
            "cartesian_pos_label": ["x", "y", "z"],
        },
        attrs=settings,
    )
    return geometry_xds, sample_step


def _field_dataset_name(ms_xdt, ms_data_group_in_name):
    """The name of the field and source dataset of a data group. Refuses an MSv4 without
    it, without ``antenna_xds`` or without a coordinate of the observation."""
    data_groups = ms_xdt.attrs.get("data_groups", {})
    if "field_and_source" not in data_groups.get(ms_data_group_in_name, {}):
        raise KeyError(
            f"The data group {ms_data_group_in_name!r} does not name a field_and_source "
            f"dataset; the data groups are {data_groups}."
        )
    field_dataset_name = data_groups[ms_data_group_in_name]["field_and_source"]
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
        if name not in ms_xdt.dataset.coords
    ]
    if missing:
        raise KeyError(
            f"The Measurement Set has no {missing}; the loaders keep the sub-datasets "
            "and field_name with load_sub_datasets=True."
        )
    return field_dataset_name


def _telescope_name(antenna_xds):
    return str(antenna_xds.attrs.get("overall_telescope_name", "unknown"))


def _resolve_parallactic_angle_site(antenna_xds, parallactic_angle_site):
    """The site itself, or that of the telescope for ``None``."""
    if parallactic_angle_site is None:
        return default_parallactic_angle_site(_telescope_name(antenna_xds))
    return parallactic_angle_site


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


def _read_angles(direction, label_dimension, name, frames=DIRECTION_FRAMES):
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
    site_position = observatory_position(_telescope_name(antenna_xds), antenna_position)
    site = _resolve_parallactic_angle_site(antenna_xds, parallactic_angle_site)
    return tuple(
        azimuth_axis_positions(antenna_position, site_position, site, kind)
        for kind in (mount, "ALT-AZ")
    )


def _antenna_pointings(
    time,
    integration_time,
    antenna_name,
    pointing_xds,
    horizon_position,
    direction_frame,
):
    """``[n_time, n_antenna, 2]`` directions (rad) of the antennas ``antenna_name`` at
    ``time`` ([n_time], unix seconds), from the pointing table; NaN where it does not tell
    them. Azimuth and elevation are over the horizons at ``horizon_position`` ([n_antenna,
    3], ITRF, m). And the step (s) of the table."""
    if "POINTING_BEAM" not in pointing_xds:
        raise ValueError(
            "The pointing table (pointing_xds) has no POINTING_BEAM. "
            "pointing='phase_center' lets every antenna point at the phase centre."
        )
    name = "pointing_xds.POINTING_BEAM"
    beam = pointing_xds["POINTING_BEAM"]
    time_dimension = "time" if "time" in beam.dims else "time_pointing"
    if set(beam.dims) != {time_dimension, "antenna_name", "local_sky_dir_label"}:
        raise ValueError(
            f"{name} must have the dimensions time or "
            "time_pointing, antenna_name and local_sky_dir_label, got "
            f"{beam.dims}."
        )
    _check_time(beam[time_dimension], f"pointing_xds.{time_dimension}")
    sample_time = beam[time_dimension].values
    # An antenna that the table does not have gets NaN: it has no sample.
    in_table = np.flatnonzero(np.isin(antenna_name, beam.antenna_name.values))
    rows = _positions_of_names(
        xr.DataArray(antenna_name[in_table]),
        beam.antenna_name,
        "pointing_xds.antenna_name",
    )
    beam = beam.drop_vars(time_dimension).transpose(time_dimension, ...)

    def read(samples):
        block = beam.isel({time_dimension: samples, "antenna_name": rows})
        return _read_angles(block, "local_sky_dir_label", name, _POINTING_FRAMES)

    _, frame = read(slice(0, 0))
    angles = np.full((time.size, antenna_name.size, 2), np.nan)
    angles[:, in_table], sample_step = _interpolate_directions(
        time,
        integration_time,
        sample_time,
        lambda samples: read(samples)[0],
        in_table.size,
        _samples_per_block(beam, time_dimension),
        pointing_xds.attrs.get("sample_step"),
    )
    is_known = np.isfinite(angles).all(axis=-1)
    # The conversions are for finite angles.
    angles[~is_known] = 0.0
    n_time = max(1, _DIRECTIONS_PER_BLOCK // max(1, antenna_name.size))
    for start in range(0, time.size, n_time):
        block = slice(start, start + n_time)
        if frame == "altaz":
            angles[block] = _convert_azimuth_elevation(
                angles[block], time[block], horizon_position, direction_frame
            )
        else:
            angles[block] = _convert_ra_dec(angles[block], frame, direction_frame)
    angles[~is_known] = np.nan
    return angles, sample_step


def _samples_per_block(beam, time_dimension):
    """How many samples of a pointing table to read at once. Those of a stored one are whole
    chunks, because a part of a chunk needs all of it."""
    n_sample = max(1, beam.sizes[time_dimension])
    n_block = max(1, _ANGLES_PER_BLOCK // max(1, beam.size // n_sample))
    chunks = beam.chunksizes.get(time_dimension) or [
        (beam.encoding.get("preferred_chunks") or {}).get(time_dimension, 1)
    ]
    return max(1, n_block // chunks[0]) * chunks[0]


def _interpolate_directions(
    time, integration_time, sample_time, read, n_antenna, n_block, sample_step=None
):
    """Directions of the antennas at ``time`` from samples at other times.

    Parameters
    ----------
    time : np.ndarray, [n_time], s
    integration_time : float, s
    sample_time : np.ndarray, [n_sample], s
    read : callable
        ``read(samples)`` returns ``[n, n_antenna, 2]``, longitude and latitude (rad) in any
        frame, for some samples: a slice or their numbers. A sample with a NaN, also in its
        time, is missing.
    n_antenna : int
    n_block : int
        Samples to read at once.
    sample_step : float, s, optional
        The step of the table, if the samples are only a part of it.

    Returns
    -------
    np.ndarray, [n_time, n_antenna, 2], rad
        NaN where samples of an antenna are missing for more than an integration
        (:func:`calculate_observation_geometry`, Notes).
    float, s
        The step of the table.
    """
    in_order = np.argsort(sample_time, kind="stable")
    in_order = in_order[np.isfinite(sample_time[in_order])]
    is_sorted = np.array_equal(in_order, np.arange(in_order.size))
    has_sample = np.empty((in_order.size, n_antenna), dtype=bool)
    by_time = np.argsort(time, kind="stable")
    wanted = time[by_time]
    # The samples before and after each time. They are the same one at an equal time and
    # outside the samples.
    times = np.full((2, n_antenna, time.size), np.nan)
    directions = np.full((2, n_antenna, time.size, 2), np.nan)
    # Of each antenna its last sample of the blocks before, and the number of the times that
    # are not later than it.
    last = [(np.empty(0), np.empty((0, 2)))] * n_antenna
    n_done = np.zeros(n_antenna, dtype=int)
    for start in range(0, in_order.size, n_block):
        block = slice(start, min(start + n_block, in_order.size))
        angles = read(block if is_sorted else in_order[block])
        of_block = np.isfinite(angles).all(axis=-1)
        has_sample[block] = of_block
        for antenna in np.flatnonzero(of_block.any(axis=0)):
            own = np.flatnonzero(of_block[:, antenna])
            own_time = np.append(last[antenna][0], sample_time[in_order[block][own]])
            own_angles = np.concatenate([last[antenna][1], angles[own, antenna]])
            first, stop = (
                n_done[antenna],
                np.searchsorted(wanted, own_time[-1], "right"),
            )
            after = np.searchsorted(own_time, wanted[first:stop])
            before = np.maximum(after - 1, 0)
            before = np.where(own_time[after] == wanted[first:stop], after, before)
            for number, samples in enumerate((before, after)):
                times[number, antenna, by_time[first:stop]] = own_time[samples]
                directions[number, antenna, by_time[first:stop]] = own_angles[samples]
            last[antenna] = own_time[-1:].copy(), own_angles[-1:].copy()
            n_done[antenna] = stop
        del angles  # before the next block is read
    for antenna, (own_time, own_angles) in enumerate(last):
        if own_time.size:
            times[:, antenna, by_time[n_done[antenna] :]] = own_time
            directions[:, antenna, by_time[n_done[antenna] :]] = own_angles

    if sample_step is None:
        sample_step = _step_of_samples(sample_time[in_order], has_sample)
    largest_gap, holds = _limits_of_samples(sample_step, integration_time)
    angles = np.full((time.size, n_antenna, 2), np.nan)
    for antenna in range(n_antenna):
        (before, after), of_antenna = times[:, antenna], directions[:, antenna]
        nearest = (np.abs(after - time) < np.abs(time - before)).astype(int)
        distance = np.abs(np.where(nearest, after, before) - time)
        is_near = np.flatnonzero(distance <= holds)
        angles[is_near, antenna] = of_antenna[nearest[is_near], is_near]

        between = np.flatnonzero((before < after) & (after - before <= largest_gap))
        before, after = before[between], after[between]
        weight = (time[between] - before) / (after - before)
        weight = weight[:, None]
        x, y, z = (
            (1.0 - weight) * directional_cosines(of_antenna[0, between])
            + weight * directional_cosines(of_antenna[1, between])
        ).T
        angles[between, antenna, 0] = np.mod(np.arctan2(x, -y), 2.0 * np.pi)
        angles[between, antenna, 1] = np.arctan2(z, np.hypot(x, y))
    return angles, sample_step


def _step_of_samples(sample_time, has_sample):
    """The step (s) of a pointing table with ascending times, from the samples
    ``has_sample[n_sample, n_antenna]`` of its antennas; 0 if no antenna has two of them."""
    steps = []
    for antenna in range(has_sample.shape[1]):
        own = has_sample[:, antenna]
        if antenna and np.array_equal(own, has_sample[:, antenna - 1]):
            continue
        step = np.diff(sample_time[own])
        # Neither the gaps of the table nor two samples at one time change the quartile.
        if step.any():
            steps.append(float(np.quantile(step[step > 0], 0.25, method="lower")))
    return min(steps, default=0.0)


def _limits_of_samples(sample_step, integration_time):
    """The longest time (s) between two samples without a missing one, and how long before
    and after a sample the antenna points at its direction."""
    largest_gap = max(_LARGEST_STEP * sample_step, integration_time) + _TIME_ROUNDING
    return largest_gap, _SAMPLE_HOLDS_FOR * sample_step + _TIME_ROUNDING
