"""The section of a report on the input of an imaging run, and the facts of the input that
other sections name."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

# At most this many Measurement Sets are rows of the table, and at most this many entries
# of a list, such as the names of the fields, are in one of its cells.
MAX_SUMMARY_ROWS = 50
MAX_CELL_ENTRIES = 12
# At most this many visibilities (times and baselines) are read for the shortest baseline
# and the coverage of the uv plane; of more, times that are spread evenly. A figure gets
# at most so many of them.
_MAX_UVW_READ = 5_000_000
_MAX_UVW_KEPT = 200_000
# The motion of the antennas is found from so many Measurement Sets, spread evenly.
_MAX_SETS_WITH_POINTINGS = 8


class RunInput(NamedTuple):
    """What the report of a run tells of its input.

    Attributes
    ----------
    ps_store : str
    scan_intents : list of str or None
        Those of the run.
    data_group : str
        The data group that the run imaged.
    summary : pandas.DataFrame
        A row for each Measurement Set, from ``ps_xdt.xr_ps.summary``.
    data_groups : dict
        ``{Measurement Set: {data group: {role: variable}}}``.
    telescope : str
    n_antennas : int
        The largest number of antennas of a Measurement Set.
    time_range : tuple of float
        The start of the first integration and the end of the last one in seconds since
        1970, UTC.
    n_integrations : int
        Those at the same time in several Measurement Sets count once.
    time_on_source : float
        The seconds that these integrations take together.
    integration_time : float or None
        The median of their lengths in seconds.
    n_samples : int
        The visibilities of two different antennas in all channels, also the flagged ones,
        but not those that a Measurement Set lacks: a time without a baseline.
    spectral_windows : list of tuple
        ``(first channel, last channel, number of channels, width of a channel)`` of the
        different spectral windows, the frequencies in Hz.
    centre : str
        The field in the middle and its phase centre in words.
    centre_direction : astropy.coordinates.SkyCoord
    uvw : numpy.ndarray, [n, 3]
        Baselines in metres, a sample of all visibilities.
    shortest_baseline, longest_baseline : float
        The shortest and the longest projected baseline in metres, NaN without any.
    dish_diameter : float or None
        The median of the diameters of the antennas in metres.
    pointing_motion : float or None
        How far the antennas move over the sky in an integration, in radians. ``None``
        without a pointing table that tells it.
    """

    ps_store: str
    scan_intents: list | None
    data_group: str
    summary: object
    data_groups: dict
    telescope: str
    n_antennas: int
    time_range: tuple
    n_integrations: int
    time_on_source: float
    integration_time: float | None
    n_samples: int
    spectral_windows: list
    centre: str
    centre_direction: object
    uvw: np.ndarray
    shortest_baseline: float
    longest_baseline: float
    dish_diameter: float | None
    pointing_motion: float | None

    @property
    def fields(self):
        """The names of the fields."""
        names = [np.ravel(name) for name in self.summary["field_name"]]
        return list(dict.fromkeys(str(name) for name in np.concatenate(names)))

    @property
    def channel_width(self):
        """The width of the widest channels in Hz, ``None`` if it is not known."""
        width = np.max([width for *_, width in self.spectral_windows])
        return float(width) if width > 0 else None


def read_input(parameters):
    """Read what a report tells of the input of a run.

    Parameters
    ----------
    parameters : dict or None
        The arguments of the run: ``ps_store``, ``scan_intents``,
        ``processing_set_data_group_name`` and ``msv2_open_options`` are used.

    Returns
    -------
    RunInput or None
        ``None`` without parameters.
    """
    from astroviper.utils.data_tree import release_data_tree

    if parameters is None:
        return None
    group = parameters.get("processing_set_data_group_name", "corrected")
    ps_xdt = _open(parameters)
    try:
        summary = ps_xdt.xr_ps.summary(data_group_name=group)
        sets = [ps_xdt[name] for name in ps_xdt]
        antennas = [ms_xdt["antenna_xds"] for ms_xdt in sets]
        lengths = [_lengths_of_the_integrations(ms_xdt) for ms_xdt in sets]
        time_range, n_integrations, time_on_source = _integrations(sets, lengths)
        integration_time = float(np.median(np.concatenate(lengths)))
        centre, direction = _centre(ps_xdt, group)
        uvw, shortest, longest = _baselines(sets, group)
        return RunInput(
            ps_store=parameters["ps_store"],
            scan_intents=parameters.get("scan_intents"),
            data_group=group,
            summary=summary,
            data_groups={
                name: dict(ps_xdt[name].attrs.get("data_groups", {})) for name in ps_xdt
            },
            telescope=str(antennas[0].attrs.get("overall_telescope_name", "")),
            n_antennas=max(xds.sizes["antenna_name"] for xds in antennas),
            time_range=time_range,
            n_integrations=n_integrations,
            time_on_source=time_on_source,
            integration_time=integration_time if integration_time > 0 else None,
            n_samples=sum(_n_samples(ms_xdt, group) for ms_xdt in sets),
            spectral_windows=sorted({_spectral_window(ms_xdt) for ms_xdt in sets}),
            centre=centre,
            centre_direction=direction,
            uvw=uvw,
            shortest_baseline=shortest,
            longest_baseline=longest,
            dish_diameter=_dish_diameter(antennas),
            pointing_motion=_pointing_motion(sets, group),
        )
    finally:
        release_data_tree(ps_xdt)


def _open(parameters):
    """The input of a run, lazily opened as the run opened it."""
    from xradio.measurement_set import open_processing_set

    from astroviper.utils.io.measurement_set_v2 import is_measurement_set_v2
    from astroviper.utils.io.measurement_set_v2_input import open_processing_set_msv2

    ps_store, scan_intents = parameters["ps_store"], parameters.get("scan_intents")
    if is_measurement_set_v2(ps_store):
        return open_processing_set_msv2(
            ps_store,
            scan_intents=scan_intents,
            msv2_open_options=parameters.get("msv2_open_options"),
        )
    return open_processing_set(ps_store, scan_intents=scan_intents)


def _integrations(sets, lengths):
    """The start of the first and the end of the last integration, the number of the
    integrations and the seconds that they take together, from their ``lengths`` in each
    set. No second counts twice."""
    times = [np.asarray(ms_xdt["time"].values, dtype=np.float64) for ms_xdt in sets]
    time, length = np.concatenate(times), np.concatenate(lengths)
    # The same time in two sets may differ by its rounding.
    n_integrations = len(np.unique(np.round(time, 3)))
    order = np.argsort(time - 0.5 * length)
    start = (time - 0.5 * length)[order]
    end = np.maximum.accumulate((time + 0.5 * length)[order])
    counted = np.append(start[0], end[:-1])
    seconds = float(np.sum(end - np.maximum(start, counted), where=end > counted))
    return (float(start[0]), float(end[-1])), n_integrations, seconds


def _lengths_of_the_integrations(ms_xdt):
    """The seconds of each integration of a set: the longest one of its baselines, because
    the last one of a scan of averaged data is shorter than the others. A set that does not
    tell them has one length for all."""
    time = np.asarray(ms_xdt["time"].values, dtype=np.float64)
    length = ms_xdt["time"].attrs.get("integration_time")
    length = length.get("data") if isinstance(length, dict) else length
    if length is None or not np.ravel(length)[0] > 0:
        length = np.median(np.diff(time)) if time.size > 1 else 0.0
    lengths = np.full(time.size, float(np.ravel(length)[0]))
    if "EFFECTIVE_INTEGRATION_TIME" in ms_xdt:
        longest = ms_xdt["EFFECTIVE_INTEGRATION_TIME"].max("baseline_id").values
        np.copyto(lengths, longest, where=longest > 0)
    return lengths


def _n_samples(ms_xdt, group):
    """The visibilities of a set, without those of an antenna with itself and without those
    of the pairs of a time and a baseline that were not observed, which have no uvw."""
    first, second = (
        ms_xdt[f"baseline_antenna{number}_name"].values for number in (1, 2)
    )
    u = ms_xdt[ms_xdt.attrs["data_groups"][group]["uvw"]].isel(uvw_label=0)
    n_times = np.isfinite(u).sum("time").values
    return int(np.sum(n_times, where=first != second)) * ms_xdt.sizes["frequency"]


def _spectral_window(ms_xdt):
    """``(first channel, last channel, number of channels, width of a channel)``."""
    frequency = np.asarray(ms_xdt["frequency"].values, dtype=np.float64)
    width = ms_xdt["frequency"].attrs.get("channel_width")
    width = width.get("data") if isinstance(width, dict) else width
    if width is None:
        width = np.abs(np.diff(frequency)).mean() if frequency.size > 1 else np.nan
    return frequency.min(), frequency.max(), frequency.size, float(np.mean(width))


def _centre(ps_xdt, group):
    """The field in the middle with its phase centre, in words and as a direction."""
    from astropy.coordinates import SkyCoord

    combined = ps_xdt.xr_ps.get_combined_field_and_source_xds(group)
    name = combined.attrs.get("center_field_name")
    direction = combined.FIELD_PHASE_CENTER_DIRECTION
    frame = str(direction.attrs.get("frame", "icrs")).lower()
    centre = SkyCoord(*direction.sel(field_name=name).values, unit="rad", frame=frame)
    n_fields = combined.sizes.get("field_name", 1)
    text = (
        f"The centre field {name} (of {n_fields}) has its phase centre at "
        f"{centre.to_string('hmsdms', precision=3)} ({frame})"
    )
    return text, centre


def _dish_diameter(antennas):
    """The median of the diameters of the antennas in metres, ``None`` if a set does not
    tell them."""
    name = "ANTENNA_DISH_DIAMETER"
    if not all(name in antenna_xds for antenna_xds in antennas):
        return None
    diameter = np.median(np.concatenate([xds[name].values for xds in antennas]))
    return float(diameter) if diameter > 0 else None


def _pointing_motion(sets, group):
    """How far the antennas move over the sky in an integration, in radians: the median over
    the integrations of a few sets, ``None`` if their pointing tables do not tell it."""
    from astroviper.processing_functions.coordinates.observation_geometry import (
        calculate_observation_geometry,
        calculate_pointing_motion,
        interval_width,
    )

    sets = [ms_xdt for ms_xdt in sets if "pointing_xds" in ms_xdt.children]
    chosen = np.linspace(0, len(sets) - 1, min(len(sets), _MAX_SETS_WITH_POINTINGS))
    ways = [np.empty(0)]
    for number in chosen.round().astype(int):
        ms_xdt = sets[number]
        try:
            pointing = calculate_observation_geometry(ms_xdt, group, "icrs")
        except (KeyError, ValueError):  # a table that the imagers do not read either
            continue
        motion = calculate_pointing_motion(
            ms_xdt["time"].values,
            pointing["pointing_ra_dec"],
            _lengths_of_the_integrations(ms_xdt),
            interval_width(ms_xdt["time"], "integration_time"),
        )
        ways.append(np.hypot(*motion.T))
    ways = np.concatenate(ways)
    ways = ways[np.isfinite(ways)]
    return float(np.median(ways)) if ways.size else None


def _baselines(sets, group):
    """A sample of the baselines ``[n, 3]`` and the lengths of the shortest and of the
    longest one across the line of sight, in metres."""
    n_visibilities = sum(
        ms_xdt.sizes["time"] * ms_xdt.sizes["baseline_id"] for ms_xdt in sets
    )
    read = max(1, int(np.ceil(n_visibilities / _MAX_UVW_READ)))
    keep = max(1, int(np.ceil(n_visibilities / read / _MAX_UVW_KEPT)))
    kept, shortest, longest = [], np.inf, 0.0
    for ms_xdt in sets:
        uvw = ms_xdt[ms_xdt.attrs["data_groups"][group]["uvw"]]
        uvw = uvw.isel(time=slice(None, None, read)).transpose("time", ..., "uvw_label")
        uvw = np.asarray(uvw.values, dtype=np.float64)
        distance = np.hypot(uvw[..., 0], uvw[..., 1])
        # Not those of an antenna with itself, nor of data that are missing.
        distance = distance[distance > 0]
        shortest = min(shortest, np.min(distance, initial=np.inf))
        longest = max(longest, np.max(distance, initial=0.0))
        # The first time of each set, so that no field is left out.
        kept.append(uvw[::keep].reshape(-1, 3))
    if not longest:
        shortest = longest = np.nan
    return np.concatenate(kept), float(shortest), float(longest)


def add_input(document, run_input, images):
    """The input of the run: for an image of one field this field against the image, and in
    a fold what the Measurement Sets have in common, what differs, and their data groups.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    run_input : RunInput
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
    """
    from astroviper.distributed_applications.reports.figure_style import count_text
    from astroviper.distributed_applications.reports.report import file_name

    document.subsection("Input")
    text = (
        f"The run read {count_text(len(run_input.summary), 'Measurement Sets')} of "
        f"{file_name(run_input.ps_store)}."
    )
    if images.phase_centers is None:
        text += f" {run_input.centre}{_distance_text(run_input, images)}."
    document.text(text)
    with document.fold("The Measurement Sets and their data groups"):
        _add_measurement_sets(document, run_input)


def _add_measurement_sets(document, run_input):
    """The table of the Measurement Sets and the tree of their data groups."""
    import pandas as pd

    from astroviper.distributed_applications.reports.report import add_tree

    summary = run_input.summary.set_index("name")
    n_sets = len(summary)
    texts = summary.map(_cell_text)
    texts = texts.loc[:, ~texts.isin(["", "---"]).all()]
    same = [column for column in texts if texts[column].nunique() == 1]
    document.text(
        "The table of ps_xdt.xr_ps.summary(), for the Measurement Sets with "
        f"scan_intents = {run_input.scan_intents!r}."
    )
    document.table(
        pd.DataFrame(
            {"value": [texts[column].iloc[0] for column in same]},
            index=pd.Index([column.replace("_", " ") for column in same], name=""),
        ),
        caption="The same in all Measurement Sets." if n_sets > 1 else None,
    )
    if n_sets > 1:
        differs = texts.drop(columns=same).head(MAX_SUMMARY_ROWS)
        differs.columns = [column.replace("_", " ") for column in differs]
        document.table(
            differs,
            caption="What differs"
            + (
                f", for the first {MAX_SUMMARY_ROWS} of {n_sets} Measurement Sets."
                if n_sets > MAX_SUMMARY_ROWS
                else "."
            ),
        )
    # The date is that of the conversion or of the first use.
    groups = {
        name: {
            group: {key: value for key, value in variables.items() if key != "date"}
            for group, variables in of_set.items()
        }
        for name, of_set in list(run_input.data_groups.items())[:MAX_SUMMARY_ROWS]
    }
    if len({str(value) for value in groups.values()}) == 1:
        groups = {"all Measurement Sets": next(iter(groups.values()))}
    add_tree(
        document,
        groups,
        caption=f"The data groups (the run imaged {run_input.data_group!r}).",
    )


def _cell_text(value):
    """A cell of the summary: a list of one entry as this entry, and spaces in a list so
    that it can be broken into lines. Of a long list the first and the last entries."""
    if isinstance(value, (list, tuple, np.ndarray)):
        entries = [_cell_text(entry) for entry in value]
        if len(entries) > MAX_CELL_ENTRIES:
            return (
                f"{len(entries)} entries: {', '.join(entries[:3])}, ..., {entries[-1]}"
            )
        return ", ".join(entries)
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


def _distance_text(run_input, images):
    """How far the centre of the image is from the field in the middle."""
    from astropy.coordinates import SkyCoord

    from astroviper.distributed_applications.reports.figure_style import number_text

    if images.centre is None:
        return ""
    direction, frame = images.centre
    image = SkyCoord(*direction, unit="rad", frame=frame)
    distance = run_input.centre_direction.separation(image)
    # Two directions that are the same differ by their rounding.
    if distance.rad < 1e-3 * images.cell_size:
        return ", the centre of the image"
    return (
        f"; the centre of the image is at {image.to_string('hmsdms', precision=3)} "
        f"({frame}), {number_text(distance.arcsec)} arcsec from it"
    )
