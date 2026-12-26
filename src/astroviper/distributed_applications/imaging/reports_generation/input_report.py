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
        The first and the last time in seconds since 1970, UTC.
    spectral_windows : list of tuple
        ``(first channel, last channel, number of channels, width of a channel)`` of the
        different spectral windows, the frequencies in Hz.
    centre : str
        The field in the middle and its phase centre in words.
    centre_direction : astropy.coordinates.SkyCoord
    uvw : numpy.ndarray, [n, 3]
        Baselines in metres, a sample of all visibilities.
    shortest_baseline : float
        The shortest projected baseline in metres, NaN without any.
    """

    ps_store: str
    scan_intents: list | None
    data_group: str
    summary: object
    data_groups: dict
    telescope: str
    n_antennas: int
    time_range: tuple
    spectral_windows: list
    centre: str
    centre_direction: object
    uvw: np.ndarray
    shortest_baseline: float

    @property
    def fields(self):
        """The names of the fields."""
        names = [np.ravel(name) for name in self.summary["field_name"]]
        return list(dict.fromkeys(str(name) for name in np.concatenate(names)))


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
        times = [ms_xdt["time"].values for ms_xdt in sets]
        centre, direction = _centre(ps_xdt, group)
        uvw, shortest = _baselines(sets, group)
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
            time_range=(
                float(min(time.min() for time in times)),
                float(max(time.max() for time in times)),
            ),
            spectral_windows=sorted({_spectral_window(ms_xdt) for ms_xdt in sets}),
            centre=centre,
            centre_direction=direction,
            uvw=uvw,
            shortest_baseline=shortest,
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


def _baselines(sets, group):
    """A sample of the baselines ``[n, 3]`` and the length of the shortest one across the
    line of sight, in metres."""
    n_visibilities = sum(
        ms_xdt.sizes["time"] * ms_xdt.sizes["baseline_id"] for ms_xdt in sets
    )
    read = max(1, int(np.ceil(n_visibilities / _MAX_UVW_READ)))
    keep = max(1, int(np.ceil(n_visibilities / read / _MAX_UVW_KEPT)))
    kept, shortest = [], np.inf
    for ms_xdt in sets:
        uvw = ms_xdt[ms_xdt.attrs["data_groups"][group]["uvw"]]
        uvw = uvw.isel(time=slice(None, None, read)).transpose("time", ..., "uvw_label")
        uvw = np.asarray(uvw.values, dtype=np.float64)
        distance = np.hypot(uvw[..., 0], uvw[..., 1])
        # Not those of an antenna with itself, nor of data that are missing.
        shortest = min(shortest, np.min(distance[distance > 0], initial=np.inf))
        # The first time of each set, so that no field is left out.
        kept.append(uvw[::keep].reshape(-1, 3))
    return np.concatenate(kept), float(shortest) if np.isfinite(shortest) else np.nan


def add_input(document, run_input, images):
    """The input of the run: what its Measurement Sets have in common and a table of what
    differs, their data groups, and for an image of one field this field against the image.

    Parameters
    ----------
    document : astroviper.distributed_applications.reports.report.Report
    run_input : RunInput
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
    """
    import pandas as pd

    from astroviper.distributed_applications.reports.report import add_tree

    document.subsection("Input")
    summary = run_input.summary.set_index("name")
    n_sets = len(summary)
    texts = summary.map(_cell_text)
    texts = texts.loc[:, ~texts.isin(["", "---"]).all()]
    same = [column for column in texts if texts[column].nunique() == 1]
    document.text(
        f"The run read {run_input.ps_store}: {n_sets} Measurement "
        f"Set{'s' if n_sets > 1 else ''} of the data group {run_input.data_group!r}, "
        f"selected with scan_intents = {run_input.scan_intents!r}. This is the table of "
        "ps_xdt.xr_ps.summary()."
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
    if images.phase_centers is None:
        document.text(f"{run_input.centre}{_distance_text(run_input, images)}.")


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

    if images.centre is None:
        return ""
    direction, frame = images.centre
    image = SkyCoord(*direction, unit="rad", frame=frame)
    # Two directions that are the same differ by their rounding.
    distance = round(run_input.centre_direction.separation(image).arcsec, 6)
    return (
        f"; the centre of the image is at {image.to_string('hmsdms', precision=3)} "
        f'({frame}), {distance:.4g}" from it'
    )
