"""Coordinates and attributes of the Measurement Set v4 that the simulator writes.

:func:`make_empty_visibility_xds` gives the main dataset without data variables;
:mod:`astroviper.utils.io.measurement_set_v4` writes it to disk, and the node tasks
fill the data variables. Everything follows ``xradio.measurement_set.schema``
(schema version ``4.0.0``), which the unit tests check with
``xradio.schema.check.check_datatree``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np
import xarray as xr

from astroviper.utils.data_group_tools import modify_data_groups_xds
from astroviper.utils.polarization_labels import normalize_polarization

MSV4_SCHEMA_VERSION = "4.0.0"


def baseline_antenna_pairs(
    n_antenna: int, auto_correlations: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Antenna index pairs ``(antenna1, antenna2)`` of all baselines.

    Ordering is antenna1-major (``antenna1 <= antenna2``), matching the
    MSv4 baseline ordering produced by XRADIO.

    Returns
    -------
    antenna1, antenna2 : np.ndarray, [n_baseline] int
    """
    offset = 0 if auto_correlations else 1
    antenna1, antenna2 = np.triu_indices(n_antenna, k=offset)
    return antenna1.astype(np.int64), antenna2.astype(np.int64)


def number_of_baselines(n_antenna: int, auto_correlations: bool = False) -> int:
    """Number of baselines for ``n_antenna`` antennas."""
    return (
        (n_antenna * (n_antenna + 1)) // 2
        if auto_correlations
        else (n_antenna * (n_antenna - 1)) // 2
    )


def make_time_coordinate(time_params: dict) -> dict:
    """Time coordinate (measures dictionary) of the simulated observation.

    Parameters
    ----------
    time_params : dict
        ``time_start`` (str, ``YYYY-MM-DDTHH:MM:SS.SSS`` UTC; the start of the
        first integration), ``time_delta`` (float, s; also the integration
        time) and ``n_samples`` (int).

    Returns
    -------
    dict
        ``{"dims": "time", "data": unix seconds (UTC), "attrs": {...}}`` with the
        MSv4 ``time`` coordinate attributes.  Following the MS convention
        (v2 and v4), each ``time`` value is the **midpoint** of its sampling
        interval: ``time_start + (k + 1/2) * time_delta``.
    """
    from graphviper.graph_tools.coordinate_utils import make_time_coord

    coord = make_time_coord(
        time_start=time_params["time_start"],
        time_delta=time_params["time_delta"],
        n_samples=time_params["n_samples"],
        time_scale="utc",
    )
    # make_time_coord returns the start grid; shift to integration midpoints.
    coord["data"] = np.asarray(coord["data"]) + 0.5 * float(time_params["time_delta"])
    coord["attrs"] = {
        "type": "time",
        "units": "s",
        "scale": "utc",
        "format": "unix",
        "integration_time": {
            "attrs": {"type": "quantity", "units": "s"},
            "data": float(time_params["time_delta"]),
            "dims": [],
        },
    }
    return coord


def make_frequency_coordinate(frequency_params: dict) -> dict:
    """Frequency coordinate (measures dictionary) of the simulated spectral window.

    Parameters
    ----------
    frequency_params : dict
        ``freq_start`` (Hz), ``freq_delta`` (Hz, channel spacing), ``n_channels``,
        optional ``channel_width`` (Hz, defaults to ``freq_delta``),
        ``spectral_window_name`` (default ``"spw_0"``), ``observer`` (spectral
        frame label, default ``"lsrk"``, see Notes) and ``spectral_window_intents``.

    Returns
    -------
    dict
        ``{"dims": "frequency", "data": ..., "attrs": {...}}`` with the MSv4
        ``frequency`` coordinate attributes.

    Notes
    -----
    The simulator evaluates visibilities at the given channel frequencies without
    any Doppler tracking, so the spectral frame defaults to ``"lsrk"`` purely as a
    label (the value XRADIO/AstroVIPER imaging expects). With the effect
    ``"aberration"`` of :mod:`~astroviper.processing_functions.simulation.measured_visibilities`
    the label counts: the array measures the frequencies that this observer sees as those
    of the channels, at another place in each integration, as in data that were
    converted. ``"TOPO"`` is for channels as the array has measured them.
    """
    n_channels = int(frequency_params["n_channels"])
    freq_start = float(frequency_params["freq_start"])
    freq_delta = float(frequency_params["freq_delta"])
    data = freq_start + freq_delta * np.arange(n_channels, dtype=np.float64)
    channel_width = float(frequency_params.get("channel_width", abs(freq_delta)))
    observer = frequency_params.get("observer", "lsrk")
    return {
        "dims": "frequency",
        "data": data,
        "attrs": {
            "type": "spectral_coord",
            "units": "Hz",
            "observer": observer,
            "spectral_window_name": frequency_params.get(
                "spectral_window_name", "spw_0"
            ),
            "spectral_window_intents": list(
                frequency_params.get("spectral_window_intents", ["UNSPECIFIED"])
            ),
            "reference_frequency": {
                "attrs": {
                    "type": "spectral_coord",
                    "units": "Hz",
                    "observer": observer,
                },
                "data": float(data[n_channels // 2]),
                "dims": [],
            },
            "channel_width": {
                "attrs": {"type": "quantity", "units": "Hz"},
                "data": channel_width,
                "dims": [],
            },
        },
    }


def make_field_and_source_xds(
    field_name: Sequence[str],
    phase_center_ra_dec: np.ndarray,
    frame: str = "fk5",
    source_name: Sequence[str] | None = None,
) -> xr.Dataset:
    """Build an MSv4 ``field_and_source_xds`` for one or more fields.

    Parameters
    ----------
    field_name : sequence of str, [n_field]
        Unique field names.
    phase_center_ra_dec : np.ndarray, [n_field, 2], radians
        Phase centre of each field.
    frame : str
        Sky frame of the directions (``"fk5"`` or ``"icrs"``).
    source_name : sequence of str, optional
        Defaults to ``field_name``.

    Returns
    -------
    xr.Dataset
        Dataset following ``xradio.measurement_set.schema.FieldSourceXds``.
    """
    field_name = np.asarray(field_name, dtype=str)
    phase_center_ra_dec = np.asarray(phase_center_ra_dec, dtype=np.float64).reshape(
        len(field_name), 2
    )
    if source_name is None:
        source_name = field_name
    sky_attrs = {"type": "sky_coord", "units": "rad", "frame": frame}
    xds = xr.Dataset(
        coords={
            "field_name": ("field_name", field_name),
            "source_name": ("field_name", np.asarray(source_name, dtype=str)),
            "sky_dir_label": ("sky_dir_label", ["ra", "dec"]),
        }
    )
    xds["FIELD_PHASE_CENTER_DIRECTION"] = xr.DataArray(
        phase_center_ra_dec, dims=("field_name", "sky_dir_label"), attrs=dict(sky_attrs)
    )
    xds["FIELD_REFERENCE_CENTER_DIRECTION"] = xr.DataArray(
        phase_center_ra_dec.copy(),
        dims=("field_name", "sky_dir_label"),
        attrs=dict(sky_attrs),
    )
    xds["SOURCE_DIRECTION"] = xr.DataArray(
        phase_center_ra_dec.copy(),
        dims=("field_name", "sky_dir_label"),
        attrs=dict(sky_attrs),
    )
    xds.attrs["type"] = "field_and_source"
    return xds


def make_pointing_xds(
    pointing_ra_dec: np.ndarray,
    time_coord: dict,
    antenna_name: Sequence[str],
    frame: str,
) -> xr.Dataset:
    """Build an MSv4 ``pointing_xds`` at the times of the visibilities.

    Parameters
    ----------
    pointing_ra_dec : np.ndarray, [n_time | 1, n_antenna | 1, 2], radians
        Direction of the centre of the beam of each antenna.
    time_coord : dict
        From :func:`make_time_coordinate`.
    antenna_name : sequence of str, [n_antenna]
    frame : str
        Sky frame of the directions (``"fk5"`` or ``"icrs"``).

    Returns
    -------
    xr.Dataset
        Dataset following ``xradio.measurement_set.schema.PointingXds``.
    """
    time = np.asarray(time_coord["data"], dtype=np.float64)
    time_attrs = {
        name: time_coord["attrs"][name] for name in ("type", "units", "scale", "format")
    }
    direction = np.broadcast_to(pointing_ra_dec, (time.size, len(antenna_name), 2))
    return xr.Dataset(
        {
            "POINTING_BEAM": (
                ("time", "antenna_name", "local_sky_dir_label"),
                np.array(direction, dtype=np.float64),
                {"type": "sky_coord", "units": "rad", "frame": frame},
            )
        },
        coords={
            "time": ("time", time, time_attrs),
            "antenna_name": np.asarray(antenna_name, dtype=str),
            "local_sky_dir_label": ["ra", "dec"],
        },
        attrs={"type": "pointing"},
    )


def resolve_fields(
    phase_center_ra_dec: np.ndarray,
    field_name: Sequence[str] | str | None,
    n_time: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand (possibly singleton) per-time phase centres and field names.

    Parameters
    ----------
    phase_center_ra_dec : np.ndarray, [n_time | 1, 2], radians
    field_name : sequence of str [n_time | 1], str or None
        ``None`` names fields ``field_0``, ``field_1``, ... in order of first
        appearance of distinct phase centres.
    n_time : int

    Returns
    -------
    field_name_per_time : np.ndarray, [n_time] str
    unique_field_name : np.ndarray, [n_field] str
        In order of first appearance.
    unique_phase_center : np.ndarray, [n_field, 2]
    """
    pc = np.asarray(phase_center_ra_dec, dtype=np.float64)
    if pc.ndim != 2 or pc.shape[1] != 2 or pc.shape[0] not in (1, n_time):
        raise ValueError(
            f"phase_center_ra_dec must have shape [n_time | 1, 2]; got {pc.shape} for n_time={n_time}."
        )
    pc_per_time = np.broadcast_to(pc, (n_time, 2))

    if field_name is None:
        # distinct phase centres, in order of first appearance
        _, first_index, inverse = np.unique(
            pc_per_time, axis=0, return_index=True, return_inverse=True
        )
        order = np.argsort(first_index)
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        field_index = rank[np.ravel(inverse)]
        names_per_time = np.array([f"field_{i}" for i in field_index], dtype=str)
    else:
        names = np.atleast_1d(np.asarray(field_name, dtype=str))
        if names.shape[0] not in (1, n_time):
            raise ValueError(
                f"field_name must have length 1 or n_time={n_time}; got {names.shape[0]}."
            )
        names_per_time = np.broadcast_to(names, (n_time,)).copy()

    unique_names, first = np.unique(names_per_time, return_index=True)
    order = np.argsort(first)
    unique_names = unique_names[order]
    unique_pc = np.stack(
        [pc_per_time[first[order][i]] for i in range(len(unique_names))]
    )
    # A field name stands for one phase centre: only this one is written, and every
    # reader calculates the phases of the field with it.
    for name, centre in zip(unique_names, unique_pc, strict=True):
        mask = names_per_time == name
        if np.any(pc_per_time[mask] != centre):
            raise ValueError(f"Field '{name}' is used with more than one phase centre.")
    return names_per_time, unique_names, unique_pc


def make_empty_visibility_xds(
    time_coord: dict,
    frequency_coord: dict,
    polarization: Sequence[str],
    antenna_xds: xr.Dataset,
    field_name_per_time: np.ndarray,
    auto_correlations: bool = False,
    scan_name: str = "scan_1",
    scan_intents: Sequence[str] = ("OBSERVE_TARGET#ON_SOURCE",),
    observation_info: dict | None = None,
    processor_info: dict | None = None,
    description: str = "Simulated visibilities (AstroVIPER simulation).",
) -> xr.Dataset:
    """Build the coordinates and attributes of an MSv4 main dataset (no data variables).

    Parameters
    ----------
    time_coord, frequency_coord : dict
        From :func:`make_time_coordinate` / :func:`make_frequency_coordinate`.
    polarization : sequence of str
        MSv4 polarization labels (or casacore codes), see :func:`normalize_polarization`.
    antenna_xds : xr.Dataset
        MSv4 antenna dataset (:func:`astroviper.processing_functions.simulation.telescope_layout.read_telescope_layout`).
    field_name_per_time : np.ndarray, [n_time] str
    auto_correlations : bool
    scan_name : str
    scan_intents : sequence of str
    observation_info, processor_info : dict, optional
        MSv4 info dictionaries; sensible simulation defaults are used when ``None``.
    description : str
        Description stored in the ``base`` data group.

    Returns
    -------
    xr.Dataset
        Main dataset with all required coordinates and attributes; the data
        variables (``VISIBILITY``, ``UVW``, ``WEIGHT``, ``FLAG``) are created on
        disk by :func:`~astroviper.utils.io.measurement_set_v4.create_empty_measurement_set_v4_on_disk`.
    """
    from importlib import metadata

    try:
        version = metadata.version("astroviper")
    except metadata.PackageNotFoundError:
        version = "0.0.0"

    polarization = normalize_polarization(polarization)
    antenna_name = np.asarray(antenna_xds.antenna_name.values, dtype=str)
    antenna1, antenna2 = baseline_antenna_pairs(len(antenna_name), auto_correlations)
    n_time = len(time_coord["data"])
    field_name_per_time = np.asarray(field_name_per_time, dtype=str)
    if field_name_per_time.shape != (n_time,):
        raise ValueError("field_name_per_time must have shape [n_time].")

    xds = xr.Dataset(
        coords={
            "time": (
                "time",
                np.asarray(time_coord["data"], dtype=np.float64),
                dict(time_coord["attrs"]),
            ),
            "baseline_id": ("baseline_id", np.arange(len(antenna1), dtype=np.int64)),
            "frequency": (
                "frequency",
                np.asarray(frequency_coord["data"], dtype=np.float64),
                dict(frequency_coord["attrs"]),
            ),
            "polarization": ("polarization", np.array(polarization, dtype=str)),
            "uvw_label": ("uvw_label", ["u", "v", "w"]),
            "baseline_antenna1_name": ("baseline_id", antenna_name[antenna1]),
            "baseline_antenna2_name": ("baseline_id", antenna_name[antenna2]),
            "field_name": ("time", field_name_per_time),
            "scan_name": (
                "time",
                np.array([scan_name] * n_time, dtype=str),
                {"scan_intents": list(scan_intents)},
            ),
        }
    )
    telescope = str(antenna_xds.attrs.get("overall_telescope_name", "unknown"))
    now = datetime.now(UTC).isoformat()
    xds.attrs.update(
        {
            "type": "visibility",
            "schema_version": MSV4_SCHEMA_VERSION,
            "creator": {"software_name": "astroviper", "version": version},
            "creation_date": now,
            "observation_info": observation_info
            or {
                "observer": ["astroviper"],
                "project_UID": "astroviper_simulation",
                "release_date": now,
                "execution_block_UID": telescope + "_simulation",
            },
            "processor_info": processor_info
            or {"type": "CORRELATOR", "sub_type": "SIMULATED"},
            "data_groups": {},
        }
    )
    modify_data_groups_xds(
        xds,
        data_group_out_name="base",
        data_group_out={
            "correlated_data": "VISIBILITY",
            "flag": "FLAG",
            "weight": "WEIGHT",
            "uvw": "UVW",
            "field_and_source": "field_and_source_base_xds",
        },
        description=description,
    )
    return xds
