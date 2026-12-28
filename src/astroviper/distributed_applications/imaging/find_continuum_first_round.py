"""findContinuum's first round, kept in a Zarr store.

``image_cube_single_field`` (with ``find_continuum_first_round``) makes
findContinuum's first round while it images the cube, in a store next to the
cube (:func:`find_continuum_first_round_store_path`); ``find_continuum_ultra``
makes it in its first pass, in its work directory, when it is given none.
The store (:func:`create_find_continuum_first_round_store`, version 3) holds
the bit-packed primary-beam limit and spectrum masks of every channel, their
tile occupancy, the per-channel rows of the residual and of the primary beam,
and the integrated and maximum moments of every spectral window. The imager's
worker processes accumulate the moments; :func:`drain_first_round_moments`
merges them after the imaging compute, for the windows whose every channel was
added exactly once. The store is bound to the cube it was made from
(:func:`bind_find_continuum_first_round_store`) and is used only on that cube
(:func:`validate_find_continuum_first_round`).
"""

import bisect
import contextlib
import hashlib
import os
import shutil
from typing import NamedTuple

import numpy as np
import toolviper.utils.logger as logger
import zarr

from astroviper.node_tasks.imaging.find_continuum_first_round import (
    discard_first_round_moments,
    merge_first_round_moment_tile,
    pop_first_round_moments,
)
from astroviper.processing_functions.imaging.config_check.param_check_find_continuum import (
    FIND_CONTINUUM_FIRST_ROUND_VERSION,
    check_find_continuum_first_round_store,
)
from astroviper.processing_functions.imaging.find_continuum_ultra.cube_reductions import (
    SPECTRUM_PRIMARY_BEAM_LEVEL,
)

#: Inner chunk (px) of which merge tiles are made along an axis that one chunk
#: of the cube spans.
MERGE_TILE_INNER_CHUNK = 625

_IMAGE_DIMS = ("time", "frequency", "polarization", "l", "m")
# The per-channel rows (FirstRoundRows in upper case): dtype and fill value.
_ROWS = {
    "SKY_VALID_COUNT": (np.int64, 0),
    "SKY_MINIMUM": (np.float64, np.nan),
    "SKY_MAXIMUM": (np.float64, np.nan),
    "PRIMARY_BEAM_VALID_COUNT": (np.int64, 0),
    "PRIMARY_BEAM_MINIMUM": (np.float64, np.nan),
}
# Shortest wait for the result of a finished pop.
_POP_FETCH_SECONDS = 30.0


class FirstRoundStoreInputs(NamedTuple):
    """What a validated first-round store gives a spectral window."""

    store: str
    window_index: int | None  # the stored window equal to the channel range
    moments_usable: bool  # that window's moments are complete
    written_by: str


def find_continuum_first_round_store_path(image_store: str) -> str:
    """Path of the first-round store of an image store.

    Parameters
    ----------
    image_store : str
        Path of the xradio image store.

    Returns
    -------
    str
        ``<image_store without .img.zarr or .zarr>_find_continuum_first_round.zarr``.
    """
    path = os.path.normpath(image_store)
    for suffix in (".img.zarr", ".zarr"):
        if path.endswith(suffix):
            path = path.removesuffix(suffix)
            break
    return f"{path}_find_continuum_first_round.zarr"


def find_continuum_first_round_partials_path(first_round_store: str) -> str:
    """Directory of the slots of the imager's first-round moments.

    Parameters
    ----------
    first_round_store : str
        Path of the first-round store.

    Returns
    -------
    str
        ``<first_round_store without .zarr>_moments_partials``, next to the
        store.
    """
    return (
        f"{os.path.normpath(first_round_store).removesuffix('.zarr')}_moments_partials"
    )


def find_continuum_merge_tile_counts(map_shape: tuple, tile_shape: tuple) -> list[int]:
    """Merge tiles of the moment maps along ``l`` and ``m``.

    About two inner chunks of the cube per tile, or two of
    ``MERGE_TILE_INNER_CHUNK`` pixels along an axis that one chunk spans (an
    image without ``l`` and ``m`` chunking), so that a merge task never holds
    whole planes.

    Parameters
    ----------
    map_shape : sequence of int
        ``(l, m)`` pixels of the cube.
    tile_shape : sequence of int
        ``(l, m)`` inner chunks of the cube.

    Returns
    -------
    list of int
        ``n_chunks`` of ``make_parallel_coord`` along ``l`` and ``m``.
    """
    return [
        -(-n // (2 * (chunk if chunk < n else MERGE_TILE_INNER_CHUNK)))
        for n, chunk in zip(map_shape, tile_shape, strict=True)
    ]


def find_continuum_first_round_task_priorities(
    task_priorities: dict, node_task_data_mapping: dict, windows: list
) -> dict:
    """The imager's shard-wave task priorities, one spectral window after the
    other.

    A worker process holds the moments of ``FIRST_ROUND_WINDOWS_IN_MEMORY``
    windows and saves the least recently used one to a slot before it
    allocates another
    (:func:`~astroviper.node_tasks.imaging.find_continuum_first_round.add_first_round_moments`).
    The waves of
    :func:`~astroviper.utils.io.chunk_io.compute_shard_task_priorities`
    step through every shard of the cube, so a worker would take tasks of
    every window in every wave and save a slot at each change of window. Here
    the waves step through the shards of one window before those of the next,
    and a worker saves about one slot per window.

    Parameters
    ----------
    task_priorities : dict
        ``{task_id: -rank}``, the ranks of the tasks in the shard waves.
    node_task_data_mapping : dict
        The imager's mapping: ``task_coords["frequency"]["slice"]`` of every
        task, in channels of the cube.
    windows : list of dict
        Spectral windows of the cube in channel order, with ``channel_range``
        (``[start, stop)``).

    Returns
    -------
    dict
        ``{task_id: -(window * n_ranks + rank)}``, ``window`` that of the
        task's first channel and ``n_ranks`` one more than the largest rank.
    """
    starts = [window["channel_range"][0] for window in windows]
    n_ranks = 1 - min(task_priorities.values())
    return {
        task: priority
        - n_ranks
        * (
            bisect.bisect_right(
                starts,
                node_task_data_mapping[task]["task_coords"]["frequency"]["slice"].start
                or 0,
            )
            - 1
        )
        for task, priority in task_priorities.items()
    }


def create_find_continuum_first_round_store(
    first_round_store: str,
    n_channels: int,
    image_shape: tuple,
    tile_shape: tuple,
    merge_tile_shape: tuple,
    primary_beam_limit: float,
    variables: dict,
    polarization_index: int,
    value_dtypes: dict,
    run_id: str | None,
    written_by: str,
    windows: list,
    rest_frequency: float,
) -> None:
    """Create an empty first-round store (Zarr v3, version 3), replacing one
    of that path.

    Parameters
    ----------
    first_round_store : str
        Path of the store.
    n_channels : int
        Channels of the cube.
    image_shape : tuple of int
        Shape of the cube; its last two axes are ``l`` and ``m``.
    tile_shape : tuple of int
        ``(l, m)`` inner chunks of the cube, the tiles of the occupancy arrays.
    merge_tile_shape : tuple of int
        ``(l, m)`` chunks of ``SKY_MOMENT_INTEGRATED`` and
        ``SKY_MOMENT_MAXIMUM``, the tiles the moments are merged in.
    primary_beam_limit : float
        Level of the primary-beam limit mask.
    variables : dict
        ``{"sky": ..., "primary_beam": ...}``, the data variables of the cube
        and of its primary beam.
    polarization_index : int
        Index of Stokes I along ``polarization``.
    value_dtypes : dict
        ``{"sky": ..., "primary_beam": ...}``, the dtypes of the cube's data
        variables; ``SKY_MOMENT_MAXIMUM`` has the sky dtype, in which it is
        exact.
    run_id : str or None
        Imaging run of the worker-local moments; ``None``: no moments.
    written_by : str
        ``"image_cube_single_field"`` or ``"find_continuum_ultra"``.
    windows : list of dict
        Spectral windows of the store in channel order: ``channel_range``
        (``[start, stop)``), ``first_frequency``, ``channel_increment`` and
        ``n_channels`` (of
        :func:`~astroviper.processing_functions.imaging.find_continuum_ultra.settings.linear_spectral_axis`
        on the window's frequencies); other keys are not stored.
    rest_frequency : float
        Rest frequency of the cube (Hz).

    Notes
    -----
    Arrays: ``PRIMARY_BEAM_LIMIT_MASK`` and ``PRIMARY_BEAM_SPECTRUM_MASK``
    (uint8 ``(n_channels, l, ceil(m / 8))``, bit-packed along ``m``, one chunk
    per channel), ``PRIMARY_BEAM_LIMIT_TILES`` and
    ``PRIMARY_BEAM_SPECTRUM_TILES`` (bool ``(n_channels, n_tiles_l,
    n_tiles_m)``), ``SKY_VALID_COUNT`` and ``PRIMARY_BEAM_VALID_COUNT`` (int64
    ``(n_channels,)``, 0 until written), ``SKY_MINIMUM``, ``SKY_MAXIMUM`` and
    ``PRIMARY_BEAM_MINIMUM`` (float64 ``(n_channels,)``, NaN until written),
    ``SKY_MOMENT_INTEGRATED`` (float64, weighted by the radio velocity of the
    window's rest frequency,
    :func:`~astroviper.processing_functions.imaging.utils.spectral_windows.window_rest_frequency`)
    and ``SKY_MOMENT_MAXIMUM`` (``(window, l, m)``, NaN until drained).
    Attributes ``find_continuum_first_round``:
    ``version``, ``reduction_sky_convention`` (``flat_noise``), ``written_by``,
    ``run_id``, ``primary_beam_limit``,
    ``spectrum_primary_beam_level``, ``variables``, ``polarization_index``,
    ``value_dtypes``, ``tile_shape``, ``merge_tile_shape``, ``windows``,
    ``rest_frequency``, ``complete`` and ``moments_complete`` (per window)
    false, and ``n_missing`` and ``n_duplicated`` ``None`` until drained;
    :func:`bind_find_continuum_first_round_store` adds ``image_binding``.
    """
    n_l, n_m = (int(n) for n in image_shape[-2:])
    n_packed = -(-n_m // 8)
    n_tiles = (-(-n_l // tile_shape[0]), -(-n_m // tile_shape[1]))
    zstd = zarr.codecs.ZstdCodec(level=1)
    group = zarr.open_group(first_round_store, mode="w", zarr_format=3)
    for name in ("PRIMARY_BEAM_LIMIT_MASK", "PRIMARY_BEAM_SPECTRUM_MASK"):
        group.create_array(
            name,
            shape=(n_channels, n_l, n_packed),
            chunks=(1, n_l, n_packed),
            dtype=np.uint8,
            fill_value=0,
            compressors=zstd,
            dimension_names=("frequency", "l", "m_packed"),
        )
    for name in ("PRIMARY_BEAM_LIMIT_TILES", "PRIMARY_BEAM_SPECTRUM_TILES"):
        group.create_array(
            name,
            shape=(n_channels, *n_tiles),
            chunks=(n_channels, *n_tiles),
            dtype=bool,
            fill_value=False,
            compressors=zstd,
            dimension_names=("frequency", "l_tile", "m_tile"),
        )
    for name, (dtype, fill_value) in _ROWS.items():
        group.create_array(
            name,
            shape=(n_channels,),
            chunks=(n_channels,),
            dtype=dtype,
            fill_value=fill_value,
            compressors=zstd,
            dimension_names=("frequency",),
        )
    for name, dtype in (
        ("SKY_MOMENT_INTEGRATED", np.float64),
        ("SKY_MOMENT_MAXIMUM", value_dtypes["sky"]),
    ):
        group.create_array(
            name,
            shape=(len(windows), n_l, n_m),
            chunks=(1, *merge_tile_shape),
            dtype=dtype,
            fill_value=np.nan,
            compressors=None,
            dimension_names=("window", "l", "m"),
        )
    group.attrs["find_continuum_first_round"] = {
        "version": FIND_CONTINUUM_FIRST_ROUND_VERSION,
        "reduction_sky_convention": "flat_noise",
        "written_by": written_by,
        "run_id": run_id,
        "primary_beam_limit": float(primary_beam_limit),
        "spectrum_primary_beam_level": SPECTRUM_PRIMARY_BEAM_LEVEL,
        "variables": dict(variables),
        "polarization_index": int(polarization_index),
        "value_dtypes": {
            role: np.dtype(dtype).name for role, dtype in value_dtypes.items()
        },
        "tile_shape": [int(size) for size in tile_shape],
        "merge_tile_shape": [int(size) for size in merge_tile_shape],
        "windows": [
            {
                "channel_range": [int(channel) for channel in window["channel_range"]],
                "first_frequency": float(window["first_frequency"]),
                "channel_increment": float(window["channel_increment"]),
                "n_channels": int(window["n_channels"]),
            }
            for window in windows
        ],
        "rest_frequency": float(rest_frequency),
        "complete": False,
        "moments_complete": [False] * len(windows),
        "n_missing": None,
        "n_duplicated": None,
    }


def drain_first_round_moments(
    run_id: str,
    first_round_store: str,
    windows: list,
    timeout_seconds: float = 600.0,
) -> tuple[dict, list]:
    """Merge the imager's worker-local moments into the first-round store.

    Every process that ran imaging tasks takes its moments of ``run_id`` off
    its registry
    (:func:`~astroviper.node_tasks.imaging.find_continuum_first_round.pop_first_round_moments`):
    with a distributed client, one pop per worker, pinned to it, in sorted
    address order (a pop not finished after ``timeout_seconds``, or whose
    result cannot be fetched within 30 s after that, is cancelled, so the
    channels of its worker count as missing); otherwise the driver's own
    process. A window is complete when every pop ran where it was sent, the
    pops added each of its channels exactly once, listed each of its slots
    once and saved all of them. The slots of a complete
    window, sorted by worker address, process and sequence, are merged tile by
    tile into ``SKY_MOMENT_INTEGRATED`` and ``SKY_MOMENT_MAXIMUM``
    (:func:`~astroviper.node_tasks.imaging.find_continuum_first_round.merge_first_round_moment_tile`,
    a task each with a distributed client); a window with a tile that fails to
    merge is left incomplete. The partials directory is then removed, also
    when the drain fails, and ``moments_complete``, ``n_missing`` and
    ``n_duplicated`` (per window) are set in the store's attributes.

    Parameters
    ----------
    run_id : str
        Imaging run.
    first_round_store : str
        Path of the first-round store.
    windows : list of dict
        Spectral windows of the store, in its order, with ``channel_range``
        (``[start, stop)``).
    timeout_seconds : float, default 600.0
        Longest wait for the pops.

    Returns
    -------
    result : dict
        ``moments_complete``, ``n_missing`` and ``n_duplicated`` (lists per
        window), ``slot_bytes`` and ``n_slots``.
    records : list of dict
        Timing records: one per pop (stage ``"first_round_pop"``, the pop's
        result without its counts and slots) and one per merge task (stage
        ``"first_round_merge"``).
    """
    partials_directory = find_continuum_first_round_partials_path(first_round_store)
    client = _distributed_client()
    try:
        if client is None:
            pops = [pop_first_round_moments(run_id, None, partials_directory)]
        else:
            pops = _pop_on_workers(client, run_id, partials_directory, timeout_seconds)
        ranges = [window["channel_range"] for window in windows]
        counts = np.zeros(ranges[-1][1], dtype=np.int64)
        slots = [[] for _ in windows]
        lost = set()
        for pop in pops:
            if pop["counts"] is not None:
                counts += pop["counts"]
            for window, name in pop["slots"]:
                pid, _, sequence = name.split("-")
                slots[window].append(
                    (pop["address"] or "", int(pid), int(sequence), name)
                )
            lost.update(pop["lost_windows"])
        placement_ok = all(pop["placement_ok"] for pop in pops)
        n_missing = [int(np.sum(counts[start:stop] == 0)) for start, stop in ranges]
        n_duplicated = [int(np.sum(counts[start:stop] > 1)) for start, stop in ranges]
        names = [[name for *_, name in sorted(window_slots)] for window_slots in slots]
        reasons = [[] for _ in windows]
        for window, window_names in enumerate(names):
            if n_missing[window]:
                reasons[window].append(f"{n_missing[window]} channels missing")
            if n_duplicated[window]:
                reasons[window].append(
                    f"{n_duplicated[window]} channels added twice or more"
                )
            if not placement_ok:
                reasons[window].append("a pop ran on another worker")
            # Two pops listing one slot would merge one file twice.
            if len(set(window_names)) != len(window_names):
                reasons[window].append("a slot listed twice")
            if window in lost:
                reasons[window].append("a slot could not be saved")
        records = [
            {
                "stage": "first_round_pop",
                "n_slots": len(pop["slots"]),
                **{
                    key: value
                    for key, value in pop.items()
                    if key not in ("counts", "slots")
                },
            }
            for pop in pops
        ]
        group = zarr.open_group(first_round_store, mode="r+")
        tiles = _merge_tiles(group["SKY_MOMENT_INTEGRATED"])
        tasks = [
            (first_round_store, partials_directory, window, names[window], tile)
            for window, window_reasons in enumerate(reasons)
            if not window_reasons
            for tile in tiles
        ]
        if client is None:
            merges = [
                (task, _call(merge_first_round_moment_tile, *task)) for task in tasks
            ]
        else:
            merges = [
                (task, client.submit(merge_first_round_moment_tile, *task, pure=False))
                for task in tasks
            ]
        for task, merge in merges:
            try:
                records.append(merge.result())
            except Exception as exc:
                if not reasons[task[2]]:
                    reasons[task[2]].append(f"a tile failed to merge ({exc!r})")
    finally:
        # A cancelled pop may still be writing slots.
        shutil.rmtree(partials_directory, ignore_errors=True)
    moments_complete = [not window_reasons for window_reasons in reasons]
    group.attrs["find_continuum_first_round"] = dict(
        group.attrs["find_continuum_first_round"],
        moments_complete=moments_complete,
        n_missing=n_missing,
        n_duplicated=n_duplicated,
    )
    for window, window_reasons in enumerate(reasons):
        if window_reasons:
            logger.warning(
                f"The imager's moments of channels {ranges[window]} are incomplete "
                f"({', '.join(window_reasons)}): find_continuum computes them."
            )
    result = {
        "moments_complete": moments_complete,
        "n_missing": n_missing,
        "n_duplicated": n_duplicated,
        "slot_bytes": int(sum(pop["slot_bytes"] for pop in pops)),
        "n_slots": sum(len(pop["slots"]) for pop in pops),
    }
    return result, records


def clear_first_round_moments(run_id: str | None, first_round_store: str) -> None:
    """Drop the imager's worker-local moments of a run without merging them,
    and remove the directory of their slots (after a failed imaging compute
    or drain).

    Every worker process of the distributed client (otherwise this process)
    discards its moments of the run
    (:func:`~astroviper.node_tasks.imaging.find_continuum_first_round.discard_first_round_moments`).
    An error is logged, not raised.

    Parameters
    ----------
    run_id : str or None
        Imaging run; ``None``: no moments (only the directory is removed).
    first_round_store : str
        Path of the first-round store.
    """
    try:
        if run_id is not None:
            client = _distributed_client()
            if client is None:
                discard_first_round_moments(run_id)
            else:
                client.run(discard_first_round_moments, run_id, on_error="ignore")
    except Exception as exc:
        logger.error(f"The imager's find_continuum moments were not cleared: {exc!r}")
    finally:
        shutil.rmtree(
            find_continuum_first_round_partials_path(first_round_store),
            ignore_errors=True,
        )


def bind_find_continuum_first_round_store(
    first_round_store: str, input_image_store: str
) -> None:
    """Bind a first-round store to its cube as the cube is now.

    Sets the store's ``image_binding`` attribute: the modification time of
    the image store's ``zarr.json`` (ns), the sha1 digests of the float64
    ``frequency``, ``l`` and ``m`` coordinates, and the image shape. Call it
    after the cube's metadata is consolidated.

    Parameters
    ----------
    first_round_store : str
        Path of the first-round store.
    input_image_store : str
        Path of the xradio image store it was made from.
    """
    group = zarr.open_group(first_round_store, mode="r+")
    group.attrs["image_binding"] = _image_binding(input_image_store)


def validate_find_continuum_first_round(
    first_round_store: str,
    input_image_store: str,
    primary_beam_limit: float,
    channel_range: list,
    image_data_group_in_name: str = "residual",
) -> FirstRoundStoreInputs:
    """Require a first-round store complete for a spectral window and made from
    the cube as it is now and from the data variables of the call.

    Reads the store's attributes and the cube's metadata only.

    Parameters
    ----------
    first_round_store : str
        Path of the first-round store.
    input_image_store : str
        Path of the xradio image store of the cube.
    primary_beam_limit : float
        Primary beam limit of the find_continuum call.
    channel_range : list of int
        ``[start, stop)``, channels of the cube that findContinuum sees.
    image_data_group_in_name : str, default "residual"
        Image data group of the find_continuum call, whose ``sky`` and
        ``primary_beam`` the store must have been made from.

    Returns
    -------
    FirstRoundStoreInputs
        The store, the index of its window equal to ``channel_range``
        (``None`` when no stored window equals it), whether that window's
        moments are complete, and who wrote the store.

    Raises
    ------
    ValueError
        The data group has no ``sky`` or ``primary_beam``, or the reason the
        store cannot be used
        (:func:`~astroviper.processing_functions.imaging.config_check.param_check_find_continuum.check_find_continuum_first_round_store`).
    """
    try:
        attributes = dict(zarr.open_group(first_round_store, mode="r").attrs)
    except FileNotFoundError:
        attributes = None
    first_round = (attributes or {}).get("find_continuum_first_round")
    cube = zarr.open_group(input_image_store, mode="r")
    data_group = cube.attrs.get("data_groups", {}).get(image_data_group_in_name, {})
    variables = {role: data_group.get(role) for role in ("sky", "primary_beam")}
    if None in variables.values():
        raise ValueError(
            f"The image data group {image_data_group_in_name!r} of "
            f"{input_image_store} has no sky or no primary_beam."
        )
    check_find_continuum_first_round_store(
        attributes,
        _image_binding(input_image_store),
        primary_beam_limit,
        cube["polarization"][...].tolist().index("I"),
        cube[variables["sky"]].chunks[-2:],
        variables,
        channel_range,
        sky_convention=cube[variables["sky"]].attrs.get("sky_convention", "flat_noise"),
    )
    ranges = [window["channel_range"] for window in first_round["windows"]]
    window_range = [int(channel) for channel in channel_range]
    window_index = ranges.index(window_range) if window_range in ranges else None
    return FirstRoundStoreInputs(
        store=first_round_store,
        window_index=window_index,
        moments_usable=window_index is not None
        and bool(first_round["moments_complete"][window_index]),
        written_by=first_round["written_by"],
    )


def create_find_continuum_first_round(
    image_store, img_xds, primary_beam_limit, compute_backend
):
    """Create the empty first-round store of the cube and the directory of
    the moments' slots; return the node tasks' ``find_continuum_first_round_params``.

    The spectral windows are the linear runs of the cube's channels. Without
    the Dask backend the run has no ``run_id`` (the drain cannot address MPI
    ranks), so no moments.
    """
    import shutil
    import uuid

    from graphviper.graph_tools.coordinate_utils import make_parallel_coord

    from astroviper.processing_functions.imaging.find_continuum_ultra.settings import (
        linear_spectral_axis,
    )
    from astroviper.processing_functions.imaging.utils.spectral_windows import (
        linear_channel_ranges,
        window_rest_frequency,
    )

    residual = img_xds.attrs["data_groups"]["residual"]
    variables = {role: residual[role] for role in ("sky", "primary_beam")}
    arrays = {
        role: zarr.open_array(os.path.join(image_store, variable), mode="r")
        for role, variable in variables.items()
    }
    tile_shape = arrays["sky"].chunks[-2:]
    frequency = img_xds.frequency.values
    rest_frequency = float(img_xds.frequency.attrs["rest_frequency"]["data"])
    windows = []
    for start, stop in linear_channel_ranges(frequency):
        n_channels, first_frequency, _, channel_increment = linear_spectral_axis(
            frequency[start:stop]
        )
        windows.append(
            {
                "channel_range": [start, stop],
                "first_frequency": first_frequency,
                "channel_increment": channel_increment,
                "n_channels": n_channels,
                "rest_frequency": window_rest_frequency(
                    frequency, [start, stop], rest_frequency
                ),
            }
        )
    store = find_continuum_first_round_store_path(image_store)
    params = {
        "first_round_store": store,
        "variables": variables,
        "polarization_index": list(img_xds.polarization.values).index("I"),
        "primary_beam_limit": primary_beam_limit,
        "tile_shape": tile_shape,
        "value_dtypes": {role: array.dtype.name for role, array in arrays.items()},
        "run_id": uuid.uuid4().hex if compute_backend == "dask" else None,
        "windows": windows,
        "partials_directory": find_continuum_first_round_partials_path(store),
        "rest_frequency": rest_frequency,
    }
    # The merge tiles of find_continuum_ultra's moments.
    merge_tile_shape = [
        len(
            make_parallel_coord(coord=img_xds[dim], n_chunks=n_chunks)["data_chunks"][0]
        )
        for dim, n_chunks in zip(
            ("l", "m"),
            find_continuum_merge_tile_counts(arrays["sky"].shape[-2:], tile_shape),
            strict=True,
        )
    ]
    create_find_continuum_first_round_store(
        first_round_store=store,
        n_channels=frequency.size,
        image_shape=arrays["sky"].shape,
        tile_shape=tile_shape,
        merge_tile_shape=merge_tile_shape,
        primary_beam_limit=primary_beam_limit,
        variables=variables,
        polarization_index=params["polarization_index"],
        value_dtypes=params["value_dtypes"],
        run_id=params["run_id"],
        written_by="image_cube_single_field",
        windows=params["windows"],
        rest_frequency=params["rest_frequency"],
    )
    shutil.rmtree(params["partials_directory"], ignore_errors=True)
    if params["run_id"] is not None:
        os.makedirs(params["partials_directory"])
    return params


def write_imager_first_round(imaging_dict, first_round_params, img_xds, timing):
    """Write the per-channel rows of the imager's first round and drain the
    moments of its worker processes, after the imaging compute.

    A failure is logged, not raised, and leaves the first round incomplete,
    or its moments (which are then cleared). The moments are drained also
    when the rows are incomplete, so that the worker processes free them.

    Parameters
    ----------
    imaging_dict : dict
        The result of the imaging graph. Its ``find_continuum_first_round``
        (the rows of the node tasks) is removed, and the records of the
        drain are added to its ``timing_reduce_nodes``.
    first_round_params : dict
        The node tasks' ``find_continuum_first_round_params``
        (:func:`create_find_continuum_first_round`).
    img_xds : xarray.Dataset
        The image of the cube.
    timing : dict
        The driver's timing: ``T_find_continuum_first_round_write`` and
        ``T_find_continuum_first_round_drain`` are set.

    Returns
    -------
    complete : bool
        Whether the rows were written and the first round is complete
        (:func:`~astroviper.node_tasks.imaging.find_continuum_first_round.write_first_round_rows`).
    moments_complete : list of bool
        Per spectral window, whether its moments are complete; all ``False``
        without the run's ``run_id`` or when the drain fails.
    """
    import time

    from astroviper.node_tasks.imaging.find_continuum_first_round import (
        write_first_round_rows,
    )

    first_round_store = first_round_params["first_round_store"]
    run_id = first_round_params["run_id"]
    start = time.time()
    rows = imaging_dict.pop("find_continuum_first_round", None)
    try:
        first_round_complete = (
            rows is not None
            and write_first_round_rows(
                first_round_store, rows, img_xds.sizes["frequency"]
            )["complete"]
        )
    except Exception as exc:
        logger.error(f"The find_continuum first round could not be written: {exc!r}")
        first_round_complete = False
    timing["T_find_continuum_first_round_write"] = time.time() - start
    # Also when incomplete, so that the worker processes free their moments.
    start = time.time()
    moments_complete = [False] * len(first_round_params["windows"])
    if run_id is not None:
        try:
            drained, records = drain_first_round_moments(
                run_id, first_round_store, first_round_params["windows"]
            )
            moments_complete = drained["moments_complete"]
            imaging_dict.setdefault("timing_reduce_nodes", []).extend(records)
        except Exception as exc:
            logger.error(
                f"The imager's find_continuum moments could not be drained: {exc!r}"
            )
            clear_first_round_moments(run_id, first_round_store)
    timing["T_find_continuum_first_round_drain"] = time.time() - start
    return first_round_complete, moments_complete


def bind_imager_first_round(
    imaging_dict, first_round_params, first_round, image_store, n_map_tasks, timing
):
    """Record the imager's tasks and times in the first-round store, bind the
    store to the cube and set the first round of the imaging result.

    Call it after the cube's metadata is consolidated. A failure is logged,
    not raised. A first round that is incomplete or could not be bound is
    reported with a warning, and its result is ``None``.

    Parameters
    ----------
    imaging_dict : dict
        The result of the imaging graph. Its ``timing_node_tasks`` gives the
        tasks' ``T_find_continuum_first_round``; its
        ``find_continuum_first_round`` is set: the store, the primary-beam
        limit, ``complete`` and ``moments_complete``, or ``None``.
    first_round_params : dict
        The node tasks' ``find_continuum_first_round_params``
        (:func:`create_find_continuum_first_round`).
    first_round : tuple
        ``(complete, moments_complete)``, from
        :func:`write_imager_first_round`.
    image_store : str
        Path of the image store of the cube.
    n_map_tasks : int
        Number of map tasks of the imaging graph.
    timing : dict
        The driver's timing: its ``T_find_continuum_first_round_drain`` is
        recorded, and the time of this step is added to
        ``T_find_continuum_first_round_write``.
    """
    import time

    first_round_store = first_round_params["first_round_store"]
    first_round_complete, moments_complete = first_round
    start = time.time()
    # Absent when no task loaded its data.
    task_seconds = imaging_dict["timing_node_tasks"].get("T_find_continuum_first_round")
    try:
        group = zarr.open_group(first_round_store, mode="r+")
        group.attrs["find_continuum_first_round"] = dict(
            group.attrs["find_continuum_first_round"],
            imager={
                "n_tasks": n_map_tasks,
                "T_find_continuum_first_round_sum": 0.0
                if task_seconds is None
                else float(task_seconds.sum()),
                "T_drain": timing["T_find_continuum_first_round_drain"],
            },
        )
        bind_find_continuum_first_round_store(first_round_store, image_store)
    except Exception as exc:
        logger.error(
            "The find_continuum first-round store could not be bound to the "
            f"cube: {exc!r}"
        )
        first_round_complete = False
    timing["T_find_continuum_first_round_write"] += time.time() - start
    if not first_round_complete:
        logger.warning(
            "The find_continuum first round was not made: a chunk of the "
            "cube or its first round could not be written."
        )
    imaging_dict["find_continuum_first_round"] = (
        {
            "store": first_round_store,
            "primary_beam_limit": first_round_params["primary_beam_limit"],
            "complete": True,
            "moments_complete": moments_complete,
        }
        if first_round_complete
        else None
    )


def _call(function, *args):
    """A call made in this process, as a finished future."""
    import concurrent.futures

    future = concurrent.futures.Future()
    try:
        future.set_result(function(*args))
    except Exception as exc:
        future.set_exception(exc)
    return future


def _distributed_client():
    """The distributed client that ``dask.compute`` uses, or ``None``."""
    from dask.base import get_scheduler
    from distributed import Client

    client = getattr(get_scheduler(), "__self__", None)
    return client if isinstance(client, Client) else None


def _pop_on_workers(client, run_id, partials_directory, timeout_seconds):
    """The pops of every worker that finished and could be fetched; the
    others are cancelled."""
    import time

    import distributed

    deadline = time.time() + timeout_seconds
    futures = [
        client.submit(
            pop_first_round_moments,
            run_id,
            address,
            partials_directory,
            workers=[address],
            allow_other_workers=False,
            pure=False,
        )
        for address in sorted(client.nthreads())
    ]
    with contextlib.suppress(TimeoutError):
        distributed.wait(futures, timeout=timeout_seconds)
    pops, unfinished = [], []
    for future in futures:
        # A pop is pinned to its worker: the result of a worker lost after
        # the pop finished can never be fetched again.
        try:
            if future.status != "finished":
                raise TimeoutError
            pops.append(
                future.result(timeout=max(_POP_FETCH_SECONDS, deadline - time.time()))
            )
        except Exception:
            unfinished.append(future)
    if unfinished:
        client.cancel(unfinished)
        logger.warning(
            f"The pops of the imager's moments on {len(unfinished)} of "
            f"{len(futures)} workers did not finish: the channels of those "
            "workers count as missing."
        )
    return pops


def _merge_tiles(moments):
    """``[[l0, l1], [m0, m1]]`` of every chunk of a moment array."""
    _, n_l, n_m = moments.shape
    _, tile_l, tile_m = moments.chunks
    return [
        [[l0, min(l0 + tile_l, n_l)], [m0, min(m0 + tile_m, n_m)]]
        for l0 in range(0, n_l, tile_l)
        for m0 in range(0, n_m, tile_m)
    ]


def _image_binding(input_image_store):
    """The binding of an image store: ``zarr.json`` mtime, coordinate digests
    and shape."""
    cube = zarr.open_group(input_image_store, mode="r")
    return {
        "image_store_zarr_json_mtime_ns": os.stat(
            os.path.join(input_image_store, "zarr.json")
        ).st_mtime_ns,
        **{
            f"{name}_sha1": hashlib.sha1(
                np.ascontiguousarray(cube[name][...], dtype=np.float64)
            ).hexdigest()
            for name in ("frequency", "l", "m")
        },
        "shape": [cube[name].shape[0] for name in _IMAGE_DIMS],
    }
