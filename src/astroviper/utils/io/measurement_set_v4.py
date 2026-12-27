"""Measurement Set v4 stores: written chunk by chunk, and their sub-datasets read."""

import os
from collections.abc import Callable, Container

import numpy as np
import xarray as xr

from astroviper.utils.index_slices import places_of_slices


def create_empty_measurement_set_v4_on_disk(
    ps_store: str,
    ms_name: str,
    ms_xds: xr.Dataset,
    antenna_xds: xr.Dataset,
    field_and_source_xds: xr.Dataset,
    parallel_coords: dict,
    compressor=None,
    double_precision: bool = True,
    overwrite: bool = False,
    pointing_xds: xr.Dataset | None = None,
) -> str:
    """Write an empty MSv4 ready for chunk-wise writes into a new or existing processing set.

    Creates ``<ps_store>/`` (root group with ``type="processing_set"``) unless
    it is already a processing set, whose other MSv4s are kept,
    ``<ps_store>/<ms_name>`` with the coordinates/attrs of ``ms_xds`` and the
    ``antenna_xds`` / ``field_and_source_base_xds`` / ``pointing_xds`` children, then pre-allocates
    ``VISIBILITY``, ``UVW``, ``WEIGHT`` and ``FLAG`` (chunked along the
    ``parallel_coords`` dimensions) without touching the data.

    Parameters
    ----------
    ps_store : str
        Output processing-set directory (conventionally ``*.ps.zarr``).
    ms_name : str
        Name of the MSv4 group inside the processing set.
    ms_xds : xr.Dataset
        From :func:`~astroviper.processing_functions.simulation.measurement_set_layout.make_empty_visibility_xds`.
    antenna_xds, field_and_source_xds : xr.Dataset
    parallel_coords : dict
        GraphVIPER parallel coordinates (keys ``time`` and/or ``frequency``).
    compressor : numcodecs compressor or None
    double_precision : bool
        ``VISIBILITY`` complex128 / ``WEIGHT`` float64 if True, else complex64 / float32.
    overwrite : bool
        Replace an MSv4 named ``ms_name`` in ``ps_store``, or a ``ps_store``
        that is not a processing set. Without it either raises
        ``FileExistsError``.
    pointing_xds : xr.Dataset, optional
        Directions of the antennas; ``None`` writes none.

    Returns
    -------
    str
        Path of the MSv4 group (``<ps_store>/<ms_name>``).
    """
    import shutil

    import zarr
    from xradio._utils.zarr.config import ZARR_FORMAT
    from zarr.errors import BaseZarrError

    from astroviper.utils.io.image_store import (
        create_empty_data_variables_on_disk,
        visibility_data_variables_and_dims_double_precision,
        visibility_data_variables_and_dims_single_precision,
    )

    if os.path.exists(ps_store):
        try:
            root_type = zarr.open_group(ps_store, mode="r").attrs.get("type")
        except BaseZarrError:  # a directory or array, not a group
            root_type = None
        if root_type != "processing_set":
            if not overwrite:
                raise FileExistsError(
                    f"{ps_store} exists; pass overwrite=True to replace it."
                )
            shutil.rmtree(ps_store)
    ms_path = os.path.join(ps_store, ms_name)
    if os.path.exists(ms_path):
        if not overwrite:
            raise FileExistsError(
                f"{ms_path} exists; pass overwrite=True to replace it."
            )
        shutil.rmtree(ms_path)

    if not os.path.exists(ps_store):
        root = xr.DataTree()
        root.attrs["type"] = "processing_set"
        root.to_zarr(store=ps_store, mode="w", zarr_format=ZARR_FORMAT)

    ms_xdt = xr.DataTree(ms_xds)
    ms_xdt["antenna_xds"] = xr.DataTree(antenna_xds)
    ms_xdt["field_and_source_base_xds"] = xr.DataTree(field_and_source_xds)
    if pointing_xds is not None:
        ms_xdt["pointing_xds"] = xr.DataTree(pointing_xds)
    ms_xdt.to_zarr(store=ms_path, mode="w", zarr_format=ZARR_FORMAT)

    definitions = (
        visibility_data_variables_and_dims_double_precision
        if double_precision
        else visibility_data_variables_and_dims_single_precision
    )
    create_empty_data_variables_on_disk(
        ms_path,
        list(definitions.keys()),
        shape_dict=dict(ms_xds.sizes),
        parallel_coords=parallel_coords,
        compressor=compressor,
        double_precision=double_precision,
        data_variable_definitions=definitions,
    )
    return ms_path


def write_visibility_chunk_to_disk(
    ms_path: str, task_coords: dict, chunk_xds: xr.Dataset
) -> None:
    """Region-write the data variables of ``chunk_xds`` into an on-disk MSv4.

    Parameters
    ----------
    ms_path : str
        ``<ps_store>/<ms_name>`` created by :func:`create_empty_measurement_set_v4_on_disk`.
    task_coords : dict
        GraphVIPER task coordinates; ``task_coords[dim]["slice"]`` selects the
        region along each parallel dimension.
    chunk_xds : xr.Dataset
        In-memory chunk with (a subset of) ``VISIBILITY``, ``UVW``, ``WEIGHT``,
        ``FLAG`` whose dims match the on-disk arrays.
    """
    import zarr

    group = zarr.open_group(ms_path, mode="r+")
    for name, da in chunk_xds.data_vars.items():
        if name not in group:
            continue
        index = tuple(
            task_coords[dim]["slice"] if dim in task_coords else slice(None)
            for dim in da.dims
        )
        array = group[name]
        array[index] = np.asarray(da.values, dtype=array.dtype)


def require_measurement_sets(
    ps_xdt: xr.DataTree,
    path: str,
    scan_intents: str | list[str] | None,
    open_without_selection: Callable[[], xr.DataTree],
) -> None:
    """Refuse a processing set that has no Measurement Set after a selection.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        The processing set, with the Measurement Sets that have one of ``scan_intents``.
    path : str
        Where it is, for the error.
    scan_intents : str, list of str or None
        The selection. ``None``: all.
    open_without_selection : callable
        Opens the data with all scan intents, to name them in the error.

    Raises
    ------
    ValueError
        If ``ps_xdt`` has no child.
    """
    if ps_xdt.children:
        return
    if scan_intents is None:
        raise ValueError(
            f"{path} holds no visibilities that can be imaged (no MSv4 was opened)."
        )
    if isinstance(scan_intents, str):
        scan_intents = [scan_intents]
    of_data = {
        intent
        for ms_xdt in open_without_selection().children.values()
        for intent in ms_xdt.xr_ms.get_partition_info()["scan_intents"]
    }
    raise ValueError(
        f"No measurement set of {path} has one of the scan intents {list(scan_intents)}. "
        f"The data have {sorted(of_data)}. Pass scan_intents=None to image every scan "
        "intent."
    )


def observation_sub_dataset_names(
    ms_name: str,
    data_group: dict,
    sub_datasets: Container[str],
    load_pointing_table: bool = True,
) -> list[str]:
    """Names of the sub-datasets that describe the observation of an MSv4.

    Parameters
    ----------
    ms_name : str
        Name or path of the MSv4, for the errors.
    data_group : dict
        Data group that names the field and source dataset.
    sub_datasets : container of str
        What the MSv4 has: the children of its ``DataTree`` or its Zarr group.
    load_pointing_table : bool, optional
        If false, ``pointing_xds`` is left out.

    Returns
    -------
    list of str
        ``antenna_xds``, the field and source dataset of the data group and, if
        the MSv4 has one, ``pointing_xds``.

    Raises
    ------
    KeyError
        If the data group does not name a field and source dataset, or if the
        MSv4 does not have this dataset or ``antenna_xds``.
    """
    if "field_and_source" not in data_group:
        raise KeyError(
            f"The data group of {ms_name} names no field_and_source dataset: "
            f"{data_group}."
        )
    names = ["antenna_xds", data_group["field_and_source"]]
    missing = [name for name in names if name not in sub_datasets]
    if missing:
        raise KeyError(f"{ms_name} does not have the sub-datasets {missing}.")
    if load_pointing_table and "pointing_xds" in sub_datasets:
        names.append("pointing_xds")
    return names


def select_main_dataset(selection: dict | None) -> dict:
    """The part of a task's selection of an MSv4 that is for its main dataset.

    Parameters
    ----------
    selection : dict or None
        ``{dimension: selector}``. The selector of the times can be a list of slices
        (:func:`~astroviper.utils.index_slices.slices_of_places`). The key
        ``"pointing_xds"`` is for :func:`select_pointing_samples`.

    Returns
    -------
    dict
        ``{dimension: selector}`` for ``isel``: slices and integers of places.
    """
    selectors = {
        dimension: selector
        for dimension, selector in (selection or {}).items()
        if dimension != "pointing_xds"
    }
    times = selectors.get("time")
    if isinstance(times, list) and all(isinstance(part, slice) for part in times):
        selectors["time"] = places_of_slices(times)
    return selectors


def attach_sub_datasets(
    ms_xdt: xr.DataTree,
    ms_path: str,
    data_group_name: str,
    selection: dict | None,
    pointing_selection: dict | None = None,
    load_pointing_table: bool = True,
) -> None:
    """Load the sub-datasets that describe the observation of an MSv4 into memory.

    Parameters
    ----------
    ms_xdt : xr.DataTree
        The main dataset, as a node task loaded it. Changed in place: the
        datasets of :func:`observation_sub_dataset_names` become its children
        (:func:`add_sub_dataset`), and it gets the coordinate ``field_name`` and
        the stored attributes of ``time`` and ``frequency``, such as the integration
        time, the width of the channels and the observer of the frequencies.
    ms_path : str
        Path of the stored MSv4.
    data_group_name : str
        Data group of ``ms_xdt`` that names the field and source dataset.
    selection : dict or None
        ``{dimension: selector}`` with which ``ms_xdt`` was read. The
        sub-datasets are read whole.
    pointing_selection : dict, optional
        The samples of ``pointing_xds`` that are read instead of all of them, for
        :func:`select_pointing_samples`.
    load_pointing_table : bool, optional
        If false, ``pointing_xds`` is left out.

    Raises
    ------
    KeyError
        As :func:`observation_sub_dataset_names`.
    """
    import zarr

    from astroviper.utils.io.chunk_io.zarr_chunks import retry_transient_io

    def sub_dataset_names():
        return observation_sub_dataset_names(
            ms_path,
            ms_xdt.attrs["data_groups"][data_group_name],
            zarr.open_group(ms_path, mode="r", use_consolidated=False),
            load_pointing_table,
        )

    def open_dataset(group=None):
        return xr.open_zarr(ms_path, group=group, chunks=None, consolidated=False)

    def load_sub_dataset(name):
        sub_xds = open_dataset(name)
        if "time" in sub_xds.dims and "time" not in sub_xds.coords:
            # A store has the axis that a group shares with the main dataset once.
            sub_xds = sub_xds.assign_coords(time=main_xds["time"].variable)
        if name == "pointing_xds":
            sub_xds = select_pointing_samples(sub_xds, pointing_selection)
        return sub_xds.load()

    names = retry_transient_io(f"groups of {ms_path}", sub_dataset_names)
    main_xds = retry_transient_io(
        f"times and frequencies of {ms_path}",
        lambda: open_dataset()[["time", "frequency", "field_name"]].load(),
    )
    of_times = {"time": selection["time"]} if "time" in (selection or {}) else {}
    ms_xdt.coords["field_name"] = main_xds["field_name"].variable.isel(of_times)
    for name in ("time", "frequency"):
        ms_xdt[name].attrs = {**main_xds[name].attrs, **ms_xdt[name].attrs}
    for name in names:
        sub_xds = retry_transient_io(
            f"{name} of {ms_path}", lambda name=name: load_sub_dataset(name)
        )
        add_sub_dataset(ms_xdt, name, sub_xds)


def select_pointing_samples(
    pointing_xds: xr.Dataset, selection: dict | None = None
) -> xr.Dataset:
    """What the directions of the antennas need of a pointing table, not read.

    Parameters
    ----------
    pointing_xds : xr.Dataset
        A pointing table, lazy or in memory.
    selection : dict or None
        ``"time"``, a list of slices of the samples, and ``"sample_step"``, the step of the
        whole table in s. ``None`` takes all samples.

    Returns
    -------
    xr.Dataset
        ``POINTING_BEAM`` alone, with these samples, or nothing if the table does not have
        it. The attribute ``sample_step`` tells that they are only a part
        (:func:`~astroviper.processing_functions.coordinates.observation_geometry.pointing_samples_of_times`).
    """
    pointing_xds = pointing_xds[
        [name for name in pointing_xds if name == "POINTING_BEAM"]
    ]
    if selection is None:
        return pointing_xds
    dims = pointing_xds.POINTING_BEAM.dims
    samples = places_of_slices(selection["time"])
    return pointing_xds.isel(
        {"time" if "time" in dims else "time_pointing": samples}
    ).assign_attrs(sample_step=selection["sample_step"])


def attach_integration_times(
    ms_xdt: xr.DataTree, ms_path: str, selection: dict | None
) -> None:
    """Load the integration times of the samples of an MSv4 into memory.

    Parameters
    ----------
    ms_xdt : xr.DataTree
        The main dataset, as a node task loaded it. Changed in place: it gets the variable
        ``EFFECTIVE_INTEGRATION_TIME`` (s), if the stored MSv4 has it.
    ms_path : str
        Path of the stored MSv4.
    selection : dict or None
        ``{dimension: selector}`` with which ``ms_xdt`` was read.
    """
    from astroviper.utils.io.chunk_io.zarr_chunks import retry_transient_io

    name = "EFFECTIVE_INTEGRATION_TIME"
    if name in ms_xdt.data_vars:  # XRADIO's loader reads it with the others.
        return

    def load():
        xds = xr.open_zarr(ms_path, chunks=None, consolidated=False)
        if name in xds:
            variable = xds[name].variable
            return variable.isel(selection or {}, missing_dims="ignore").load()

    variable = retry_transient_io(f"{name} of {ms_path}", load)
    if variable is not None:
        ms_xdt[name] = variable


def add_sub_dataset(ms_xdt: xr.DataTree, name: str, sub_xds: xr.Dataset) -> None:
    """Put a sub-dataset, whole, under an MSv4 in memory.

    A group of a ``DataTree`` must have the same axis ``time`` as the group above
    it. A sub-dataset on the times of the whole MSv4 therefore gets an axis of its
    own if ``ms_xdt`` has a selection of these times: ``pointing_xds`` gets
    ``time_pointing``, the name of MSv4 for pointings at other times than the data,
    and the field and source dataset of an ephemeris ``time_field_and_source``. Its
    ``time_ephemeris`` is another axis: the times of the ephemeris.

    Parameters
    ----------
    ms_xdt : xr.DataTree
        The MSv4. Changed in place: it gets the child ``name``.
    name : str
        Name of the sub-dataset.
    sub_xds : xr.Dataset
        The sub-dataset with the coordinates of all its axes.
    """
    if "time" in sub_xds.dims and not sub_xds.indexes["time"].equals(
        ms_xdt.dataset.indexes["time"]
    ):
        own_time = (
            "time_pointing" if name == "pointing_xds" else "time_field_and_source"
        )
        sub_xds = sub_xds.rename(time=own_time)
        sub_xds[own_time].attrs["type"] = own_time
    ms_xdt[name] = xr.DataTree(sub_xds)
