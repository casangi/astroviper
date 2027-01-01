"""Names, store and routing functions shared by the continuum cache creators and consumers."""

CONTINUUM_WEIGHT_CACHE_VARIABLE = "WEIGHT_IMAGING_CONTINUUM_CACHE"
CONTINUUM_WEIGHT_CACHE_GROUP = "_CONTINUUM_WEIGHT_CACHE"
MFS_VISIBILITY_GRID_CACHE_GROUP = "_MFS_VISIBILITY_GRID_CACHE"
MVC_VISIBILITY_GRID_CACHE_GROUP = "_MVC_VISIBILITY_GRID_CACHE"
MVC_OBSERVED_VISIBILITY_CACHE = "_MVC_OBSERVED_VISIBILITY_CACHE"
MVC_OBSERVED_NORMALIZATION_CACHE = "_MVC_OBSERVED_NORMALIZATION_CACHE"
MVC_LOCAL_BEAM_ADDITIVE_VARIABLES = (
    "MVC_RESIDUAL_BEAM_SQUARED_TAYLOR_SUM",
    "MVC_RESIDUAL_WEIGHT_TAYLOR_SUM",
    "MVC_RESIDUAL_BEAM_CHANNEL_COUNT",
)
MVC_LOCAL_BEAM_STATIC_VARIABLES = (
    "MVC_RESIDUAL_BEAM_SQUARED_TAYLOR_SUM",
    "MVC_RESIDUAL_WEIGHT_TAYLOR_SUM",
    "MVC_RESIDUAL_BEAM_SUPPORTED",
)
WIDEBAND_PRIMARY_BEAM_CACHE_GROUP = "_WIDEBAND_PRIMARY_BEAM_CACHE"
WIDEBAND_PRIMARY_BEAM_CACHE_VARIABLE = "PRIMARY_BEAM"

# Each continuum cache by name: the group that holds it in the image store; for
# a cache held per task in memory, the label of its task-mismatch error and its
# keys in a map task's result (leaf), in a reduced result (mapping) and in a
# task's mapping.
CONTINUUM_CACHES = {
    "imaging_weights": {
        "group": CONTINUUM_WEIGHT_CACHE_GROUP,
        "label": "imaging-weight",
        "leaf_key": "weight_datasets",
        "mapping_key": "weight_cache_mapping",
        "task_key": "weight_datasets",
    },
    "mfs_visibility_grid": {"group": MFS_VISIBILITY_GRID_CACHE_GROUP},
    "mvc_visibility_grid": {
        "group": MVC_VISIBILITY_GRID_CACHE_GROUP,
        "label": "MVC visibility-grid",
        "leaf_key": "observed_visibility_grid_xds",
        "mapping_key": "observed_visibility_grid_mapping",
        "task_key": "observed_visibility_grid_xds",
    },
    "wideband_primary_beam": {
        "group": WIDEBAND_PRIMARY_BEAM_CACHE_GROUP,
        "label": "MVC primary-beam",
        "leaf_key": "pb_xds",
        "mapping_key": "pb_cache_mapping",
        "task_key": "primary_beam_xds",
    },
    # Those of a continuum image with beam models, beside its imaging weights: the tables of a
    # gridder with a beam, the weights for the PSFs of the regions, the functions of each
    # region, the residual before a model update, the clean masks, and large datasets that the
    # tasks of the next graph read.
    "gridder_tables": {"group": "_GRIDDER_TABLE_CACHE"},
    "region_weights": {"group": "_REGION_WEIGHT_CACHE"},
    "region_functions": {"group": "_REGION_FUNCTION_CACHE"},
    "residual": {"group": "_RESIDUAL_CACHE"},
    "clean_mask": {"group": "_CLEAN_MASK_CACHE"},
    "sky_model": {"group": "_SKY_MODEL_CACHE"},
}
BEAM_MODEL_CACHES = (
    "gridder_tables",
    "region_weights",
    "region_functions",
    "residual",
    "clean_mask",
    "sky_model",
)
# The most pixels of a Stokes plane in one chunk of the residual or of a mask: as many as the
# length of a model update is found from at a time.
_PIXELS_OF_CHUNK = 1 << 20


def kept_caches(caches, memory_modes):
    """Name the caches that a continuum run keeps, and where it keeps each.

    Parameters
    ----------
    caches : tuple of (str, str)
        The ``caches`` of a continuum imager: the name of each cache in
        ``CONTINUUM_CACHES`` and the memory-mode parameter that places it.
    memory_modes : dict
        The value of each of those parameters.

    Returns
    -------
    dict of str to str
        ``"in_place"`` or ``"in_memory"`` by cache name, in the order of
        ``caches``; a cache whose memory mode is ``"recompute"`` is not kept
        and not listed.
    """
    return {
        name: memory_modes[parameter]
        for name, parameter in caches
        if memory_modes[parameter] in ("in_place", "in_memory")
    }


def cache_array_dims(array):
    """The dimension names of a Zarr array.

    Parameters
    ----------
    array : zarr.Array
        An array of Zarr format 3 (names in its metadata) or 2 (names in its
        ``_ARRAY_DIMENSIONS`` attribute).

    Returns
    -------
    tuple of str
    """
    if array.metadata.zarr_format == 3:
        return tuple(array.metadata.dimension_names)
    return tuple(array.attrs["_ARRAY_DIMENSIONS"])


def replace_cache_group(image_store, cache_name):
    """Replace the group of a continuum cache by an empty one.

    Parameters
    ----------
    image_store : str
        The Zarr image store.
    cache_name : str
        A key of ``CONTINUUM_CACHES``.

    Returns
    -------
    zarr.Group
        The new group, in the Zarr format of the store.
    """
    import zarr

    root = zarr.open_group(image_store, mode="r+", use_consolidated=False)
    group = CONTINUUM_CACHES[cache_name]["group"]
    if group in root:
        del root[group]
    return root.create_group(group)


def create_cache_arrays(group, arrays, zarr_format, compressor):
    """Create cache arrays in a group, in order, then write their dimension names.

    Parameters
    ----------
    group : zarr.Group
        The group that holds the arrays.
    arrays : dict
        ``{name: (dims, options)}``: the dimension names of each array and
        the keyword arguments of ``zarr.Group.create_array``.
    zarr_format : int
        The Zarr format of the store: 3 passes the dimension names to
        ``create_array``; 2 passes ``compressor`` for each array without
        ``data`` and writes the names as the ``_ARRAY_DIMENSIONS`` attribute
        once every array exists.
    compressor : object
        The Zarr format 2 compressor.
    """
    created = {}
    for name, (dims, options) in arrays.items():
        options = dict(options)
        if zarr_format == 3:
            options["dimension_names"] = dims
        elif "data" not in options:
            options["compressor"] = compressor
        created[name] = group.create_array(name, **options)
    if zarr_format == 2:
        for name, (dims, _) in arrays.items():
            created[name].attrs["_ARRAY_DIMENSIONS"] = list(dims)


def open_cache_group(image_store, cache_name, mode, message):
    """Open the group of a continuum cache.

    Parameters
    ----------
    image_store : str
        The Zarr image store.
    cache_name : str
        A key of ``CONTINUUM_CACHES``.
    mode : {"r", "r+"}
        The mode of ``zarr.open_group``.
    message : str
        The text of the error when the store has no such group.

    Returns
    -------
    zarr.Group

    Raises
    ------
    KeyError
        If the store has no group of the cache.
    """
    import zarr

    root = zarr.open_group(image_store, mode=mode, use_consolidated=False)
    group = CONTINUUM_CACHES[cache_name]["group"]
    if group not in root:
        raise KeyError(message)
    return root[group]


def remove_cache_group(image_store, cache_name):
    """Remove the group of a continuum cache if it exists.

    Parameters
    ----------
    image_store : str
        The Zarr image store.
    cache_name : str
        A key of ``CONTINUUM_CACHES``.
    """
    import zarr

    root = zarr.open_group(image_store, mode="r+", use_consolidated=False)
    group = CONTINUUM_CACHES[cache_name]["group"]
    if group in root:
        del root[group]


def remove_cache_entry(image_store, cache_name, name):
    """Remove one array or dataset of a continuum cache if it exists.

    Parameters
    ----------
    image_store : str
        The Zarr image store.
    cache_name : str
        A key of ``CONTINUUM_CACHES``.
    name : str
        The name with which :func:`write_cache_planes` or :func:`write_cache_dataset` wrote
        it.
    """
    group = open_cache_group(
        image_store, cache_name, "r+", _MISSING_CACHE.format(cache_name)
    )
    if name in group:
        del group[name]


_MISSING_CACHE = "The image store has no cache {!r}."


def write_cache_planes(image_store, cache_name, name, planes):
    """Write images with Taylor terms and Stokes planes as one array of a cache.

    Its chunks hold all terms of some rows of one Stokes plane. One of them at a time is
    copied. An array of numbers that are not whole is not compressed, as noise does not get
    smaller.

    Parameters
    ----------
    image_store : str
        The Zarr image store.
    cache_name : str
        A key of ``CONTINUUM_CACHES``.
    name : str
        Name of the array. One of the same name is replaced.
    planes : numpy.ndarray
        ``[n_time, n_taylor_terms, n_polarization, n_l, n_m]``.
    """
    group = open_cache_group(
        image_store, cache_name, "r+", _MISSING_CACHE.format(cache_name)
    )
    n_time, n_terms, n_polarization, n_l, n_m = planes.shape
    n_rows = min(n_l, max(1, _PIXELS_OF_CHUNK // n_m))
    array = group.create_array(
        name,
        shape=planes.shape,
        chunks=(n_time, n_terms, 1, n_rows, n_m),
        dtype=planes.dtype,
        compressors=None if planes.dtype.kind == "f" else "auto",
        fill_value=0,
        overwrite=True,
    )
    for polarization in range(n_polarization):
        for row in range(0, n_l, n_rows):
            chunk = (
                ...,
                slice(polarization, polarization + 1),
                slice(row, min(row + n_rows, n_l)),
                slice(None),
            )
            array[chunk] = planes[chunk]


def read_cache_planes(
    image_store, cache_name, name, polarization=slice(None), rows=slice(None)
):
    """Read what :func:`write_cache_planes` wrote.

    Parameters
    ----------
    image_store : str
        The Zarr image store.
    cache_name : str
        A key of ``CONTINUUM_CACHES``.
    name : str
        Name of the array.
    polarization, rows : slice, optional
        The Stokes planes and the rows along ``l``. All of them by default.

    Returns
    -------
    numpy.ndarray
        ``[n_time, n_taylor_terms, n_polarization, n_l, n_m]`` of this part.
    """
    group = open_cache_group(
        image_store, cache_name, "r", _MISSING_CACHE.format(cache_name)
    )
    return group[name][..., polarization, rows, :]


def write_cache_dataset(image_store, cache_name, name, xds):
    """Write a dataset as a group of a cache, each variable as one chunk.

    Tasks can write datasets of different names at the same time.

    Parameters
    ----------
    image_store : str
        The Zarr image store.
    cache_name : str
        A key of ``CONTINUUM_CACHES``.
    name : str
        Name of the group. One of the same name is replaced.
    xds : xarray.Dataset
        In memory. Its attributes are values for JSON.
    """
    group = open_cache_group(
        image_store, cache_name, "r+", _MISSING_CACHE.format(cache_name)
    )
    xds.to_zarr(
        image_store,
        group=f"{CONTINUUM_CACHES[cache_name]['group']}/{name}",
        mode="w",
        consolidated=False,
        zarr_format=group.metadata.zarr_format,
        encoding={
            variable: {"chunks": xds[variable].shape, "compressors": None}
            for variable in xds.data_vars
            if xds[variable].size
        },
    )


def read_cache_dataset(image_store, cache_name, name, without=(), only=None):
    """Read what :func:`write_cache_dataset` wrote.

    Parameters
    ----------
    image_store : str
        The Zarr image store.
    cache_name : str
        A key of ``CONTINUUM_CACHES``.
    name : str
        Name of the group.
    without : sequence of str, optional
        Variables that are not read.
    only : list of str, optional
        The variables that are read, with their coordinates. ``None`` (default): all.

    Returns
    -------
    xarray.Dataset
        In memory.
    """
    import xarray as xr

    group = f"{CONTINUUM_CACHES[cache_name]['group']}/{name}"
    with xr.open_zarr(image_store, group=group, consolidated=False, chunks=None) as xds:
        chosen_xds = xds.drop_vars(without, errors="ignore")
        return (chosen_xds if only is None else chosen_xds[only]).load()


def stored_coordinate_indexer(stored_values, selected_values, dimension):
    """Map a loaded coordinate onto its exact positions in the Zarr store."""
    import numpy as np

    stored_values = np.asarray(stored_values)
    selected_values = np.asarray(selected_values)
    if np.array_equal(stored_values, selected_values):
        return slice(None)

    if np.unique(stored_values).size != stored_values.size:
        raise ValueError(f"Stored coordinate {dimension!r} contains duplicate values.")

    positions = {
        value.item() if hasattr(value, "item") else value: index
        for index, value in enumerate(stored_values)
    }
    try:
        indices = np.asarray(
            [
                positions[value.item() if hasattr(value, "item") else value]
                for value in selected_values
            ],
            dtype=np.int64,
        )
    except KeyError as exc:
        raise ValueError(
            f"Selected coordinate {dimension!r} contains value {exc.args[0]!r} "
            "that is absent from the in-place store."
        ) from exc

    return indices


def write_cache_region(io_engine, target, array_path, indexers, values):
    """Write ``values`` at ``indexers`` of the cache array ``target``.

    ``"xradio"`` writes the orthogonal selection with zarr-python. ``"chunk"``
    writes whole chunks with :func:`astroviper.utils.io.chunk_io.write_zarr`: the
    task owns the contiguous positions it writes along ``frequency`` (one chunk
    per channel), every other dimension is written in full and positions the
    task does not hold keep the cache's fill value.
    """
    import os

    import numpy as np

    if io_engine != "chunk":
        target.oindex[tuple(indexers)] = values
        return

    import xarray as xr

    from astroviper.utils.io import chunk_io

    dims = (
        tuple(target.metadata.dimension_names)
        if target.metadata.zarr_format == 3
        else tuple(target.attrs["_ARRAY_DIMENSIONS"])
    )
    axis = dims.index("frequency")
    index = [
        np.arange(n)[ix] if isinstance(ix, slice) else np.asarray(ix)
        for ix, n in zip(indexers, target.shape, strict=True)
    ]
    owned = index[axis]
    start, stop = int(owned.min()), int(owned.min()) + owned.size
    if not np.array_equal(np.sort(owned), np.arange(start, stop)):
        raise ValueError(
            f"{array_path}: the task's frequency positions are not contiguous."
        )
    values = np.asarray(values)
    shape = list(target.shape)
    shape[axis] = stop - start
    block = np.full(shape, target.fill_value, dtype=values.dtype)
    index[axis] = owned - start
    block[np.ix_(*index)] = values
    store, name = os.path.split(array_path)
    chunk_io.write_zarr(
        store,
        [name.lower()],
        {"frequency": {"slice": slice(start, stop)}},
        xr.Dataset({name: (dims, block)}),
    )


def single_leaf_cache_mapping(input_data, cache_name, fallback=None):
    """Normalize an unreduced one-task cache to the reducer's mapping schema.

    Parameters
    ----------
    input_data : dict
        A reduced result, or the result of one map task that no reduction
        combined.
    cache_name : str
        A key of ``CONTINUUM_CACHES`` of a cache held per task.
    fallback : dict, optional
        The mapping when ``input_data`` has no entry under the cache's mapping
        key.

    Returns
    -------
    dict or None
        The cache's mapping in ``input_data``, else ``fallback``; if that is
        None and ``input_data`` holds the cache's leaf, ``{task_id: leaf}``.

    Raises
    ------
    KeyError
        If the leaf is to be normalized and ``input_data`` has no ``task_id``.
    """
    mapping_key = CONTINUUM_CACHES[cache_name]["mapping_key"]
    leaf_key = CONTINUUM_CACHES[cache_name]["leaf_key"]
    mapping = input_data.get(mapping_key, fallback)
    if mapping is not None or leaf_key not in input_data:
        return mapping
    if "task_id" not in input_data:
        raise KeyError(
            f"A single-leaf {leaf_key!r} result must also contain 'task_id'."
        )
    return {int(input_data["task_id"]): input_data[leaf_key]}


def merge_task_caches(
    destination,
    result,
    cache_name,
    input_index,
    *,
    duplicate_message,
    mapping_message,
    task_id_message=None,
    check=None,
):
    """Merge one reducer input's entries of a cache held per task.

    A map task's result holds the cache under its leaf key, with its
    ``task_id``; a reduced result holds the cache's mapping by task ID. The
    leaf is merged first, then the mapping's entries in their order.

    Parameters
    ----------
    destination : dict
        The reduced mapping of the cache by task ID, updated in place.
    result : dict
        One input of the reducer.
    cache_name : str
        A key of ``CONTINUUM_CACHES`` of a cache held per task.
    input_index : int
        The position of ``result`` among the reducer's inputs.
    duplicate_message : str
        The text of the ``ValueError`` for a task that ``destination``
        already holds; ``{task_id}`` stands for the task ID.
    mapping_message : str
        The text of the ``TypeError`` for a mapping that is not a dictionary;
        ``{input_index}`` and ``{type_name}`` stand for the position and the
        name of the mapping's type.
    task_id_message : str, optional
        The text of the ``KeyError`` for a leaf without ``task_id``;
        ``{input_index}`` stands for the position. Without it, such a leaf
        raises ``KeyError('task_id')``.
    check : callable, optional
        ``check(task_id, entry)``, called for each entry after the duplicate
        check and before the entry is stored.

    Raises
    ------
    KeyError
        If the leaf comes without ``task_id``.
    TypeError
        If the mapping is not a dictionary.
    ValueError
        If ``destination`` already holds a task.
    """
    leaf_key = CONTINUUM_CACHES[cache_name]["leaf_key"]
    mapping_key = CONTINUUM_CACHES[cache_name]["mapping_key"]
    if leaf_key in result:
        if task_id_message is not None and "task_id" not in result:
            raise KeyError(task_id_message.format(input_index=input_index))
        _merge_task_entries(
            destination,
            {int(result["task_id"]): result[leaf_key]},
            duplicate_message,
            check,
        )
    if mapping_key in result:
        incoming = result[mapping_key]
        if not isinstance(incoming, dict):
            raise TypeError(
                mapping_message.format(
                    input_index=input_index, type_name=type(incoming).__name__
                )
            )
        _merge_task_entries(destination, incoming, duplicate_message, check)


def _merge_task_entries(destination, incoming, duplicate_message, check):
    """Store each entry of ``incoming`` in ``destination`` by integer task ID."""
    for task_id, entry in incoming.items():
        task_id = int(task_id)
        if task_id in destination:
            raise ValueError(duplicate_message.format(task_id=task_id))
        if check is not None:
            check(task_id, entry)
        destination[task_id] = entry


def check_task_caches(node_task_data_mapping, cache_mapping, cache_name):
    """Require a cache entry for every continuum task and no foreign task IDs.

    Compare task ownership only. Product layout checks stay with their consumers,
    and duplicate-result checks stay with reduction. Neither mapping is modified.

    Parameters
    ----------
    node_task_data_mapping : dict
        The continuum tasks by task ID.
    cache_mapping : dict
        The cache's entries by task ID.
    cache_name : str
        A key of ``CONTINUUM_CACHES`` of a cache held per task.

    Raises
    ------
    ValueError
        If the two mappings do not hold the same task IDs.
    """
    expected = {int(task_id) for task_id in node_task_data_mapping}
    actual = {int(task_id) for task_id in cache_mapping}
    if actual != expected:
        label = CONTINUUM_CACHES[cache_name]["label"]
        raise ValueError(
            f"The {label} cache does not match the continuum tasks: "
            f"expected={sorted(expected)}, received={sorted(actual)}."
        )


def mapping_with_task_caches(node_task_data_mapping, cache_mapping, cache_name):
    """Attach only each task's own entry of an in-memory cache to its mapping.

    Parameters
    ----------
    node_task_data_mapping : dict
        The continuum tasks by task ID; not modified.
    cache_mapping : dict
        The cache's entries by task ID; not modified.
    cache_name : str
        A key of ``CONTINUUM_CACHES`` of a cache held per task.

    Returns
    -------
    dict
        By integer task ID, a copy of each task's mapping with the task's own
        entry under the cache's task key.

    Raises
    ------
    ValueError
        If the cache's task IDs are not the tasks' (``check_task_caches``).
    """
    check_task_caches(node_task_data_mapping, cache_mapping, cache_name)

    task_key = CONTINUUM_CACHES[cache_name]["task_key"]
    task_mapping = {}
    for task_id, mapping in node_task_data_mapping.items():
        task_id = int(task_id)
        task_mapping[task_id] = dict(mapping)
        task_mapping[task_id][task_key] = cache_mapping[task_id]
    return task_mapping
