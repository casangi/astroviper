"""Names and store functions shared by the continuum cache creators and consumers."""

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

# Each continuum cache by name: the group that holds it in the image store.
CONTINUUM_CACHES = {
    "imaging_weights": {"group": CONTINUUM_WEIGHT_CACHE_GROUP},
    "mfs_visibility_grid": {"group": MFS_VISIBILITY_GRID_CACHE_GROUP},
    "mvc_visibility_grid": {"group": MVC_VISIBILITY_GRID_CACHE_GROUP},
    "wideband_primary_beam": {"group": WIDEBAND_PRIMARY_BEAM_CACHE_GROUP},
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
    writes whole chunks with :func:`astroviper.utils.chunk_io.write_zarr`: the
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

    from astroviper.utils import chunk_io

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
