"""Lifecycle helpers for xarray DataTree/Dataset objects."""


def clear_cached_accessors(xds) -> None:
    """Break the reference cycle between ``xds`` and its cached accessors.

    The first access to a registered accessor (for example ``img_xds.xr_img``)
    stores the accessor in the ``_cache`` of the object, and the accessor refers
    back to the object. This cycle keeps every array of the dataset in memory
    until a full garbage collection. xarray makes an accessor again at the next
    access, so the cache can be cleared at any time.

    Parameters
    ----------
    xds : xarray.Dataset, xarray.DataTree or None
        Changed in place: its accessor cache is cleared. Nothing is done for an
        object without a cache.
    """
    cache = getattr(xds, "_cache", None)
    if isinstance(cache, dict):
        cache.clear()


def release_data_tree(xdt) -> None:
    """Take a DataTree apart, so that its arrays are freed with the last reference.

    A parent node refers to its children and a child to its parent. A tree that
    is dropped as it is therefore stays in memory, with the visibilities and
    weights of its task, until a full garbage collection. Call this function on a
    tree that only the task owns, right before the last reference to it goes.

    Parameters
    ----------
    xdt : xarray.DataTree
        Changed in place: no node has children afterwards. Nothing is done for
        another type, such as the dictionary of datasets of the data-loading
        layer, which tasks can share.
    """
    import xarray as xr

    if not isinstance(xdt, xr.DataTree):
        return
    for node in list(xdt.subtree)[::-1]:
        clear_cached_accessors(node)
        node.children = {}


def move_into_tree(parent, name, xdt) -> None:
    """Put a tree that nobody else uses into another one, as ``parent[name] = xdt``.

    xarray puts a shallow copy of the tree there. The tree itself would keep all arrays in
    memory until a full garbage collection, so it is taken apart.

    Parameters
    ----------
    parent : xarray.DataTree or dict
        Changed in place. A dictionary gets ``xdt`` itself.
    name : str
    xdt : xarray.DataTree
        Not usable afterwards, if ``parent`` is a tree.
    """
    parent[name] = xdt
    if parent[name] is not xdt:
        release_data_tree(xdt)
