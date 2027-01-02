"""One Measurement Set in place of many that differ only in their times."""

import copy

import numpy as np
import xarray as xr

from astroviper.utils.data_tree import move_into_tree
from astroviper.utils.index_slices import as_slice

# What the imaging reads from the attributes of the channels: the observer of their
# frequencies, their width, and the image channel that each one belongs to.
_CHANNEL_ATTRIBUTES = ("observer", "channel_width", "image_frequency_boundaries")
# The coordinate that tells which Measurement Set each time of a joined one comes from.
_SOURCE_OF_TIME = "measurement_set_name"


def join_measurement_sets(ps_xdt: xr.DataTree | dict[str, xr.DataTree]) -> xr.DataTree:
    """Join the Measurement Sets that differ only in their times.

    A mosaic often has one Measurement Set for each field, and every stage of the imaging
    takes some time for each of them. The images are the same without the join.

    Parameters
    ----------
    ps_xdt : xr.DataTree or dict of xr.DataTree
        Measurement Sets v4 by name, with the sub-datasets ``antenna_xds`` and
        ``observation_geometry_xds`` (from
        :func:`~astroviper.processing_functions.coordinates.observation_geometry.add_observation_geometry`).
        They stay as they are.

    Returns
    -------
    xr.DataTree
        A new processing set. Those Measurement Sets are joined that have the same antennas
        at the same positions, the same baselines in the same order, the same integration
        time, channels, polarizations, variables and data groups, and the same geometry
        apart from what changes with the time. The channels must also have the same width
        and the same observer; the name of their spectral window can differ. The result is
        sorted by time and has the name and the attributes of the first of them. Its
        coordinate ``measurement_set_name`` has the name of the one that each time comes
        from (:func:`times_of_measurement_sets`). Its
        sub-datasets are ``antenna_xds`` and ``observation_geometry_xds``, which has the
        phase centre of each time. So it has no dataset of the fields. Every other
        Measurement Set is the one of ``ps_xdt``, without a copy of its variables. No data
        group names a dataset of the fields, because the imager needs the same data groups
        in all Measurement Sets.

    Raises
    ------
    KeyError
        If a Measurement Set has no ``observation_geometry_xds``.
    """
    groups = []
    for ms_name, ms_xdt in ps_xdt.items():
        if "observation_geometry_xds" not in ms_xdt.children:
            raise KeyError(
                f"The Measurement Set {ms_name!r} has no observation_geometry_xds."
            )
        for names, parts in groups:
            if _differ_only_in_time(parts[0], ms_xdt):
                parts.append(ms_xdt)
                names.append(ms_name)
                break
        else:
            groups.append(([ms_name], [ms_xdt]))
    joined = xr.DataTree()
    for names, parts in groups:
        if len(parts) > 1:
            move_into_tree(joined, names[0], _join(names, parts))
        else:
            joined[names[0]] = parts[0]
    if isinstance(ps_xdt, xr.DataTree):
        joined.attrs = copy.deepcopy(ps_xdt.attrs)
    for ms_xdt in joined.values():
        # A data group that is added to the new processing set is not added to the old one.
        ms_xdt.attrs = copy.deepcopy(ms_xdt.attrs)
        for data_group in ms_xdt.attrs["data_groups"].values():
            data_group.pop("field_and_source", None)
    return joined


def times_of_measurement_sets(ms_name, ms_xdt):
    """Where the times of each original Measurement Set are in one of a joined processing set.

    Parameters
    ----------
    ms_name : str
    ms_xdt : xr.DataTree
        A Measurement Set of the result of :func:`join_measurement_sets`, or any other one.

    Returns
    -------
    dict of slice or numpy.ndarray
        For the name of each original Measurement Set the places of its times, in their order.
        Only ``{ms_name: slice(None)}`` for one that is not joined.
    """
    if _SOURCE_OF_TIME not in ms_xdt.coords:
        return {ms_name: slice(None)}
    source = ms_xdt.coords[_SOURCE_OF_TIME].values
    return {
        str(name): as_slice(np.flatnonzero(source == name))
        for name in np.unique(source)
    }


def _differ_only_in_time(first, second):
    """Whether everything that a joined Measurement Set takes from its first part is right
    for the second one, too."""
    of_first, of_second = _without_times(first), _without_times(second)
    return (
        _channels(first).identical(_channels(second))
        # Those of the times are their scale, their format and the integration time.
        and first.time.variable[:0].identical(second.time.variable[:0])
        and _data_groups(first) == _data_groups(second)
        and of_first.equals(of_second)
        and all(
            variable.dtype == of_second[name].dtype
            for name, variable in of_first.data_vars.items()
        )
        and _without_times(first["antenna_xds"]).equals(
            _without_times(second["antenna_xds"])
        )
        and _without_times(first["observation_geometry_xds"]).identical(
            _without_times(second["observation_geometry_xds"])
        )
    )


def _channels(ms_xdt):
    """The frequencies with the attributes that count. Others can differ, such as the name of
    the spectral window, which has a number from the execution."""
    frequency = ms_xdt.frequency.variable.copy(deep=False)
    frequency.attrs = {
        name: frequency.attrs[name]
        for name in _CHANNEL_ATTRIBUTES
        if name in frequency.attrs
    }
    return frequency


def _without_times(node):
    """The dataset of a node, with no element on the axis of the time."""
    xds = node.to_dataset(inherit=False)
    return xds.isel(time=slice(0, 0), missing_dims="ignore")


def _data_groups(ms_xdt):
    """The variable of each role in each data group."""
    return {
        name: {
            role: variable
            for role, variable in data_group.items()
            if role not in ("date", "description", "field_and_source")
        }
        for name, data_group in ms_xdt.attrs["data_groups"].items()
    }


def _join(names, parts):
    """One Measurement Set of parts that differ only in their times, and their ``names``."""
    time = np.concatenate([ms_xdt.time.values for ms_xdt in parts])
    # The place of each time of the parts, one after the other, in the result.
    place = np.empty(time.size, int)
    place[np.argsort(time, kind="stable")] = np.arange(time.size)
    first_of_part = np.cumsum([ms_xdt.sizes["time"] for ms_xdt in parts])[:-1]
    places = [as_slice(of_part) for of_part in np.split(place, first_of_part)]

    def join(nodes):
        # What has no axis of the time comes from the first part, without a comparison:
        # _differ_only_in_time has made it. The geometry has no coordinate of the time of
        # its own, so both datasets are sorted by the same numbers.
        datasets = [node.to_dataset(inherit=False) for node in nodes]
        first = datasets[0]
        joined = {
            name: _join_variable([xds.variables[name] for xds in datasets], places)
            for name, variable in first.variables.items()
            if "time" in variable.dims
        }
        coords = {name: joined.pop(name) for name in first.coords if name in joined}
        return xr.DataTree(first.drop_dims("time").assign(joined).assign_coords(coords))

    ms_xdt = join(parts)
    source = np.empty(time.size, np.asarray(names).dtype)
    for name, of_part in zip(names, places, strict=True):
        source[of_part] = name
    ms_xdt.coords[_SOURCE_OF_TIME] = ("time", source)
    ms_xdt["antenna_xds"] = xr.DataTree(
        parts[0]["antenna_xds"].to_dataset(inherit=False)
    )
    ms_xdt["observation_geometry_xds"] = join(
        [part["observation_geometry_xds"] for part in parts]
    )
    return ms_xdt


def _join_variable(of_parts, places):
    """One variable of all parts, whose times go to ``places``. Each part is written into the
    result, which is the only new array."""
    first = of_parts[0]
    axis = first.dims.index("time")
    shape = list(first.shape)
    shape[axis] = sum(variable.shape[axis] for variable in of_parts)
    values = np.empty(shape, np.result_type(*(variable.dtype for variable in of_parts)))
    for variable, of_part in zip(of_parts, places, strict=True):
        values[(slice(None),) * axis + (of_part,)] = variable.values
    return xr.Variable(first.dims, values, first.attrs)
