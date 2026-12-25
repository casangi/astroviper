"""One Measurement Set in place of many that differ only in their times."""

import copy

import numpy as np
import xarray as xr


def join_measurement_sets(ps_xdt: xr.DataTree | dict[str, xr.DataTree]) -> xr.DataTree:
    """Join the Measurement Sets that differ only in their times.

    A mosaic often has one Measurement Set for each field. All pointings share the grid of
    the image, but a gridder with ``w`` layers makes its FFTs for each Measurement Set.
    After the join it makes them once. The images stay the same.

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
        apart from what changes with the time. The result is sorted by time and has the
        name and the attributes of the first of them. Its sub-datasets are
        ``antenna_xds`` and ``observation_geometry_xds``, which has the phase centre of
        each time. So it has no dataset of the fields. Every other Measurement Set is the
        one of ``ps_xdt``, without a copy of its variables. No data group names a dataset of
        the fields, because the imager needs the same data groups in all Measurement Sets.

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
        for _, parts in groups:
            if _differ_only_in_time(parts[0], ms_xdt):
                parts.append(ms_xdt)
                break
        else:
            groups.append((ms_name, [ms_xdt]))
    joined = xr.DataTree.from_dict(
        {
            ms_name: _join(parts) if len(parts) > 1 else parts[0]
            for ms_name, parts in groups
        }
    )
    if isinstance(ps_xdt, xr.DataTree):
        joined.attrs = copy.deepcopy(ps_xdt.attrs)
    for ms_xdt in joined.values():
        # A data group that is added to the new processing set is not added to the old one.
        ms_xdt.attrs = copy.deepcopy(ms_xdt.attrs)
        for data_group in ms_xdt.attrs["data_groups"].values():
            data_group.pop("field_and_source", None)
    return joined


def _differ_only_in_time(first, second):
    """Whether everything that a joined Measurement Set takes from its first part is right
    for the second one, too."""
    of_first, of_second = _without_times(first), _without_times(second)
    return (
        # The attributes of the channels can tell which image channel each one belongs to.
        first.frequency.identical(second.frequency)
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


def _join(parts):
    """One Measurement Set of parts that differ only in their times."""
    time = np.concatenate([ms_xdt.time.values for ms_xdt in parts])
    order = np.argsort(time, kind="stable")

    def join(nodes):
        # What has no axis of the time comes from the first part, without a comparison:
        # _differ_only_in_time has made it. The geometry has no coordinate of the time of
        # its own, so both datasets are sorted by the same numbers.
        xds = xr.concat(
            [node.to_dataset(inherit=False) for node in nodes],
            dim="time",
            data_vars="minimal",
            coords="minimal",
            compat="override",
            join="override",
            combine_attrs="override",
        )
        return xr.DataTree(xds.isel(time=order))

    ms_xdt = join(parts)
    ms_xdt["antenna_xds"] = xr.DataTree(
        parts[0]["antenna_xds"].to_dataset(inherit=False)
    )
    ms_xdt["observation_geometry_xds"] = join(
        [part["observation_geometry_xds"] for part in parts]
    )
    return ms_xdt
