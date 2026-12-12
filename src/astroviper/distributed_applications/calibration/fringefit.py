"""
Fringefit tests written by Claude 5.something to replace the broken one small@jive.eu wrote by hand
"""

from collections.abc import Mapping

import dask
import xarray as xr
from graphviper.graph_tools.coordinate_utils import (
    interpolate_data_coords_onto_parallel_coords,
    make_parallel_coord,
)
from graphviper.graph_tools.generate_dask_workflow import generate_dask_workflow
from graphviper.graph_tools.map import map
from xradio.measurement_set.processing_set_xdt import ProcessingSetXdt

from astroviper.distributed_applications.calibration.utils import make_cal_map
from astroviper.node_tasks.calibration.fringefit_tasks import (
    _apply_cal_task,
    _fringe_fft_mbd_node_task,
    _fringe_fft_node_task,
    _fringe_global_mbd_node_task,
    _fringe_global_node_task,
    get_cal_for_xds,
)
from astroviper.processing_functions.calibration.fringe_functions import (
    SingleFringeJones,
)
from astroviper.utils.coordinate_tools import split_by_scan, split_by_solint


def _scatter_ps(ps):
    """Scatter a processing set once per worker through the distributed
    client, if there is one, instead of embedding it in every task."""
    if isinstance(ps, xr.DataTree):
        # A used xr_ps/xr_ms accessor gets cached on the tree and holds
        # a weakref, which makes the tree unpicklable; a shallow copy
        # sheds the cache.
        ps = ps.copy()
    try:
        from dask.distributed import get_client

        client = get_client()
    except (ImportError, ValueError):
        return ps
    return client.scatter(ps, broadcast=True, hash=False)


def _distribute_ps_params(input_params, ps, selection, ps_store):
    """Arrange for node tasks to get at the processing set without the
    whole thing (and the dask graph of every lazy variable in it) being
    serialized into each task's parameters.

    If we know where the processing set lives on disk (``ps_store``),
    the node tasks open it themselves on the workers and only read
    their own chunk. Otherwise the ps is scattered once per worker via
    the distributed client when one exists; as a last resort it is
    embedded in the graph as before."""
    if ps_store is not None:
        input_params["ps_store"] = str(ps_store)
        input_params["ps_selection"] = dict(selection or {})
    else:
        input_params["ps"] = _scatter_ps(ps)


class TreeFilterer:
    def __init__(self, vis_key):
        self.vis_key = vis_key
        self.good_parents = set()

    def __call__(self, dt):
        if (self.vis_key in dt.variables) and (dt[self.vis_key].size > 0):
            self.good_parents.add(dt.path)
            return True
        else:
            for a in dt.parents:
                if a.path in self.good_parents:
                    return True
            else:
                return False


def fringefit_fft_ps(
    ps: ProcessingSetXdt,
    ref_ant: str,
    selection: dict | None = None,
    options: dict | None = None,
):
    """Fringefits a ProcessingSetXdt, handling each spw separately.

    This is the top level function!
    Currently assumes that each there will be one xdt for each spw in the ProcessingSetXdt.
    """
    if selection is None:
        selection = {}
    if options is None:
        options = {}
    vis_key = options.get("vis_key", "VISIBILITY")
    ps1 = ps.sel(**selection)

    # This returns *all* the xdses with that timerange filter
    # applied. Many of them will now have no entries in the time
    # dimension, so we filter to remove those
    fun = TreeFilterer(vis_key)
    ps2 = ps1.filter(fun)
    xds_ants = ps1.xr_ps.get_combined_antenna_xds()
    parallel_coords = {}
    parallel_coords["baseline_id"] = make_parallel_coord(
        coord=xds_ants.baseline_id, n_chunks=1
    )
    if "solint" in options:
        time_split = split_by_solint(ps2, options["solint"])
        parallel_coords["time"] = time_split
    multiband = options.get("combine_spw", False)
    if multiband:
        ps_partition = []
    else:
        ps_partition = ["spectral_window_name"]
    node_task_data_mapping = interpolate_data_coords_onto_parallel_coords(
        parallel_coords, ps2, ps_partition=ps_partition
    )
    subsel = {}
    res0 = _fringefit_fft(
        ps2,
        node_task_data_mapping,
        subsel,
        ref_ant=ref_ant,
        vis_key=vis_key,
        options=options,
        selection=selection,
    )
    # Now we collect these into a single DataTree.
    res_cal_tree = xr.DataTree(
        children={f"part{i}": xr.DataTree(dataset=q) for i, q in enumerate(res0)}
    )
    return res_cal_tree


def fringefit_global_ps(
    ps: ProcessingSetXdt,
    ref_ant: str,
    initial_cal_tree: xr.DataTree,
    selection: dict | None = None,
    options: dict | None = None,
):
    """Refines a fringefit calibration using an estimate from the fringefit stage"""
    if selection is None:
        selection = {}
    if options is None:
        options = {}
    ps2 = ps.sel(**selection)
    # It would be very cool to do solint!
    # Add solution interval, split on scan boundaries *optionally*, split on spw!
    parallel_coords = {}
    multiband = options.get("combine_spw", False)
    if multiband:
        ps_partition = []
    else:
        ps_partition = ["spectral_window_name"]
    node_task_data_mapping = interpolate_data_coords_onto_parallel_coords(
        parallel_coords, ps2, ps_partition=ps_partition
    )
    subsel = {}
    res0 = _fringefit_global(
        ps2,
        node_task_data_mapping,
        subsel,
        ref_ant,
        initial_cal_tree,
        options,
        selection=selection,
    )
    # Now we collect these into a single DataTree!
    res_cal_tree = xr.DataTree(
        children={f"part{i}": xr.DataTree(dataset=q) for i, q in enumerate(res0)}
    )
    return res_cal_tree


def _fringefit_fft(
    ps: ProcessingSetXdt,
    node_task_data_mapping: dict,
    sub_selection: dict,
    ref_ant: str,
    vis_key: str | None = None,
    options: dict | None = None,
    selection: dict | None = None,
):
    """Fringefits via the FFT method (only).

    If options['combine_spw'] is true, do a multiband FFT"""

    input_params = {}
    input_params["data_sub_selection"] = sub_selection
    _distribute_ps_params(input_params, ps, selection, options.get("ps_store"))
    input_params["ref_ant"] = ref_ant
    if vis_key is not None:
        input_params["vis_key"] = vis_key
    if not options.get("combine_spw", False):
        node_task = _fringe_fft_node_task
    else:
        node_task = _fringe_fft_mbd_node_task
    graph = map(
        input_data=ps,
        node_task_data_mapping=node_task_data_mapping,
        node_task=node_task,
        input_params=input_params,
    )
    dask_graph = generate_dask_workflow(graph)
    # dask.visualize(dask_graph, filename="dask.svg")
    # Strip the singleton list wrapper at source
    [res] = dask.compute(dask_graph)
    return res


def _fringefit_global(
    ps: ProcessingSetXdt,
    node_task_data_mapping: Mapping,
    data_sub_selection: Mapping,
    ref_ant: str,
    cal_tree: xr.DataTree,
    options: dict | None = None,
    selection: dict | None = None,
):
    """The top level Dask routine for global fringefit."""
    if options is None:
        options = {}
    if options.get("combine_spw", False):
        print("Combining!")
        node_task = _fringe_global_mbd_node_task
    else:
        print(f"Not combining! {options=}")
        node_task = _fringe_global_node_task
    vis_key = options.get("vis_key", "VISIBILITY")
    input_params = {}
    input_params["data_sub_selection"] = data_sub_selection
    _distribute_ps_params(input_params, ps, selection, options.get("ps_store"))
    input_params["ref_ant"] = ref_ant
    input_params["cal_map"] = make_cal_map(cal_tree)
    input_params["vis_key"] = vis_key
    input_params["options"] = options
    graph = map(
        input_data=ps,
        node_task_data_mapping=node_task_data_mapping,
        node_task=node_task,
        input_params=input_params,
        # in_memory_compute=False,
    )
    dask_graph = generate_dask_workflow(graph)
    [res] = dask.compute(dask_graph)
    return res


# This doesn't use the dask stuff!
# Deprecate it!
def _apply_cal_serially(
    ps: ProcessingSetXdt,
    cal_tree: xr.DataTree,
    *,
    selection: None | dict = None,
    spw_map: None | dict = None,
    vis_key_in: str = "VISIBILITY",
    vis_key_out: str = "VISIBILITY_CORRECTED",
):
    """Apply a cal_tree to a processing set (or a selection from one)"""
    if selection is None:
        selection = {}

    ps2 = ps.sel(**selection)
    for k, xds in ps2.items():
        cal = get_cal_for_xds(xds, cal_tree, spw_map)
        sfj = SingleFringeJones(cal)
        new_xds = sfj.apply_cal(xds, vis_key_in=vis_key_in, vis_key_out=vis_key_out)
        ps2[k] = new_xds
    return ps2


def apply_cal_ps(
    ps: ProcessingSetXdt,
    cal_tree: xr.DataTree,
    *,
    selection: None | dict = None,
    spw_map: None | dict = None,
    ps_store: None | str = None,
    options: None | dict = None,
):
    if selection is None:
        selection = {}
    if options is None:
        options = {}

    vis_key_in = options.get("vis_key_in", "VISIBILITY")
    vis_key_out = options.get("vis_key_out", "VISIBILITY_CORRECTED_FF")

    ps2 = ps.sel(**selection)
    # This returns *all* the xdses with that selection applied. If a
    # time range is selction many of them will be empty, so we filter
    # to remove those
    # fun = TreeFilterer(vis_key_in)
    # ps2 = ps2.filter(fun)

    parallel_coords = {}
    if "solint" in options:
        time_split = split_by_solint(ps2, options["solint"])
        parallel_coords["time"] = time_split
        print(f"{len(time_split['data_chunk_slices'])=}")
    else:
        time_split = split_by_scan(ps2)
        parallel_coords["time"] = time_split
        print(f"By scan! {len(time_split['data_chunk_slices'])=}")
    multiband = options.get("combine_spw", False)
    if multiband:
        ps_partition = []
    else:
        ps_partition = ["spectral_window_name"]

    node_task_data_mapping = interpolate_data_coords_onto_parallel_coords(
        parallel_coords, ps2, ps_partition=ps_partition, skip_empty=True
    )
    input_params = {
        "cal_tree": _scatter_ps(cal_tree.copy().load()),
        "spw_map": spw_map,
        "vis_key_in": vis_key_in,
    }
    _distribute_ps_params(
        input_params,
        ps2,
        selection,
        ps_store if ps_store is not None else options.get("ps_store"),
    )
    graph = map(
        input_data=ps2,
        node_task_data_mapping=node_task_data_mapping,
        node_task=_apply_cal_task,
        input_params=input_params,
    )
    print("Made a graph in apply_cal_dask")
    dask_graph = generate_dask_workflow(graph)
    # Strip the singleton list wrapper at source
    [res] = dask.compute(dask_graph)
    # This is now a list of pairs (xds_name, DataArray)
    res_d = {}
    for name, da in res:
        res_d.setdefault(name, []).append(da)
    for k, v in res_d.items():
        xds_contents = xr.concat(v, dim="time", join="outer")
        old_xds = ps[k]
        new_xds = old_xds.assign({vis_key_out: xds_contents})
        # Now we add the new data group:
        new_xds.attrs["data_groups"][vis_key_out] = {
            "correlated_data": vis_key_out,
            "flag": "FLAG",
            "weight": "WEIGHT",
            "uvw": "UVW",
        }
        ps2[k] = new_xds
    return ps2
