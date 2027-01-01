"""Distributed single-field continuum imaging application.

The notebook-facing setup remains outside, while graph construction and execution
live in :func:`image_continuum_single_field`.
"""

import copy
import inspect
import os
from typing import Any

import toolviper.utils.parameter
import zarr
from zarr.codecs import BloscCodec

import astroviper.node_tasks as node_tasks
from astroviper.distributed_applications.imaging.continuum_timing import (
    accumulate_graph_timings,
    combine_graph_timing_frames,
    graph_timing_record,
)
from astroviper.distributed_applications.imaging.driver_steps import (
    read_only_mappings_as_dicts,
)
from astroviper.node_tasks.imaging.image_continuum_single_field import (
    prepare_continuum_result_for_transfer,
)
from astroviper.utils.io.continuum_cache import (
    CONTINUUM_WEIGHT_CACHE_GROUP,
    CONTINUUM_WEIGHT_CACHE_VARIABLE,
    WIDEBAND_PRIMARY_BEAM_CACHE_VARIABLE,
    cache_array_dims,
    create_cache_arrays,
    kept_caches,
    mapping_with_task_caches,
    merge_task_caches,
    open_cache_group,
    remove_cache_group,
    replace_cache_group,
)
from astroviper.utils.param_docs import shares_param_docs

# toolviper reads the parameter-check schemas of this module's functions from
# parameter_json/<module name>.param.json beside it.
_PARAM_CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "parameter_json"
)

DISTRIBUTED_APPLICATION_TIMING_PHASES = [
    (
        "DRIVER SETUP",
        None,
        [
            ("create empty image xds", "T_make_empty_image_xds"),
            (
                "determine chunks + parallel coords",
                "T_determine_chunks_and_parallel_coords",
            ),
            ("open processing set", "T_open_processing_set"),
            ("interpolate data coords", "T_interpolate_data_coords"),
            ("input preflight", "T_input_preflight"),
            ("write empty image", "T_write_empty_image"),
            ("get compute resources", "T_get_compute_resources"),
        ],
    ),
    (
        "GLOBAL WEIGHTING GRAPHS",
        None,
        [
            ("create density graph", "T_create_imaging_weight_graph"),
            ("generate density graph", "T_generate_imaging_weight_dask_graph"),
            ("compute density graph", "T_compute_imaging_weight_graph"),
            ("calculate Briggs factors", "T_calculate_global_briggs_factors"),
            ("create weight-degrid graph", "T_create_imaging_weight_degrid_graph"),
            (
                "generate weight-degrid graph",
                "T_generate_imaging_weight_degrid_dask_graph",
            ),
            ("compute weight-degrid graph", "T_compute_imaging_weight_degrid_graph"),
        ],
    ),
    (
        "CACHE MANAGEMENT",
        None,
        [
            ("create weight cache", "T_create_in_place_weight_cache"),
            ("activate imaging weights", "T_persist_imaging_weights"),
            ("create visibility cache", "T_create_in_place_visibility_cache"),
            ("create wideband-PB cache", "T_create_in_place_widebandpb_cache"),
            ("remove weight cache", "T_remove_in_place_weight_cache"),
        ],
    ),
    (
        "CONTINUUM IMAGING GRAPHS",
        None,
        [
            (
                "create map/reduce/append graphs",
                "T_create_map_reduce_append_graph",
            ),
            ("generate dask graph", "T_generate_dask_graph"),
            ("compute graph", "T_compute_dask_graph"),
        ],
    ),
    (
        "FINAL OUTPUT",
        None,
        [
            ("install final model", "T_install_final_model"),
            ("write final continuum image", "T_write_final_image"),
            ("consolidate metadata", "T_consolidate_metadata"),
        ],
    ),
]

DISTRIBUTED_APPLICATION_TIMING_TOTAL_KEY = "T_total"


def _create_wideband_primary_beam_cache_store(
    image_store,
    img_xds,
    frequency_values,
    correlations,
    single_precision_image,
    compressor,
):
    """Create the temporary MVC channel-primary-beam cache in the image store."""
    import numpy as np

    cache = replace_cache_group(image_store, "wideband_primary_beam")

    frequencies = np.asarray(frequency_values, dtype=np.float64)
    polarizations = tuple(correlations)
    dimensions = ("time", "frequency", "polarization", "l", "m")
    shape = (
        int(img_xds.sizes["time"]),
        int(frequencies.size),
        len(polarizations),
        int(img_xds.sizes["l"]),
        int(img_xds.sizes["m"]),
    )
    chunks = (
        1,
        1,
        1,
        min(512, shape[-2]),
        min(512, shape[-1]),
    )
    array_options = {
        "shape": shape,
        "dtype": np.dtype("<f4" if single_precision_image else "<f8"),
        "chunks": chunks,
        "fill_value": np.nan,
        "attributes": {
            "description": "Temporary task-partitioned MVC primary-beam cache.",
            "type": "primary_beam",
            "method": "airy_disk",
            "polarization_values": list(polarizations),
        },
    }
    frequency_options = {
        "data": frequencies,
        "chunks": (min(1024, max(1, frequencies.size)),),
    }
    create_cache_arrays(
        cache,
        {
            WIDEBAND_PRIMARY_BEAM_CACHE_VARIABLE: (dimensions, array_options),
            "frequency": (("frequency",), frequency_options),
        },
        cache.metadata.zarr_format,
        compressor,
    )

    zarr.consolidate_metadata(image_store)


def _create_mfs_visibility_grid_cache_store(
    image_store,
    img_xds,
    image_params,
    correlations,
    single_precision_image,
    compressor,
):
    """Create the temporary globally reduced MFS observed-grid cache."""
    import numpy as np

    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )

    cache = replace_cache_group(image_store, "mfs_visibility_grid")

    n_taylor_terms = int(image_params["n_taylor_terms"])
    polarizations = np.asarray(tuple(correlations))
    n_u, n_v = padded_grid_size(
        (img_xds.sizes["l"], img_xds.sizes["m"]),
        image_params["fft_padding"],
    )
    visibility_dims = ("time", "taylor_term", "polarization", "u", "v")
    normalization_dims = ("time", "taylor_term", "polarization")
    visibility_shape = (
        int(img_xds.sizes["time"]),
        n_taylor_terms,
        int(polarizations.size),
        int(n_u),
        int(n_v),
    )
    normalization_shape = visibility_shape[:3]
    zarr_format = cache.metadata.zarr_format

    visibility_options = {
        "shape": visibility_shape,
        "dtype": np.dtype("<c8" if single_precision_image else "<c16"),
        "chunks": (
            1,
            1,
            1,
            min(256, int(n_u)),
            min(256, int(n_v)),
        ),
        "fill_value": np.nan + 1j * np.nan,
        "attributes": {"description": "Temporary MFS observed visibility grid."},
    }
    normalization_options = {
        "shape": normalization_shape,
        "dtype": np.dtype("<f8"),
        "chunks": (1, 1, 1),
        "fill_value": np.nan,
        "attributes": {"description": "Temporary MFS visibility normalization."},
    }
    create_cache_arrays(
        cache,
        {
            "VISIBILITY": (visibility_dims, visibility_options),
            "VISIBILITY_NORMALIZATION": (normalization_dims, normalization_options),
        },
        zarr_format,
        compressor,
    )

    coordinate_values = {
        "time": np.asarray(img_xds.coords["time"].values),
        "taylor_term": np.arange(n_taylor_terms, dtype=np.int64),
        "polarization": polarizations,
    }
    for name, values in coordinate_values.items():
        options = {
            "data": values,
            "chunks": (max(1, values.size),),
            # Coordinate values such as time=0 and Taylor order zero are valid
            # data, not missing-value sentinels for xarray's Zarr decoder.
            "fill_value": None,
        }
        create_cache_arrays(cache, {name: ((name,), options)}, zarr_format, compressor)

    cache.attrs["data_groups"] = {
        "residual": {
            "visibility": "VISIBILITY",
            "visibility_normalization": "VISIBILITY_NORMALIZATION",
        }
    }
    cache.attrs["visibility_grid_source"] = "observed_data"
    zarr.consolidate_metadata(image_store)


def _create_mvc_visibility_grid_cache_store(
    image_store,
    img_xds,
    image_params,
    frequency_values,
    correlations,
    single_precision_image,
    compressor,
):
    """Create the temporary frequency-resolved MVC observed-grid cache."""
    import numpy as np

    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )

    cache = replace_cache_group(image_store, "mvc_visibility_grid")

    frequencies = np.asarray(frequency_values, dtype=np.float64)
    polarizations = tuple(correlations)
    n_u, n_v = padded_grid_size(
        (img_xds.sizes["l"], img_xds.sizes["m"]),
        image_params["fft_padding"],
    )
    visibility_dims = ("time", "frequency", "polarization", "u", "v")
    normalization_dims = ("time", "frequency", "polarization")
    visibility_shape = (
        int(img_xds.sizes["time"]),
        int(frequencies.size),
        len(polarizations),
        int(n_u),
        int(n_v),
    )
    normalization_shape = visibility_shape[:3]

    visibility_options = {
        "shape": visibility_shape,
        "dtype": np.dtype("<c8" if single_precision_image else "<c16"),
        "chunks": (
            1,
            1,
            1,
            min(256, int(n_u)),
            min(256, int(n_v)),
        ),
        "fill_value": np.nan + 1j * np.nan,
        "attributes": {"description": "Temporary MVC observed visibility grid."},
    }
    normalization_options = {
        "shape": normalization_shape,
        "dtype": np.dtype("<f8"),
        "chunks": (1, 1, 1),
        "fill_value": np.nan,
        "attributes": {"description": "Temporary MVC visibility normalization."},
    }
    frequency_options = {
        "data": frequencies,
        "chunks": (min(1024, max(1, frequencies.size)),),
    }
    create_cache_arrays(
        cache,
        {
            "VISIBILITY": (visibility_dims, visibility_options),
            "VISIBILITY_NORMALIZATION": (normalization_dims, normalization_options),
            "frequency": (("frequency",), frequency_options),
        },
        cache.metadata.zarr_format,
        compressor,
    )

    zarr.consolidate_metadata(image_store)


def _create_continuum_weight_cache_store(
    ps_xdt,
    ps_store,
    image_store,
    processing_set_data_group_name,
    compressor,
    has_type_of_input=False,
):
    """Create a temporary disk-backed weight cache beside the output image.

    With ``has_type_of_input`` the weights have the type of the input weights. Every
    residual update reads them, and its estimated memory has room for no larger type.
    """
    import numpy as np

    weight_sources = []
    ps_root = zarr.open_group(ps_store, mode="r", use_consolidated=False)
    image_root = zarr.open_group(image_store, mode="r+", use_consolidated=False)

    for ms_name, ms_xdt in ps_xdt.items():
        data_groups = ms_xdt.dataset.attrs.get("data_groups", {})
        if processing_set_data_group_name not in data_groups:
            raise KeyError(
                f"Processing-set child {ms_name!r} does not contain data group "
                f"{processing_set_data_group_name!r}."
            )

        data_group = data_groups[processing_set_data_group_name]
        source_weight_name = data_group.get("weight")
        if source_weight_name is None:
            raise KeyError(
                f"Data group {processing_set_data_group_name!r} in child "
                f"{ms_name!r} does not register an input weight."
            )

        # Open the child directly: disabling root consolidation does not
        # disable a child's own consolidated metadata.
        ms_group = zarr.open_group(
            ps_root.store, path=ms_name, mode="r", use_consolidated=False
        )
        if source_weight_name not in ms_group:
            raise KeyError(
                f"Registered input weight {source_weight_name!r} is absent "
                f"from processing-set child {ms_name!r}."
            )
        weight_sources.append((ms_name, ms_xdt, ms_group[source_weight_name]))

    # The output image belongs to this run, so separate image stores provide
    # independent caches without locking or per-run names in the input PS.
    cache_root = replace_cache_group(image_store, "imaging_weights")
    output_zarr_format = image_root.metadata.zarr_format

    for ms_name, ms_xdt, source in weight_sources:
        ms_cache = cache_root.create_group(ms_name)
        zarr_format = source.metadata.zarr_format
        if zarr_format == 3:
            dimensions = tuple(source.metadata.dimension_names)
        else:
            dimensions = tuple(source.attrs["_ARRAY_DIMENSIONS"])
        chunks = list(source.chunks)
        frequency_axis = dimensions.index("frequency")

        # Separate frequency chunks prevent concurrent tasks that own disjoint
        # channels from performing read/modify/write operations on one
        # compressed Zarr chunk.
        chunks[frequency_axis] = 1
        create_options = {
            "shape": source.shape,
            # Imaging-weight calculations accumulate in float64 even when the
            # input statistical weights are float32.  Preserve that precision
            # so in-place and in-memory execution remain numerically identical.
            "dtype": source.dtype if has_type_of_input else np.dtype("<f8"),
            "chunks": tuple(chunks),
            "fill_value": np.nan,
            "attributes": dict(source.attrs),
        }
        create_cache_arrays(
            ms_cache,
            {CONTINUUM_WEIGHT_CACHE_VARIABLE: (dimensions, create_options)},
            output_zarr_format,
            compressor,
        )

        for dimension, size in zip(dimensions, source.shape, strict=True):
            if dimension not in ms_xdt.dataset.coords:
                raise KeyError(
                    f"Coordinate {dimension!r} required by the imaging weights "
                    f"is missing from processing-set child {ms_name!r}."
                )
            values = np.asarray(ms_xdt.dataset.coords[dimension].values)
            if values.shape != (size,):
                raise ValueError(
                    f"Coordinate {dimension!r} in processing-set child "
                    f"{ms_name!r} has shape {values.shape}; expected {(size,)}."
                )
            coordinate_options = {
                "data": values,
                "chunks": (min(1024, max(1, size)),),
            }
            create_cache_arrays(
                ms_cache,
                {dimension: ((dimension,), coordinate_options)},
                output_zarr_format,
                compressor,
            )

    zarr.consolidate_metadata(image_store)


def _persist_continuum_weight_cache_to_processing_set(
    ps_xdt,
    ps_store,
    image_store,
    processing_set_data_group_name,
):
    """Copy a completed external weight cache into the input PS on request."""
    import numpy as np

    from astroviper.utils.data_group_tools import (
        create_data_groups_in_and_out,
        modify_data_groups_xds,
    )

    cache_root = open_cache_group(
        image_store,
        "imaging_weights",
        "r",
        "The continuum imaging-weight cache is missing.",
    )
    ps_root = zarr.open_group(ps_store, mode="r+", use_consolidated=False)

    # Validate all children before modifying the input Processing Set.
    for ms_name in ps_xdt:
        if ms_name not in cache_root:
            raise KeyError(f"No cached imaging weights exist for {ms_name!r}.")

    for ms_name, ms_xdt in ps_xdt.items():
        cached = cache_root[ms_name][CONTINUUM_WEIGHT_CACHE_VARIABLE]
        ms_group = zarr.open_group(
            ps_root.store, path=ms_name, mode="r+", use_consolidated=False
        )
        if CONTINUUM_WEIGHT_CACHE_VARIABLE in ms_group:
            del ms_group[CONTINUUM_WEIGHT_CACHE_VARIABLE]

        dimensions = cache_array_dims(cached)
        options = {
            "shape": cached.shape,
            "dtype": cached.dtype,
            "chunks": cached.chunks,
            "fill_value": np.nan,
            "attributes": dict(cached.attrs),
        }
        if ms_group.metadata.zarr_format == 3:
            options["dimension_names"] = dimensions
        else:
            # The temporary image-store cache can be Zarr v3 while Processing
            # Sets are commonly Zarr v2. A v3 codec pipeline cannot be passed
            # through the deprecated v2 ``compressor`` argument.
            options["compressor"] = (
                cached.compressor if cached.metadata.zarr_format == 2 else None
            )
        destination = ms_group.create_array(
            CONTINUUM_WEIGHT_CACHE_VARIABLE,
            **options,
        )
        if ms_group.metadata.zarr_format == 2:
            destination.attrs["_ARRAY_DIMENSIONS"] = list(dimensions)

        frequency_axis = dimensions.index("frequency")
        for channel in range(cached.shape[frequency_axis]):
            selection = [slice(None)] * len(dimensions)
            selection[frequency_axis] = slice(channel, channel + 1)
            selection = tuple(selection)
            destination[selection] = cached[selection]

        _, data_group_out = create_data_groups_in_and_out(
            ms_xdt.dataset,
            data_group_in_name=processing_set_data_group_name,
            data_group_out_name=processing_set_data_group_name,
            data_group_out_modified={
                "weight_imaging": CONTINUUM_WEIGHT_CACHE_VARIABLE,
            },
            overwrite=True,
        )
        modify_data_groups_xds(
            ms_xdt.dataset,
            data_group_out_name=processing_set_data_group_name,
            data_group_out=data_group_out,
            description="AstroVIPER continuum imaging weights retained by request.",
        )
        ms_group.attrs["data_groups"] = copy.deepcopy(
            ms_xdt.dataset.attrs["data_groups"]
        )
        zarr.consolidate_metadata(ps_store, path=ms_name)
    zarr.consolidate_metadata(ps_store)


def _write_continuum_fits(
    image_store,
    output_image,
    image_data_variables_keep,
    double_precision,
    telescope,
    frequency_attrs,
    restoring_beam=None,
):
    """Write the finished continuum image as FITS, one file per variable and
    Taylor term (``<VARIABLE>.tt<k>.fits``) with the reference frequency on the
    spectral axis (with ``frequency_attrs``, the spectral frame of the image
    setup) and the beam fit in the BEAMS tables; with a ``restoring_beam`` the
    restored images carry it as their header beam."""
    import shutil

    import xarray as xr

    from astroviper.utils.io.chunk_io import write_fits_image
    from astroviper.utils.io.image_store import (
        beam_params_dims,
        full_dims_lm,
        imaging_data_variables_and_dims_double_precision,
    )

    registry = imaging_data_variables_and_dims_double_precision
    kept = [
        key
        for key in image_data_variables_keep
        if registry[key]["name"] in output_image
    ]
    beam_keys = [key for key in kept if key.startswith("beam_fit_params")]
    frequency = output_image.frequency.copy()
    frequency.attrs = {**frequency_attrs, **frequency.attrs}
    beams = {}
    for key in beam_keys:
        beam = output_image[registry[key]["name"]]
        # The restored beam is labelled as xradio's beam fits already.
        if "beam_params" in beam.dims:
            beam = beam.rename({"beam_params": "beam_params_label"})
        if "frequency" not in beam.dims:
            beam = beam.expand_dims(frequency=frequency.values, axis=1)
        beams[key] = beam.transpose(*beam_params_dims)
    os.makedirs(image_store)
    for key in kept:
        if key in beam_keys:
            continue
        name = registry[key]["name"]
        variable = output_image[name]
        term_dim = next(
            (d for d in ("taylor_term", "psf_taylor_order") if d in variable.dims),
            None,
        )
        terms = [None] if term_dim is None else range(variable.sizes[term_dim])
        for term in terms:
            plane = variable if term is None else variable.isel({term_dim: term})
            if "frequency" not in plane.dims:
                plane = plane.expand_dims(frequency=frequency.values, axis=1)
            xds = xr.Dataset(
                {name: plane.transpose(*full_dims_lm)},
                attrs=output_image.attrs,
            )
            for beam_key, beam in beams.items():
                xds[registry[beam_key]["name"]] = beam
            xds = xds.assign_coords(frequency=frequency)
            suffix = "" if term is None else f".tt{term}"
            scratch = os.path.join(image_store, f".{name}{suffix}")
            write_fits_image(
                scratch,
                xds,
                [key, *beam_keys],
                data_variable_definitions={
                    key: {"dims": full_dims_lm},
                    **{beam_key: {"dims": beam_params_dims} for beam_key in beam_keys},
                },
                double_precision=double_precision,
                telescope_name=telescope,
                restoring_beam=restoring_beam,
            )
            os.replace(
                os.path.join(scratch, f"{name}.fits"),
                os.path.join(image_store, f"{name}{suffix}.fits"),
            )
            shutil.rmtree(scratch)


def _continuum_image_for_disk(img_xds, image_data_variables_keep):
    """Return a lazy view containing the requested finalized continuum products.

    Continuum products carry Taylor-term and PSF-Taylor-order dimensions that
    cannot be represented by the frequency-cube placeholders created before the
    graph runs.  This helper therefore derives the disk schema from the final
    in-memory image itself and only removes products the caller did not request.
    """
    import copy

    from astroviper.utils.io.image_store import (
        imaging_data_variables_and_dims_double_precision,
    )

    registry = imaging_data_variables_and_dims_double_precision
    requested_names = {registry[key]["name"] for key in image_data_variables_keep}
    # The MVC PB Taylor fit is a compact diagnostic product requested as part
    # of the continuum result, not a configurable intermediate/cache variable.
    if "PRIMARY_BEAM_TAYLOR" in img_xds:
        requested_names.add("PRIMARY_BEAM_TAYLOR")
    output = img_xds.copy(deep=False)
    # The XRADIO deletion accessor mutates its dataset in place; isolate the
    # attributes while retaining zero-copy views of the large arrays.
    output.attrs = copy.deepcopy(img_xds.attrs)
    variables_to_drop = [
        name for name in output.data_vars if name not in requested_names
    ]
    if variables_to_drop:
        output.xr_img.delete_data_variables(variables=variables_to_drop)

    return output


###############################################################################
# The main functions to build and reduce graphviper graphs
###############################################################################


def compute_continuum_graph(
    *,
    ps_xdt,
    node_task_data_mapping,
    cycle_input_params,
    reduce_input_params,
    disk_chunk_sizes,
    processing_set_data_group_name,
    monitor_resources_seconds,
    task_priorities,
    reduce_mode,
    reduce_n_batch,
    append_node=None,
    append_input_params=None,
    map_node=None,
    reduce_node=None,
):
    """The graph performs

    map -> reduce -> append_node

    Parameters
    ----------
    ps_xdt
        Processing set used as the map input.
    node_task_data_mapping
        Mapping between processing-set coordinates and map-task coordinates.
    cycle_input_params : dict
        Parameters forwarded to each residual imaging-cycle map task.
    reduce_input_params : dict
        Parameters forwarded to :func:`combine_continuum_chunks`.
    disk_chunk_sizes : dict or None
        Native disk-level chunk sizes used by the GraphVIPER map stage.
    processing_set_data_group_name : str
        Processing-set data group loaded by each map task.
    monitor_resources_seconds : float or None
        Resource-monitor sampling interval for map tasks.
    task_priorities
        Optional GraphVIPER task priorities.
    reduce_mode : str
        GraphVIPER reduction mode.
    reduce_n_batch : int
        Number of inputs combined per reduction batch.
    append_node : callable, optional
        Global node executed after reduction.
    append_input_params : dict, optional
        Parameters forwarded to ``append_node``.
    map_node, reduce_node : callable, optional
        The map tasks and the reduction of another imager. By default the residual update
        of this application and :func:`combine_continuum_chunks`.

    Returns
    -------
    tuple
        Graph result and graph-construction/execution timing dictionary.

    Raises
    ------
    ValueError
        If only one of ``append_node`` and ``append_input_params`` is supplied.
    """
    import time

    import dask
    from graphviper.graph_tools import append, generate_dask_workflow, map, reduce

    from astroviper.processing_functions.imaging.config_check.param_check_driver_workflow import (
        check_continuum_graph_arguments,
    )

    check_continuum_graph_arguments(append_node, append_input_params)

    timings = {}

    start = time.time()

    # Mapping stage: Residual update (calculation of taylor order uv grids)
    viper_graph = map(
        input_data=ps_xdt,
        node_task_data_mapping=node_task_data_mapping,
        node_task=(
            node_tasks.imaging.residual_update_continuum_single_field
            if map_node is None
            else map_node
        ),
        input_params=cycle_input_params,
        in_memory_compute=False,
        data_loading_task=None,
        disk_chunk_sizes=disk_chunk_sizes,
        load_node_input_params={
            "processing_set_data_group_name": processing_set_data_group_name,
        },
        monitor_resources_seconds=monitor_resources_seconds,
        task_priorities=task_priorities,
    )

    # Reduce stage: Combine uv grids
    viper_graph = reduce(
        viper_graph,
        reduce_node or combine_continuum_chunks,
        reduce_input_params,
        mode=reduce_mode,
        n_batch=reduce_n_batch,
    )

    # Append node: Either model update or finalization
    if append_node is not None:
        viper_graph = append(
            viper_graph,
            append_node,
            append_input_params,
        )

    timings["T_create_map_reduce_append_graph"] = time.time() - start

    start = time.time()
    dask_graph = generate_dask_workflow(viper_graph)
    timings["T_generate_dask_graph"] = time.time() - start

    start = time.time()
    timings["compute_start_unixtime"] = start
    graph_result = dask.compute(dask_graph)[0]
    timings["compute_end_unixtime"] = time.time()
    timings["T_compute_dask_graph"] = timings["compute_end_unixtime"] - start

    return graph_result, timings


def compute_continuum_finalization_graph(input_data, input_params, finalize_node=None):
    """Run one final node after residual convergence, without visibility I/O.

    Restoration-only state enters this graph once. Intermediate imaging graphs
    neither receive it nor return the unchanged static cache after cycle one.

    Parameters
    ----------
    input_data : dict
        Verified final image, without iterative cache payloads.
    input_params : dict
        Accumulated model, final beam-fit inputs, and restoration controls.
    finalize_node : callable, optional
        The final node of another imager. By default ``continuum_finalize_node``.

    Returns
    -------
    result : dict
        Finalized image, model, and node timing records.
    timings : dict
        Graph construction and execution timings.
    """
    import time

    import dask

    import astroviper.node_tasks as node_tasks

    start = time.time()
    task = dask.delayed(
        node_tasks.imaging.continuum_finalize_node
        if finalize_node is None
        else finalize_node,
        pure=False,
    )(
        input_data,
        input_params,
        input_checked=True,
    )
    timings = {
        "T_create_map_reduce_append_graph": time.time() - start,
        "T_generate_dask_graph": 0.0,
    }
    start = time.time()
    timings["compute_start_unixtime"] = start
    result = dask.compute(task)[0]
    timings["compute_end_unixtime"] = time.time()
    timings["T_compute_dask_graph"] = timings["compute_end_unixtime"] - start
    return result, timings


def prepare_continuum_imaging_weights_global(
    *,
    ps_xdt,
    node_task_data_mapping,
    input_params,
    disk_chunk_sizes,
    processing_set_data_group_name,
    monitor_resources_seconds,
    task_priorities,
    reduce_mode="tree",
    reduce_n_batch=2,
):
    """Prepare global weights with density-reduction and lookup graphs.

    Collapse density frequency planes before reduction, calculate Briggs
    factors, then attach or persist each partition's imaging weights.
    Return the weight mapping and graph timings.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or mapping
        Processing Set used as the input to both weighting graphs.
    node_task_data_mapping : dict
        GraphVIPER mapping from task identifiers to Processing Set selections.
    input_params : dict
        Parameters forwarded to the density-grid and weight-degridding nodes.
    disk_chunk_sizes : dict or None
        Disk-level chunk sizes used when loading each map-task partition.
    processing_set_data_group_name : str
        Processing Set data group loaded by the weighting nodes.
    monitor_resources_seconds : float or None
        Resource-monitor sampling interval for map tasks.
    task_priorities : dict or None
        Optional GraphVIPER task-priority configuration.
    reduce_mode : {"tree", "single_node", "tree_n"}, optional
        GraphVIPER reduction topology.
    reduce_n_batch : int, optional
        Number of inputs combined by each ``"tree_n"`` reduction task.

    Returns
    -------
    weight_result : dict
        Task-indexed imaging-weight cache mapping and graph timing records.
    timings : dict
        Graph construction, execution, and Briggs-factor timings.
    """
    import time

    import dask
    import numpy as np
    import xarray as xr
    from graphviper.graph_tools import generate_dask_workflow, map, reduce

    from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.briggs_weighting import (
        calculate_briggs_params,
    )
    from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights import (
        check_continuum_briggs_factor_shape,
        check_continuum_weight_density_products,
    )

    timings = {}

    start = time.time()

    weight_density_graph = map(
        input_data=ps_xdt,
        node_task_data_mapping=node_task_data_mapping,
        node_task=(node_tasks.imaging.grid_imaging_weight_density_continuum_node),
        input_params=input_params,
        in_memory_compute=False,
        data_loading_task=None,
        disk_chunk_sizes=disk_chunk_sizes,
        load_node_input_params={
            "processing_set_data_group_name": (processing_set_data_group_name),
        },
        monitor_resources_seconds=monitor_resources_seconds,
        task_priorities=task_priorities,
    )

    weight_density_graph = reduce(
        weight_density_graph,
        combine_continuum_weight_density_chunks,
        {},
        mode=reduce_mode,
        n_batch=reduce_n_batch,
    )

    timings["T_create_imaging_weight_graph"] = time.time() - start

    start = time.time()
    dask_graph = generate_dask_workflow(weight_density_graph)
    timings["T_generate_imaging_weight_dask_graph"] = time.time() - start

    start = time.time()
    weight_density_timings = {"compute_start_unixtime": start}
    weight_density_result = dask.compute(dask_graph)[0]
    weight_density_timings["compute_end_unixtime"] = time.time()
    weight_density_timings["T_compute_dask_graph"] = (
        weight_density_timings["compute_end_unixtime"] - start
    )
    timings["T_compute_imaging_weight_graph"] = weight_density_timings[
        "T_compute_dask_graph"
    ]
    graph_records = []
    record = graph_timing_record(
        "global weight density",
        weight_density_result,
        weight_density_timings,
        stage_kind="weighting",
    )
    if record is not None:
        graph_records.append(record)

    # =============================================================
    # Compute global Briggs factors
    # =============================================================

    start = time.time()

    if "weight_density" not in weight_density_result:
        raise KeyError(
            "The weight-density graph result does not contain 'weight_density'."
        )

    global_weight_density_xds = weight_density_result["weight_density"]

    check_continuum_weight_density_products(
        global_weight_density_xds, name="weight_density_result['weight_density']"
    )
    global_weight_density_da = global_weight_density_xds["WEIGHT_DENSITY_GRID"]
    global_sum_weight_da = global_weight_density_xds["SUM_WEIGHT"]

    global_weight_density_grid = np.asarray(
        global_weight_density_da.values,
    )

    global_sum_weight = np.asarray(
        global_sum_weight_da.values,
        dtype=np.float64,
    )

    weight_params = input_params["imaging_weights_params"]
    if not input_params.get("input_checked", False):
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )
        from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
            check_weight_density_method,
        )

        check_residual_update(
            {"imaging_weights_params": weight_params}, mode=CONTINUUM_SINGLE_FIELD
        )
        check_weight_density_method(weight_params)

    global_briggs_factors = calculate_briggs_params(
        global_weight_density_grid,
        global_sum_weight,
        weight_params,
    )

    global_briggs_factors = np.asarray(global_briggs_factors)

    check_continuum_briggs_factor_shape(
        global_briggs_factors, global_weight_density_xds
    )

    if not np.all(np.isfinite(global_briggs_factors)):
        raise ValueError("The global Briggs factors contain non-finite values.")

    T_calculate_global_briggs_factors = time.time() - start

    timings["T_calculate_global_briggs_factors"] = T_calculate_global_briggs_factors

    # =============================================================
    # Package factors into an xr.DataArray
    # =============================================================

    global_briggs_factors_da = xr.DataArray(
        global_briggs_factors,
        dims=(
            "briggs_parameter",
            "frequency",
            "weight_polarization",
        ),
        coords={
            "briggs_parameter": np.arange(
                global_briggs_factors.shape[0],
                dtype=np.int64,
            ),
            "frequency": global_weight_density_xds.coords["frequency"],
            "weight_polarization": (
                global_weight_density_xds.coords["weight_polarization"]
            ),
        },
        name="BRIGGS_FACTORS",
        attrs={
            "description": (
                "Global Briggs factors calculated from the reduced "
                "continuum weight-density grid."
            ),
            "weighting": weight_params["weighting"],
            "robust": weight_params.get("robust"),
        },
    )

    # =============================================================
    # Add factors to the global dataset
    # =============================================================

    global_weight_density_xds["BRIGGS_FACTORS"] = global_briggs_factors_da

    # =============================================================
    # Degridding
    # =============================================================

    weight_degrid_input_params = dict(input_params)

    weight_degrid_input_params["global_weighting_xds"] = global_weight_density_xds

    (
        weight_result,
        weight_degrid_timings,
    ) = compute_continuum_imaging_weight_degrid_graph(
        ps_xdt=ps_xdt,
        node_task_data_mapping=node_task_data_mapping,
        input_params=weight_degrid_input_params,
        disk_chunk_sizes=disk_chunk_sizes,
        processing_set_data_group_name=(processing_set_data_group_name),
        monitor_resources_seconds=monitor_resources_seconds,
        task_priorities=task_priorities,
        reduce_mode=reduce_mode,
        reduce_n_batch=reduce_n_batch,
    )

    accumulate_graph_timings(timings, weight_degrid_timings)
    record = graph_timing_record(
        "global weight degridding",
        weight_result,
        weight_degrid_timings,
        stage_kind="weighting",
    )
    if record is not None:
        graph_records.append(record)

    if "weight_cache_mapping" not in weight_result:
        raise RuntimeError(
            "The imaging-weight preparation graph did not return "
            "'weight_cache_mapping'."
        )

    expected_task_ids = set(range(len(node_task_data_mapping)))
    actual_task_ids = set(weight_result["weight_cache_mapping"])

    if actual_task_ids != expected_task_ids:
        raise RuntimeError(
            "The imaging-weight preparation graph returned an unexpected "
            "set of task identifiers: "
            f"expected={sorted(expected_task_ids)}, "
            f"received={sorted(actual_task_ids)}."
        )

    weight_result["timing_graphs"] = graph_records
    return weight_result, timings


def compute_continuum_imaging_weight_degrid_graph(
    *,
    ps_xdt,
    node_task_data_mapping,
    input_params,
    disk_chunk_sizes,
    processing_set_data_group_name,
    monitor_resources_seconds,
    task_priorities,
    reduce_mode="tree",
    reduce_n_batch=2,
):
    """Compute final per-visibility weights from global weighting products.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or mapping
        Processing Set used as the map input.
    node_task_data_mapping : dict
        GraphVIPER mapping from task identifiers to Processing Set selections.
    input_params : dict
        Parameters forwarded to each weight-degridding node. Must contain
        ``global_weighting_xds``.
    disk_chunk_sizes : dict or None
        Disk-level chunk sizes used when loading each map-task partition.
    processing_set_data_group_name : str
        Processing Set data group loaded by each map task.
    monitor_resources_seconds : float or None
        Resource-monitor sampling interval for map tasks.
    task_priorities : dict or None
        Optional GraphVIPER task-priority configuration.
    reduce_mode : {"tree", "single_node", "tree_n"}, optional
        GraphVIPER reduction topology.
    reduce_n_batch : int, optional
        Number of inputs combined by each ``"tree_n"`` reduction task.

    Returns
    -------
    result : dict
        Task-indexed imaging-weight cache mapping and node timing records.
    timings : dict
        Graph construction and execution timings.
    """
    import time

    import dask
    from graphviper.graph_tools import generate_dask_workflow, map, reduce

    if "global_weighting_xds" not in input_params:
        raise KeyError("Graph 2 input parameters must contain 'global_weighting_xds'.")

    timings = {}

    start = time.time()

    weight_graph = map(
        input_data=ps_xdt,
        node_task_data_mapping=node_task_data_mapping,
        node_task=(node_tasks.imaging.degrid_imaging_weights_continuum_node),
        input_params=input_params,
        in_memory_compute=False,
        data_loading_task=None,
        disk_chunk_sizes=disk_chunk_sizes,
        load_node_input_params={
            "processing_set_data_group_name": (processing_set_data_group_name),
        },
        monitor_resources_seconds=monitor_resources_seconds,
        task_priorities=task_priorities,
    )

    weight_graph = reduce(
        weight_graph,
        combine_continuum_imaging_weight_chunks,
        {},
        mode=reduce_mode,
        n_batch=reduce_n_batch,
    )

    timings["T_create_imaging_weight_degrid_graph"] = time.time() - start

    start = time.time()
    dask_graph = generate_dask_workflow(weight_graph)
    timings["T_generate_imaging_weight_degrid_dask_graph"] = time.time() - start

    start = time.time()
    timings["compute_start_unixtime"] = start
    result = dask.compute(dask_graph)[0]
    timings["compute_end_unixtime"] = time.time()
    timings["T_compute_imaging_weight_degrid_graph"] = (
        timings["compute_end_unixtime"] - start
    )

    # GraphViper does not call the reducer for a one-leaf graph, so normalize
    # that map result to the same task-indexed schema produced by reduction.
    if "weight_cache_mapping" not in result and {
        "task_id",
        "weight_datasets",
    }.issubset(result):
        result = dict(result)
        result["weight_cache_mapping"] = {
            int(result["task_id"]): result["weight_datasets"]
        }

    if "weight_cache_mapping" not in result:
        raise RuntimeError(
            "The imaging-weight degrid graph did not return 'weight_cache_mapping'."
        )

    expected_task_ids = set(range(len(node_task_data_mapping)))
    actual_task_ids = {int(task_id) for task_id in result["weight_cache_mapping"]}

    if actual_task_ids != expected_task_ids:
        raise RuntimeError(
            "The imaging-weight degrid graph returned an unexpected "
            "set of task identifiers: "
            f"expected={sorted(expected_task_ids)}, "
            f"received={sorted(actual_task_ids)}."
        )

    return result, timings


def combine_continuum_chunks(input_data, input_params):
    """Combine frequency-chunk continuum map results.

    This function is intended for use as the ``combine`` function passed to
    :func:`graphviper.graph_tools.reduce`. It is associative: the returned object
    has the same structure as each input element, allowing reductions using
    ``mode="tree"``, ``mode="tree_n"``, or ``mode="single_node"``.

    Each input element is expected to have the form

    .. code-block:: python

        {
            "image": img_xds,
            "timing_node_tasks": timing_df,
            "deconvolution": deconvolution_return_dict,
        }

    where ``img_xds`` contains the continuum imaging products produced by one
    frequency chunk.

    By default, the reducer performs an element-wise sum of the additive image
    products

    * ``VISIBILITY``;
    * ``VISIBILITY_NORMALIZATION``;
    * ``UV_SAMPLING``;
    * ``UV_SAMPLING_NORMALIZATION``.

    With the current continuum implementation these variables have dimensions

    ``VISIBILITY``
        ``(time, taylor_term, polarization, u, v)``

    ``VISIBILITY_NORMALIZATION``
        ``(time, taylor_term, polarization)``

    ``UV_SAMPLING``
        ``(time, psf_taylor_order, polarization, u, v)``

    ``UV_SAMPLING_NORMALIZATION``
        ``(time, psf_taylor_order, polarization)``.

    MFS with a gridder that makes the images itself (``"w_projection"``,
    ``"direct_fourier_transform"``) supplies the unnormalised Taylor
    images ``SKY_RESIDUAL`` and ``POINT_SPREAD_FUNCTION`` in place of the two
    grids.

    MVC supplies a mode-specific additive list. Every imaging cycle reduces
    ``MVC_RESIDUAL_TAYLOR_NUMERATOR`` and ``MVC_RESIDUAL_WEIGHT_SUM``; the first
    cycle additionally reduces ``MVC_PSF_TAYLOR_NUMERATOR``,
    ``MVC_PSF_WEIGHT_SUM``, ``MVC_PRIMARY_BEAM_WEIGHTED_SUM``,
    ``MVC_PRIMARY_BEAM_TAYLOR_NUMERATOR``, and
    ``MVC_PRIMARY_BEAM_FIT_WEIGHT_MOMENTS``. For ``local_beam_moments`` it also
    reduces the squared-beam moments, beam-free spectral moments, and valid
    channel count in that first cycle. After the complete reduction, the append
    caches Boolean channel support together with the fixed spectral moments.
    None of those MVC products has a frequency dimension.

    MFS also carries ``PRIMARY_BEAM_REFERENCE`` with dimensions
    ``(time, polarization, l, m)`` as a non-additive static product. When
    restoration is requested, first-cycle map tasks additionally form the
    additive ``MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR`` and
    ``MFS_PRIMARY_BEAM_FIT_MOMENTS``. The first append node fits their globally
    reduced polynomial and keeps that final-only diagnostic outside subsequent
    iterative graphs.

    All remaining dataset variables (for example metadata, coordinates, primary
    beam products, and other non-additive quantities) are copied from the first
    input dataset after verifying consistency across all inputs.

    Parameters
    ----------
    input_data : list of dict
        Leaf map-task results or partially reduced results.

    input_params : dict, optional
        Optional reducer configuration. Supported entries are

        ``additive_variables`` : sequence of str, optional
            Dataset variables that are accumulated by element-wise addition.
            Defaults to

            ``("VISIBILITY", "VISIBILITY_NORMALIZATION",
            "UV_SAMPLING", "UV_SAMPLING_NORMALIZATION")``.

        ``strict`` : bool, optional
            If ``True``, every additive variable must exist in every input and
            dimensions, coordinates, and selected metadata must agree exactly.
            Defaults to ``True``.

        ``copy_image_deep`` : bool, optional
            If ``True``, the first image dataset is deep-copied before
            accumulation. This avoids modifying an input object at the cost of
            additional temporary memory. Defaults to ``True``.

    Returns
    -------
    dict
        Dictionary with the same structure as a map-task result.

        ``"image"``
            Dataset containing the accumulated continuum products.

        ``"timing_node_tasks"``
            Concatenated timing dataframe containing one row per original map
            task.

        ``"deconvolution"``
            Combined deconvolution metadata.

    Notes
    -----
    This reducer performs an unnormalized accumulation of continuum products.
    Any final normalization by globally accumulated weights or the effective
    MVC primary beam is performed later, after all chunks have been reduced.

    The reducer assumes that all inputs were produced using identical continuum
    imaging parameters (for example, reference frequency, Taylor expansion, and
    image geometry). These metadata are validated when available before
    accumulation.
    """
    import numpy as np
    import xarray as xr

    from astroviper.processing_functions.imaging.utils.cycle_control import (
        merge_imaging_dicts,
    )
    from astroviper.utils.task_records import gather_timing

    if input_params is None:
        input_params = {}

    additive_variables = tuple(
        input_params.get(
            "additive_variables",
            (
                "VISIBILITY",
                "VISIBILITY_NORMALIZATION",
                "UV_SAMPLING",
                "UV_SAMPLING_NORMALIZATION",
            ),
        )
    )
    strict = bool(input_params.get("strict", True))
    copy_image_deep = bool(input_params.get("copy_image_deep", True))
    if not input_data:
        raise ValueError("combine_continuum_chunks received no inputs.")

    # Execution policy comes only from the reduce-stage parameters. Image
    # metadata records how a product was formed; it does not select the path.
    if "static_variables" in input_params:
        static_variables = tuple(input_params["static_variables"])
    else:
        from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
            check_imager,
        )
        from astroviper.processing_functions.imaging.imager_registry import IMAGERS

        imager = input_params.get("imager", "continuum_mvc_single_field")
        check_imager(imager, imaging_kind="continuum")
        static_variables = IMAGERS[imager].static_variables

    # ------------------------------------------------------------------
    # Helper functions
    # ------------------------------------------------------------------

    # Kept inline due to their shortness.
    # returns dictionary of metadata
    def _continuum_metadata(dataset):
        metadata = dataset.attrs.get("continuum_imaging", {})

        return {
            "n_taylor_terms": metadata.get(
                "n_taylor_terms",
                dataset.attrs.get("n_taylor_terms"),
            ),
            "reference_frequency": metadata.get(
                "reference_frequency",
                dataset.attrs.get("reference_frequency"),
            ),
            "n_psf_taylor_terms": metadata.get(
                "n_psf_taylor_terms",
                dataset.attrs.get("n_psf_taylor_terms"),
            ),
        }

    # validate metadata
    def _validate_metadata(reference_dataset, candidate_dataset, input_index):
        reference = _continuum_metadata(reference_dataset)
        candidate = _continuum_metadata(candidate_dataset)

        for key in (
            "n_taylor_terms",
            "n_psf_taylor_terms",
        ):
            reference_value = reference[key]
            candidate_value = candidate[key]

            if (
                reference_value is not None
                and candidate_value is not None
                and int(reference_value) != int(candidate_value)
            ):
                raise ValueError(
                    f"Continuum metadata mismatch for {key!r}: "
                    f"reference={reference_value}, "
                    f"input[{input_index}]={candidate_value}."
                )

        reference_frequency = reference["reference_frequency"]
        candidate_frequency = candidate["reference_frequency"]

        if (
            reference_frequency is not None
            and candidate_frequency is not None
            and not np.isclose(
                float(reference_frequency),
                float(candidate_frequency),
                rtol=1.0e-12,
                atol=0.0,
            )
        ):
            raise ValueError(
                "All continuum chunks must use the same reference frequency: "
                f"reference={reference_frequency}, "
                f"input[{input_index}]={candidate_frequency}."
            )

        # The sums of the setup of an imager with beam models have their own record.
        reference_terms = reference_dataset.attrs.get("taylor_terms")
        candidate_terms = candidate_dataset.attrs.get("taylor_terms")
        if reference_terms != candidate_terms:
            raise ValueError(
                "Continuum metadata mismatch for 'taylor_terms': "
                f"reference={reference_terms}, input[{input_index}]={candidate_terms}."
            )

    # validate that additive variables match in dimensions
    def _validate_additive_variable(
        reference_array,
        candidate_array,
        variable_name,
        input_index,
    ):
        if reference_array.dims != candidate_array.dims:
            raise ValueError(
                f"Dimension mismatch for {variable_name!r}: "
                f"reference={reference_array.dims}, "
                f"input[{input_index}]={candidate_array.dims}."
            )

        if reference_array.shape != candidate_array.shape:
            raise ValueError(
                f"Shape mismatch for {variable_name!r}: "
                f"reference={reference_array.shape}, "
                f"input[{input_index}]={candidate_array.shape}."
            )

        # join="exact" catches mismatched Taylor, spatial, polarization, and
        # time coordinates while avoiding silent coordinate reindexing.
        try:
            xr.align(
                reference_array,
                candidate_array,
                join="exact",
                copy=False,
            )
        except ValueError as exc:
            raise ValueError(
                f"Coordinate mismatch for {variable_name!r} in input[{input_index}]."
            ) from exc

    def _check_task_weights(task_id, weight_datasets):
        if not isinstance(weight_datasets, dict):
            raise TypeError(
                "Imaging weights for task "
                f"{task_id} must be a dictionary; "
                f"received "
                f"{type(weight_datasets).__name__}."
            )

        if not weight_datasets:
            raise ValueError(f"Imaging-weight mapping for task {task_id} is empty.")

    # ------------------------------------------------------------------
    # Timing and deconvolution metadata
    # ------------------------------------------------------------------

    deconvolution_dicts = []
    # Optional: gather imaging weights
    weight_cache_mapping = {}
    # Optional: gather channelized primary beams
    pb_cache_mapping = {}
    # Optional: gather task-local MVC observed visibility grids
    observed_visibility_grid_mapping = {}

    for input_index, result in enumerate(input_data):
        if not isinstance(result, dict):
            raise TypeError(
                f"input[{input_index}] must be a "
                f"dictionary; received "
                f"{type(result).__name__}."
            )

        if "timing_node_tasks" not in result:
            raise KeyError(
                "Every continuum map/reduce result must contain 'timing_node_tasks'."
            )

        if "deconvolution" in result:
            deconvolution_dicts.append(result["deconvolution"])

        # The caches held per task: a first-imaging-cycle map task's leaf, or
        # the mapping of a partially reduced result from an earlier tree level.
        merge_task_caches(
            weight_cache_mapping,
            result,
            "imaging_weights",
            input_index,
            duplicate_message="Duplicate imaging-weight result for task {task_id}.",
            mapping_message=(
                "Imaging-weight mapping from input[{input_index}] must be a "
                "dictionary; received {type_name}."
            ),
            task_id_message=(
                "input[{input_index}] contains 'weight_datasets' but does not "
                "contain 'task_id'."
            ),
            check=_check_task_weights,
        )
        merge_task_caches(
            pb_cache_mapping,
            result,
            "wideband_primary_beam",
            input_index,
            duplicate_message="Duplicate MVC PB cache for task {task_id}.",
            mapping_message="pb_cache_mapping must be a dictionary.",
        )
        merge_task_caches(
            observed_visibility_grid_mapping,
            result,
            "mvc_visibility_grid",
            input_index,
            duplicate_message=(
                "Duplicate MVC visibility-grid cache for task {task_id}."
            ),
            mapping_message="observed_visibility_grid_mapping must be a dictionary.",
        )

    # ------------------------------------------------------------------
    # Taylor-image reduction
    # ------------------------------------------------------------------

    first_result = input_data[0]

    if "image" not in first_result:
        raise KeyError(
            "Every continuum map/reduce result must contain an 'image' dataset."
        )

    first_image = first_result["image"]

    if not isinstance(first_image, xr.Dataset):
        raise TypeError(
            "result['image'] must be an xarray.Dataset; received "
            f"{type(first_image).__name__}."
        )

    # Make a copy for the combined image
    # In this way, dimensions, shapes, metadata and coordinates are going to be correct
    combined_image = first_image.copy(deep=copy_image_deep)

    for variable_name in additive_variables:
        if variable_name not in combined_image:
            if strict:
                raise KeyError(
                    f"Additive variable {variable_name!r} is absent from the "
                    "first continuum image."
                )
            continue

        # A deep Dataset copy already owns this array. For a shallow copy, or
        # an unusual non-NumPy/read-only backend, materialize one writable
        # accumulator now so later inputs can be added without temporaries.
        accumulator_data = combined_image[variable_name].data
        if (
            not copy_image_deep
            or not isinstance(accumulator_data, np.ndarray)
            or not accumulator_data.flags.writeable
        ):
            combined_image[variable_name] = combined_image[variable_name].copy(
                data=np.array(accumulator_data, copy=True)
            )

    # Main loop: Loop over input data to combine
    for input_index, result in enumerate(input_data[1:], start=1):
        if "image" not in result:
            raise KeyError(f"input[{input_index}] does not contain an 'image' dataset.")

        candidate_image = result["image"]

        # Sanity checks
        if not isinstance(candidate_image, xr.Dataset):
            raise TypeError(
                f"input[{input_index}]['image'] must be an xarray.Dataset; "
                f"received {type(candidate_image).__name__}."
            )

        _validate_metadata(
            combined_image,
            candidate_image,
            input_index,
        )

        for variable_name in static_variables:
            reference_has_static = variable_name in combined_image
            candidate_has_static = variable_name in candidate_image
            if not reference_has_static and not candidate_has_static:
                continue
            if not reference_has_static:
                combined_image[variable_name] = candidate_image[variable_name].copy(
                    deep=True
                )
                continue
            if not candidate_has_static:
                continue
            reference_static = combined_image[variable_name]
            candidate_static = candidate_image[variable_name]
            _validate_additive_variable(
                reference_static, candidate_static, variable_name, input_index
            )
            if not np.allclose(
                np.asarray(reference_static.values),
                np.asarray(candidate_static.values),
                rtol=1.0e-12,
                atol=0.0,
                equal_nan=True,
            ):
                raise ValueError(
                    f"Static variable {variable_name!r} differs in input[{input_index}]."
                )

        # combine for every additive variable
        for variable_name in additive_variables:
            accumulator_has_variable = variable_name in combined_image
            candidate_has_variable = variable_name in candidate_image

            if not accumulator_has_variable or not candidate_has_variable:
                if strict:
                    raise KeyError(
                        f"Additive variable {variable_name!r} must be present "
                        f"in every input. Present in accumulator: "
                        f"{accumulator_has_variable}; present in "
                        f"input[{input_index}]: {candidate_has_variable}."
                    )
                continue

            accumulator = combined_image[variable_name]
            candidate = candidate_image[variable_name]

            _validate_additive_variable(
                accumulator,
                candidate,
                variable_name,
                input_index,
            )

            np.add(
                accumulator.data,
                np.asarray(candidate.data),
                out=accumulator.data,
            )

    combined_timing, _ = gather_timing(input_data)
    # Record how many original map-task rows contributed to this partial or
    # complete reduction. Because timing rows are concatenated at each tree
    # level, this remains correct for partially reduced inputs.
    combined_image.attrs["n_continuum_chunks_combined"] = int(len(combined_timing))
    combined_image.attrs["continuum_additive_variables"] = list(additive_variables)

    combined_deconvolution = merge_imaging_dicts(deconvolution_dicts)

    return_dict = {
        "image": combined_image,
        "timing_node_tasks": combined_timing,
        "deconvolution": combined_deconvolution,
    }

    auto_weight_summaries = [result.get("auto_weight_sums") for result in input_data]
    if any(summary is not None for summary in auto_weight_summaries):
        if any(summary is None for summary in auto_weight_summaries):
            raise ValueError(
                "Automatic sensitivity weight sums are missing from a continuum partition."
            )
        combined = auto_weight_summaries[0].copy(deep=True)
        for summary in auto_weight_summaries[1:]:
            first, second = xr.align(combined, summary, join="exact")
            combined = first + second
        return_dict["auto_weight_sums"] = combined

    weight_statistics = [
        result["weight_statistics"]
        for result in input_data
        if result.get("weight_statistics") is not None
    ]
    if weight_statistics:
        return_dict["weight_statistics"] = xr.concat(weight_statistics, "frequency")

    if weight_cache_mapping:
        return_dict["weight_cache_mapping"] = weight_cache_mapping

    if pb_cache_mapping:
        return_dict["pb_cache_mapping"] = pb_cache_mapping

    if observed_visibility_grid_mapping:
        return_dict["observed_visibility_grid_mapping"] = (
            observed_visibility_grid_mapping
        )

    prepare_continuum_result_for_transfer(return_dict)
    return return_dict


def combine_continuum_weight_density_chunks(
    input_data,
    input_params,
):
    """Combine partition-local continuum weight-density contributions.

    This function is intended for use as the ``combine`` function passed to
    :func:`graphviper.graph_tools.reduce` for the first distributed weighting
    graph.

    Each leaf input is expected to contain

    .. code-block:: python

        {
            "task_id": task_id,
            "weight_density": weight_density_xds,
            "timing_node_tasks": timing_df,
        }

    where ``weight_density_xds`` contains

    ``WEIGHT_DENSITY_GRID``
        Dimensions ``(frequency, weight_polarization, u, v)``.

    ``SUM_WEIGHT``
        Dimensions ``(frequency, weight_polarization)``.

    Partially reduced inputs have the same structure, except that ``task_id``
    is omitted.

    Every input must carry ``continuum_frequency_collapsed=True`` and contain
    one frequency plane. These planes are added positionally, without aligning
    their representative frequency coordinates or expanding channel grids.
    Channel counts and their representative frequencies are combined across
    tree levels; geometry, weighting metadata and timing remain validated.

    Parameters
    ----------
    input_data : list of dict
        Leaf map-task results or partially reduced results.

    input_params : dict, optional
        Optional reducer configuration. Supported entries are

        ``copy_density_deep`` : bool, optional
            Whether to deep-copy the first density dataset before
            accumulation. Defaults to ``True``.

    Returns
    -------
    dict
        Associative partial or complete reduction result containing

        ``"weight_density"``
            Dataset containing the globally accumulated
            ``WEIGHT_DENSITY_GRID`` and ``SUM_WEIGHT``.

        ``"timing_node_tasks"``
            Concatenated timing dataframe containing one row per original map
            task.

    Notes
    -----
    This reducer only sums raw weight-density and sum-of-weight contributions.
    Briggs factors must be calculated from the fully reduced result after this
    graph has completed.
    """
    import numpy as np
    import pandas as pd
    import xarray as xr

    from astroviper.utils.task_records import gather_timing

    if input_params is None:
        input_params = {}

    copy_density_deep = bool(input_params.get("copy_density_deep", True))

    if not input_data:
        raise ValueError("combine_continuum_weight_density_chunks received no inputs.")

    required_variables = (
        "WEIGHT_DENSITY_GRID",
        "SUM_WEIGHT",
    )

    from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights import (
        check_continuum_weight_density_products,
    )

    # -------------------------------------------------------------
    # Validate one reducer input and return its density dataset.
    # -------------------------------------------------------------
    def _get_density_dataset(result, input_index):
        if not isinstance(result, dict):
            raise TypeError(
                f"input[{input_index}] must be a dictionary; received "
                f"{type(result).__name__}."
            )

        if "weight_density" not in result:
            raise KeyError(f"input[{input_index}] does not contain 'weight_density'.")

        density_xds = result["weight_density"]

        check_continuum_weight_density_products(
            density_xds, name=f"input[{input_index}]['weight_density']"
        )

        return density_xds

    # -------------------------------------------------------------
    # Validate non-frequency geometry and weighting metadata.
    # -------------------------------------------------------------
    def _validate_compatible_layout(
        reference_xds,
        candidate_xds,
        input_index,
    ):
        for dimension in (
            "weight_polarization",
            "u",
            "v",
        ):
            reference_size = reference_xds.sizes.get(dimension)
            candidate_size = candidate_xds.sizes.get(dimension)

            if reference_size != candidate_size:
                raise ValueError(
                    f"Dimension {dimension!r} differs for "
                    f"input[{input_index}]: reference={reference_size}, "
                    f"candidate={candidate_size}."
                )

            if dimension in reference_xds.coords and dimension in candidate_xds.coords:
                try:
                    xr.align(
                        reference_xds.coords[dimension],
                        candidate_xds.coords[dimension],
                        join="exact",
                        copy=False,
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"Coordinate {dimension!r} differs for input[{input_index}]."
                    ) from exc

        metadata_keys = (
            "weighting",
            "robust",
            "casa_weighting_implementation",
            "cell_size_l",
            "cell_size_m",
        )

        for key in metadata_keys:
            reference_value = reference_xds.attrs.get(key)
            candidate_value = candidate_xds.attrs.get(key)

            if reference_value is None or candidate_value is None:
                continue

            if isinstance(reference_value, float | np.floating) or isinstance(
                candidate_value, float | np.floating
            ):
                if not np.isclose(
                    float(reference_value),
                    float(candidate_value),
                    rtol=1.0e-12,
                    atol=0.0,
                ):
                    raise ValueError(
                        f"Weight-density metadata {key!r} differs for "
                        f"input[{input_index}]: "
                        f"reference={reference_value}, "
                        f"candidate={candidate_value}."
                    )
            elif reference_value != candidate_value:
                raise ValueError(
                    f"Weight-density metadata {key!r} differs for "
                    f"input[{input_index}]: "
                    f"reference={reference_value!r}, "
                    f"candidate={candidate_value!r}."
                )

    # -------------------------------------------------------------
    # Initialize accumulation.
    # -------------------------------------------------------------
    density_inputs = [
        _get_density_dataset(result, input_index)
        for input_index, result in enumerate(input_data)
    ]
    combined_xds = density_inputs[0].copy(deep=copy_density_deep)

    # Ensure the two numerical accumulators own writable arrays.
    for variable_name in required_variables:
        combined_xds[variable_name] = combined_xds[variable_name].copy(deep=True)

    # -------------------------------------------------------------
    # Collect timing from every input, including the first.
    # -------------------------------------------------------------
    for input_index, result in enumerate(input_data):
        if "timing_node_tasks" not in result:
            raise KeyError(
                f"input[{input_index}] does not contain 'timing_node_tasks'."
            )

        timing_df = result["timing_node_tasks"]

        if not isinstance(timing_df, pd.DataFrame):
            raise TypeError(
                f"input[{input_index}]['timing_node_tasks'] must be a "
                f"pandas.DataFrame; received "
                f"{type(timing_df).__name__}."
            )

    combined_timing, _ = gather_timing(input_data)

    # -------------------------------------------------------------
    # Accumulate remaining density datasets.
    # -------------------------------------------------------------
    for input_index, candidate_xds in enumerate(density_inputs[1:], start=1):
        _validate_compatible_layout(combined_xds, candidate_xds, input_index)
        for variable_name in required_variables:
            combined_xds[variable_name].data[...] += np.asarray(
                candidate_xds[variable_name].values
            )

    input_frequency_counts = np.asarray(
        [
            int(dataset.attrs.get("n_input_frequency_channels", 1))
            for dataset in density_inputs
        ],
        dtype=np.int64,
    )
    representative_frequencies = np.asarray(
        [float(dataset.frequency.values[0]) for dataset in density_inputs],
        dtype=np.float64,
    )
    total_input_frequency_channels = int(input_frequency_counts.sum())
    combined_xds = combined_xds.assign_coords(
        frequency=[
            float(
                np.average(
                    representative_frequencies,
                    weights=input_frequency_counts,
                )
            )
        ]
    )
    combined_xds.attrs["n_input_frequency_channels"] = total_input_frequency_channels

    combined_xds.attrs["n_weight_density_chunks_combined"] = int(len(combined_timing))

    # This count is additive across tree-reduction levels because the input
    # datasets carry the number of original MS datasets represented.
    combined_xds.attrs["n_processing_set_datasets_gridded"] = sum(
        int(dataset.attrs.get("n_processing_set_datasets_gridded", 0))
        for dataset in density_inputs
    )

    result = {
        "weight_density": combined_xds,
        "timing_node_tasks": combined_timing,
    }
    prepare_continuum_result_for_transfer(result)
    return result


def combine_continuum_imaging_weight_chunks(
    input_data,
    input_params,
):
    """Collect per-task imaging-weight preparation results.

    The function is associative and can therefore be used by GraphViper's
    tree, tree_n, and single-node reduction modes.

    Parameters
    ----------
    input_data : list of dict
        Leaf or partially reduced imaging-weight results.
    input_params : dict
        Reserved reducer configuration; currently unused.

    Returns
    -------
    dict
        Combined ``weight_cache_mapping`` and concatenated node-task timings.
    """

    from astroviper.utils.task_records import gather_timing

    del input_params

    if not input_data:
        raise ValueError("combine_continuum_imaging_weight_chunks received no inputs.")

    weight_cache_mapping = {}

    for input_index, result in enumerate(input_data):
        if not isinstance(result, dict):
            raise TypeError(
                f"Weight-preparation input[{input_index}] must be a "
                f"dictionary; received {type(result).__name__}."
            )

        # Leaf result from the preparation map.
        if "task_id" in result:
            task_id = int(result["task_id"])

            if task_id in weight_cache_mapping:
                raise ValueError(f"Duplicate imaging-weight result for task {task_id}.")

            if "weight_datasets" not in result:
                raise KeyError(
                    f"Weight-preparation result for task {task_id} does not "
                    "contain 'weight_datasets'."
                )

            weight_cache_mapping[task_id] = result["weight_datasets"]

        # Partially reduced result.
        elif "weight_cache_mapping" in result:
            for task_id, weight_datasets in result["weight_cache_mapping"].items():
                task_id = int(task_id)

                if task_id in weight_cache_mapping:
                    raise ValueError(
                        f"Duplicate imaging-weight result for task {task_id}."
                    )

                weight_cache_mapping[task_id] = weight_datasets

        else:
            raise KeyError(
                f"Weight-preparation input[{input_index}] contains neither "
                "'task_id' nor 'weight_cache_mapping'."
            )

    result = {
        "weight_cache_mapping": weight_cache_mapping,
        "timing_node_tasks": gather_timing(input_data)[0],
    }
    prepare_continuum_result_for_transfer(result)
    return result


###############################################################################
# Generic Helper Functions
###############################################################################


def calculate_number_of_chunks_for_continuum_imaging(
    img_xds,
    single_precision_image,
    n_frequency_chunks,
    thread_info,
    n_taylor_terms=1,
    n_correlations=2,
    fft_padding=1.2,
):
    """Determine the number of frequency chunks for continuum imaging.

    Computes the memory required per single-frequency chunk and delegates to
    :func:`~astroviper.utils.data_partitioning.calculate_data_chunking` to find a chunk count that satisfies both
    memory and parallelism constraints. If ``n_frequency_chunks`` is already
    provided it is returned unchanged.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Empty image dataset whose ``sizes`` attribute provides the grid dimensions.
    single_precision_image : bool
        If ``True``, use single-precision (complex64 / float32) memory estimates
        for the image-domain arrays; otherwise double-precision
        (complex128 / float64).
    n_frequency_chunks : int or None
        If not ``None``, this value is returned directly without any computation.
    thread_info : dict or None
        Thread information as returned by :func:`~astroviper.utils.data_partitioning.get_thread_info`.
        If ``None``, thread information is queried automatically.
    n_taylor_terms : int, optional
        Number of continuum Taylor terms held by every map task.
    n_correlations : int, optional
        Number of instrument-basis correlation planes gridded by each task.
    fft_padding : float, optional
        FFT padding used to size the task-local UV grids.

    Returns
    -------
    int
        Number of frequency chunks to use for the parallel imaging graph.
    """
    import toolviper.utils.logger as logger

    if n_frequency_chunks is None:
        from astroviper.processing_functions.imaging.utils.fft_sizing import (
            padded_grid_size,
        )
        from astroviper.utils.data_partitioning import bytes_in_dtype

        float_bytes, complex_bytes = (
            (bytes_in_dtype["float32"], bytes_in_dtype["complex64"])
            if single_precision_image
            else (bytes_in_dtype["float64"], bytes_in_dtype["complex128"])
        )
        n_image_pixels = img_xds.sizes["l"] * img_xds.sizes["m"] * img_xds.sizes["time"]
        n_u, n_v = padded_grid_size(
            (img_xds.sizes["l"], img_xds.sizes["m"]), fft_padding
        )
        n_uv_pixels = int(n_u) * int(n_v) * img_xds.sizes["time"]
        fudge_factor = 1.2
        # Selected-channel scratch grows with the number of channels in a task.
        memory_per_frequency = fudge_factor * (
            n_image_pixels
            * n_correlations
            * (3 * complex_bytes + 3 * float_bytes)
            / (1024**3)
        )
        # Taylor grids are allocated once per task, not once per input channel.
        # The residual has n_taylor_terms UV grids and the PSF has 2*n_taylor_terms-1, all in
        # the correlation basis. Taylor residual/model work arrays are in the
        # requested Stokes basis and are constant per task as well.
        # A gridder that makes images holds Taylor images and one padded plane
        # instead of the grids. It needs less than this: 100 of 170 bytes per image
        # pixel (w_projection, one channel of two correlations in single precision,
        # one Taylor term, measured).
        n_taylor_uv_grids = n_taylor_terms + (2 * n_taylor_terms - 1)
        constant_memory = (
            fudge_factor
            * (
                n_uv_pixels * n_correlations * n_taylor_uv_grids * complex_bytes
                + n_image_pixels
                * img_xds.sizes["polarization"]
                * 3
                * n_taylor_terms
                * float_bytes
            )
            / (1024**3)
        )

        logger.info(
            "Continuum task memory model: "
            f"{memory_per_frequency} GiB per frequency channel + "
            f"{constant_memory} GiB task-local Taylor grids"
        )

        from astroviper.utils.data_partitioning import calculate_frequency_chunking

        n_frequency_chunks = calculate_frequency_chunking(
            img_xds.sizes["frequency"],
            memory_per_frequency,
            constant_memory,
            n_chunks=None,
            thread_info=thread_info,
            tasks_per_thread=4,
        )
        logger.info(
            "Number of frequency chunks: "
            + str(n_frequency_chunks)
            + " frequency channels: "
            + str(img_xds.sizes["frequency"])
        )
    return n_frequency_chunks


def _warn_on_disabled_momentum(previous_state_xds, state_xds):
    """Warn when Nesterov momentum has switched off on further planes."""
    import toolviper.utils.logger as logger

    if state_xds is None or "MOMENTUM_DISABLED" not in state_xds:
        return
    disabled = state_xds["MOMENTUM_DISABLED"]
    if previous_state_xds is not None:
        disabled = disabled & ~previous_state_xds["MOMENTUM_DISABLED"]
    if disabled.any():
        planes = disabled.stack(plane=disabled.dims)
        logger.warning(
            f"Nesterov momentum is switched off on the {disabled.dims} planes "
            f"{planes.plane.values[planes.values].tolist()}: their residual norm "
            "grew twice after steps with momentum. Any later model increment "
            "of these planes is added without momentum."
        )


###############################################################################
# Main distributed layer level function call
###############################################################################


@shares_param_docs
@toolviper.utils.parameter.validate(config_dir=_PARAM_CONFIG_DIR)
def image_continuum_single_field(
    ps_store: str,
    image_store: str,
    image_params: dict[str, Any],
    imaging_weights_params: dict[str, Any],
    cycle_control_params: dict[str, Any],
    gridder: str = "anti_alias",
    deconvolver: str = "hogbom",
    primary_beam_limit: float | None = None,
    continuum_mode: str = "mvc",
    mvc_model_update_approximation: str = "local_beam_moments",
    instrument_polarization_basis: str = "linear",
    scan_intents: list[str] | None = ["OBSERVE_TARGET#ON_SOURCE"],  # noqa: B006 - None means every intent, so the default stays a list; never mutated
    field_name: str | None = None,
    clean_mask: str | None = None,
    auto_mask_params: dict[str, Any] | None = None,
    image_data_variables_keep: list[str] = [  # noqa: B006 - param.json requires a list (not nullable); never mutated
        "sky_model",
        "sky_residual",
        "point_spread_function",
        "primary_beam",
        "beam_fit_params_point_spread_function",
    ],
    compressor=None,
    processing_set_data_group_name: str = "corrected",
    single_precision_image: bool = True,
    thread_info: dict | None = None,
    processing_function_threads: int = 1,
    n_mapping_parallelism: dict[str, int | None] | None = None,
    overwrite: bool = False,
    memory_mode: str = "in_memory",
    weight_memory_mode: str = "in_place",
    visibility_memory_mode: str = "recompute",
    wideband_primary_beam_memory_mode: str = "recompute",
    cache_directory: str | None = None,
    write_visibility_model_to_ps: bool = False,
    write_imaging_weights_to_ps: bool = False,
    clear_cache: bool = True,
    vizualize_graph: bool = False,
    disk_chunk_sizes: dict[str, int] | str | None = None,
    fft_backend: str = "scipy",
    restore: bool = False,
    restoration_output: str = "primary_beam_corrected",
    restoring_beam: list[float] | None = None,
    gridding_kernel_params: dict[str, Any] | None = None,
    io_engine: str = "chunk",
    output_image_format: str = "zarr",
    compute_backend: str = "dask",
    mpi_cluster_setup: dict[str, Any] | None = None,
    reduce_mode: str = "tree",
    reduce_n_batch: int = 2,
    image_sharding: dict[str, int] | None = None,
    image_chunking: dict[str, int] | None = None,
    task_time_kill_switch_seconds: float | None = None,
    monitor_resources_seconds: float | None = None,
    cycle_acceleration: str = "none",
    momentum_coefficient: float = 0.5,
    report: str | None = None,
    report_known_sky_image: str | None = None,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
    beam_models: list | None = None,
    beam_model_map: list | dict | None = None,
    beam_params: dict | None = None,
    visibility_prediction_params: dict | None = None,
    pointing: str = "pointing_table",
    parallactic_angle_site: str | None = None,
    data_effects: list[str] | None = None,
    sky_components: list | None = None,
) -> dict:
    """Run distributed MFS or MVC continuum imaging.

    MFS reduces Taylor UV grids before the global inverse FFT. MVC performs
    channel FFTs and PB correction in map tasks, then reduces Taylor
    contributions. Native MT-MFS updates the complete Taylor model; Högbom
    updates Taylor term zero. Asp (``"asp"``) updates Taylor term zero as
    Högbom does and requires ``image_params["n_taylor_terms"] = 1``; with
    more Taylor terms it raises ``ValueError`` before anything is written.
    In MVC the significance test of Asp (``asp_scale_significance``) needs a
    suitable ``clean_mask`` or automatic mask (see ``deconvolver``). All verify
    refreshed residuals before finalization. MT-MFS needs two to four Taylor
    terms.
    Restoration is optional. ``cycle_acceleration`` optionally replaces each
    model increment by a conjugate gradient or Nesterov momentum step.
    Incompatible algorithm/order combinations raise without substitution.

    The imaging cycle loop (``cycle_control_params``) does not run separately
    for every frequency channel as in cube imaging. Continuum performs one
    model update after reduction across frequency partitions: Högbom and Asp
    update Taylor term zero, while MT-MFS jointly updates all Taylor terms.
    Higher terms never run independent imaging-cycle loops.

    ``imaging_weights_params`` also accepts ``weighting_scope``, the uv
    weight density that uniform and Briggs weights are made from:
    ``"local"`` (default) grids the density of each channel on its own, as
    cube imaging does; ``"global"`` grids one density from all channels, the
    density of the continuum image, and refuses ``"briggs_abs"``. Natural
    weights use no density, so the scope does not change them.

    When ``deconvolver="mtmfs"``, ``cycle_control_params`` also accepts
    ``scales``, ``small_scale_bias``, and ``mask_threshold``. These names are
    passed unchanged through the Python and native layers.

    With ``deconvolver="mtmfs"`` the divergence test of a model update
    (``max_iter_divergence``) is made on the Taylor-zero residual with the
    RMS limit of Asp and the peak limit of Hogbom: a plane is stopped as
    diverged when its RMS has been above ``(1 + gain)`` times the lowest RMS
    of the model update for ``max_iter_divergence`` consecutive iterations,
    or at once when its peak exceeds ``(1 + gain)`` times its peak at the
    start of the model update.

    With ``gridder="direct_fourier_transform"`` the residuals, the PSFs and
    the model visibilities are made by the exact direct Fourier transform, w
    term included, over the unpadded image
    (:mod:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform`):
    the map tasks return sums of images, which are reduced and divided by the
    sum of the imaging weights, and the model is predicted from its images
    without an FFT. Each image costs one transform of its samples: one per
    channel with MVC, and one per residual Taylor term, PSF order and model
    Taylor term with MFS. ``visibility_memory_mode="in_memory"`` or
    ``"in_place"`` and a kept ``visibility`` or ``uv_sampling`` grid are
    refused with it, before anything is written, as they are made of uv grids.
    All of this holds for ``gridder="w_projection"`` as well, which makes the
    same products with FFTs, to the error of the gridding kernel: one of its
    transforms runs an FFT for each of its layers in w.

    Continuum imaging has no ``exact_psf_subtraction`` (it makes no PSF of
    twice the image size): ``exact_psf_subtraction=True`` raises
    ``ValueError`` before anything is written.

    With ``beam_models`` (MVC only) the sky model is seen through the beams of
    the antennas, in every channel of the data. Give them where the beams
    change over the band or over the time, for Stokes Q, U and V away from the
    pointing centre, for antennas of different sizes, and for spectral indices
    far out in the beam. The Taylor terms are then those of the sky without the
    beams. A setup before the imaging cycles makes the point spread function,
    that of each region (``psf_region_size``) and the primary beam from the
    weights of the data. Between two graphs no image stays in the memory: the
    tasks keep what they need later in ``image_store``.

    Parameters
    ----------
    ps_store : str
        Path or URL of the input Processing Set.
    image_store : str
        Path/URL of the on-disk Zarr image cube.
    restore : bool
        If ``True`` restore every Taylor coefficient after deconvolution and
        write the products selected by ``restoration_output``. With at least
        two Taylor terms also write ``ALPHA`` and ``ALPHA_ERROR``; with at least
        three also write ``BETA``. ``ALPHA_ERROR`` is a pixel-residual diagnostic,
        not a statistically calibrated one-sigma uncertainty. With ``beam_models`` it
        is the standard deviation of ``ALPHA`` from the noise of the restored terms, if
        the weights of the data are 1 / variance: ``CHI_SQUARED / (2 N_VALID)`` in the
        ``chi_squared_xds`` of the record is then near 1 at the end.
    scan_intents : list of str, str or None, optional
        Scan intent or intents passed to
        :func:`xradio.measurement_set.open_processing_set` when opening the
        input Processing Set. ``None`` images every scan intent.
    field_name : str or None, optional
        Reserved field-selection argument, retained for future support. It does
        not currently filter fields; prepare a single-field input Processing Set.
    memory_mode : str, optional
        General processing-set memory policy. Continuum imaging currently
        supports only ``"in_memory"``; the weight, visibility-grid, and
        wideband-primary-beam policies are controlled separately below.
    cache_directory : str or None, optional
        Reserved general processing-set cache location. It is currently ignored
        by continuum imaging.
    clear_cache : bool, optional
        Reserved general processing-set cache cleanup switch. It is currently
        ignored by continuum imaging; private continuum caches are always
        removed when their lifetime ends.
    write_visibility_model_to_ps : bool
        Reserved processing-set model-persistence switch. Continuum imaging does
        not currently write predicted model visibilities to the input Processing
        Set.
    write_imaging_weights_to_ps : bool
        Copy the completed disk-backed imaging weights into the input Processing
        Set; requires ``weight_memory_mode="in_place"``. Later runs do not use
        them: every run calculates its own imaging weights.
    compute_backend : str, optional
        Reserved backend selector. The continuum driver currently builds and
        computes Dask graphs regardless of this value.
    mpi_cluster_setup : dict or None, optional
        Reserved MPI cluster configuration. It is currently ignored by the
        continuum driver.
    reduce_mode : {"tree", "single_node", "tree_n"}, optional
        GraphVIPER reduction topology used for continuum and global-weighting
        graphs.
    reduce_n_batch : int, optional
        Number of inputs combined by each ``"tree_n"`` reduction task. Must be
        at least 2; ignored by the other reduction modes.
    task_time_kill_switch_seconds : float, optional
        Abort a continuum map task when its wall-clock runtime exceeds this
        many seconds. ``None`` disables the limit.
    monitor_resources_seconds : float, optional
        Sampling interval in seconds for per-task CPU, memory, and I/O resource
        monitoring. ``None`` disables sampling.
    image_params : dict
        Image geometry and output coordinates: ``image_size`` (pixels), ``cell_size``
        and ``phase_direction`` (rad), ``frequency_coords``, the centres of the image
        channels (Hz), ``time_coords``, ``polarization_coords`` and the
        ``fft_padding`` gridding/FFT padding factor. ``polarization_coords`` is
        ``["I", "Q"]`` (linear feeds) or ``["I", "V"]`` (circular feeds) to image
        the two parallel hands, or ``["I", "Q", "U", "V"]`` to image all four
        correlations (see ``instrument_polarization_basis``). The labels must be a
        nonempty one-dimensional vector. An xarray DataArray must have exactly
        the dimension ``polarization``; other dimension names are rejected.
        ``time_coords`` accepts XRADIO image-factory time formats: numeric MJD
        (UTC) days, numeric strings, ISO time strings, datetime64 values, Python
        datetime objects, or Astropy Time, as scalars or one-dimensional sequences.
        Times must be finite and nonempty; validation preserves the supplied values.
        ``direction_reference``, the frame of ``phase_direction`` and of the image, is
        ``"fk5"`` (default) or ``"icrs"``. With ``beam_models`` the applications
        ``image_cube_single_field`` and ``image_continuum_single_field`` take that of the
        phase centre of the data by default, and their node tasks need it.
        Distributed single-field imagers require exactly one image time plane and
        an explicit ``fft_padding``. Designed kernels, including the default,
        require padding at least 1.05; CASA's fixed kernel permits 1.0.
        Continuum imaging also requires
        ``n_taylor_terms`` (CASA ``nterms``) and ``reference_frequency`` in Hz.
        ``spectral_reference``
        sets the spectral frame (default ``"lsrk"``). ``taylor_variable`` is the
        variable ``x`` of the Taylor terms: ``"frequency"`` (default), ``nu /
        reference_frequency - 1``, or, only for the imager with beam models of the
        antennas, ``"log_frequency"``, ``ln(nu / reference_frequency)``. That imager
        refuses the keys that follow, of a round beam. ``primary_beam_model``
        selects ``airy`` (default) or ``casa_airy``; ``list_dish_diameters`` and
        ``list_blockage_diameters`` are arrays in metres,
        ``primary_beam_max_radius_1ghz`` is a radius in radians at 1 GHz, and
        ``primary_beam_ipower`` is the exponent applied to the voltage pattern
        (default 2, the power beam). A diameter that is left out is that of the
        antennas of the data
        (:func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_diameters`).
        With ``beam_models``, ``frequency_coords`` gives only the band: each channel of the
        data that is nearest to one of these frequencies is used, and the application makes
        the image channels itself. ``direction_reference`` is by default that of the phase
        centre of the data. ``n_taylor_terms`` is 1 to 4 then, and the terms are
        those of the sky without the primary beam. They describe spectra that are smooth
        over the band. The residual reaches 1e-6 of the brightest source only if the sky is
        such a polynomial. A power law with a spectral index of -0.7 over 2 to 4 GHz differs
        from two terms by 2 per cent of the flux, from three terms by 0.3 per cent and from
        four by 0.06 per cent (with ``taylor_variable="log_frequency"`` by 0.9, 0.04 and
        0.001 per cent). In the residual image about 5e-4 of the brightest source remain
        with two terms and 1e-4 with three; for an index of -2.5 it is 4e-3 to 8e-3 and
        1e-3 to 2e-3. Set ``threshold`` above this value: cleaned deeper, false components
        grow. Then about 1e-3 of the brightest source is wrong in the restored term 0 with
        three terms and indices from -1 to 1; four terms or ``"log_frequency"`` leave less.
        Spectral indices need three terms or more. They are right to 0.01 for sources above
        a third of the brightest one well inside the beam, and to some 0.01 for faint
        sources near a bright one or far from the pointing centre. An index is written only
        where Stokes I is above five times its own noise. Q and U turn with the wavelength:
        over 2 to 4 GHz three terms are right to 1 per cent of the polarized flux up to a
        rotation measure of 16 rad/m**2, four terms up to 39 rad/m**2; over one spectral
        window of 128 MHz at 3 GHz two terms are enough up to 295 rad/m**2. What the terms
        cannot describe stays in the residual image, with its sidelobes. It changes Stokes I
        only through the instrumental polarization, by about 1e-5 of the brightest source
        for 5 per cent of polarization and a rotation measure of 100 rad/m**2. The terms of
        Q and U do not measure the rotation measure: for stronger rotation image a part of
        the band, or a cube with wide channels, and use rotation measure synthesis. More
        terms need more signal: the third term has about 30 times the noise of the image.
    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
        ``weighting_scope`` is ``"local"`` (default) for a density per
        frequency channel or ``"global"`` for one density across all selected
        channels in distributed continuum imaging. Natural weighting is
        independent of this scope. With ``beam_models`` the frequency channel of a
        density is an image channel, a group of channels of the data (``beam_models``).
    continuum_mode : {"mfs", "mvc"}
        Top-level workflow selection; do not place it inside ``image_params``.
        The default is ``"mvc"``.
        ``"mfs"`` grids Taylor-weighted
        visibilities directly. Its ``SKY_MODEL`` Taylor coefficients describe
        the apparent sky, ``A_nu * I_nu``; consequently ``tt1 / tt0`` contains
        both the intrinsic source spectral index and the primary-beam spectral
        index. Wideband primary-beam correction fits the beam in the same Taylor
        basis and divides the apparent-sky polynomial by the beam polynomial
        before restoration, removing that contribution from corrected spectral
        products.
        ``"mvc"`` forms
        channel images and common-beam Taylor equations, and predicts
        ``M_nu * A_nu / Abar``. Its ``SKY_MODEL`` coefficients therefore describe
        the intrinsic spectrum under the common-beam convention, so
        ``tt1 / tt0`` excludes the primary-beam spectral index. These conventions
        match CASA's standard-gridder MT-MFS and MVC behavior. MVC images the two
        parallel hands only; ``["I", "Q", "U", "V"]`` is refused. With ``beam_models``
        the mode must be ``"mvc"``, which then images all four Stokes planes, too.
    mvc_model_update_approximation : {"channel_psf", "local_beam_moments"}, optional
        MVC approximation used to construct the Taylor residuals and PSFs.
        The default ``"local_beam_moments"`` is the least-squares-consistent
        operator used by the main MVC path.
        ``"channel_psf"`` retains the frequency-dependent channel PSFs while
        approximating the channel-to-common-beam ratio as one and is retained
        as the CASA-comparison option. On wide bands at low effective primary-
        beam response it can satisfy the Taylor-zero stopping threshold while
        silently biasing compact-source flux and spectral index.
        ``"local_beam_moments"`` retains local frequency-dependent primary-beam
        moments while approximating the channel PSFs by a common response. The
        setting is ignored by MFS.
    deconvolver : str
        Deconvolution algorithm for the model update. ``"hogbom"`` (C++,
        threaded across planes) requires one Taylor term. Use ``"mtmfs"``
        for two to four terms. ``"asp"``
        (C++, adaptive scale pixel) cleans Taylor term zero only and needs
        ``image_params["n_taylor_terms"] = 1``. In MVC its significance test
        (``asp_scale_significance``) needs a ``clean_mask`` or an automatic mask
        that leaves more pixels of the primary-beam support outside it than the
        image has outside that support: Asp takes the noise from the median
        absolute deviation of the pixels outside its mask, and MVC sets the
        residual to 0 outside the support. Without either that noise is 0, or
        after the residual-shaped components that of their sidelobes there (a
        warning is logged). ``"mtmfs"`` (C++, multi-term multi-frequency
        synthesis) cleans the Taylor terms together and needs
        ``image_params["n_taylor_terms"]`` from 2 to 4. Other values are
        refused before anything is written, without substituting another algorithm
        or Taylor order.
    primary_beam_limit : float
        Primary-beam cutoff in ``[0, 1]``. This single setting controls CLEAN
        support, MVC channel correction and spectral fitting, and final
        model-first PB-corrected restoration. Pixels below this limit are
        excluded from cleaning and blanked with NaN in the corrected product.
        This corresponds to CASA ``pblimit`` / ``pbmask``. ``None`` (default) is
        0.2, or with ``beam_models`` the value in ``cycle_control_params``, 0.05
        without one.
    instrument_polarization_basis : str
        Correlation (instrument) polarization basis the gridding is performed in:
        ``"linear"`` or ``"circular"``. The residual update grids and degrids the
        correlations of this basis and the model update deconvolves in the
        Stokes basis, in which the image is written. The Stokes planes requested
        in ``image_params["polarization_coords"]`` fix the correlations that are
        loaded and gridded: the two parallel hands give ``I, Q`` (linear) or
        ``I, V`` (circular), all four correlations give ``I, Q, U, V``. A sample
        is used only if none of its loaded correlations is flagged.
    image_data_variables_keep : list of str
        Logical image-variable keys to retain on disk (e.g. ``"sky_residual"``,
        ``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``).
        Restoration automatically retains its selected restored Taylor
        products, the derived ``"alpha"``, ``"alpha_error"``, and, when
        available, ``"beta"``, and ``"beam_fit_params_sky_restored"``, the beam
        the restore applied; with a ``restoring_beam`` also
        ``"beam_fit_params_point_spread_function"``.
        Restored and spectral products require ``restore=True``. Alpha products
        require at least two Taylor terms; beta requires at least three.
        MFS can retain the Taylor UV grids ``visibility`` and ``uv_sampling``;
        MVC cannot publish channel UV grids. Kept UV grids and normalizations
        are written and returned in the Stokes basis of the image. Unavailable
        products are rejected before input reads or graph construction.
    compressor : object, optional
        Output Zarr compressor.
    processing_set_data_group_name : str
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
    single_precision_image : bool
        If ``True`` the image-domain arrays (gridded uv grids and sky/PSF/model
        images) are single precision (``complex64`` / ``float32``) and the model
        update runs in single precision. If ``False`` they are double precision.
        The visibilities that a gridder predicts always have double precision.
    thread_info : dict, optional
        Resource description used for partition planning.
    processing_function_threads : int
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels. A distributed application resolves ``0`` (auto) once, before
        its checks, to the CPUs per Dask worker thread of the host with the
        fewest, at least 1 (1 where these are not known, as under MPI), and
        warns when a host's worker threads times the count exceed its CPUs
        (see
        :func:`~astroviper.utils.data_partitioning.resolve_processing_function_threads`).
        Node tasks and processing functions do not resolve ``0``; those that
        check the count refuse it. Given a count below 1, a C++ kernel and the
        PSF fit run one thread, and the Python FFTs pass the count to scipy.fft
        and pyfftw, whose scipy interfaces refuse ``0`` and read a negative
        ``n`` (down to ``-os.cpu_count()``) as ``os.cpu_count() + 1 + n``.
        numpy.fft takes no count: under ``"numpy"`` the Python FFTs run one
        thread.
    n_mapping_parallelism : dict, optional
        Mapping parallelism as ``{"frequency": count}``. ``count=None`` or a
        missing dictionary auto-determines the number of frequency chunks.
        With ``beam_models`` a chunk is one image channel or more. There are then
        as many chunks as the memory of the workers allows, at most one for each
        Dask thread, and a run that does not fit into a worker is refused before
        anything is written (see Notes). With a ``count`` it starts, and the
        same message is a warning.
    overwrite : bool
        Allow replacement of the output image store.
    vizualize_graph : bool
        Reserved graph-visualization switch. It is currently ignored.
    disk_chunk_sizes : dict or str, optional
        Input chunk sizes; ``"Auto"`` infers native storage chunks.
    fft_backend : str
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    io_engine : {"chunk", "xradio"}
        I/O engine of the node tasks. ``"chunk"`` reads and writes Zarr chunk
        blobs (and FITS data blocks) directly by byte offset
        (:mod:`astroviper.utils.io.chunk_io`); ``"xradio"`` reads with XRADIO's
        loaders and xarray and writes with zarr-python. A Measurement Set v2
        and CASA or FITS images are read through XRADIO by both. Default
        ``"chunk"``.
    output_image_format : {"zarr", "fits"}, optional
        Format of ``image_store``: a Zarr store, or (``io_engine="chunk"``) a
        directory with one FITS file per variable and Taylor term
        (``<VARIABLE>.tt<k>.fits``, ``PRIMARY_BEAM.fits``) with the reference
        frequency on the spectral axis and the beam fit in the ``BEAMS``
        tables. Default ``"zarr"``.
    cycle_control_params : dict
        CLEAN cycle controls. An **imaging cycle** (below simply a cycle)
        is one **residual update** (degrid the model, form residual
        visibilities, grid and inverse FFT them into the residual image)
        followed by one **model update** (deconvolve the residual image into
        the sky model). Every limit and threshold is applied independently to
        each image plane, unless ``polarization_threshold_fraction`` couples
        the polarization planes: a plane stops when it meets its own criterion.
        Cube imaging runs the cycle loop separately for every frequency channel
        (one channel per node task); continuum imaging has one controller for
        the Taylor stack after reduction across frequency partitions. **Cycle
        control** is the stop test between the residual update and the model
        update, which
        decides whether a plane gets another cycle and sets the limits of its
        next model update. It is made after every residual update, the first
        included, on the residual that update has just made, never on the
        residual a model update ends with, and the residual and restored
        images written are those of the last residual update. **Iteration
        control** is the stop test inside the model update, made by the
        deconvolver at every iteration against those limits. The CASA
        ``tclean`` equivalent is given in brackets.
        Keys:

        - ``max_iter`` [CASA ``niter``] : Maximum number of deconvolution
          iterations (flux components) per plane, summed over all cycles. A
          plane stops once it has spent this budget. ``max_iter = 0`` makes
          only the dirty image (no deconvolution). *Differs from CASA*: CASA's
          ``niter`` is one budget for the whole image; here every plane gets
          the full value, and no budget is shared or split between planes. The
          regions of an image (``psf_region_size``) also spend iterations on
          sources beside them, which are cleaned again in their own region.
        - ``max_cycles`` [CASA ``nmajor``] : Maximum number of cycles.
          ``max_cycles = N`` performs at most ``N`` model updates and
          ``N + 1`` residual updates: the first makes the dirty image, and
          every model update is followed by a residual update, whose residual
          the stop test checks; the last one's residual is written. With
          ``beam_models`` one more follows if the last change of the sky model
          was too long.
          ``max_cycles = 0`` makes only the dirty image; ``max_cycles = -1``
          removes the limit. Cube imaging counts this per frequency channel;
          continuum imaging counts it once for the reduced Taylor stack.
          ``max_cycles = "auto"`` predicts the limit of an imaging unit from
          its dirty image: every plane takes ``P0``, its peak
          residual at the start of the first cycle (the ``peak_residual``
          below), ``f``, its PSF fraction (below), and ``L``, its threshold or,
          when that is 0, its theoretical point source sensitivity, worked out
          from the imaging weights as the ``SENSITIVITY`` of
          ``point_spread_function_cube_single_field``;
          ``n = ceil(ln(P0 / L) / ln(1 / f))`` cycles (at least 1) bring the
          peak down to ``L``, and the plane's limit is ``n + 3`` against a
          threshold and ``3 * n`` against the sensitivity (``EXTRA_CYCLES``
          and ``NOISY_CYCLE_SAFETY`` of
          :mod:`~astroviper.processing_functions.imaging.utils.cycle_control_heuristics`).
          Continuum imaging with ``beam_models`` takes ``n + 3`` for both.
          With a ``polarization_threshold_fraction`` ``F`` above 0.1 a plane that
          has waited for a brighter one needs about
          ``w = ceil(ln(F / 0.1) / ln(1 / f))`` cycles more: the limits are then
          ``n + 3 + w`` and at least ``n + 1 + w``.
          The sensitivity is the thermal noise of the plane when the weights
          are absolute (``WEIGHT = 1 / sigma**2``). With unit weights, as a
          simulation without noise writes them, it is not a noise level but
          about 1 over the square root of the number of visibilities (natural
          weighting; 1e-3 for a million) in the units of the data; the limit
          grows only with ``ln(P0 / L)``, and on the same prediction ``3 * n``
          cycles bring the peak down to ``P0 * (L / P0)**3``. The imaging unit's
          ``max_cycles`` is the largest limit of its planes (at least 1; a
          plane without a pixel in the clean mask, with a peak of 0 or without
          data is left out) and then counts down like a number. Every plane
          records its limit as ``max_cycles_auto`` in the returned convergence
          record. Needs ``max_psf_fraction < 1``.
        - ``threshold`` [CASA ``threshold``] : Absolute stopping threshold, as a
          float in Jy, or a list of one float per Stokes plane in the order of
          ``polarization_coords`` (the floors of the Stokes planes of noise free
          data scale with their fluxes). The distributed application and the
          node task also take a nested list of shape (n_frequency,
          n_polarization), one row per image channel in the order of the image
          frequency coordinate; each channel gets its row. A plane stops when the
          peak of its residual inside the clean mask, as the latest residual
          update made it, falls to or below its threshold times
          ``1 + threshold_tolerance``; the threshold is
          also a hard floor on ``threshold_per_cycle``. ``0`` disables the
          absolute stop. *Differs from CASA*: floats in Jy only, no ``'1mJy'``
          strings. Continuum imaging with ``beam_models`` compares it with the
          size of all Taylor terms of a pixel, whose noise peaks are higher:
          where one image needs 5 times the noise, two, three and four terms
          need 5.4, 5.6 and 5.9 times.
        - ``threshold_tolerance`` : Relative tolerance of the threshold stop,
          a finite number ``>= 0``: a plane whose threshold is above 0 stops
          with imaging stop code 2, and gets no iterations while other planes of
          its channel go on, once the peak of its residual inside the clean mask
          is at most ``threshold * (1 + threshold_tolerance)``; the model update
          of a plane that goes on still cleans down to ``threshold_per_cycle``,
          floored at the threshold itself. Default 0.02 (``THRESHOLD_TOLERANCE`` of
          :mod:`~astroviper.processing_functions.imaging.utils.cycle_control_heuristics`).
          No CASA equivalent.
        - ``polarization_threshold_fraction`` : Lower limit of the
          ``threshold_per_cycle`` of a plane, as a fraction of the highest
          ``psf_fraction * peak_residual`` (below) of the polarization planes of
          its time and channel, a finite number in ``[0, 1]``. With ``0`` every
          plane has its own level, with ``1`` they all share the highest one. A
          wide field needs a value above 0, for example 0.5: a model update leaves
          a part of a bright source of Stokes I there, and the polarized response
          of the beam puts some of it into Q, U and V, which get false emission if
          they are cleaned below this pattern. A plane whose peak is not above the
          raised value waits until the brighter plane is cleaned further. It does
          not wait for a plane that stands still, as Stokes I can with very
          extended emission: if the highest value stays above 0.8 times its lowest
          one so far in two residual updates in a row, the fraction is halved, and
          again after each further one, down to 0.1 (a smaller one that is given
          stays as it is). When the value falls, the fraction is the given one
          again. If no plane that goes on has a peak above its
          ``threshold_per_cycle``, the fraction is 0.1 at once, and planes that are
          still not above it end above their ``threshold``, with the no progress
          stop code (4). With ``beam_models`` a plane with an empty clean mask
          counts, too, with its largest residual inside ``primary_beam_limit``: it
          is never cleaned, and its pattern stays in the other planes. Default 0,
          with ``beam_models`` 0.5
          (``POLARIZATION_THRESHOLD_FRACTION`` and ``WIDE_FIELD_CYCLE_CONTROL`` of
          :mod:`~astroviper.processing_functions.imaging.utils.cycle_control_heuristics`).
          No CASA equivalent.
        - ``threshold_sigma`` [CASA ``nsigma``] : Noise based stopping threshold
          per plane, as a multiple of the plane's robust residual rms
          (``1.4826 * MAD``). The effective threshold of a plane is
          ``max(threshold, threshold_sigma * rms)`` and it floors
          ``threshold_per_cycle`` in the same way. ``0`` disables it. Reserved:
          accepted but not yet implemented.
        - ``primary_beam_limit`` [CASA ``pblimit`` / ``pbmask``] : Primary beam
          mask cutoff, in ``[0, 1]``. Pixels where the primary beam is below
          it are excluded from cleaning. The primary beam is 1 at the best place
          of the field, also when this place is outside of the image. With
          ``beam_models`` it is 1 at the best place in the image or directly beside
          it. A masking cutoff, distinct from ``threshold``. Cube
          imaging reads this key (default 0). With ``beam_models`` the default is
          0.05 and less than 0.005 is refused: where the beams are weaker, the
          errors and the noise of the image make false sources, which grow in every
          cycle. The noise of an image, in the record and in the statistics, is then
          that of the pixels above this limit.
          A gridder that applies a beam needs at least 0.006. Strong sources
          in the sidelobes of the beam need a lower limit than 0.05: a source that
          is not cleaned leaves its sidelobes in the whole image. A gridder with a
          round beam does not see sources beyond the first minimum of the beams:
          they must be subtracted from the data before the imaging
          (``sky_components``). Continuum imaging instead takes
          the top-level ``primary_beam_limit`` (default 0.2) and injects it into
          cycle control so cleaning and PB correction use one cutoff.
        - ``gain`` [CASA ``gain``] : CLEAN loop gain, the fraction of the
          selected peak flux subtracted from the residual image at each
          deconvolution iteration (``0 < gain <= 1``).
        - ``psf_sidelobe_factor`` [CASA ``cyclefactor``] : Multiplier applied to
          the measured peak PSF sidelobe level (``max_psf_sidelobe``) when
          setting how deep one model update cleans (see
          ``threshold_per_cycle``). Larger values trigger the next residual
          update sooner; smaller values clean deeper before each residual
          update. With ``beam_models`` take about 2. Every source has its own
          point spread function there, and a model update that cleans below the
          difference adds false components, which can stay in the model although
          the residual becomes small: with 0.5 they had 10 % of the brightest
          source in a test without noise. The regions of an image
          (``psf_region_size``) leave a smaller difference, but 2 gives a better
          model there as well, and with 726 instead of 100,000 iterations in a
          test with point sources.
        - ``max_iter_per_cycle`` [CASA ``cycleniter``] : Maximum number of
          deconvolution iterations a plane may run in one cycle's model update
          before the next residual update is triggered. ``max_iter_per_cycle =
          -1`` lets the adaptive ``threshold_per_cycle`` govern the depth
          instead; otherwise the count is clamped to never exceed the plane's
          remaining ``max_iter``. The regions of an image (``psf_region_size``)
          share it: none gets more than an equal part of what is left for them,
          but at least 100. With ``refinement_fraction`` up to half of them go
          to the sources that are known. A small limit, as 100 for a field with
          20 sources, takes its gain away: take a larger one or ``-1``.
        - ``min_psf_fraction`` [CASA ``minpsffraction``] : Lower clamp on the PSF
          fraction defined below. Raising it limits how deep a single model
          update cleans. With ``beam_models`` it can be left out, the default is
          0.5: where the sidelobes of the point spread function are low,
          ``psf_sidelobe_factor`` alone lets an update clean below the
          differences between the sources. In tests without noise updates down
          to a quarter of the peak left errors of up to 4e-5 of the brightest
          source in the restored image, with a residual of 1e-7. Take 0.8 if
          only a part of the baselines sees a source, because it is near the
          end of the beams or between the ends of two kinds of antennas: it has
          the point spread function of these baselines alone.
        - ``max_psf_fraction`` [CASA ``maxpsffraction``] : Upper clamp on the
          same PSF fraction; it guarantees a minimum amount of cleaning per
          model update even when the PSF sidelobe level is high.
        - ``refinement_fraction`` : Lower level of a model update for the point
          sources that the sky model has already, as a fraction of the peak
          residual, above 0 and at most 1. A model update first cleans the
          pixels with a component where the residual still looks like a point
          source at the centre of the pixel down to this level. Then it looks
          for new sources down to ``threshold_per_cycle``, in small steps, and
          cleans the point sources that it knows by then after each of them.
          Below that level the sidelobes of the other sources move the peak of a
          faint source, and a component beside it would stay in the model.
          Everything else is cleaned down to ``threshold_per_cycle`` only.
          An update of Taylor terms with ``beam_models`` first moves the components
          around a point source to its pixel. In
          tests without noise on 104 fields with 20 sources at the centres of
          pixels all but one were ready after 13 to 30 cycles. With one level 97
          were not ready after 40. A source between the pixels that is not in
          the list of ``max_point_sources`` needs components at several of them,
          and keeps an error. In four mosaics with such sources and noise the
          largest error was 0.4 to 1 times that with one level, and the rms
          error away from the sources 0.3 to 1.2 times.
          A channel whose fit gets worse goes on without this level, from the
          best sky model that it had (``beam_models``).
          ``None`` cleans everything down to ``threshold_per_cycle``. It can be
          better for sources in neighbouring pixels, for sources wider than the
          clean beam, for a mask as narrow as a source, for thin uv coverage
          (few antennas in a short observation), and for a ``threshold`` below
          three times the noise, because two levels clean noise about 8 times
          faster. A small ``max_iter_per_cycle`` takes the gain away.
          Hogbom deconvolvers of cube imaging only. Default ``None``. With
          ``beam_models`` it is 0.1, if every ``threshold`` is above 0. No CASA
          equivalent.
        - ``max_point_sources`` : Length of the list of point sources in the sky
          model of each channel, for sources between the pixels. On pixels such
          a source needs many components of both signs, and its restored image
          keeps errors of some tenths of a per cent of its flux. So each model
          update first fits the flux and the place of all listed sources
          together to the residual image, the place to Stokes I, and looks for
          new ones: peaks of Stokes I above ``threshold_per_cycle`` that look
          like a point source, and components on the pixels that stand alone.
          The deconvolver then cleans what is left: extended emission, and the
          point sources for which a full list has no place. In four tests with
          40 sources and noise 9 or 10 cycles were enough, with errors at the
          noise, and without the list 20 left errors 12 to 16 times as large.
          Two sources closer than 0.8 widths of the clean beam can stay partly
          on the pixels, with larger errors. Strong sources outside of the
          image belong in ``sky_components``. The image store has the list as
          ``POINT_SOURCE_FLUX`` and ``POINT_SOURCE_RA_DEC``: the flux densities
          of the sky itself, and the places. ``SKY_MODEL`` does not hold these
          sources, the restored images do. A listed flux density is what was
          subtracted from the data. It is 0 in Q, U or V if nothing above the
          level of this plane was there. To measure a source, read the restored
          image at its place, which also has what the residual image has there.
          Needs ``beam_models``, Stokes I, one image time and
          ``output_image_format="zarr"``. 0 for no list. Default 0, with
          ``beam_models`` 100 where a list is possible. Cube imaging only. No
          CASA equivalent.
        - ``max_iter_divergence`` : Divergence test of the model update.
          Number of consecutive deconvolution iterations the RMS of
          a plane's residual, taken over the clean mask, may be above
          ``(1 + gain / 10)`` times the lowest RMS it has reached in the model
          update before that model update is stopped as diverged. For Hogbom
          a peak above ``(1 + gain)`` times the peak at the start of the
          model update stops it at once. Asp, whose least-squares components
          can raise the peak of a healthy residual, has no peak limit and
          allows ``(1 + gain)`` times the lowest RMS instead. An infinite peak
          always stops the model update. The next residual update then
          recomputes the true residual, the stop test is made on it, and the
          cycles go on (see ``max_cycles_divergence``). In an image with regions
          (``psf_region_size``) the test is made for each of them, a region that
          diverges keeps only the components up to its lowest RMS, and the
          others are cleaned as before. Default 1, the first such iteration, and
          10 with ``beam_models``: in the small mask around one strong source
          between pixels the RMS can rise in the first iteration although the
          clean converges. With 10 a model update can spend more iterations on
          the sidelobes of sources that the clean mask misses; a smaller value,
          2 or 3, stops it earlier. ``-1`` disables the two limits.
        - ``max_cycles_divergence`` : Divergence stop of the cycle control. A
          plane whose last ``max_cycles_divergence`` model updates all ended
          diverged (see ``max_iter_divergence``) gets no more iterations and
          is stopped with imaging stop code 5 by the stop test after the next
          residual update (unless a stop that takes precedence applies there:
          an empty mask, ``max_iter`` spent, the threshold or the entropy
          stop, codes 7, 1, 2 and 10), while the other planes of its channel
          carry on. In an image with regions (``psf_region_size``) one region can
          diverge while the others are cleaned: there a model update counts only
          if the largest residual of the plane, inside its clean mask, did not
          get smaller. Default ``-1``, off.
        - ``entropy_stop`` : If ``True``, a plane stops once the entropy of
          its residual has passed its maximum. The entropy (Homan, Roth and
          Pushkarev 2024, AJ 167, 11) measures how much the residual looks
          like noise everywhere. It rises while the clean removes emission
          and falls once the clean fits noise. It is worked out after every
          residual update, and the plane stops when it is lower than in an
          earlier cycle. The fall is noticed one model update after the
          maximum and the model of that model update is kept, so a small
          ``max_iter_per_cycle`` makes the stop sharper. Default ``False``.
          No CASA equivalent.
        - ``entropy_max_snr`` : The entropy of a plane is followed once the
          peak of its residual inside the clean mask is at most this many
          times the RMS of the residual. Above it the residual is dominated
          by the pattern of the point spread function. Default 6.
        - ``entropy_spatial_bins`` : Number of spatial bins along each of the
          two image axes used for the entropy. Default 7.
        - ``entropy_flux_bins`` : Number of flux bins per unit of RMS used for
          the entropy. Default 10.
        - ``record_iteration_history`` : If ``True``, every model update
          records, for every plane and every component it subtracts, the
          signed peak of the residual inside the clean mask before the
          component (the peak the threshold test sees; for MT-MFS that of
          Taylor term zero, and for a residual-shaped component of Asp with
          ``asp_residual_component_positive_only`` the largest
          positive residual), the RMS of that residual inside the clean mask
          after it, the model flux after it, and the component: its pixel
          along ``l`` and ``m``, its scale in pixels (0 for a point, -1 for an
          Asp residual-shaped component) and its flux, to follow the
          deconvolution in detail. The returned convergence record holds them
          as ``iteration_peak_residual``, ``iteration_residual_rms``,
          ``iteration_model_flux``, ``iteration_component_l``,
          ``iteration_component_m``, ``iteration_component_scale`` and
          ``iteration_component_flux``: per plane one array per cycle, with one
          value per component of that cycle's model update (empty for a cycle
          without one), so the record grows by seven float64 values per
          component. Asp counts in ``iter_done`` the iteration that ends a
          model update on one of its tests, which subtracts nothing. A
          debugging and tuning tool for every deconvolver: the images are the
          same to the bit with and without it, and the RMS comes from the sum
          of squares the peak search makes anyway, so it costs no extra pass
          over the image per component. Default ``False``. No CASA equivalent.
        - ``psf_region_size`` : For a mosaic, and for continuum imaging with
          ``beam_models``, in rad. Each source of such an image has its own point
          spread function (PSF): other pointings see each source of a mosaic, and
          the beam of each channel gives the channels other weights at each place.
          The image is divided into squares with at most this side, rounded to
          pixels, and the PSF of a square is the image of a point source in
          it. A model update cleans the squares one after the other, down to one
          ``threshold_per_cycle`` with the largest sidelobe of all these PSFs.
          Smaller squares need fewer cycles for extended emission, but more
          time for the PSFs. A PSF is three squares wide, so that all take
          about the memory of nine image planes. If the whole PSFs, twice as
          long as the image, have at most 2**23 pixels (32 MB) in a channel,
          they are not cut. In a continuum image
          a region has a PSF for each order. Only one region is kept in
          memory at a time. Without this key it is half the width
          (FWHM) of the beam at the highest frequency of the image, and none for
          ``continuum_wide_field_setup``. ``None``: one PSF for the whole
          image, which ``clean_box`` and ``record_iteration_history`` need. For
          a continuum image it is that of a source at the centre. In tests with
          20 sources without noise this left up to 4e-5 of the brightest source
          in the residual after 16 cycles, and false components in the model.
          With the squares it was less than 2e-7. This needs low sidelobes
          beyond three squares, where the PSFs of the squares of a larger image
          end: with few channels and integrations a warning tells that they are
          high. No CASA equivalent.
        - ``exact_psf_subtraction`` : If ``True``, a Hogbom model update
          subtracts the PSF of every component it finds from the whole residual
          image, with a PSF of twice the image size made once per channel from
          the same imaging weights, cell size and gridding kernel. With
          ``False`` it subtracts the image-sized PSF, which reaches about
          ``n/2`` pixels either side of the component along each axis
          (``n`` the image size in pixels), so farther pixels keep the
          sidelobes of the flux cleaned until the next residual update. The
          beam fit, ``max_psf_sidelobe`` and the PSF written use the
          image-sized PSF either way. Costs a second PSF per channel (four
          times the pixels, kept through the channel's cycles) and a
          subtraction over the whole image at every iteration. Hogbom
          deconvolvers of cube imaging only: ``deconvolver="asp"``, continuum
          imaging and a mosaic raise ``ValueError``. Default ``False``. No CASA
          equivalent.
        - ``asp_stop_after_hogbom_run`` : If ``True``, an Asp model update ends
          after each of its Hogbom runs (51 or 510 point components) unless
          the RMS of the residual has fallen, by less than a factor 1.5, since
          the model update started, as in CASA and LibRA. Their residual drifts
          from the true one during a model update; the Asp residual of
          AstroVIPER is the exact one, so with ``False`` the model update goes
          on to its ``threshold_per_cycle``, its iteration limit or the
          divergence test, which takes fewer imaging cycles. Asp only.
          Default ``False``.
        - ``asp_residual_components`` : If ``True``, each Asp model update
          starts with components shaped by the residual (Ma, Zhang & Zhang
          2026, A&A 713, A164) down to ``threshold_per_cycle``, and the Asp
          iterations go on from there. They remove the ring residuals Asp
          leaves on resolved emission in far fewer iterations, and take no
          residual below ``threshold_per_cycle``. Further keys
          (``asp_residual_component_*``) are described in
          :func:`~astroviper.processing_functions.imaging.model_update.deconvolve.asp_clean`.
          Take ``False`` for point sources in a mask of a few pixels: these
          components spread a point over the mask, and some of its sidelobes
          stay. In a test their largest residual was 3e-3 of the brightest
          source, and 1e-6 with ``False``.
          Asp only. Default ``True``. No CASA equivalent.
        - ``asp_residual_component_positive_only`` : If ``True``, the components
          shaped by the residual are only for positive residual. With ``None``
          this is so for Stokes I, and the other planes get both signs: a plane
          that can be negative gets a false flux on the scales that no baseline
          measures if these wide components have only one sign. Asp only.
          Default ``True``, with ``beam_models`` ``None``. No CASA equivalent.
        - ``asp_min_mask_coverage`` : The least share of the flux of a wide
          component that must lie on the clean mask, at least 0 and below 1.
          With 0.995 no component is wider than about a third of the mask, and a
          part of the broad emission stays in the residual. A low value lets
          components put flux beside the mask. Asp only. Default 0.995, with
          ``beam_models`` 0.7. No CASA equivalent.
        - ``asp_scale_significance`` : If ``True``, Asp measures the noise of
          the residual smoothed with each of its initial scales and, once the
          peak is below ``threshold_per_cycle``, goes on cleaning the most
          significant smoothed residual while it is as significant as the
          threshold is at the smallest scale. The noise is measured on the
          pixels outside the clean mask, without the outermost row and column
          of the image, sampling one in every ``max(1, npix // 400000)`` of
          the ``npix`` pixels of the image (one in 2 at 1024 x 1024, one in 10
          at 2048 x 2048). With fewer than 100 sampled pixels (a clean mask
          that covers the image, for example), or a noise of 0 there (a
          residual that is mostly 0 outside the mask), nothing is cleaned
          below ``threshold_per_cycle``. In the model updates that go down to
          ``threshold``, the noise of a scale is at most the one that follows
          from the noise of the residual and the point spread function, because
          the negative bowl around broad emission makes the measured one too
          large. A scale that is too wide for the shortest baselines is not
          used. Every component must lower the chi squared of the visibilities:
          one of the fit that would raise it, or hardly lower it, is replaced by
          one with the width of the tested scale and the amplitude that lowers
          the chi squared most. Asp only. Default ``True``. No CASA equivalent.

        A plane whose model updates do no iteration any more (two in a row)
        is stopped with the no progress stop code at the next stop test, so
        an all-zero plane cannot keep its channel cycling. With a
        ``polarization_threshold_fraction`` above 0, model updates that subtract
        nothing from a plane count instead, but not while it waits: its peak is
        not above its ``threshold_per_cycle``, and a brighter polarization plane
        is still cleaned or the fraction can still get smaller. With
        ``beam_models`` those that leave the sky model of a plane as it was
        count, too, for example with components smaller than the rounding of its
        pixels. The polarization planes of a time and channel that still go on
        are all stopped at once, before another model update, when none of them
        has a peak above its ``threshold_per_cycle`` with the lowest fraction,
        0.1 or a smaller one that is given.

        Derived per plane before each model update (not set by the caller):
        ``psf_fraction = clamp(max_psf_sidelobe * psf_sidelobe_factor,
        min_psf_fraction, max_psf_fraction)`` is the fraction of the current
        peak residual down to which one model update cleans, and
        ``threshold_per_cycle = max(psf_fraction * peak_residual, threshold)``,
        raised where ``polarization_threshold_fraction`` asks for more, is the
        stopping threshold of that model update, where
        ``peak_residual`` is the plane's peak residual inside the clean mask
        after the residual update of the same cycle (the peak of the stop
        test); ``refinement_threshold_per_cycle`` is the same level with
        ``refinement_fraction`` in place of ``psf_fraction``, if this is lower;
        and
        ``max_iter_per_cycle_updated = min(max_iter_per_cycle,
        max_iter_remaining)`` is the iteration limit of that model update (0
        for a plane the entropy or divergence stop has ended), where
        ``max_iter_remaining`` is what is left of ``max_iter``.
    gridder : str, optional
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default) only while ``|w| (1 - n)``, the phase
        error in turns, is small over the image (``w`` in wavelengths,
        ``n = sqrt(1 - l**2 - m**2)``), ``"w_projection"`` otherwise, and
        ``"direct_fourier_transform"`` as the exact reference for small images.
        ``"anti_alias"`` is convolutional gridding with the anti-aliasing kernel
        of ``gridding_kernel_params`` (by default the ``least_misfit`` kernel of
        support 9, oversampling 300 and linear lookup), without a w term.
        ``"w_projection"`` convolves with that kernel along ``w`` too, onto
        layers of constant ``w``, and agrees with ``"direct_fourier_transform"``
        to the error of the kernel: about 1e-5 of a source with the default
        kernel, 5e-7 with an ``exponential_semicircle`` of support 13 and
        oversampling 10000 (both at ``fft_padding`` 1.2), but 1e-2 with CASA's
        kernel, also at the phase centre. Every sample is gridded onto as many
        layers as the support of the kernel. There is one FFT of the padded image
        for each layer, image plane and measurement set, so a continuum image of
        16 spectral windows takes 16 times the FFTs of one. The layers are about
        ``max(fft_padding, 1.2) (w_max - w_min) max(1 - n)`` plus the support of
        the kernel. ``"direct_fourier_transform"`` replaces the gridding and the FFTs
        by the exact direct Fourier transform over the unpadded image: with the
        phase ``2 pi (u l + v m + w (n - 1))``, the model visibilities are
        ``sum M exp(+i phase) / n`` over the model pixels and the image is
        ``n sum W V exp(-i phase) / sum W`` over the samples, so that a source of
        flux density ``S`` has the value ``n S``. It uses no kernel and no
        ``fft_padding``. Its cost is proportional to the samples times the image
        pixels (30 to 40 s per residual update of 451,500 samples, four
        correlations and 160 x 160 pixels on one core), so give it several
        ``processing_function_threads``; its results do not depend on their
        number. Its ``VISIBILITY_NORMALIZATION`` and ``UV_SAMPLING_NORMALIZATION``
        hold the sum of the imaging weights, those of the other gridders that sum
        times the kernel's stencil sums.
        Two more gridders need ``beam_models``. ``"aw_projection"`` gives each
        visibility the beam of its two antennas while it grids it, with the ``w``
        term, and ``"a_projection"`` does it without the ``w`` term, for short
        baselines. They image the data of many pointings together: the beam is the
        weight of a pointing in the image, and the weight matrix takes it out again.
        With their default, a round beam, the image ends at the first minimum of the
        beams. A strong source beyond it cannot be cleaned, and its pattern stays in
        the image: give it in ``sky_components``, or image a single field with
        ``"w_projection"`` and a low ``primary_beam_limit``. Their normalization is
        the sum of the imaging weights.
    restoration_output : {"apparent", "primary_beam_corrected", "both"}, default "primary_beam_corrected"
        Restored products to compute: ``"apparent"``, ``"primary_beam_corrected"``,
        or ``"both"``. Cube outputs are ``SKY_RESTORED`` and
        ``SKY_RESTORED_PRIMARY_BEAM_CORRECTED``; continuum outputs are
        ``SKY_RESTORED_FLAT_NOISE`` and ``SKY_RESTORED_FLAT_SKY``.
        Cube corrects the model and residual by the channel power primary beam
        before convolution. MFS divides their Taylor polynomials; MVC divides
        by its common power primary beam. Corrected pixels below
        ``primary_beam_limit`` are blanked with NaN. Imaging workflows use this
        selector only when ``restore=True``.
    restoring_beam : list of float or None, optional
        ``None`` restores each plane with its own PSF fit [CASA ``tclean``
        ``restoringbeam=''``]. ``[major, minor, pa]`` (FWHM and position angle
        in radians, as ``BEAM_FIT_PARAMS``; ``major >= minor > 0``,
        ``|pa| <= pi``) restores every plane to that beam as ``tclean`` does
        since CASA 5.6 (CAS-12148): the model is convolved with the unit-peak
        target beam, and the residual with the Gaussian that takes the plane's
        PSF beam to the target, times the ratio of the beam areas, so it is in
        Jy per target beam. ``SKY_RESIDUAL`` is unchanged. A plane whose PSF
        beam the target does not contain, or that has no PSF fit, keeps its
        residual unconvolved and unscaled, as ``tclean`` does, and is named in a
        warning. The continuum imager refuses a target that does not contain its
        PSF beam, and any target when its PSF fit failed, right after that fit
        in its first imaging cycle: the residual update has run, but no model
        update. With primary-beam correction a restore cutoff below 1e-3 is
        refused (``primary_beam_limit``; in cube imaging that of
        ``cycle_control_params``, where 0 restores at 0.2): in the transform to
        the target, the float32 rounding of the residual divided by the primary
        beam, large near its nulls, would spread over the corrected image. The
        beam is recorded as ``BEAM_FIT_PARAMS_SKY_RESTORED``. For
        ``tclean``'s ``restoringbeam='common'``, see
        :func:`~astroviper.processing_functions.image_analysis.common_beam.common_beam`.
        With ``beam_models`` a target that does not contain the PSF beam is refused
        after the setup, before the first residual update.
        The convolution of the residual lowers a source in the high image channels,
        whose PSFs are small, more than in the low ones. The Taylor terms of the
        residual allow for it, so a point source has its spectral index there too.
        Extended emission does not: in the residual it has the resolution of each
        channel, also without a ``restoring_beam``, and its index is too steep. The
        beam should be small against the primary beam: at half power the index of a
        point source in the residual was wrong by 0.01 for a fifteenth of the
        primary beam, and by 0.1 for a fifth.

    gridding_kernel_params : dict, optional
        The gridding convolution kernel the gridder and degridder use:
        ``type`` (``"prolate_spheroidal_casa"``, Schwab's rational
        approximation of the ``m = 6``, ``alpha = 1`` function with its
        analytic correction, the kernel CASA uses; ``"prolate_spheroidal"``,
        the generalised prolate spheroidal function of Schwab 1984 with its
        bandwidth and weight exponent chosen for the image region the
        ``fft_padding`` keeps; ``"exponential_semicircle"``, the modified
        exponential of a semicircle of Barnett et al. 2019 and Arras et al.
        2021 shaped for that region; or
        ``"least_misfit"``, the table that minimises the map error over that
        region for the lookup used, after Ye et al. 2020), ``support`` (the
        odd number of grid points the kernel spans along one axis; 7 for the
        ``prolate_spheroidal_casa`` kernel, any odd number from 3 for the others),
        ``oversampling`` (samples of the kernel table per uv cell) and
        ``interpolation`` (how the gridders read the table at a stencil
        point: ``"nearest"`` takes the nearest sample, so the lookup error,
        and with it the floor the imaging cycle converges to, falls as 1 over
        the oversampling; ``"linear"`` interpolates the two neighbouring
        samples and the error falls as 1 over its square). Missing keys take
        the defaults ``{"type": "least_misfit", "support": 9,
        "oversampling": 300, "interpolation": "linear"}``, the kernel RADPS
        Memo 13a selects for kernel errors of at most 0.1 sigma at a dynamic
        range of 1e4 (its table for ``fft_padding`` 1.2 ships with the
        package, other paddings solve it at run time); ``None`` is all
        defaults. With the type ``"prolate_spheroidal_casa"`` missing keys
        take CASA's values instead, so that type alone is CASA's kernel and
        sampling, ``{"type": "prolate_spheroidal_casa", "support": 7,
        "oversampling": 100, "interpolation": "nearest"}``, with Schwab's
        analytic correction. A ``prolate_spheroidal``,
        ``exponential_semicircle`` or ``least_misfit`` kernel whose image
        plane correction falls below 1e-6 of its centre value at the edge of
        the image kept (a support too large for the ``fft_padding``, e.g. 17
        at 1.05) is refused. ``"w_projection"`` divides by the corrections of
        three axes and refuses narrower kernels, e.g. a support of 13 at 1.05.
        The kernel of the
        former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,
        not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``
        uses no kernel: ``gridding_kernel_params`` must then be ``None``.
        For ``"aw_projection"`` and ``"a_projection"`` this is the kernel of the point
        spread function only. They have other keys for the images of the sky.
        ``mueller_selection`` is the beam that they give to the data: ``None``
        (default) for one round beam for all antennas and correlations, or a list of
        elements of the Mueller matrix, 0 to 15, for the Jones matrices of the beam
        models. The round beam is the right choice for most images: the weight matrix
        and the prediction of the sky model have the Jones matrices in any case, so
        the sky is the same. With Jones matrices in the gridder an image of the VLASS
        takes 5 to 7 times as long, and their table needs up to 0.07 GB for each
        channel and pair of beam models. Where the image reaches the end of beams that
        turn on the sky, they need a ``min_psf_fraction`` of 0.33 or more (the default
        with beam models is 0.5). Dishes of two sizes need them if a
        ``primary_beam_limit`` below 0.05 lets in sources near the first null of the
        large dishes: with the round beam the cycles stop there, with a few 1e-3 of the
        brightest source left. All 16 elements always work. A part of them needs
        circular receptors, the elements 0, 5, 10 and 15 (0 and 15 for two
        correlations), and with an element ``(ab, cd)`` also ``(ba, dc)``.
        ``n_w_layers``, for ``"aw_projection"`` only, is the number of w layers. It
        changes the time and the memory, not the result, and ``None`` (default)
        chooses it from the data.
    clean_mask : str or None, optional
        Two-dimensional CLEAN mask of shape ``image_params["image_size"]``:
        the path of a NumPy ``.npy`` file for the distributed applications and
        the bool plane loaded from it
        (:func:`~astroviper.distributed_applications.imaging.driver_steps.load_clean_mask`, finite values
        greater than 0.5) for the layers below. It selects the pixels of every
        residual plane that the model update cleans: in cube imaging in place
        of the primary-beam mask of ``primary_beam_limit``, in continuum
        imaging within it. With ``beam_models`` its pixels where
        ``PRIMARY_BEAM`` is below 0.005 are not cleaned, and a warning tells their
        number. Asp measures the noise of its significance test
        (``asp_scale_significance``) outside the pixels it cleans. Without
        ``auto_mask_params``, ``None`` keeps the primary-beam mask.
    auto_mask_params : dict or None, optional
        Automatic CLEAN mask (CASA ``usemask='auto-multithresh'``, Kepley et
        al. 2020, PASP 132, 024505). ``None`` makes no automatic mask; a dict,
        empty for the defaults, updates the mask of every plane from its
        residual after every residual update, before the stop test. It is
        refused together with ``clean_mask``. A mask never loses pixels and
        holds none outside ``primary_beam_limit``; a plane with an empty mask
        stops with stop code 7. With a ``polarization_threshold_fraction`` above
        0 a polarization plane without a sky model gets a new mask after every
        residual update, also when it had none: the beams bring emission of the
        brighter planes into its residual, which goes when they are cleaned.
        A plane whose last two model updates did no
        iteration gets stop code 4 when its mask grows onto pixels above the
        threshold, and is cleaned again only if another plane keeps the imaging
        cycles going. Continuum imaging makes the mask from Taylor term zero
        and applies it to every term. With ``beam_models`` it makes a mask of
        each term in Q, U and V, whose mean over the band can be 0, and takes
        them together. In I a source whose mean over the band is 0 is never in
        the mask: give a ``clean_mask`` for it.
        *Differs from CASA*: the clean beam and
        the largest PSF sidelobe are those of each plane, not of the whole
        cube; a plane stops updating on its own, from its own
        ``threshold_per_cycle``, not with its channel or the peak of the cube;
        ``max_iter = 0`` makes a mask, ``niter=0`` none; and the mask written
        includes the update after the last model update.
        Keys, with the default and the CASA name in brackets:

        - ``sidelobe_threshold`` (3.0) [``sidelobethreshold``] : The mask starts
          from the pixels above this times the largest PSF sidelobe times the
          peak residual (the sidelobe level) or, when larger,
          ``noise_threshold`` times the noise. This is the sidelobe of the PSF of
          the image, also with regions (``psf_region_size``). ``None``
          is the default of the applications with ``beam_models``, and
          possible only there. The sidelobe level is then 2 times the largest
          sidelobe times the peak, because a model update does not look for new
          sources deeper (``psf_sidelobe_factor``), but at most
          exp(-2 ``min_beam_fraction``) of the peak: pruning never removes the
          strongest unresolved source. The peak is then that of the signs which
          the mask takes. In I it is the largest positive value, so the negative
          bowl that missing short baselines leave around extended emission keeps
          nothing out of the mask. A snapshot of an array can have sidelobes of
          0.25 and more, for which 3.0 leaves out all unresolved sources.
        - ``noise_threshold`` (5.0) [``noisethreshold``] : The noise is
          1.4826 times the median absolute deviation; every threshold is
          relative to the median of the noise sample. A large image has more
          peaks of the noise: in 600,000 beams about 150 are above 4.0 times
          the noise and 3 above 5.0. Use 5.0 or more for a mosaic.
        - ``low_noise_threshold`` (1.5) [``lownoisethreshold``] : The mask grows
          through the pixels above this times the noise or, when larger, the
          sidelobe level.
        - ``negative_threshold`` (0.0) [``negativethreshold``] : Above 0, the
          mask takes the pixels below minus this times the noise or, when
          lower, minus the sidelobe level, and smooths them. With ``None``, the
          default of the applications with ``beam_models``, it takes none
          in I. In Q, U and V, whose sources have both signs, it treats the
          negative features as the positive ones: the same thresholds, pruning,
          smoothing and growth.
        - ``smooth_factor`` (1.0) [``smoothfactor``] : Every part of the mask is
          smoothed with the clean beam scaled by this.
        - ``min_beam_fraction`` (0.3) [``minbeamfrac``] : Positive regions
          smaller than this fraction of the clean beam area are removed before
          smoothing; 0 keeps them. An unresolved source is removed whatever its
          signal to noise when a ``sidelobe_threshold`` times the largest PSF
          sidelobe is above exp(-``min_beam_fraction``), and a warning is logged.
        - ``cut_threshold`` (0.01) [``cutthreshold``] : A smoothed mask is cut
          at this fraction of its peak, in (0, 1).
        - ``grow_iterations`` (75) [``growiterations``] : Largest number of
          binary dilation steps in one update, before smoothing; 0 does not
          grow it.
        - ``grow_prune`` (``True``) [``dogrowprune``] : Remove small regions
          from the grown mask too.
        - ``min_percent_change`` (-1.0) [``minpercentchange``] : At or above 0,
          a plane whose threshold is set by the noise stops updating its mask
          once the ``threshold_per_cycle`` of its model update is the absolute
          ``threshold`` and the mask then did not change or changed by less
          than this percentage. Whatever the value, such a plane stops updating
          when its mask is empty.
        - ``fast_noise`` (``True``) [``fastnoise``] : Measure the noise on every
          pixel inside ``primary_beam_limit``. ``False`` measures it outside the
          mask or, without a mask, on the pixels Chauvenet's criterion leaves.
    image_sharding : dict, optional
        Reserved for a future node-task finalization path. Continuum imaging
        currently raises ``NotImplementedError`` when this is supplied rather
        than silently discarding the requested layout at finalization.
    image_chunking : dict, optional
        Reserved for a future node-task finalization path. Continuum imaging
        currently raises ``NotImplementedError`` when this is supplied rather
        than silently discarding the requested layout at finalization.
    weight_memory_mode : {"in_memory", "in_place"}, optional
        Storage policy for calculated continuum imaging weights.
        ``"in_memory"``
        returns task-local weights to the driver and embeds them in subsequent
        graphs. ``"in_place"`` writes each task's weights into a temporary group
        in the output image store and reloads only the required partition during
        each imaging cycle. It is the default because it bounds scheduler and
        worker memory without modifying the input Processing Set. The temporary
        group is removed when the run ends, also after an error. A completed cache
        is copied into the input only when ``write_imaging_weights_to_ps=True``.
        This option remains separate from ``memory_mode`` for now; the policies
        may be unified later.

    visibility_memory_mode : {"in_memory", "in_place", "recompute"}, optional
        Continuum residual-update storage policy for observed visibility grids.
        ``"in_memory"`` retains the first-cycle grid in driver memory, while
        ``"in_place"`` stores it temporarily in the image Zarr store. Later
        cycles grid only the predicted-model contribution and subtract it from
        the cached observed grid. ``"recompute"`` instead reloads the original
        observed visibilities and grids their visibility-domain residual every
        cycle. MFS caches the globally reduced Taylor UV grid; MVC caches each
        map task's exclusively owned frequency-resolved UV planes.

    wideband_primary_beam_memory_mode : {"in_memory", "in_place", "recompute"}, optional
        MVC-only storage policy for the frequency-dependent primary beam.
        ``"in_place"`` stores it temporarily in the image Zarr store and reads
        only task-local channels. The default ``"recompute"`` regenerates the
        analytic beam inside every later map, and ``"in_memory"`` retains it at
        the driver but passes each map only its local beam. The setting is ignored
        for MFS.

    cycle_acceleration : {"none", "conjugate_gradient", "nesterov_momentum"}, optional
        How each model update's increment ``z`` enters the model (Müller, Hsieh
        and Bhatnagar 2026, A&A 706, A77). ``"none"`` adds ``z`` unchanged.
        ``"conjugate_gradient"`` adds a step along a search direction ``p``
        that is conjugate to the previous one, with a step length fitted per
        (time, polarization) plane; ``p`` restarts from ``z`` when the
        conjugacy coefficient or its denominator is not positive, or when
        ``<r, p>`` or ``<p, B p>`` is not positive (``r`` the residual, ``B``
        the deconvolver's PSF model). ``"nesterov_momentum"``
        adds ``z + mu_j v``, with the momentum ``v = mu_j v_previous + z``, so
        that the next residual update is made at an extrapolated model. The
        coefficient ramps up as ``mu_j = min(mu, (j - 1) / (j + 2))``, with
        ``mu`` the ``momentum_coefficient`` and ``j`` the imaging cycles since
        the plane's last start or restart, so the first step after a start or
        restart is the plain ``z``; the paper keeps ``mu`` constant (Alg. 6).
        ``v`` restarts when ``<r, mu_j v + z>`` is not positive (gradient
        restart) or when the residual norm has grown after a step with
        ``mu_j > 0``, and a plane whose residual norm grows a second time after
        such a step continues with plain increments, with a logged warning.
        All these sums run over the Taylor terms and pixels of a plane. As
        ``v`` is updated with the current ``mu_j``, the first increment enters
        the second step with the weight ``mu_2**2 = 1/16``. With deep MT-MFS
        model updates on simulated data (``max_iter_per_cycle=-1``,
        ``psf_sidelobe_factor=0.25``, ``min_psf_fraction=0.01``, ``threshold``
        1 mJy, ``max_iter`` 100000), momentum reached the ``threshold`` in 5
        imaging cycles and ``"none"`` in 7, while ``max_iter`` ran out at a
        residual peak of 0.87 Jy with a constant ``mu = 0.5`` and of 50 mJy
        with the look-ahead update ``v = mu_(j-1) v_previous + z``. There the
        second step raised the residual peak from 43 to 44 mJy (``"none"``:
        16 mJy), the gradient restart fired in the third model update, and the
        later steps were plain: the ``threshold`` was reached because of that
        one restart, not because of the ramp itself. In 16 of 19 simulated
        runs with ``max_iter_per_cycle=-1``, momentum with ``mu_j > 0`` acted
        in the second model update only. Under both options a plane takes the
        plain increment when its model update brought its residual below
        ``threshold`` (within ``threshold_tolerance``), or once
        ``entropy_stop`` follows the entropy of its residual; with momentum,
        so does every plane that the stop test of the imaging cycle would stop
        on that residual, for example one that has used up ``max_iter`` or
        ``max_cycles``. With ``entropy_stop``, the conjugate
        gradient can still stop with a higher residual than ``"none"``,
        because the steps before the entropy is first followed are
        accelerated (one simulated case: residual peak 2.85 mJy against 2.45
        mJy; momentum 2.45 mJy). Both
        options reduce the number of imaging cycles mainly when model updates
        are shallow (a small ``max_iter_per_cycle``, or a
        ``threshold_per_cycle`` that stays a large fraction of the peak
        residual). With the adaptive depth (``max_iter_per_cycle=-1``), with
        deep model updates, or with a ``threshold`` within the noise, either
        option can need more imaging cycles or deconvolver iterations than
        ``"none"``. Measured on simulated data with ``max_iter_per_cycle=-1``,
        ``psf_sidelobe_factor=1.0``, ``min_psf_fraction=0.05`` and
        ``max_psf_fraction=0.8``: 11 cases needed 53 imaging cycles in all with
        ``"none"``, 48 with the conjugate gradient and 55 with momentum. On
        the data of the component tests with the same settings (``threshold``
        5 mJy, ``max_iter`` 10000), Högbom needed 6 imaging cycles with
        ``"none"``, 7 with the conjugate gradient and 5 with momentum, and
        MT-MFS 4, 8 and 6, with 654, 829 and 488 deconvolver iterations. All
        these measurements grid with CASA's kernel
        (``gridding_kernel_params={"type": "prolate_spheroidal_casa"}``).
        Neither needs an extra residual update; the conjugate gradient keeps
        three Taylor stacks between cycles and momentum one. Applies to MFS and
        MVC, Högbom, Asp and MT-MFS. With Asp (one Taylor term), on the data of
        the component tests with ``max_iter_per_cycle=10`` and CASA's kernel,
        neither option helped: with ``threshold`` 20 mJy the conjugate
        gradient took the same 8 imaging cycles as ``"none"`` and momentum left
        Stokes I at ``max_cycles=12`` (Q reached the threshold), and after 4
        imaging cycles their residual RMS was 1.81 and 1.70 times that of
        ``"none"``.

    momentum_coefficient : float, optional
        Cap ``mu`` of the momentum coefficient
        ``mu_j = min(mu, (j - 1) / (j + 2))`` in
        ``cycle_acceleration="nesterov_momentum"``, with ``j`` the imaging
        cycles since a plane's last start or restart; in ``[0, 1)``. 0 gives
        the plain imaging cycle. Default 0.5, the constant coefficient of
        Müller, Hsieh and Bhatnagar (2026), which the ramp reaches at ``j = 4``.
        A higher cap acts only on planes that run longer without a restart
        (0.9 at ``j = 28``). On simulated data with shallow MT-MFS model
        updates, caps of 0.7 and 0.9 needed 18 imaging cycles, 0.5 needed 22
        and ``"none"`` 33; the paper found models oscillating with constant
        coefficients of 0.7 to 0.9.
    report : str, optional
        Make a report of the run: ``"html"`` (one self contained file) or
        ``"pdf"``, written next to the output store as
        ``<name>_report.html`` or ``<name>_report.pdf``, ``<name>`` being the
        output store without ``.zarr`` (``cube.img.zarr`` gives
        ``cube.img_report.html``), or ``"notebook"``, displayed in the
        calling Jupyter notebook. The report has a processing section common
        to all distributed applications (performance measures, timing, task
        stream, task times and, with ``monitor_resources_seconds``, the CPU,
        memory and I/O of the cluster, of every worker slot and of the tasks)
        and a results section of the application's own; the products it
        makes with other distributed applications are kept in
        ``<name>_report_files`` next to the output store. Each figure of an
        ``html`` or ``pdf`` report is also a PNG file in
        ``<name>_report_files/figures``. The report is made after
        the output is written: a failure while making it is logged and leaves
        the results intact. It takes from about ten seconds to a minute, the
        longest for images of thousands of pixels and for hundreds of
        channels. The reports of ``image_cube_single_field``,
        ``image_cube_mosaic``, ``image_continuum_single_field`` and
        ``simulate_processing_set`` tell the parameters of the call and the
        kernels that ran: for them a ``kernels`` selection without a
        ``"trace"`` is traced into ``<name>_report_files/kernels_trace`` (the
        results do not change).
        The report of a finished run can also be made later, from the dict
        it returns, with
        :func:`~astroviper.distributed_applications.imaging.image_continuum_single_field.make_report`
        (a run without ``report`` records less for it; see its Notes). For
        memos its ``figure_formats=("png", "pdf")`` also writes each figure as
        a PDF file.
        ``None`` (default): no report.
    report_known_sky_image : str, optional
        For the report (made with ``report``, or later by :func:`make_report`, which
        takes another one, too): an image of the known sky in Jy/pixel, as
        :func:`~astroviper.distributed_applications.simulation.simulate_processing_set.simulate_processing_set`
        takes it (``sky_model_image``) or writes it (``sky_image_params``). The report
        then compares the restored image with this sky, convolved with the restoring
        beam. Its cells must have the size and the places of those of the image, their
        number may differ; a run checks this before the imaging. A channel of the image
        takes the mean of the planes of the sky inside of it, or the nearest plane. The
        point sources that ``sky_image_params`` lists beside the pixels are compared at
        their exact places. The other pixels are point sources at their centres, or, if
        the attribute ``pixels_hold_integrals`` of ``SKY`` is true, as in the image that
        ``sky_image_params`` writes, the integrals of the brightness over the pixels.
        The Taylor terms of the image are compared with those of the polynomial that
        is nearest to the spectrum of the sky at the frequencies of the image channels,
        with the weights of the imaging. ``None`` (default): no comparison.
    kernels : str, dict or None, optional
        Implementations of the compute kernels: the DFT prediction (``dft``),
        the DFT imaging (``dft_image``), the Hogbom and Asp model updates
        (``hogbom``, ``asp``), the uv <-> lm FFTs, and in the model update of
        a mosaic the subtraction of many components by FFTs (``fft``), the
        gridder (``grid``), the gridder with the beams of the antennas (``aw``), the
        gridders with w layers as a whole (``aw_image``, ``w_image``), the
        imaging-weight gridder (``weights``) and the visibilities
        of point sources with the beam of each antenna (``vis``). It does not
        choose the gridding convolution kernel (the table that ``grid``
        convolves with). ``None`` (default) calls the reference kernels, as
        without this parameter. A string selects implementations: an optional
        leading ``<impl>`` for every kernel that has it, then ``<kernel>=<impl>``
        tokens, such as ``"fast"`` or ``"fast,hogbom=gpu"``; kernels not named
        stay ``"ref"``. ``fast`` and ``gpu`` give the reference's results
        bit for bit except ``dft=fast``, ``dft=gpu``, ``fft=gpu``, ``aw=fast``,
        ``aw_image=gpu``, ``w_image=gpu``,
        ``dft_image=fast``, ``dft_image=gpu``, ``vis=fast`` and ``vis=gpu``,
        which agree to rounding, and ``grid=fast`` and ``grid=gpu``, which give
        ``grid=ref1``'s bits on the calls they take; a call they decline (a
        float32 ``weight`` or a strided ``vis_data``, for example: see
        :mod:`astroviper._kernels.fast.grid`) runs the reference as given, on
        ``processing_function_threads`` threads. ``vis=gpu`` calculates in single
        precision only: where double precision is needed, as in the simulator, it
        runs ``vis=fast``.
        ``grid=ref1`` is the reference gridder at one thread, whose grids do
        not change from run to run. A dict holds the string under ``"selection"``
        with the options ``"gpu_min_size"`` (a dict ``{kernel: size}``: for each
        kernel, the size, in its unit, below which a ``gpu`` call of it runs on
        the CPU), ``"gpu_memory_limit"`` (bytes, or a percentage such as
        ``"50%"``, of the device memory; a ``gpu`` call that does not fit in it or
        in the free device memory runs on the CPU) and ``"trace"`` (a directory
        for one JSON line per kernel call); see :mod:`astroviper._kernels`.

    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.
    beam_models : list of str, dict or xarray.Dataset, or None, optional
        Beams of the antennas, as ``simulate_processing_set`` takes them
        (:mod:`~astroviper.processing_functions.antenna_beams.beam_models`): analytic
        dicts, beam polynomial datasets and aperture (Zernike) models, which have a full
        Jones matrix. An aperture model can be given as its path, too: ``<name>.arm.zarr``
        for the default model of a store, or ``<name>.arm.zarr/<model>``. Give paths where
        you can: a dataset goes to every task through the graph, and a path is opened there.
        ``None`` (default): no beam enters the prediction of the visibilities, and the
        primary beam is that of ``image_params``.
        With beam models every pixel of the sky model is a point source. Its visibilities
        are the exact sum, in each channel of the data with its own beams and with the flux
        that the Taylor terms have there: through the Jones matrices of the two antennas,
        each with its own pointing and parallactic angle, with the ``w`` term. If there are
        many pixels, a degridder predicts the faint ones (``visibility_prediction_params``).
        The gridder makes only the images. So the residual is zero where the sky model is
        right, also with beams that change with the frequency, are different, turn on the
        sky or mix the polarizations, and the Taylor terms are those of the sky, without the
        beams.
        The channels of the data are put together to image channels: at least four for each
        Taylor term, and none wider than 6.5 per cent of its frequency
        (:func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.make_frequency_groups`).
        A model update can change the sky model too much, most of all where the emission is
        extended. Of such a change only the best part stays
        (:func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_taylor_model_step`).
        If the residual visibilities grow all the same, in two model updates one after the
        other, the image gets the sky model back that fits the data best. It goes on with
        one level of the cleaning if it had two (``refinement_fraction``), else it stops. A
        run that ends without reaching its ``threshold``, for example by ``max_cycles``, has
        the best one, too
        (:func:`~astroviper.processing_functions.imaging.residual_update.chi_squared.return_to_best_taylor_sky`).
        ``PRIMARY_BEAM`` is the effective primary beam of the whole band and, in a mosaic,
        of all pointings, one for all Stokes planes and Taylor terms
        (:mod:`~astroviper.processing_functions.imaging.normalization.taylor_normalization`).
        The sky model and the apparent restored terms are the terms of the sky times this
        beam, and the primary beam corrected ones are those of the sky.
        ``N_TAYLOR_TERMS``, which is always written, has the number of terms that the data
        measure at each pixel; a term above it is NaN in the restored images. Q and U refer
        to north at each pixel. During the imaging cycles they refer to the axis ``m`` of
        the image, which is north at its centre: so do the thresholds, the automatic masks
        and the record of the cycles in these two planes. An image of I and V alone, or of I
        and Q, takes the other two as zero: what the beams leak from them stays in it, for
        sources with 12 % linear polarization 1.6e-3 of the brightest one. The attributes
        ``measurement_equation`` and ``taylor_terms`` of the image tell what the images are,
        how far the beams were used, and what was assumed.
        The visibilities must be corrected for the parallactic angle of each antenna at the
        phase centre, which must be one, at the centre of the image.
        A sample counts as flagged if in one correlation its weight is not positive or its
        visibility not finite, if its ``uvw`` is not finite, or if it is beyond the uv grid
        because the cells of the image are too large. A gridder without the ``w`` term is
        refused if ``|w| (1 - n)`` is above 0.16 turns at the farthest pixel that the sky
        model can use.
        The time of the sum is proportional to the visibilities times the pixels that it
        takes, about 2e7 of these products in a second for one thread of the reference
        kernel and 6e8 for one of the fast one (``vis`` of ``kernels``): give a
        ``threshold`` of some times the noise, or a mask.
        ``mvc_model_update_approximation``, ``weight_memory_mode``,
        ``visibility_memory_mode``, ``wideband_primary_beam_memory_mode``,
        ``cache_directory``, ``clear_cache`` and ``cycle_acceleration`` must have their
        default values, and ``image_params`` no key of a round primary beam: these belong to
        the imagers without beam models.
        What the nodes keep between two graphs lies in ``image_store`` and is removed at the
        end, also after an error. With the Jones matrices in the gridder
        (``mueller_selection``) this has their tables, too, for each image channel.
    beam_model_map : dict of int, sequence of int, or None, optional
        Number in ``beam_models`` of the beam model of each antenna:
        ``{antenna name: number}``, or a list in the order of the antennas of the data.
        The names are those of ``antenna_xds``; XRADIO calls the antennas of a
        Measurement Set v2 ``<antenna>_<station>``. A dict serves Measurement Sets with
        different antennas, and may have more antennas than the data; a list needs the
        same antennas in all of them.
        ``None`` (default): all antennas have the one model of ``beam_models``.
    beam_params : dict or None, optional
        Evaluation of ``beam_models``: ``mueller_selection``, the row-major indices
        of the elements of the 4x4 Mueller matrix of a baseline to apply, the others
        being zero (default all 16; it needs 0, 5, 10 and 15, or 0 and 15 for an
        image from two correlations); ``frequency_interpolation``, how an aperture
        model is taken between its frequencies: ``"linear"`` (default) or
        ``"nearest"``; and ``beyond_valid_radius``, the beam of an aperture model
        beyond its valid radius: ``"extrapolate"`` (default), the far field of the
        fitted aperture field, with sidelobes at the right places, but not measured
        there (the attribute ``measurement_equation`` of the image tells how far it
        was used), or ``"zero"``, the default of ``simulate_processing_set``. Analytic
        models and beam polynomials always end at their own radius.
        Where a beam model ends inside the image above about 2 per cent of its power,
        the spectrum of a source is not reliable.
    visibility_prediction_params : dict or None, optional
        How the visibilities of the sky model are predicted with ``beam_models``;
        ``None`` without them. ``None`` or a dict with some of these keys:

        - ``predict``: ``"dft"``, the exact sum over all pixels of the sky model that
          are not zero, or ``"gridded"``, this sum over the ``n_dft_pixels`` pixels
          with the largest absolute value in any Stokes parameter or channel, and a
          degridder for the others. The degridder is that of
          ``gridder="aw_projection"`` with the Jones matrices of the beam models, for
          every ``gridder``. ``None`` (default): ``"gridded"`` where there can be a
          table of the beams, else ``"dft"``. There is none for a beam model that
          depends on the elevation, for a ``mueller_selection`` without all 16
          elements for linear receptors, or with an element ``(ab, cd)`` but not
          ``(ba, dc)``, and if the tables at one frequency need more than 2 GiB: for
          many beam models, or for a beam that ends with an edge, as beam polynomials
          do, with a small tolerance.
        - ``n_dft_pixels``: with fewer pixels the degridder is not used. ``None``
          (default): 1000000, or fewer if these pixels times the visibilities of a
          channel of the data are more than 3.1e11. For one channel of the VLASS
          (303000 visibilities, an image of 7200 x 7200 pixels, 4 threads) the sum with
          its fast kernel takes about as long for 1000000 pixels as the degridder. With
          the reference kernel this is so for 60000 pixels, and in a smaller image for
          fewer, too. 0: no sum. The attribute ``measurement_equation`` of the image
          has the number.
        - ``convolution_function_tolerance`` (default 1e-4, 3e-5 to 1e-2): the error
          of the degridder, rms, in units of the visibilities of its pixels. It sets
          the steps, the support and the radius of the tables of the beams, and their
          number: with the default nearly each channel of the data has its own.

        One table for one beam model takes 0.44 GiB at a tolerance of 1e-4 and 0.02
        GiB at 1e-3 for the VLASS. Each prediction makes them again, for one channel
        of the image after the other, and has at most 2 GiB of them in the memory at a
        time, unless one alone has more.

        Of the ``data_effects`` the degridder has the aberration only. The pixels that go
        through it do not get the mean over a channel or its smoothing, nor the mean over an
        integration. A larger ``n_dft_pixels`` keeps these effects. In a continuum image with
        these effects the sum gets the pixels for which the degridder would make the largest
        error, and far from the phase centres these can be faint.

        The degridder takes the mean of the pointings and of the parallactic angles of
        two antennas. If they differ, its error is larger than the tolerance: for the
        VLASS 7e-4 (2e-3 in RL and LR) with 20 arcsec between the pointings (rms), and
        more for antennas with different beams. Each prediction measures the error
        with a part of the data. There is a warning if it is more than 10 times the
        tolerance in units of the visibilities of all pixels. The record of the
        deconvolution has the error in units of the visibilities of the faint pixels
        as ``gridded_prediction_error`` (NaN: not measured), and as
        ``gridded_model_flux`` the flux that went through the degridder.

        In a continuum image each channel of the data has the flux densities that the
        Taylor terms give there. The pixels with the exact sum are those with the largest
        value of the sky model times ``PRIMARY_BEAM`` in the band, and the same ones for all
        channels. There are tables at some frequencies only, and a channel between two of
        them takes both, with the weights of a linear interpolation. The tables are as near
        to each other as the ``convolution_function_tolerance`` needs, for the VLA in the
        band S about 50 MHz. The two of a channel have at most 2 GiB together. If this is
        not possible at the frequency of one image channel, all pixels have the exact sum in
        the whole run, and there is one warning before it.
    pointing : {"pointing_table", "phase_center"}, optional
        Where the antennas point, with ``beam_models``. ``"pointing_table"`` (default):
        each antenna points where the pointing table of the data (``pointing_xds``)
        tells, interpolated to the times of the visibilities; data without a pointing
        table are refused. Where the samples of an antenna are missing for more than an
        integration, its direction is not known, and its data get no weight: a warning
        names the antennas and the part of the weight, and more than half of it is an
        error. ``"phase_center"``: every antenna points at the phase centre.
    parallactic_angle_site : {"antenna", "array"} or None, optional
        Place whose vertical is the azimuth axis of the antennas, for their
        parallactic angles and elevations: ``"antenna"``, each antenna stands on
        its own horizon, or ``"array"``, all mounts are parallel to the vertical at
        the reference position of the array, so that all antennas have one
        parallactic angle.  ``None`` (default) is ``"array"`` for the VLA and the
        ATCA, which are built so, and ``"antenna"`` for all other telescopes.  The
        axis of an equatorial mount is that of the Earth.
    data_effects : list of str or None, optional
        Effects of measured data that the prediction of the visibilities has with
        ``beam_models``. ``None`` (default): none, which is right for the data of
        ``simulate_processing_set`` without its ``data_effects``. Measured data need
        ``"aberration"`` and ``"integration_time"``, those of antennas that move while they
        observe also ``"beam_motion"``, averaged channels ``"channel_width"``, and data of the
        VLA after its pipeline, those of VLASS too, ``"hanning_smoothing"``. A list of these
        names:

        - ``"aberration"``: the array moves with the Earth and sees the sources in other
          directions. This changes their distances from the phase centre, and from the axis
          of a beam, by up to 1e-4, with another factor at each time and in each direction.
          Without it a source 18 arcmin from the phase centre is up to 0.1 arcsec from its
          place, and an image of two epochs with a beam of 2.5 arcsec keeps 4e-3 of a source
          at the half power point of the antennas in its residual. The ``uvw`` in data of
          the VLA and of ALMA do not have this scale. They get it in memory, for each
          integration, before anything else uses them; the stored data stay as they are.
          Data whose baselines have this scale already are refused if it differs from 1 by
          more than 1e-5: these are then longer or shorter than the distances between the
          antennas. The observer of the frequencies must be known: those that the array has
          measured (``TOPO``), or converted ones (``BARY``, ``lsrk``, ``lsrd``), which have a
          part of the effect already. Other observers are refused. The gridder has the first
          order only, which leaves 0.28 mas at 18 arcmin in the images of the cycles, and
          nothing in the sky model.
        - ``"channel_width"``: a visibility is the mean over its channel. Only for channels
          that are means over their width, for example averaged ones. Channels of the VLA and
          of ALMA that nobody averaged, also not the correlator, have no such loss, or that of
          ``"hanning_smoothing"``. On long baselines the mean makes a source weaker, the more
          the farther it is from the phase centre: a mean over 2 MHz at 3 GHz takes 3e-3 of a
          source at the half power point in the B configuration of the VLA, and 1.3e-2 at 14
          arcmin. An average of ``n`` channels without a taper loses ``1 - 1 / n^2`` of this.
          Smoothed channels that were averaged afterwards need this name, too (``mstransform``
          with ``chanbin`` after the pipeline). Of their loss about 55 % is left with 2
          channels, a quarter with 4 and 7 % with 8, because the smoothing before the mean is
          left out. It needs the attribute ``channel_width`` of ``frequency``.
        - ``"hanning_smoothing"``: a visibility has 1/4, 1/2 and 1/4 of those of three
          neighbouring channels. The pipeline of the VLA smooths continuum windows in this
          way, and line windows with a possible maser line, but none at all if the correlator
          averaged the channels of one science window. Raw data of the VLA do not need it. The
          correlator of ALMA smooths, too: its wide windows (TDM) are not averaged after this,
          the others mostly are, by two or more channels. A source loses six times as much as
          in a mean over the same width: with 2 MHz at 3 GHz 1.8e-2 at the half power point in
          the B configuration, and 7e-2 at 14 arcmin. Nothing is left of it on baselines where
          its delay is longer than half of the inverse of the width: the correlator does not
          measure this. CASA flags the first and the last channel of a window, and both
          neighbours of a flagged channel, so every channel that is left has this response. It
          needs the attribute ``channel_width`` of ``frequency``, which the smoothing leaves as
          it is, and cannot come with ``"channel_width"``. The noise of such channels is
          correlated by 2/3 with that of the next one. ``hanningsmooth`` multiplies the weights
          by 2.7, and ``statwt`` finds the same factor afterwards. This is right for one
          channel, but 2.7 times too large for an image of many channels, and the noise that a
          report takes from them is 1.6 times too small.
        - ``"integration_time"``: a visibility is the mean over its integration, in which
          the Earth turns the baselines. In 0.45 s a source at 14 arcmin loses 1.3e-5 in the
          same data, and 4e-4 on their longest baseline; the loss grows with the square of
          the time. It needs the attribute ``integration_time`` of ``time``. If the data have
          ``EFFECTIVE_INTEGRATION_TIME``, the length of each integration is the median of this
          over its samples without a flag, also for ``"beam_motion"``.
        - ``"beam_motion"``: the antennas move over the sky while they observe, as in the
          scans of VLASS: 1.5 arcmin in an integration change a source at the half power
          point by 1.5e-3. The motion comes from the pointing table, at the neighbouring
          integrations of the same Measurement Set. It is not for antennas that go from one
          pointing to the next between two integrations: with a gap in the times they do not
          move, and without one the motion would be wrong.

        The noise tells whether channels were smoothed, whoever did it: it is correlated by 2/3
        with that of the next channel and by 1/6 with that of the one after it, in raw channels
        not at all. In ``SPECTRAL_WINDOW`` of a Measurement Set ``OFFLINE_HANNING_SMOOTH`` is
        True if the pipeline smoothed (without this column see ``hanningsmooth`` in ``HISTORY``),
        ``SDM_NUM_BIN`` is above 1 if the correlator averaged, and ``SDM_WINDOW_FUNCTION`` is
        ``HANNING`` if it smoothed. A processing set has none of these.

        The names hold for all Measurement Sets of the processing set: image windows that were
        smoothed and windows that were not apart from each other.

        The width of the channels is one number for each Measurement Set: different ones
        (``EFFECTIVE_CHANNEL_WIDTH``) are not covered. The change of the beams within a
        channel and an integration is that of a mean antenna for each beam model, or for each
        size of the dishes with more than four models. In a scan of 1.5 arcmin in an
        integration, pointing errors of 20 arcsec then leave 1e-5 of a source in the residual.
        The PSF of a field and the primary beam do not have these means, because the cycles
        correct it.

        Such errors of the prediction, about 1e-5 of the brightest source, are a limit for
        ``threshold``: below it the model updates clean them, which takes several times as
        long and puts false sources into the sky model. ``sky_components`` leave the same
        errors.

        Not corrected are:

        - a delay that is longer than half of the inverse of the width of a channel, if this
          is one of the correlator (2 MHz and 11 km: from 23 arcmin on). The data have nothing
          of the source on this baseline; the prediction has it, except with
          ``"hanning_smoothing"``;
        - the axes of the baselines in the data. They were turned against those of the
          prediction by up to 3 arcsec in data of ALMA, and by less than 1 arcsec in data of
          the VLA: this moves a source by up to 1.3e-5 of its distance from the phase centre;
        - a phase centre that was moved after the observation: the means are those about the
          old one, and baselines without the scale leave 1e-4 of the move;
        - with converted frequencies the coefficients of an aperture model, which are those at
          the converted frequency, not at the measured one: up to 3e-5 of the power beam for
          the models of the VLA, and 1.7e-4 for that of MeerKAT at 1.4 GHz;
        - the change of these coefficients within a channel. Where a channel of 2 MHz holds a
          frequency of the model, it leaves up to 8e-5 of a source for the VLA in the S band
          and 2e-4 for the VLA and MeerKAT in the L band, elsewhere less than 1e-6;
        - the turn of the antennas about their axes: in a scan 8e-6 of a source for 1.5 arcmin
          in an integration and a beam with asymmetric terms of 5 %, and 4e-5 at 1 degree from
          the zenith. In a field that they follow it grows with the square of the time: for
          the VLA at 3 GHz with 3 s and 11 km 7e-7 at 23 degrees from the zenith and 2e-5 at
          1 degree; with 100 s, 370 m and very asymmetric beams 1e-4 and 5e-3;
        - the bending of the light by the Sun, up to 2.5e-7 of a distance farther than 23
          degrees from the Sun and 1.3e-6 at 10 degrees, and refraction.

        The node task calls
        :func:`~astroviper.processing_functions.visibility_prediction.data_effects.add_data_effects`
        for this; a processing function needs data after this call. The attribute
        ``measurement_equation`` of the image names the effects.
    sky_components : list of dict or None, optional
        Known sources that are subtracted from the data once, before the imaging; the
        images do not hold them. It is for strong sources outside of the image: the sky
        model has only the pixels of the image, and the sidelobes of such a source would
        stop the cycles. Needs ``beam_models``, through which the sources are seen as in
        the prediction. The components are those of ``simulate_processing_set``
        (:mod:`~astroviper.processing_functions.simulation.sky_components`), in the frame
        of the image. ``flux`` is the true flux density in Jy, not that behind the
        primary beam: a scalar for a source without polarization, or the four
        correlations of the data, ``[I + V, Q + iU, Q - iU, I - V]`` for circular feeds and
        ``[I + Q, U + iV, U - iV, I - Q]`` for linear ones. ``stokes`` takes its place
        with the Stokes parameters, ``[I, Q, U, V]``. Their axis of the frequency is that
        of the image channels, for a continuum image that of the ``frequency_coords`` given
        to the application, or has length 1; an axis of the time must have length 1.
        :func:`~astroviper.processing_functions.simulation.sky_components.sky_components_from_point_source_list`
        makes them of the listed point sources of an image with the same channels.
        ``None`` (default): nothing is subtracted.

    Notes
    -----
    The sky model is a Taylor expansion in frequency with
    ``image_params["n_taylor_terms"]`` terms (an integer of at least 1) about
    ``image_params["reference_frequency"]``, one frequency in Hz shared by all
    frequency chunks. Both are required. ``image_params["frequency_coords"]``
    defines the image channel centres; selected Processing Set channels are
    assigned to them by the shared nearest-channel rule. With ``beam_models``
    it gives only the band. These parameters are checked before anything is
    written.

    The continuum Högbom adapter uses float32 for its temporary model-update
    arrays, independently of the gridding/image precision setting.

    XRADIO may normalize the output suffix to ``.img.zarr``. All subsequent
    allocation, cache access, and output use the path returned by its writer.

    **Memory with** ``beam_models``. Before anything is written, the memory of
    each stage is estimated, and the work is divided so that it fits into the
    workers: fewer tasks at a time, a residual update that takes the data of an
    image channel in several blocks, and a model update that cleans fewer
    Stokes planes at once. A task of the residual update needs, in single
    precision and with ``"anti_alias"``, 4 bytes for each pixel, Stokes plane
    and Taylor term, 20 bytes for each pixel and correlation, and 43 bytes for
    each visibility of a block. For three epochs of VLASS, 7200 x 7200 pixels,
    I, Q, U and V and two terms these are 9.5 GB with all data of an image
    channel in one block. The other stages need less than 5 GB: the setup, the
    model update and the images at the end. Not counted is the list of the
    pixels of the sky model, up to 50 bytes for each pixel, Stokes plane and
    term. With ``weighting_scope="global"`` the process of the application
    holds a density of the weights for each image channel while a graph makes
    the weights, 8 bytes for each pixel. The estimate counts it if the tasks
    run in this process.

    Without ``beam_models`` continuum primary beams are selected once from
    antenna metadata before frequency partitioning.
    ``image_params["primary_beam_model"]`` accepts
    ``"airy"`` (default), the obscured Airy disk that cube imaging uses, or
    ``"casa_airy"``, the beam of ``tclean``, for comparisons with CASA. The
    dish and blockage diameters are those of the antennas
    (:func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_diameters`);
    explicit dish/blockage lists and ``primary_beam_max_radius_1ghz`` override
    them. EVLA polynomial beams are not implemented.

    Returns
    -------
    dict
        Final continuum result. Stable entries are:

        ``image``
            Final in-memory image dataset. Requested products are also written
            to ``image_store``.
        ``static_xds``
            Dataset containing reusable PSF, primary-beam, and beam-fit state.
        ``model_xds`` and ``model_uv_xds``
            Accumulated image-domain model and, for MFS, its Fourier-domain
            prediction state. ``model_uv_xds`` is ``None`` for MVC.
        ``n_cycles``
            Number of model-update cycles performed.
        ``deconvolution`` and ``residual_statistics``
            Accumulated deconvolution and final residual statistics.
        ``cycle_control_state``, ``stopcode``, ``stopdesc`` and
        ``residual_converged``
            Final cycle control state and convergence result. With
            ``beam_models`` ``residual_statistics`` has the ``stop_code`` and
            the ``stop_description`` of each Stokes plane, and ``stopdesc``
            sums them up.
        ``timing_node_tasks``, ``timing_model_update``, ``timing_psf_fit``,
        ``timing_restore``, ``timing_graphs`` and
        ``timing_distributed_application``
            Node, model-update, PSF-fit, restoration, graph, and driver timing
            records. Optional cache mappings may also be present for the
            selected memory policies.
        ``compute_resources``
            What the graphs ran on, see
            :func:`astroviper.utils.data_partitioning.get_compute_resources`.
        ``report_arguments``, with or without ``report``
            What the report of the run reads besides this dict, the keyword arguments that
            :func:`make_report` passes to the report function: ``image_store`` (the store
            or the directory of the FITS files written), ``output_image_format``,
            ``image_data_variables_keep`` (the variables written), ``parameters`` (a copy
            of the call's arguments), ``image_params`` (those of the call with the primary
            beam that the run took from the antennas), ``kernels`` (the value the node
            tasks were given), ``parameter_defaults`` (the defaults of this function's
            signature), ``kernel_selection`` (``{kernel: implementation}`` of ``kernels``;
            ``None`` without), ``known_sky_image`` (``report_known_sky_image``),
            ``fft_backend`` and ``processing_function_threads`` (as resolved).
        ``report``
            The path of the report file written (``None`` without one, for
            ``report="notebook"`` and when the report failed; :func:`make_report` makes it
            later from this dict).
        ``weight_statistics``, with ``report``
            The sum of the imaging weights and the noise that they give for each channel
            and Stokes plane, from
            :func:`~astroviper.processing_functions.imaging.weight_statistics.calculate_weight_statistics_single_field`.

        With ``beam_models`` ``image`` is opened from ``image_store`` (``None`` with
        FITS output). There is no ``model_xds``, ``model_uv_xds``,
        ``residual_converged``, ``timing_psf_fit`` or ``timing_restore``, but:

        ``measurement_equation``
            What the imaging assumed and how far it used the beam models. Also an
            attribute of the image.
        ``taylor_terms``
            What the Taylor terms of each image are: the reference frequency, the
            variable, the image channels with their mean frequencies, the noise of
            the terms, where a term is left out, the regions, and up to which
            rotation measure the terms describe Q and U. Also an attribute of the
            image.
        ``taylor_normalization_xds``
            Primary beam, noise and the weight of each image channel, on a raster
            over the image, from
            :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`.
        ``chi_squared_xds``
            ``CHI_SQUARED``, the sum of ``WEIGHT`` times the squared residual
            visibilities, and ``N_VALID``, their number, for each residual update
            and image channel. ``n_model_updates`` counts the model updates before
            it. Noise alone gives 2 ``N_VALID``, if the weights are 1 / sigma^2.
        ``stage_memory``
            A table with a row for each stage: the number of its tasks, the most
            that a worker has at a time, the ``estimated_bytes`` of a worker process
            with them, and ``peak_resident_bytes``, measured. The last one is the
            largest since the process has started, so it is never below that of an
            earlier stage. It is NaN for the sum of two tasks and for the weights of
            the whole band, whose nodes do not measure it.
        ``timing_finalization``
            The times of the last node, which restores and writes the images.
        ``warnings``
            The texts of the warnings that concern the whole image: Taylor terms that
            are left out where the beam models end, and imaging cycles that end with
            an earlier sky model.
    """
    from astroviper.processing_functions.imaging.config_check import (
        CONTINUUM_SINGLE_FIELD,
    )
    from astroviper.processing_functions.imaging.imager_registry import imager_name

    return run_continuum_imaging(
        imager_name(CONTINUUM_SINGLE_FIELD, continuum_mode, beam_models is not None),
        ps_store=ps_store,
        image_store=image_store,
        image_params=image_params,
        imaging_weights_params=imaging_weights_params,
        cycle_control_params=cycle_control_params,
        gridder=gridder,
        deconvolver=deconvolver,
        primary_beam_limit=primary_beam_limit,
        continuum_mode=continuum_mode,
        mvc_model_update_approximation=mvc_model_update_approximation,
        instrument_polarization_basis=instrument_polarization_basis,
        scan_intents=scan_intents,
        field_name=field_name,
        clean_mask=clean_mask,
        auto_mask_params=auto_mask_params,
        image_data_variables_keep=image_data_variables_keep,
        compressor=compressor,
        processing_set_data_group_name=processing_set_data_group_name,
        single_precision_image=single_precision_image,
        thread_info=thread_info,
        processing_function_threads=processing_function_threads,
        n_mapping_parallelism=n_mapping_parallelism,
        overwrite=overwrite,
        memory_mode=memory_mode,
        weight_memory_mode=weight_memory_mode,
        visibility_memory_mode=visibility_memory_mode,
        wideband_primary_beam_memory_mode=wideband_primary_beam_memory_mode,
        cache_directory=cache_directory,
        write_visibility_model_to_ps=write_visibility_model_to_ps,
        write_imaging_weights_to_ps=write_imaging_weights_to_ps,
        clear_cache=clear_cache,
        vizualize_graph=vizualize_graph,
        disk_chunk_sizes=disk_chunk_sizes,
        fft_backend=fft_backend,
        restore=restore,
        restoration_output=restoration_output,
        restoring_beam=restoring_beam,
        gridding_kernel_params=gridding_kernel_params,
        io_engine=io_engine,
        output_image_format=output_image_format,
        compute_backend=compute_backend,
        mpi_cluster_setup=mpi_cluster_setup,
        reduce_mode=reduce_mode,
        reduce_n_batch=reduce_n_batch,
        image_sharding=image_sharding,
        image_chunking=image_chunking,
        task_time_kill_switch_seconds=task_time_kill_switch_seconds,
        monitor_resources_seconds=monitor_resources_seconds,
        cycle_acceleration=cycle_acceleration,
        momentum_coefficient=momentum_coefficient,
        report=report,
        report_known_sky_image=report_known_sky_image,
        kernels=kernels,
        input_checked=input_checked,
        beam_models=beam_models,
        beam_model_map=beam_model_map,
        beam_params=beam_params,
        visibility_prediction_params=visibility_prediction_params,
        pointing=pointing,
        parallactic_angle_site=parallactic_angle_site,
        data_effects=data_effects,
        sky_components=sky_components,
    )


def run_continuum_imaging(
    imager,
    ps_store,
    image_store,
    image_params,
    imaging_weights_params,
    cycle_control_params,
    gridder,
    deconvolver,
    primary_beam_limit,
    continuum_mode,
    mvc_model_update_approximation,
    instrument_polarization_basis,
    scan_intents,
    field_name,
    clean_mask,
    auto_mask_params,
    image_data_variables_keep,
    compressor,
    processing_set_data_group_name,
    single_precision_image,
    thread_info,
    processing_function_threads,
    n_mapping_parallelism,
    overwrite,
    memory_mode,
    weight_memory_mode,
    visibility_memory_mode,
    wideband_primary_beam_memory_mode,
    cache_directory,
    write_visibility_model_to_ps,
    write_imaging_weights_to_ps,
    clear_cache,
    vizualize_graph,
    disk_chunk_sizes,
    fft_backend,
    restore,
    restoration_output,
    restoring_beam,
    gridding_kernel_params,
    io_engine,
    output_image_format,
    compute_backend,
    mpi_cluster_setup,
    reduce_mode,
    reduce_n_batch,
    image_sharding,
    image_chunking,
    task_time_kill_switch_seconds,
    monitor_resources_seconds,
    cycle_acceleration,
    momentum_coefficient,
    report,
    report_known_sky_image,
    *,
    kernels: str | dict | None = None,
    input_checked,
    beam_models,
    beam_model_map,
    beam_params,
    visibility_prediction_params,
    pointing,
    parallactic_angle_site,
    data_effects,
    sky_components,
):
    """Run an application that makes a continuum image, with one imager.

    The body of :func:`image_continuum_single_field`, which hands over all its arguments, and
    of
    :func:`~astroviper.distributed_applications.imaging.image_continuum_mosaic.image_continuum_mosaic`,
    which has a part of them.

    Parameters
    ----------
    imager : str
        Registry name of the imager (a key of
        :data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`), whose
        image has Taylor terms.

    The other parameters are those of :func:`image_continuum_single_field`.

    Returns
    -------
    dict
        As for :func:`image_continuum_single_field`, and ``"phase_centers"`` for a mosaic.
    """
    # The call as made, for the report: a copy, which the caller's later changes do not
    # reach and which shares no default list of this function.
    call_parameters = copy.deepcopy(read_only_mappings_as_dicts(dict(locals())))
    del call_parameters["imager"]

    from astroviper.processing_functions.imaging.imager_registry import (
        IMAGERS,
        imaging_mode,
    )
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        complete_cycle_control_params,
    )
    from astroviper.utils.data_partitioning import resolve_processing_function_threads

    processing_function_threads = resolve_processing_function_threads(
        processing_function_threads, "dask"
    )
    uses_beam_models = IMAGERS[imager].uses_beam_models
    mode = imaging_mode(imager)
    if primary_beam_limit is None and uses_beam_models:
        primary_beam_limit = complete_cycle_control_params(
            cycle_control_params, True, has_point_sources=False
        )["primary_beam_limit"]
    elif primary_beam_limit is None:
        primary_beam_limit = 0.2

    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import check_config

        check_config(locals(), mode=mode, require_complete=True)

    from astroviper.utils.io.image_store import check_image_output_destination

    check_image_output_destination(image_store, overwrite=overwrite)
    # With FITS output the run works in a Zarr store that the FITS files of
    # the finished image replace, at the path given.
    fits_store = image_store
    if output_image_format == "fits":
        check_image_output_destination(
            fits_store, overwrite=overwrite, output_image_format="fits"
        )

    import time

    import numpy as np
    import toolviper.utils.logger as logger
    from graphviper.graph_tools.coordinate_utils import get_disk_chunk_sizes
    from xradio.measurement_set import open_processing_set

    from astroviper.distributed_applications.imaging.driver_steps import (
        check_task_inputs,
        get_data_group_of_tasks,
        load_clean_mask,
        make_empty_image_xds,
        make_frequency_parallel_coords,
        map_tasks_to_input,
        select_correlations,
    )
    from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
        correlation_variables_to_stokes,
    )
    from astroviper.processing_functions.imaging.utils import (
        make_cycle_control_state_from_params,
    )
    from astroviper.processing_functions.imaging.utils.imaging_polarization import (
        correlation_selection,
        correlations_for_stokes,
    )
    from astroviper.utils.data_partitioning import get_compute_resources
    from astroviper.utils.io.image_store import write_zarr_image_store
    from astroviper.utils.io.measurement_set_v2 import is_measurement_set_v2
    from astroviper.utils.io.measurement_set_v4 import require_measurement_sets

    if compressor is None:
        compressor = BloscCodec(cname="lz4", clevel=5)

    # Validation ran at the entry boundary. Preserve the supplied configuration
    # while selecting the execution path and loading the actual CLEAN mask.
    image_params = dict(image_params)
    clean_mask_array = load_clean_mask(clean_mask, image_params["image_size"])

    from astroviper.processing_functions.imaging.config_check.common import (
        imaging_weighting_scope,
    )

    weighting = imaging_weights_params.get("weighting", "natural")
    # Resolve execution separately from the supplied configuration: natural
    # weighting always takes the local path and never builds density graphs.
    weighting_scope = imaging_weighting_scope(imaging_weights_params)

    image_data_variables_keep = _kept_continuum_image_variables(
        image_data_variables_keep,
        image_params,
        restore,
        restoration_output,
        restoring_beam,
        uses_beam_models,
    )

    # Every driver step is timed into ``timing_distributed_application``; the
    # individual per-step timing log messages are replaced by the formatted
    # summary logged just before returning.
    timing_distributed_application = {}
    application_start = time.time()

    from astroviper.processing_functions.imaging.config_check.param_check_driver_workflow import (
        check_input_storage,
    )

    check_input_storage(
        locals(), input_is_msv2=is_measurement_set_v2(ps_store), allow_msv2=False
    )

    # The residual update grids in the instrument basis and the model update
    # deconvolves in Stokes, so the requested Stokes planes fix the correlations
    # that are loaded and gridded. Checked here, before anything is created.
    correlation_coords = correlations_for_stokes(
        image_params["polarization_coords"], instrument_polarization_basis
    )
    start = time.time()
    ps_xdt = open_processing_set(ps_store, scan_intents=scan_intents)
    timing_distributed_application["T_open_processing_set"] = time.time() - start

    require_measurement_sets(
        ps_xdt, ps_store, scan_intents, lambda: open_processing_set(ps_store)
    )

    # Every measurement set must hold the needed correlations; checked here,
    # before anything is written. The index positions of the needed
    # correlations are added to the data selection of every task below.
    correlation_selections = {
        ms_name: correlation_selection(
            ms_xdt.polarization.values, correlation_coords, ms_name
        )
        for ms_name, ms_xdt in ps_xdt.items()
    }

    output_store = fits_store
    if report is not None:
        from astroviper.distributed_applications.reports.report import report_kernels

        # The report says which implementation ran each kernel call: a selection is
        # traced (see report_kernels; results unchanged).
        kernels = report_kernels(kernels, output_store)

    if mode.field_layout == "mosaic":
        from astroviper.distributed_applications.imaging.image_continuum_mosaic import (
            image_continuum_mosaic,
        )

        signature = inspect.signature(image_continuum_mosaic).parameters
    else:
        signature = inspect.signature(image_continuum_single_field).parameters
    defaults = {
        name: parameter.default
        for name, parameter in signature.items()
        if parameter.default is not inspect.Parameter.empty
    }
    call_parameters = {name: call_parameters[name] for name in signature}

    if uses_beam_models:
        from astroviper.distributed_applications.imaging.continuum_wide_field_cycles import (
            run_wide_field_imaging,
        )

        # The limit is one of the cycle controls of this imager.
        cycle_control_params = complete_cycle_control_params(
            {"primary_beam_limit": primary_beam_limit, **cycle_control_params},
            True,
            deconvolver,
            has_point_sources=False,
        )
        config = {**locals(), "kernels": kernels}
        return_dict = run_wide_field_imaging(
            ps_xdt, config, timing_distributed_application
        )
        _add_driver_timing(
            return_dict,
            timing_distributed_application,
            return_dict["timing_graphs"],
            application_start,
        )
        return _continuum_report(
            return_dict,
            output_store,
            image_data_variables_keep,
            call_parameters,
            image_params,
            defaults,
            processing_function_threads,
            kernels=kernels,
        )

    # Infer and validate the beam once from the full metadata before output
    # creation. Reuse the resolved copy for every frequency task and cycle.
    from astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam import (
        resolve_continuum_primary_beam,
    )

    resolved_image_params = resolve_continuum_primary_beam(
        image_params,
        ps_xdt.xr_ps.get_combined_antenna_xds(),
    )

    # Create an empty image on disk with the correct coordinates and dimensions.
    img_xds = make_empty_image_xds(
        image_params,
        image_data_variables_keep,
        "image_continuum_single_field",
        timing_distributed_application,
        spectral_reference=image_params.get("spectral_reference", "lsrk"),
    )

    # Determine the mapping parallelism. Continuum imaging maps only over
    # frequency, matching the cube driver's public dictionary interface.
    start = time.time()
    n_frequency_chunks = int(
        calculate_number_of_chunks_for_continuum_imaging(
            img_xds,
            single_precision_image,
            None
            if n_mapping_parallelism is None
            else n_mapping_parallelism["frequency"],
            thread_info,
            n_taylor_terms=image_params["n_taylor_terms"],
            n_correlations=len(correlation_coords),
            fft_padding=image_params["fft_padding"],
        )
    )

    # Make Parallel Coords
    parallel_coords, frequency_boundaries = make_frequency_parallel_coords(
        img_xds, n_frequency_chunks
    )
    timing_distributed_application["T_determine_chunks_and_parallel_coords"] = (
        time.time() - start
    )

    # Build the graph selection with the same nearest-channel coordinate mapping
    # used by cube imaging, then validate it before writing the image store.
    node_task_data_mapping = map_tasks_to_input(
        parallel_coords,
        ps_xdt,
        img_xds,
        frequency_boundaries,
        timing_distributed_application,
    )

    spectral_diagnostics = check_task_inputs(
        node_task_data_mapping,
        ps_xdt,
        locals(),
        image_params=image_params,
        mode=mode,
        timing=timing_distributed_application,
    )
    img_xds.attrs["input_validation"] = {"spectral_design": spectral_diagnostics}

    imager = IMAGERS[imager]
    kept = kept_caches(
        imager.caches,
        {
            "visibility_memory_mode": visibility_memory_mode,
            "wideband_primary_beam_memory_mode": wideband_primary_beam_memory_mode,
        },
    )

    start = time.time()
    image_store = write_zarr_image_store(img_xds, image_store, overwrite=overwrite)
    timing_distributed_application["T_write_empty_image"] = time.time() - start
    output_store = fits_store if output_image_format == "fits" else image_store

    # Every continuum graph is computed with Dask.
    start = time.time()
    compute_resources = get_compute_resources("dask", processing_function_threads)
    timing_distributed_application["T_get_compute_resources"] = time.time() - start

    input_params = {}
    input_params["image_params"] = image_params
    input_params["imaging_weights_params"] = imaging_weights_params
    input_params["image_store"] = image_store
    input_params["input_data_store"] = ps_store
    input_params["input_checked"] = True
    input_params["processing_set_data_group_name"] = processing_set_data_group_name
    input_params["image_data_variables_keep"] = image_data_variables_keep
    input_params["memory_mode"] = memory_mode
    input_params["weight_memory_mode"] = weight_memory_mode
    input_params["visibility_memory_mode"] = visibility_memory_mode
    input_params["wideband_primary_beam_memory_mode"] = (
        wideband_primary_beam_memory_mode
    )
    input_params["processing_function_threads"] = processing_function_threads
    input_params["cycle_control_params"] = cycle_control_params
    input_params["gridder"] = gridder
    input_params["gridding_kernel_params"] = gridding_kernel_params
    input_params["is_first_cycle"] = True
    input_params["deconvolver"] = deconvolver
    input_params["restoration_output"] = restoration_output
    input_params["restoring_beam"] = (
        None if restoring_beam is None else [float(value) for value in restoring_beam]
    )
    input_params["primary_beam_limit"] = float(primary_beam_limit)
    # The options that only this imager reads.
    imager_params = {
        name: value
        for name, value in (
            ("mvc_model_update_approximation", mvc_model_update_approximation),
        )
        if name in imager.own_params
    }
    input_params["imager"] = imager.name
    input_params["imager_params"] = imager_params
    input_params["instrument_polarization_basis"] = instrument_polarization_basis
    input_params["single_precision_image"] = single_precision_image
    input_params["fft_backend"] = fft_backend
    input_params["kernels"] = kernels
    input_params["restore"] = restore
    input_params["make_primary_beam_taylor"] = bool(restore)
    input_params["io_engine"] = io_engine
    input_params["task_time_kill_switch_seconds"] = task_time_kill_switch_seconds
    input_params["spectral_diagnostics"] = spectral_diagnostics

    input_params["report_statistics"] = report is not None
    input_params["calculate_auto_sensitivity"] = cycle_control_params.get(
        "max_cycles"
    ) == "auto" and np.any(np.asarray(cycle_control_params.get("threshold", 0.0)) <= 0)

    cycle_control_state = make_cycle_control_state_from_params(cycle_control_params)

    image_params = resolved_image_params
    input_params["image_params"] = image_params

    from astroviper.processing_functions.imaging.config_check.param_check_driver_workflow import (
        check_configuration_consistency,
    )

    validated_stage_config = copy.deepcopy(
        {
            name: input_params[name]
            for name in (
                "image_params",
                "imaging_weights_params",
                "cycle_control_params",
                "deconvolver",
                "single_precision_image",
                "imager",
            )
        }
    )

    # Node-task loaders need the resolved role->variable mapping. In addition to
    # supporting the direct-Zarr path, this lets cached-grid MFS cycles omit the
    # observed correlated-data variable from ordinary eager loads.
    input_params["data_group"] = get_data_group_of_tasks(
        node_task_data_mapping, ps_xdt, processing_set_data_group_name
    )

    # Load only the correlations that are needed: their index positions are
    # added to the selection of every measurement set that holds more (or
    # differently ordered) correlations, for the weight and the imaging
    # graphs alike. A set that holds exactly the needed ones keeps its
    # selection unchanged.
    select_correlations(node_task_data_mapping, correlation_selections)

    if kept.get("wideband_primary_beam") == "in_place":
        start = time.time()
        _create_wideband_primary_beam_cache_store(
            image_store,
            img_xds,
            image_params["frequency_coords"],
            correlation_coords,
            single_precision_image,
            compressor,
        )
        timing_distributed_application["T_create_in_place_widebandpb_cache"] = (
            time.time() - start
        )

    if kept.get("mfs_visibility_grid") == "in_place":
        start = time.time()
        _create_mfs_visibility_grid_cache_store(
            image_store,
            img_xds,
            image_params,
            correlation_coords,
            single_precision_image,
            compressor,
        )
        timing_distributed_application["T_create_in_place_visibility_cache"] = (
            time.time() - start
        )

    if kept.get("mvc_visibility_grid") == "in_place":
        start = time.time()
        _create_mvc_visibility_grid_cache_store(
            image_store,
            img_xds,
            image_params,
            image_params["frequency_coords"],
            correlation_coords,
            single_precision_image,
            compressor,
        )
        timing_distributed_application["T_create_in_place_visibility_cache"] = (
            time.time() - start
        )

    _warn_on_registered_imaging_weights(ps_xdt, processing_set_data_group_name)

    weight_cache_is_active = False
    if weight_memory_mode == "in_place":
        start = time.time()
        _create_continuum_weight_cache_store(
            ps_xdt,
            ps_store,
            image_store,
            processing_set_data_group_name,
            compressor,
        )
        timing_distributed_application["T_create_in_place_weight_cache"] = (
            time.time() - start
        )

    # The temporary disk-backed weights are removed however the run ends.
    # The input Processing Set is touched only after a successful run and only
    # when write_imaging_weights_to_ps=True.
    try:
        # Auto-detect native on-disk chunk sizes if not supplied by the caller.
        if disk_chunk_sizes == "Auto":
            disk_chunk_sizes = get_disk_chunk_sizes(ps_xdt, parallel_coords)
            logger.info("Auto-detected disk chunk sizes: " + str(disk_chunk_sizes))

        input_params["image_params"] = image_params

        task_priorities = None

        # =============================================================
        # Distributed imaging-cycle loop
        # =============================================================

        # These timing entries accumulate over all imaging cycles
        timing_distributed_application["T_create_map_reduce_append_graph"] = 0.0

        timing_distributed_application["T_generate_dask_graph"] = 0.0

        timing_distributed_application["T_compute_dask_graph"] = 0.0

        # State carried between independently computed distributed graphs.
        is_first_cycle = True
        static_xds = None
        restoration_xds = None
        model_xds = None
        model_uv_xds = None
        cycle_acceleration_state_xds = None
        observed_visibility_grid_xds = None
        observed_visibility_grid_mapping = None
        last_cycle_return_dict = None
        n_cycles = 0
        timing_graphs = []

        # =============================================================
        # Prepare imaging weights once before entering the imaging-cycle loop.
        # =============================================================

        weight_preparation_input_params = {
            "input_checked": True,
            "image_params": input_params["image_params"],
            "imaging_weights_params": imaging_weights_params,
            "input_data_store": ps_store,
            "processing_set_data_group_name": (processing_set_data_group_name),
            "instrument_polarization_basis": (instrument_polarization_basis),
            "processing_function_threads": (processing_function_threads),
            "weight_memory_mode": weight_memory_mode,
            "image_store": image_store,
            "data_group": input_params["data_group"],
            "io_engine": io_engine,
            "kernels": kernels,
        }

        if weighting in ("natural", "briggs", "briggs_abs", "uniform"):
            if weighting_scope == "global":
                (
                    weight_return_dict,
                    weight_graph_timings,
                ) = prepare_continuum_imaging_weights_global(
                    ps_xdt=ps_xdt,
                    node_task_data_mapping=node_task_data_mapping,
                    input_params=weight_preparation_input_params,
                    disk_chunk_sizes=disk_chunk_sizes,
                    processing_set_data_group_name=(processing_set_data_group_name),
                    monitor_resources_seconds=monitor_resources_seconds,
                    task_priorities=task_priorities,
                    reduce_mode=reduce_mode,
                    reduce_n_batch=reduce_n_batch,
                )
                if weight_memory_mode == "in_place":
                    weight_return_dict["weight_cache_mapping"] = None
                    weight_cache_is_active = True
            else:
                # Local weights are calculated inside every first-imaging-cycle map
                # task, returned as a cache, and reattached in later cycles.
                weight_return_dict = {"weight_cache_mapping": None}
                weight_graph_timings = {}

        accumulate_graph_timings(
            timing_distributed_application,
            weight_graph_timings,
        )
        timing_graphs.extend(weight_return_dict.pop("timing_graphs", []))

        weight_cache_mapping = weight_return_dict["weight_cache_mapping"]
        pb_cache_mapping = None

        # ---------------------------------------------------------
        # Main loop
        # ---------------------------------------------------------

        # Model-update stopping is provisional. The next residual graph verifies
        # it and its append either continues cleaning or finalizes that residual.
        while True:
            n_cycles += 1

            logger.debug(f"Starting continuum imaging cycle {n_cycles}.")

            # ---------------------------------------------------------
            # Configure the distributed residual/imaging-cycle map tasks.
            # ---------------------------------------------------------
            cycle_input_params = dict(input_params)

            cycle_input_params["is_first_cycle"] = is_first_cycle

            # Prepared once before the imaging-cycle loop. In-memory weights
            # are attached task by task below so GraphViper does not deep-copy
            # the complete all-task cache into every map-node parameter dict.
            cycle_input_params["weight_cache_is_active"] = weight_cache_is_active

            if not is_first_cycle:
                _check_cycle_inputs(
                    model_xds, model_uv_xds, static_xds, imager, n_cycles
                )

                # The model the map tasks predict from, as the imager names it.
                cycle_input_params[imager.map_task_model] = {
                    "model_xds": model_xds,
                    "model_uv_xds": model_uv_xds,
                }[imager.map_task_model]

            # During the first imaging cycle the PSF and residual Taylor products
            # are reduced. Later cycles only produce new residual products; the
            # static PSF/PB products are supplied by
            # continuum_cycle_append_node.
            reduce_input_params = {
                "imager": imager.name,
                "additive_variables": imager.additive_variables(
                    gridder, is_first_cycle, restore, imager_params
                ),
            }

            # ---------------------------------------------------------
            # Configure the global continuum model-update append node.
            # ---------------------------------------------------------
            append_input_params = {
                "input_checked": True,
                "cycle_control_params": cycle_control_params,
                "deconvolver": deconvolver,
                "processing_function_threads": processing_function_threads,
                "is_first_cycle": is_first_cycle,
                "cycle_control_state": cycle_control_state,
                "image_data_group_in_name": "residual",
                "image_data_group_out_name": "model",
                "image_params": image_params,
                "gridding_kernel_params": gridding_kernel_params,
                "gridder": gridder,
                "image_data_variables_keep": image_data_variables_keep,
                "fft_backend": fft_backend,
                "single_precision_image": single_precision_image,
                "instrument_polarization_basis": instrument_polarization_basis,
                "imager": imager.name,
                "imager_params": imager_params,
                "visibility_memory_mode": visibility_memory_mode,
                "image_store": image_store,
                "primary_beam_limit": primary_beam_limit,
                "make_primary_beam_taylor": bool(restore),
                "clean_mask": clean_mask_array,
                "auto_mask_params": auto_mask_params,
                "spectral_diagnostics": spectral_diagnostics,
                "restore": restore,
                "restoration_output": restoration_output,
                "restoring_beam": input_params["restoring_beam"],
                "cycle_acceleration": cycle_acceleration,
                "momentum_coefficient": momentum_coefficient,
                "kernels": kernels,
            }

            check_configuration_consistency(validated_stage_config, cycle_input_params)
            check_configuration_consistency(
                validated_stage_config,
                append_input_params,
                names=(
                    "image_params",
                    "cycle_control_params",
                    "deconvolver",
                    "single_precision_image",
                    "imager",
                ),
            )

            # Static products from the first cycle are required in later cycles.
            # This holds static quantities such as PSF and PB
            if not is_first_cycle:
                append_input_params["hessian_cache"] = last_cycle_return_dict.get(
                    "hessian_cache"
                )
                append_input_params["static_xds"] = static_xds
                append_input_params["model_xds"] = model_xds
                append_input_params["model_uv_xds"] = model_uv_xds
                append_input_params["cycle_acceleration_state_xds"] = (
                    cycle_acceleration_state_xds
                )
                append_input_params["deconvolution"] = last_cycle_return_dict[
                    "deconvolution"
                ]
                append_input_params["auto_mask_state"] = last_cycle_return_dict[
                    "auto_mask_state"
                ]
                if kept.get("mfs_visibility_grid") == "in_memory":
                    if observed_visibility_grid_xds is None:
                        raise RuntimeError(
                            "No cached observed-data MFS grid is available for "
                            f"imaging cycle {n_cycles}."
                        )
                    append_input_params["observed_visibility_grid_xds"] = (
                        observed_visibility_grid_xds
                    )

            # ---------------------------------------------------------
            # Execute one imaging cycle followed by one model update.
            # ---------------------------------------------------------

            # The append node completes this imaging cycle after the reduction.
            cycle_node_task_data_mapping = node_task_data_mapping
            if weight_cache_mapping is not None:
                cycle_node_task_data_mapping = mapping_with_task_caches(
                    cycle_node_task_data_mapping,
                    weight_cache_mapping,
                    "imaging_weights",
                )
            if not is_first_cycle and kept.get("wideband_primary_beam") == "in_memory":
                cycle_node_task_data_mapping = mapping_with_task_caches(
                    cycle_node_task_data_mapping,
                    pb_cache_mapping,
                    "wideband_primary_beam",
                )
            if not is_first_cycle and kept.get("mvc_visibility_grid") == "in_memory":
                cycle_node_task_data_mapping = mapping_with_task_caches(
                    cycle_node_task_data_mapping,
                    observed_visibility_grid_mapping,
                    "mvc_visibility_grid",
                )

            cycle_return_dict, graph_timings = compute_continuum_graph(
                ps_xdt=ps_xdt,
                node_task_data_mapping=cycle_node_task_data_mapping,
                cycle_input_params=cycle_input_params,
                reduce_input_params=reduce_input_params,
                disk_chunk_sizes=disk_chunk_sizes,
                processing_set_data_group_name=processing_set_data_group_name,
                monitor_resources_seconds=monitor_resources_seconds,
                task_priorities=task_priorities,
                reduce_mode=reduce_mode,
                reduce_n_batch=reduce_n_batch,
                append_node=node_tasks.imaging.continuum_cycle_append_node,
                append_input_params=append_input_params,
            )

            _record_cycle_graph_timing(
                cycle_return_dict,
                graph_timings,
                n_cycles,
                timing_distributed_application,
                timing_graphs,
            )

            # Get current status for bookkeeping
            last_cycle_return_dict = cycle_return_dict
            cycle_control_state = cycle_return_dict["cycle_control_state"]

            # ---------------------------------------------------------
            # Capture append-prepared state for the next cycle.
            # ---------------------------------------------------------
            if is_first_cycle:
                if "static_xds" not in cycle_return_dict:
                    raise KeyError(
                        "The first continuum append node did not return 'static_xds'."
                    )

                # PSF, PB and PSF sidelobe level are computed only in cycle one.
                static_xds = cycle_return_dict.pop("static_xds")
                restoration_xds = cycle_return_dict.pop("restoration_xds", None)
                weight_statistics = cycle_return_dict.pop("weight_statistics", None)

                if kept.get("mfs_visibility_grid") == "in_memory":
                    observed_visibility_grid_xds = cycle_return_dict.get(
                        "observed_visibility_grid_xds"
                    )
                    if observed_visibility_grid_xds is None:
                        raise RuntimeError(
                            "The first MFS cycle did not return its globally reduced "
                            "observed-data visibility-grid cache."
                        )

                if kept.get("mvc_visibility_grid") == "in_memory":
                    observed_visibility_grid_mapping = cycle_return_dict.get(
                        "observed_visibility_grid_mapping"
                    )
                    if observed_visibility_grid_mapping is None:
                        raise RuntimeError(
                            "The first MVC cycle did not return its task-local "
                            "observed visibility-grid caches."
                        )
                    expected_task_ids = {
                        int(task_id) for task_id in node_task_data_mapping
                    }
                    actual_task_ids = {
                        int(task_id) for task_id in observed_visibility_grid_mapping
                    }
                    if actual_task_ids != expected_task_ids:
                        raise RuntimeError(
                            "The first MVC cycle returned an incomplete observed "
                            "visibility-grid cache: "
                            f"expected={sorted(expected_task_ids)}, "
                            f"received={sorted(actual_task_ids)}."
                        )

            model_xds, model_uv_xds, cycle_acceleration_state_xds = (
                _check_appended_model_state(
                    cycle_return_dict,
                    cycle_acceleration,
                    cycle_acceleration_state_xds,
                    imager,
                )
            )

            # Locally calculated weights either return to the driver or become
            # visible through the Processing Set after the first graph completes.
            if (
                is_first_cycle
                and weight_memory_mode == "in_memory"
                and weight_cache_mapping is None
            ):
                weight_cache_mapping = cycle_return_dict.get("weight_cache_mapping")

                if weight_cache_mapping is None:
                    raise RuntimeError(
                        "The first imaging cycle did not return the locally calculated "
                        "imaging-weight cache."
                    )

                expected_task_ids = {int(task_id) for task_id in node_task_data_mapping}
                actual_task_ids = {int(task_id) for task_id in weight_cache_mapping}

                if actual_task_ids != expected_task_ids:
                    raise RuntimeError(
                        "The first imaging cycle returned an incomplete imaging-weight "
                        "cache: "
                        f"expected={sorted(expected_task_ids)}, "
                        f"received={sorted(actual_task_ids)}."
                    )

            if (
                is_first_cycle
                and weight_memory_mode == "in_place"
                and not weight_cache_is_active
            ):
                weight_cache_is_active = True

            # Store frequency-dependent primary beam in the cache if running as mvc
            if is_first_cycle and kept.get("wideband_primary_beam") == "in_memory":
                pb_cache_mapping = cycle_return_dict.get("pb_cache_mapping")
                if pb_cache_mapping is None:
                    raise RuntimeError(
                        "The first MVC imaging cycle did not return "
                        "the frequency-dependent PB cache."
                    )
                expected_task_ids = {int(task_id) for task_id in node_task_data_mapping}
                actual_task_ids = {int(task_id) for task_id in pb_cache_mapping}
                if actual_task_ids != expected_task_ids:
                    raise RuntimeError(
                        "The first MVC imaging cycle returned an incomplete primary-beam "
                        "cache: "
                        f"expected={sorted(expected_task_ids)}, "
                        f"received={sorted(actual_task_ids)}."
                    )

            is_first_cycle = False
            if cycle_return_dict["residual_converged"]:
                # Verification does not constitute a model update or consume a cycle.
                n_cycles -= 1
                final_return_dict = cycle_return_dict
                logger.debug(
                    "Continuum stopped after refreshed residual verification: "
                    f"{cycle_return_dict['stopdesc']}"
                )
                break

        _finalize_continuum_image(
            final_return_dict,
            model_xds,
            static_xds,
            restoration_xds,
            image_params,
            imager,
            deconvolver,
            restore,
            restoration_output,
            input_params["restoring_beam"],
            primary_beam_limit,
            processing_function_threads,
            fft_backend,
            timing_distributed_application,
            timing_graphs,
            kernels=kernels,
        )

        # =============================================================
        # Assemble the final application result
        # =============================================================

        return_dict = final_return_dict

        # Finalization has already installed an independent accumulated model
        # and optional restored products; avoid another full model-sized copy.

        # Final append retains cumulative deconvolution history and reports the
        # stop code from the refreshed residual, without a fictitious model update.

        return_dict["static_xds"] = static_xds
        if weight_statistics is not None:
            return_dict["weight_statistics"] = weight_statistics.sortby("frequency")
        return_dict["n_cycles"] = n_cycles
        return_dict["compute_resources"] = compute_resources

        # The initial on-disk arrays are cube-shaped NaN placeholders.  Continuum
        # finalization instead produces Taylor-term products, so replace the store
        # with the finalized dataset and let its real dimensions define the schema.
        start = time.time()
        # The kept uv grids and normalizations, in the correlation basis in
        # memory, are written in the Stokes basis of the image.
        output_image = correlation_variables_to_stokes(
            _continuum_image_for_disk(
                return_dict["image"],
                image_data_variables_keep,
            ),
            correlation_coords,
        )
        output_image.attrs.setdefault("input_validation", {})["spectral_design"] = (
            spectral_diagnostics
        )
        # So are they in the image returned.
        return_dict["image"] = correlation_variables_to_stokes(
            return_dict["image"], correlation_coords
        )
        return_dict["image"].attrs.setdefault("input_validation", {})[
            "spectral_design"
        ] = copy.deepcopy(spectral_diagnostics)
        return_dict["input_validation"] = copy.deepcopy(
            output_image.attrs["input_validation"]
        )
        if write_imaging_weights_to_ps:
            persist_start = time.time()
            _persist_continuum_weight_cache_to_processing_set(
                ps_xdt,
                ps_store,
                image_store,
                processing_set_data_group_name,
            )
            timing_distributed_application["T_persist_imaging_weights"] = (
                time.time() - persist_start
            )
        for cache_name, memory_mode in kept.items():
            if memory_mode == "in_place":
                remove_cache_group(image_store, cache_name)
        _write_continuum_image(
            output_image,
            image_store,
            fits_store,
            output_image_format,
            image_data_variables_keep,
            single_precision_image,
            ps_xdt,
            img_xds,
            input_params["restoring_beam"],
            compressor,
            start,
            timing_distributed_application,
        )
    finally:
        if weight_memory_mode == "in_place" and os.path.isdir(
            os.path.join(image_store, CONTINUUM_WEIGHT_CACHE_GROUP)
        ):
            start = time.time()
            remove_cache_group(image_store, "imaging_weights")
            timing_distributed_application["T_remove_in_place_weight_cache"] = (
                time.time() - start
            )

    _add_driver_timing(
        return_dict, timing_distributed_application, timing_graphs, application_start
    )
    return _continuum_report(
        return_dict,
        output_store,
        image_data_variables_keep,
        call_parameters,
        resolved_image_params,
        defaults,
        processing_function_threads,
        kernels=kernels,
    )


def _continuum_report(
    return_dict,
    output_store,
    image_data_variables_keep,
    call_parameters,
    resolved_image_params,
    defaults,
    processing_function_threads,
    *,
    kernels,
):
    """Keep the arguments for a later report and make the requested one."""
    report = call_parameters["report"]
    kernel_selection = None
    if kernels is not None:
        from astroviper._kernels import parse_kernels

        kernel_selection = dict(parse_kernels(kernels).selection)
    return_dict["report_arguments"] = {
        "image_store": output_store,
        "output_image_format": call_parameters["output_image_format"],
        "image_data_variables_keep": list(image_data_variables_keep),
        "parameters": call_parameters,
        "image_params": copy.deepcopy(resolved_image_params),
        "kernels": copy.deepcopy(kernels),
        "parameter_defaults": copy.deepcopy(defaults),
        "kernel_selection": kernel_selection,
        "known_sky_image": call_parameters["report_known_sky_image"],
        "fft_backend": call_parameters["fft_backend"],
        "processing_function_threads": processing_function_threads,
    }
    return_dict["report"] = None
    if report is not None:
        # The module, not its make_report: that name would be local to this whole
        # function.
        import astroviper.distributed_applications.reports.report

        return_dict["report"] = (
            astroviper.distributed_applications.reports.report.make_report(
                make_report, return_dict, report=report
            )
        )
    return return_dict


def _add_driver_timing(return_dict, timing, timing_graphs, start):
    """Give the record of a run the times of the application and of its graphs, and log both.

    Parameters
    ----------
    return_dict : dict
        The record. Changed in place: it gets ``timing_distributed_application`` and
        ``timing_graphs``.
    timing : dict
        Seconds of the steps of the application. Changed in place: it gets the total.
    timing_graphs : list of dict
        The records of the graphs.
    start : float
        Time (``time.time()``) at which the application began.
    """
    import time

    from astroviper.distributed_applications.imaging.driver_steps import (
        log_driver_timing,
    )

    end = time.time()
    timing["T_total"] = end - start
    timing["application_start_unixtime"] = start
    timing["application_end_unixtime"] = end

    # The reduce already produced ``{"timing_node_tasks", "deconvolution"}``; add
    # the driver-level timing so the full return dict carries timing for both the
    # distributed application (this driver) and the per-chunk node tasks.
    return_dict["timing_distributed_application"] = timing
    return_dict["timing_graphs"] = timing_graphs

    # Driver-level ("distributed application") timing breakdown.
    log_driver_timing(
        timing,
        DISTRIBUTED_APPLICATION_TIMING_PHASES,
        DISTRIBUTED_APPLICATION_TIMING_TOTAL_KEY,
    )

    _log_continuum_task_timing(timing_graphs, return_dict)


@shares_param_docs
@toolviper.utils.parameter.validate(config_dir=_PARAM_CONFIG_DIR)
def make_report(
    return_dict: dict,
    report: str = "html",
    known_sky_image: str | None = None,
    figure_formats: tuple[str, ...] = ("png",),
) -> str | None:
    """Make the report of an ``image_continuum_single_field`` run from its return dict.

    A run given ``report`` makes its report with this function once its output is written,
    through :func:`astroviper.distributed_applications.reports.report.make_report`, which
    logs a failure and keeps the results. Called after the run, it makes the report of a run
    made without ``report``, again in another format, or after a report failed, also in
    another session from a return dict saved with ``pickle``. It passes ``return_dict`` and
    its ``"report_arguments"`` to
    :func:`~astroviper.distributed_applications.imaging.reports_generation.image_continuum_single_field_report.image_continuum_single_field_report`.

    Parameters
    ----------
    return_dict : dict
        The dict the distributed application returned, with or without
        ``report`` (also a copy saved with ``pickle``, when everything in its
        ``"report_arguments"`` pickles): its results and ``"report_arguments"``,
        what the report reads besides them. It is not modified.
    report : str, optional
        The report to make: ``"html"`` (default; one self contained file) or
        ``"pdf"``, written where a run of the application with this
        ``report`` writes it, or ``"notebook"``, displayed in the calling
        Jupyter notebook.
    known_sky_image : str, optional
        An image of the known sky in Jy/pixel, as for ``report_known_sky_image`` of the
        application. ``None`` (default): the ``report_known_sky_image`` of the run.
    figure_formats : sequence of {"png", "pdf"}, optional
        The files that the report writes of each figure into
        ``<name>_report_files/figures``. Default ``("png",)``. For memos
        ``("png", "pdf")``: the text and the lines of a PDF file are vectors.
        With the PDF files the report takes up to one and a half times as long.

    Returns
    -------
    str or None
        The path of the report written, ``<name>_report.html`` or ``<name>_report.pdf``
        next to the image store (``field.img.zarr`` gives ``field.img_report.html``),
        replacing a report there; its figures as files are in ``<name>_report_files``. ``None`` for
        ``"notebook"``.

    Raises
    ------
    toolviper.utils.parameter.ParameterError
        A ``ValueError``, from the ``"make_report"`` block of the module's schema:
        ``report`` is not ``"html"``, ``"pdf"`` or ``"notebook"``, ``known_sky_image`` is
        not a str or ``None``, ``figure_formats`` holds something else than ``"png"`` and
        ``"pdf"``, or ``return_dict`` is not a dict holding ``"report_arguments"``.

    See Also
    --------
    image_continuum_single_field : The run, which makes this report with ``report``.
    astroviper.distributed_applications.imaging.reports_generation.image_continuum_single_field_report.image_continuum_single_field_report

    Notes
    -----
    With beam models the report uses the local Taylor normalization. To compare with a
    known sky later, supply ``report`` or ``report_known_sky_image`` at imaging time so
    the run keeps the sums of weights for each channel and antenna pair.

    Without beam models a run without ``report`` records less. Its report leaves out the
    noise that the weights give and the counts of the samples beyond the uv grid. The
    Taylor terms of a known sky and the error of the spectral index depend on the weights of
    the channels. The report of such a run takes the most equal weights that have the
    moments of its point spread functions.

    The images are those of ``return_dict["image"]``. With a copy of the dict without this
    entry, which is large, the report takes them from the files that the run wrote.

    Import this function with ``from ... import make_report``, as in the Examples: the
    package ``astroviper.distributed_applications.imaging`` binds the function
    ``image_continuum_single_field`` over the module's name.

    Examples
    --------
    >>> from astroviper.distributed_applications.imaging.image_continuum_single_field import (
    ...     make_report,
    ... )
    >>> path = make_report(return_dict, report="pdf")  # doctest: +SKIP
    >>> path = make_report(
    ...     return_dict, known_sky_image="sky.img.zarr", figure_formats=("png", "pdf")
    ... )  # doctest: +SKIP
    """
    # Imported here: only a report needs it.
    from astroviper.distributed_applications.imaging.reports_generation.image_continuum_single_field_report import (
        image_continuum_single_field_report,
    )

    arguments = dict(return_dict["report_arguments"])
    if known_sky_image is not None:
        arguments["known_sky_image"] = known_sky_image
    return image_continuum_single_field_report(
        return_dict, report=report, figure_formats=figure_formats, **arguments
    )


def _kept_continuum_image_variables(
    image_data_variables_keep,
    image_params,
    restore,
    restoration_output,
    restoring_beam,
    uses_beam_models=False,
):
    """The image variables the continuum driver keeps: those asked for, with beam models
    the number of the Taylor terms, and the spectral and restored products of a restore.

    Parameters
    ----------
    image_data_variables_keep : list of str
        The variables asked for; not modified.
    image_params : dict
        The image parameters; ``n_taylor_terms`` is read only with a restore.
    restore : bool
        Whether the run restores.
    restoration_output : {"apparent", "primary_beam_corrected", "both"}
        The restored images of a restore.
    restoring_beam : list of float or None
        The restoring beam of a restore.
    uses_beam_models : bool, optional
        Whether the imager uses beam models: the number of the Taylor terms then changes
        over the image.

    Returns
    -------
    list of str
        ``image_data_variables_keep`` itself if nothing is added; otherwise a new list of
        its variables followed by the added ones.
    """
    if uses_beam_models and "n_taylor_terms" not in image_data_variables_keep:
        image_data_variables_keep = [*image_data_variables_keep, "n_taylor_terms"]
    # When restoring, ensure the derived spectral products are written without
    # retaining the intermediate apparent restored Taylor image.
    if restore:
        n_taylor_terms = image_params["n_taylor_terms"]
        spectral_products = ("alpha", "alpha_error") if n_taylor_terms >= 2 else ()
        if n_taylor_terms >= 3:
            spectral_products += ("beta",)
        image_data_variables_keep = list(image_data_variables_keep) + [
            product
            for product in spectral_products
            if product not in image_data_variables_keep
        ]
    if restore:
        restored_products = {
            "apparent": ("sky_restored_flat_noise",),
            "primary_beam_corrected": ("sky_restored_flat_sky",),
            "both": ("sky_restored_flat_noise", "sky_restored_flat_sky"),
        }[restoration_output]
        # A restore records the beam it applied, a restore to a target beside
        # the PSF beam.
        restored_products += ("beam_fit_params_sky_restored",)
        if restoring_beam is not None:
            restored_products += ("beam_fit_params_point_spread_function",)
        image_data_variables_keep = list(image_data_variables_keep) + [
            key for key in restored_products if key not in image_data_variables_keep
        ]
    return image_data_variables_keep


def _warn_on_registered_imaging_weights(ps_xdt, processing_set_data_group_name):
    """Warn when the data group of a measurement set registers imaging
    weights, which the run does not use.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        The processing set.
    processing_set_data_group_name : str
        The data group of the measurement sets that the run images.
    """
    import toolviper.utils.logger as logger

    # Imaging weights already registered in the data group (kept or left
    # behind by an earlier run, or written by another tool) are not used.
    registered_weight_names = set()
    for ms_xdt in ps_xdt.values():
        data_group = ms_xdt.dataset.attrs["data_groups"].get(
            processing_set_data_group_name, {}
        )
        if "weight_imaging" in data_group:
            registered_weight_names.add(data_group["weight_imaging"])
    if registered_weight_names:
        logger.warning(
            f"Data group {processing_set_data_group_name!r} registers the imaging "
            f"weights {sorted(registered_weight_names)}. They are not used: this "
            "run calculates its own imaging weights from imaging_weights_params."
        )


def _check_cycle_inputs(model_xds, model_uv_xds, static_xds, imager, n_cycles):
    """Refuse an imaging cycle after the first when the state that the earlier
    cycles returned is missing.

    Parameters
    ----------
    model_xds : xarray.Dataset or None
        The accumulated model.
    model_uv_xds : xarray.Dataset or None
        The Fourier-domain model, which MFS needs.
    static_xds : xarray.Dataset or None
        The static products of the first imaging cycle.
    imager : type
        The continuum imager of the run (a class of
        :data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`).
    n_cycles : int
        The number of the imaging cycle.

    Raises
    ------
    RuntimeError
        When the accumulated model, the Fourier-domain model of MFS or the
        static products are missing.
    """
    if model_xds is None:
        raise RuntimeError(
            f"No accumulated continuum model is available for imaging cycle {n_cycles}."
        )

    if imager.map_task_model == "model_uv_xds" and model_uv_xds is None:
        raise RuntimeError("No Fourier-domain MFS model is available.")

    if static_xds is None:
        raise RuntimeError(
            f"No static continuum products are available for imaging cycle {n_cycles}."
        )


def _record_cycle_graph_timing(
    cycle_return_dict, graph_timings, n_cycles, timing, timing_graphs
):
    """Add the timing of an imaging cycle's graph to the driver's timing and
    append the graph's timing record.

    ``timing`` and ``timing_graphs`` are updated in place.

    Parameters
    ----------
    cycle_return_dict : dict
        The result of the graph; ``residual_converged`` marks the final
        residual graph.
    graph_timings : dict
        The timing of the graph.
    n_cycles : int
        The number of the imaging cycle.
    timing : dict
        The driver's timing; the graph's timing is added.
    timing_graphs : list of dict
        The timing records of the graphs; the graph's record is appended.
    """
    # Gather timing information while retaining this graph's task stream.
    accumulate_graph_timings(
        timing,
        graph_timings,
    )
    is_final_graph = bool(cycle_return_dict["residual_converged"])
    if is_final_graph:
        graph_stage = "final residual"
    else:
        graph_stage = f"imaging cycle {n_cycles} (residual + model update)"
    record = graph_timing_record(
        graph_stage,
        cycle_return_dict,
        graph_timings,
        stage_kind="final" if is_final_graph else "imaging_cycle",
        includes_restoration=False,
    )
    if record is not None:
        timing_graphs.append(record)


def _check_appended_model_state(
    cycle_return_dict, cycle_acceleration, cycle_acceleration_state_xds, imager
):
    """Check the model state that the append node of an imaging cycle
    returned; with Nesterov momentum, warn when momentum switched off on
    further planes.

    Parameters
    ----------
    cycle_return_dict : dict
        The result of the imaging cycle's graph.
    cycle_acceleration : {"none", "conjugate_gradient", "nesterov_momentum"}
        The cycle acceleration.
    cycle_acceleration_state_xds : xarray.Dataset or None
        The cycle-acceleration state of the previous imaging cycle.
    imager : type
        The continuum imager of the run (a class of
        :data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`).

    Returns
    -------
    model_xds : xarray.Dataset or None
        The accumulated model.
    model_uv_xds : xarray.Dataset or None
        The Fourier-domain model of MFS.
    cycle_acceleration_state_xds : xarray.Dataset or None
        The cycle-acceleration state of this imaging cycle.

    Raises
    ------
    KeyError
        When the result holds no ``model_xds`` or no ``model_uv_xds``.
    RuntimeError
        When MFS returns no Fourier-domain model, or MVC returns one.
    """
    if "model_xds" not in cycle_return_dict:
        raise KeyError(
            "The continuum append node did not return accumulated 'model_xds' state."
        )
    if "model_uv_xds" not in cycle_return_dict:
        raise KeyError("The continuum append node did not return 'model_uv_xds' state.")

    model_xds = cycle_return_dict["model_xds"]
    model_uv_xds = cycle_return_dict["model_uv_xds"]
    if cycle_acceleration == "nesterov_momentum":
        _warn_on_disabled_momentum(
            cycle_acceleration_state_xds,
            cycle_return_dict.get("cycle_acceleration_state_xds"),
        )
    cycle_acceleration_state_xds = cycle_return_dict.get("cycle_acceleration_state_xds")

    if imager.map_task_model == "model_uv_xds" and model_uv_xds is None:
        raise RuntimeError(
            "The MFS append node did not prepare the Fourier-domain model."
        )
    if imager.map_task_model != "model_uv_xds" and model_uv_xds is not None:
        raise RuntimeError("The MVC append node returned unexpected MFS UV state.")
    return model_xds, model_uv_xds, cycle_acceleration_state_xds


def _finalize_continuum_image(
    final_return_dict,
    model_xds,
    static_xds,
    restoration_xds,
    image_params,
    imager,
    deconvolver,
    restore,
    restoration_output,
    restoring_beam,
    primary_beam_limit,
    processing_function_threads,
    fft_backend,
    timing,
    timing_graphs,
    *,
    kernels: str | dict | None = None,
):
    """Finalize the image of the final residual graph: without a restore and
    without restoration state, install the accumulated model into it;
    otherwise run the finalization graph, which also restores it with a
    restore.

    ``final_return_dict``, ``timing`` and ``timing_graphs`` are updated in
    place.

    Parameters
    ----------
    final_return_dict : dict
        The result of the final residual graph; its ``image`` is finalized.
    model_xds : xarray.Dataset
        The accumulated model.
    static_xds : xarray.Dataset
        The static products of the first imaging cycle.
    restoration_xds : xarray.Dataset or None
        The restoration state of the first imaging cycle.
    image_params : dict
        The resolved image parameters.
    imager : type
        The continuum imager of the run (a class of
        :data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`).
    deconvolver : str
        The deconvolver.
    restore : bool
        Whether the run restores.
    restoration_output : {"apparent", "primary_beam_corrected", "both"}
        The restored images of a restore.
    restoring_beam : list of float or None
        The restoring beam, as the node tasks take it.
    primary_beam_limit : float
        The primary-beam cutoff.
    processing_function_threads : int
        The threads of the processing functions.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        The FFT library.
    timing : dict
        The driver's timing: ``T_install_final_model``, or the finalization
        graph's timing added.
    timing_graphs : list of dict
        The timing records of the graphs; the finalization graph's is appended.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    import time

    if not restore and restoration_xds is None:
        # MFS without restoration has no remaining image-domain science.
        # Install the accumulated model locally and avoid transferring the
        # complete image and model through an otherwise one-node graph.
        start = time.time()
        imager.install_model(final_return_dict["image"], model_xds)
        final_return_dict["model_xds"] = model_xds
        final_return_dict["timing_restore"] = None
        timing["T_install_final_model"] = time.time() - start
    else:
        # Restoration and final-only PB products run in one distributed node.
        # Send only the image/model/static state this node actually uses.
        final_payload = {"image": final_return_dict["image"]}
        final_params = {
            "prepared_continuum_image": True,
            # A prepared final image already contains PSF/beam-fit products.
            # Only the correlation-basis common PB is needed to label the MVC
            # diagnostic; do not send its large G/C preconditioner cache again.
            "static_xds": static_xds[["PRIMARY_BEAM"]],
            "restoration_xds": restoration_xds,
            "model_xds": model_xds,
            "image_params": image_params,
            "imager": imager.name,
            "deconvolver": deconvolver,
            "restore": restore,
            "restoration_output": restoration_output,
            "restoring_beam": restoring_beam,
            "primary_beam_limit": primary_beam_limit,
            "processing_function_threads": processing_function_threads,
            "fft_backend": fft_backend,
            "kernels": kernels,
        }
        finalized, final_timings = compute_continuum_finalization_graph(
            final_payload, final_params
        )
        final_return_dict.update(finalized)
        accumulate_graph_timings(timing, final_timings)
        record = graph_timing_record(
            "restoration" if restore else "finalization",
            {"timing_finalization": finalized["timing_finalization"]},
            final_timings,
            stage_kind="final",
            includes_restoration=restore,
            timing_key="timing_finalization",
        )
        if record is not None:
            timing_graphs.append(record)


def _write_continuum_image(
    output_image,
    image_store,
    fits_store,
    output_image_format,
    image_data_variables_keep,
    single_precision_image,
    ps_xdt,
    img_xds,
    restoring_beam,
    compressor,
    start,
    timing,
):
    """Write the final continuum image: its FITS files in place of the working
    Zarr store, or the Zarr store with its metadata consolidated.

    Parameters
    ----------
    output_image : xarray.Dataset
        The image to write.
    image_store : str
        The working Zarr store.
    fits_store : str
        The directory of the FITS files.
    output_image_format : {"zarr", "fits"}
        The format of the output image.
    image_data_variables_keep : list of str
        The kept image variables.
    single_precision_image : bool
        Whether the image is written in single precision.
    ps_xdt : xarray.DataTree
        The processing set; the FITS files name the telescope of its first
        measurement set.
    img_xds : xarray.Dataset
        The empty image dataset; the FITS files take its frequency attributes.
    restoring_beam : list of float or None
        The restoring beam, as the node tasks take it.
    compressor : object
        The compressor of the Zarr store.
    start : float
        The ``time.time()`` at which ``T_write_final_image`` starts.
    timing : dict
        The driver's timing: ``T_write_final_image`` set, and for a Zarr store
        ``T_consolidate_metadata``.
    """
    import time

    from xradio.image import write_image

    if output_image_format == "fits":
        import shutil

        # The working Zarr store (and its caches) is replaced by the FITS
        # files of the finished image.
        output_image = output_image.load()
        shutil.rmtree(image_store)
        if os.path.lexists(fits_store):
            shutil.rmtree(fits_store)
        _write_continuum_fits(
            fits_store,
            output_image,
            image_data_variables_keep,
            not single_precision_image,
            next(iter(ps_xdt.values()))
            .dataset.attrs.get("observation_info", {})
            .get("telescope_name")
            or "UNKNOWN",
            img_xds.frequency.attrs,
            restoring_beam=restoring_beam,
        )
        timing["T_write_final_image"] = time.time() - start
    else:
        write_image(
            output_image,
            imagename=image_store,
            out_format="zarr",
            overwrite=True,
            compressor=compressor,
        )
        timing["T_write_final_image"] = time.time() - start

        # Consolidate metadata
        start = time.time()
        zarr.consolidate_metadata(image_store)
        timing["T_consolidate_metadata"] = time.time() - start


def _log_continuum_task_timing(timing_graphs, return_dict):
    """Log the timing of the node tasks of every graph and the summed timing of
    the model updates.

    Parameters
    ----------
    timing_graphs : list of dict
        The timing records of the graphs.
    return_dict : dict
        The driver's result; its ``timing_node_tasks`` are logged when no
        record holds node-task timing.
    """
    import toolviper.utils.logger as logger

    from astroviper.processing_functions.imaging.utils import (
        CONTINUUM_IMAGING_TIMING_PHASES,
        CONTINUUM_MODEL_UPDATE_TIMING_PHASES,
        IMAGING_TIMING_TOTAL_KEY,
    )
    from astroviper.utils.timing import format_timing_summary, node_task_timing_table

    # Summarize every map task of every graph; ``timing_node_tasks`` of the
    # result holds the last residual-update graph only.
    timing_node_tasks = combine_graph_timing_frames(
        timing_graphs,
        "timing_node_tasks",
    )
    if timing_node_tasks is None:
        timing_node_tasks = return_dict["timing_node_tasks"]
    logger.info(
        f"AstroVIPER continuum task timing over all {len(timing_node_tasks)} graph "
        "tasks (seconds)\n"
        + node_task_timing_table(
            timing_node_tasks,
            CONTINUUM_IMAGING_TIMING_PHASES,
            total_key=IMAGING_TIMING_TOTAL_KEY,
        ).to_string(float_format="{:.3f}".format)
    )

    timing_model_updates = combine_graph_timing_frames(
        timing_graphs,
        "timing_model_update",
    )
    if timing_model_updates is not None:
        logger.info(
            format_timing_summary(
                timing_model_updates.sum(numeric_only=True).to_dict(),
                CONTINUUM_MODEL_UPDATE_TIMING_PHASES,
                total_key="T_model_update_node_task",
                title="AstroVIPER continuum model-update timing (all cycles, seconds)",
            )
        )
