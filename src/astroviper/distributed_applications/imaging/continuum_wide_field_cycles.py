"""A continuum image with beam models: from the opened data to the finished image store.

:func:`run_wide_field_imaging` is what
:func:`~astroviper.distributed_applications.imaging.image_continuum_single_field.run_continuum_imaging`
does for an imager with beam models. :func:`run_wide_field_cycles` computes the graphs between
the first and the last write: the setup, the point spread functions of the regions, the
imaging cycles and the conclusion, with the nodes of
:mod:`~astroviper.node_tasks.imaging.image_continuum_wide_field`.
"""

import copy
import os
import shutil
import time

import numpy as np
import pandas as pd
import toolviper.utils.logger as logger
import xarray as xr
import zarr

import astroviper.node_tasks as node_tasks
from astroviper.distributed_applications.imaging.continuum_timing import (
    accumulate_graph_timings,
    graph_timing_record,
)
from astroviper.distributed_applications.imaging.image_continuum_single_field import (
    _create_continuum_weight_cache_store,
    _persist_continuum_weight_cache_to_processing_set,
    _warn_on_registered_imaging_weights,
    _write_continuum_fits,
    compute_continuum_finalization_graph,
    compute_continuum_graph,
    prepare_continuum_imaging_weights_global,
)
from astroviper.node_tasks.imaging.image_continuum_wide_field import OF_MODEL_UPDATE
from astroviper.utils.io.continuum_cache import (
    BEAM_MODEL_CACHES,
    cache_array_dims,
    remove_cache_entry,
    remove_cache_group,
    replace_cache_group,
    write_cache_planes,
)

# Each Taylor term gets at least so many image channels.
_CHANNELS_OF_TERM = 4
# An image that has the axis of the Taylor terms, or of the orders of the PSF.
_AXES_OF_TERMS = {
    "SKY_RESIDUAL": "taylor_term",
    "SKY_MODEL": "taylor_term",
    "POINT_SPREAD_FUNCTION": "psf_taylor_order",
}
# The parameters that the nodes take as the application got them.
_NODE_PARAMS = (
    "auto_mask_params",
    "beam_model_map",
    "beam_models",
    "beam_params",
    "compressor",
    "data_effects",
    "deconvolver",
    "fft_backend",
    "gridder",
    "gridding_kernel_params",
    "image_data_variables_keep",
    "imager",
    "imaging_weights_params",
    "instrument_polarization_basis",
    "io_engine",
    "kernels",
    "parallactic_angle_site",
    "pointing",
    "processing_function_threads",
    "processing_set_data_group_name",
    "restoration_output",
    "restore",
    "single_precision_image",
    "sky_components",
    "task_time_kill_switch_seconds",
    "visibility_prediction_params",
)
# What the map tasks do not read of ``taylor_normalization_xds``. It can have more than 10 MB,
# and each task gets a copy of the rest.
_NOT_FOR_REGIONS = ("CHANNEL_BEAM", "FLAT_NOISE_MATRIX", "TAYLOR_NOISE_MOMENTS")
_NOT_FOR_RESIDUAL_UPDATE = (
    "FLAT_NOISE_MATRIX",
    "TAYLOR_FIT_WEIGHT",
    "TAYLOR_MOMENTS",
    "TAYLOR_NOISE_MOMENTS",
)


def run_wide_field_imaging(ps_xdt, config, timing):
    """Make a continuum image with beam models, once the data are open.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        The Measurement Sets of ``ps_store``.
    config : dict
        The arguments of ``run_continuum_imaging`` after its checks, with
        ``cycle_control_params`` complete. Beside them ``clean_mask_array`` (the mask of the
        user or ``None``), ``correlation_selections`` (for each Measurement Set the
        correlations that the image needs) and ``fits_store``.
    timing : dict
        The times of the application. Changed in place.

    Returns
    -------
    dict
        What the application returns, without its times.

    Raises
    ------
    ValueError
        If the data do not fit the image or the beam models, or if a stage does not fit into
        the memory of a worker. Nothing is written then.
    """
    from astroviper.processing_functions.imaging.config_check.common import (
        imaging_weighting_scope,
    )
    from astroviper.utils.data_partitioning import get_compute_resources
    from astroviper.utils.io.image_store import write_zarr_image_store

    start = time.time()
    compute_resources = get_compute_resources(
        "dask", config["processing_function_threads"]
    )
    timing["T_get_compute_resources"] = time.time() - start
    config = {**config, "compute_resources": compute_resources}
    img_xds, image_channels, params, stage_memory, phase_centers = _prepare_run(
        ps_xdt, config, timing
    )
    # The comparison with a known sky needs the sums of each image channel.
    params["keep_weight_sums"] = (
        config.get("report") is not None
        or config.get("report_known_sky_image") is not None
    )
    # Without a density the weights of a block are made again from its data.
    params["caches_imaging_weights"] = (
        config["imaging_weights_params"].get("weighting", "natural") != "natural"
        or config["write_imaging_weights_to_ps"]
    )

    start = time.time()
    # The image has one frequency, that of its Taylor terms.
    empty_xds = img_xds.isel(frequency=[0]).assign_coords(
        frequency=[params["image_params"]["reference_frequency"]]
    )
    empty_xds.frequency.attrs = dict(img_xds.frequency.attrs)
    image_store = write_zarr_image_store(
        empty_xds, config["image_store"], overwrite=config["overwrite"]
    )
    params["image_store"] = image_store
    timing["T_write_empty_image"] = time.time() - start
    group_name = config["processing_set_data_group_name"]
    _warn_on_registered_imaging_weights(ps_xdt, group_name)
    try:
        for name in BEAM_MODEL_CACHES:
            replace_cache_group(image_store, name)
        clean_mask = config["clean_mask_array"]
        params["has_clean_mask"] = clean_mask is not None
        if clean_mask is not None:
            write_cache_planes(
                image_store, "clean_mask", "user", clean_mask[None, None, None]
            )
        timing_graphs = []
        if params["caches_imaging_weights"]:
            start = time.time()
            _create_continuum_weight_cache_store(
                ps_xdt,
                config["ps_store"],
                image_store,
                group_name,
                config["compressor"],
                has_type_of_input=True,
            )
            timing["T_create_in_place_weight_cache"] = time.time() - start
        graph_options = {
            name: config[name]
            for name in ("reduce_mode", "reduce_n_batch", "monitor_resources_seconds")
        }
        if imaging_weighting_scope(config["imaging_weights_params"]) == "global":
            weight_params = {**params, "weight_memory_mode": "in_place"}
            weights, seconds = prepare_continuum_imaging_weights_global(
                ps_xdt=ps_xdt,
                node_task_data_mapping=dict(enumerate(image_channels)),
                input_params=weight_params,
                disk_chunk_sizes=None,
                processing_set_data_group_name=group_name,
                task_priorities=None,
                **graph_options,
            )
            accumulate_graph_timings(timing, seconds)
            timing_graphs += weights["timing_graphs"]
        result = run_wide_field_cycles(
            image_channels, params, timing, timing_graphs, **graph_options
        )
        if config["write_imaging_weights_to_ps"]:
            start = time.time()
            _persist_continuum_weight_cache_to_processing_set(
                ps_xdt, config["ps_store"], image_store, group_name
            )
            timing["T_persist_imaging_weights"] = time.time() - start
    finally:
        start = time.time()
        for name in (*BEAM_MODEL_CACHES, "imaging_weights"):
            remove_cache_group(image_store, name)
        # Its list of all arrays was last written while they were there.
        zarr.consolidate_metadata(image_store)
        timing["T_remove_in_place_weight_cache"] = time.time() - start

    start = time.time()
    stage_memory["peak_resident_bytes"] = pd.Series(result.pop("peak_memory"))
    static_xds = result["static_xds"].assign_coords(empty_xds.coords)
    static_xds.attrs = {
        **empty_xds.attrs,
        **static_xds.attrs,
        # That of the whole band, not that of one image channel from the setup.
        "measurement_equation": empty_xds.attrs["measurement_equation"],
    }
    result["static_xds"] = static_xds
    image = _finish_image(image_store, static_xds, config, ps_xdt)
    timing["T_write_final_image"] = time.time() - start
    if phase_centers is not None:
        result["phase_centers"] = phase_centers
    return {
        "image": image,
        **result,
        "timing_graphs": timing_graphs,
        "stage_memory": stage_memory,
        "compute_resources": compute_resources,
        "input_validation": copy.deepcopy(static_xds.attrs["input_validation"]),
        "measurement_equation": copy.deepcopy(static_xds.attrs["measurement_equation"]),
        "taylor_terms": copy.deepcopy(static_xds.attrs["taylor_terms"]),
    }


def _prepare_run(ps_xdt, config, timing):
    """All that is known before the first write: the empty image with its channels, what of
    the data belongs to each of them, the parameters of the nodes, the memory of each stage,
    and the phase centres of a mosaic or ``None``."""
    from astroviper.distributed_applications.imaging.continuum_task_memory import (
        divide_continuum_work,
    )
    from astroviper.distributed_applications.imaging.driver_steps import (
        check_task_inputs,
        get_data_group_of_tasks,
        make_empty_image_xds,
        make_frequency_parallel_coords,
        map_tasks_to_input,
        select_correlations,
        select_integrations,
    )
    from astroviper.node_tasks.imaging.config_check import preflight_wide_field_inputs
    from astroviper.processing_functions.coordinates.observation_geometry import (
        phase_center_frame,
    )
    from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
        check_selected_samples,
    )
    from astroviper.processing_functions.imaging.config_check.wide_field import (
        prediction_params_of_tasks,
    )
    from astroviper.processing_functions.imaging.imager_registry import imaging_mode
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        make_frequency_groups,
    )

    mode = imaging_mode(config["imager"])
    group_name = config["processing_set_data_group_name"]
    requested = np.asarray(config["image_params"]["frequency_coords"], dtype=float)
    band, first_channels = _select_band(ps_xdt, requested)
    check_selected_samples(band)
    frequency = make_frequency_groups(
        np.concatenate([ms_xdt.frequency.values for ms_xdt in band.values()]),
        _CHANNELS_OF_TERM * config["image_params"]["n_taylor_terms"],
    )
    image_params = {
        # The antennas point in the frame of the image. By default it is that of the data.
        "direction_reference": phase_center_frame(
            next(iter(band.values())), group_name
        ),
        **config["image_params"],
        "frequency_coords": frequency,
    }
    config = {**config, "image_params": image_params}
    img_xds = make_empty_image_xds(
        image_params,
        config["image_data_variables_keep"],
        f"image_continuum_{mode.field_layout}",
        timing,
        spectral_reference=image_params.get("spectral_reference", "lsrk"),
    )

    # One entry for each image channel. They are put together to tasks later.
    parallel_coords, frequency_boundaries = make_frequency_parallel_coords(
        img_xds, frequency.size
    )
    mapping = map_tasks_to_input(
        parallel_coords, band, img_xds, frequency_boundaries, timing
    )
    spectral_diagnostics = check_task_inputs(
        mapping,
        band,
        {**config, "img_xds": img_xds},
        image_params=image_params,
        mode=mode,
        timing=timing,
    )
    img_xds.attrs["input_validation"] = {"spectral_design": spectral_diagnostics}
    start = time.time()
    measurement_equation, phase_centers, integrations = preflight_wide_field_inputs(
        band,
        img_xds,
        {
            **config,
            "clean_mask": config["clean_mask_array"],
            "sky_components_frequency": requested,
        },
        mode=mode,
    )
    img_xds.attrs["measurement_equation"] = measurement_equation
    config["visibility_prediction_params"] = prediction_params_of_tasks(
        config["visibility_prediction_params"], measurement_equation
    )
    timing["T_input_preflight"] += time.time() - start

    data_group = get_data_group_of_tasks(mapping, band, group_name)
    if integrations is not None:
        select_integrations(mapping, band, **integrations, pointing=config["pointing"])
    for channel in mapping.values():
        for ms_name, selection in channel["data_selection"].items():
            of_band, first = selection["frequency"], first_channels[ms_name]
            selection["frequency"] = slice(of_band.start + first, of_band.stop + first)
    select_correlations(mapping, config["correlation_selections"])
    image_channels = [
        {
            "image_channel": number,
            "task_coords": channel["task_coords"],
            "data_selection": channel["data_selection"],
        }
        for number, channel in mapping.items()
    ]
    restoring_beam = config["restoring_beam"]
    params = {name: config[name] for name in _NODE_PARAMS} | {
        "image_params": image_params,
        "input_data_store": config["ps_store"],
        "data_group": data_group,
        "cycle_control_params": {
            **config["cycle_control_params"],
            "psf_region_size": measurement_equation.get("psf_region_size"),
        },
        "primary_beam_limit": config["cycle_control_params"]["primary_beam_limit"],
        "restoring_beam": (
            None if restoring_beam is None else [float(x) for x in restoring_beam]
        ),
        "sky_components_frequency": requested,
        "input_checked": True,
    }
    config["cycle_control_params"] = params["cycle_control_params"]
    division, stage_memory = divide_continuum_work(
        ps_xdt, img_xds, image_channels, config
    )
    return img_xds, image_channels, params | division, stage_memory, phase_centers


def _select_band(ps_xdt, frequency):
    """The part of each Measurement Set whose data channels an image of ``frequency`` takes,
    and the number of its first channel. A Measurement Set without one is left out."""
    from astroviper.processing_functions.imaging.config_check.common import (
        selected_frequency_mask,
    )

    band, first_channels = {}, {}
    for ms_name, ms_xdt in ps_xdt.items():
        channels = np.flatnonzero(
            selected_frequency_mask(ms_xdt.frequency.values, frequency)
        )
        if channels.size:
            first_channels[ms_name] = int(channels[0])
            band[ms_name] = ms_xdt.isel(frequency=slice(channels[0], channels[-1] + 1))
    return band, first_channels


def run_wide_field_cycles(
    image_channels,
    params,
    timing,
    timing_graphs,
    *,
    reduce_mode="tree",
    reduce_n_batch=2,
    monitor_resources_seconds=None,
):
    """Compute the graphs of a continuum image with beam models.

    Between two graphs no image is in the memory. The nodes keep what the next graph needs in
    the image store.

    Parameters
    ----------
    image_channels : list of dict
        ``image_channel``, ``task_coords`` and ``data_selection`` of each image channel, as
        the map nodes take them.
    params : dict
        The parameters of all nodes. ``image_store`` is the empty image with the caches
        :data:`~astroviper.utils.io.continuum_cache.BEAM_MODEL_CACHES`. With
        ``keep_weight_sums`` the record has the ``weight_sums_xds`` of
        :func:`~astroviper.node_tasks.imaging.image_continuum_wide_field.continuum_wide_field_setup_append_node`.
    timing : dict
        The times of the application. Changed in place.
    timing_graphs : list of dict
        Gets the record of each graph
        (:func:`~astroviper.distributed_applications.imaging.continuum_timing.graph_timing_record`).
    reduce_mode, reduce_n_batch, monitor_resources_seconds : optional
        As for the applications.

    Returns
    -------
    dict
        The record of the run. ``warnings`` has the texts that the nodes have logged on the
        image as a whole.
    """
    from astroviper.processing_functions.imaging.residual_update.chi_squared import (
        warning_of_best_taylor_sky,
    )

    image_store = params["image_store"]
    graph_options = {
        "reduce_mode": reduce_mode,
        "reduce_n_batch": reduce_n_batch,
        "monitor_resources_seconds": monitor_resources_seconds,
    }
    records = {"timing": timing, "timing_graphs": timing_graphs, "peak_memory": {}}
    of_sums = {name: params[name] for name in ("imager", "gridder")}
    setup = _compute_graph(
        "setup",
        ("setup", "images of the setup"),
        _tasks(image_channels, params.get("n_setup_tasks", 1)),
        node_tasks.imaging.continuum_wide_field_setup_node,
        params,
        node_tasks.imaging.add_taylor_sums,
        {**of_sums, "is_first_cycle": True},
        node_tasks.imaging.continuum_wide_field_setup_append_node,
        params,
        graph_options,
        records,
    )
    static_xds, setup_products = setup["static_xds"], setup["setup_products"]
    taylor_normalization_xds = setup_products["taylor_normalization_xds"]
    if "regions_xds" in setup_products:
        regions = range(setup_products["regions_xds"].sizes["region"])
        n_tasks = min(params.get("n_region_tasks", 1), len(regions))
        region_params = {
            "static_xds": static_xds[["l", "m"]],
            "setup_products": {
                "regions_xds": setup_products["regions_xds"],
                "taylor_normalization_xds": taylor_normalization_xds.drop_vars(
                    _NOT_FOR_REGIONS
                ),
            },
            "image_store": image_store,
            "processing_set_data_group_name": params["processing_set_data_group_name"],
            "processing_function_threads": params["processing_function_threads"],
            "fft_backend": params["fft_backend"],
            "kernels": params["kernels"],
        }
        append_params = {
            **params,
            "static_xds": static_xds,
            "setup_products": setup_products,
        }
        static_xds = _compute_graph(
            "point spread functions of the regions",
            ("point spread functions of the regions", None),
            [
                {"regions": [int(region) for region in task]}
                for task in np.array_split(regions, n_tasks)
            ],
            node_tasks.imaging.taylor_region_functions_node,
            region_params,
            node_tasks.imaging.gather_region_records,
            {},
            node_tasks.imaging.continuum_wide_field_regions_append_node,
            append_params,
            graph_options,
            records,
        )["static_xds"]

    tasks = _tasks(image_channels, params.get("n_residual_update_tasks", 1))
    of_band = {
        "taylor_normalization_xds": taylor_normalization_xds.drop_vars(
            _NOT_FOR_RESIDUAL_UPDATE
        )
    }
    number, n_cycles, last_result, fit, of_prediction = 0, 0, None, [], None
    while True:
        sky_xds = None if last_result is None else last_result["sky_xds"]
        if isinstance(sky_xds, xr.Dataset):
            sky_xds = sky_xds.drop_vars(OF_MODEL_UPDATE, errors="ignore")
        residual_params = {**params, "setup_products": of_band, "sky_xds": sky_xds}
        model_params = {
            **params,
            "static_xds": static_xds,
            "setup_products": setup_products,
            "number": number,
            "last_result": last_result,
        }
        last_result = _compute_graph(
            f"residual update {number + 1}",
            ("residual update", "model update"),
            tasks,
            node_tasks.imaging.residual_update_continuum_wide_field_node,
            residual_params,
            node_tasks.imaging.add_taylor_sums,
            {**of_sums, "is_first_cycle": False},
            node_tasks.imaging.continuum_wide_field_append_node,
            model_params,
            graph_options,
            records,
            stage_kind="imaging_cycle",
        )
        fit.append((n_cycles, last_result["chi_squared"], last_result["n_valid"]))
        if number == 0:
            # Flags can leave much less to do for one image channel than for another.
            tasks = _tasks(image_channels, len(tasks), last_result["n_valid"])
        if of_prediction is None and last_result["warning_of_prediction"] is not None:
            of_prediction = last_result["warning_of_prediction"]
            logger.warning(of_prediction)
        for cache_name, name in (
            ("residual", str(number - 1)),
            ("clean_mask", str(number - 1)),
            ("sky_model", f"last_{number - 1}"),
            ("sky_model", f"best_{number - 1}"),
        ):
            remove_cache_entry(image_store, cache_name, name)
        if last_result["outcome"] == "converged":
            break
        n_cycles += last_result["outcome"] == "continue"
        number += 1

    final, seconds = compute_continuum_finalization_graph(
        {
            "static_xds": static_xds,
            "setup_products": setup_products,
            "number": number,
            "sky_xds": last_result["sky_xds"],
        },
        params,
        node_tasks.imaging.continuum_wide_field_finalize_node,
    )
    accumulate_graph_timings(timing, seconds)
    timing_graphs.append(
        graph_timing_record(
            "restoration" if params["restore"] else "finalization",
            final,
            seconds,
            stage_kind="final",
            includes_restoration=params["restore"],
            timing_key="timing_finalization",
        )
    )
    _record_peak(records["peak_memory"], "conclusion", final["timing_finalization"])
    after, chi_squared, n_valid = zip(*fit, strict=True)
    dims = ("residual_update", "image_channel")
    image_frequency = np.asarray(params["image_params"]["frequency_coords"])
    record = {
        name: last_result[name]
        for name in (
            "cycle_control_state",
            "stopcode",
            "stopdesc",
            "residual_statistics",
            "timing_node_tasks",
            "timing_model_update",
        )
    }
    if "weight_sums_xds" in setup:
        record["weight_sums_xds"] = setup["weight_sums_xds"]
    from astroviper.processing_functions.imaging.utils.wide_field_record import (
        beam_warnings,
    )

    warnings = beam_warnings(
        record["residual_statistics"],
        params["cycle_control_params"]["primary_beam_limit"],
        continuum=True,
    )
    for message in warnings:
        logger.warning(message)
    of_best_sky = warning_of_best_taylor_sky(
        last_result["model_history"]["best_models"]
    )
    return record | {
        "warnings": [
            *final["static_xds"].attrs["taylor_terms"]["warnings"],
            *warnings,
            *(text for text in (of_best_sky, of_prediction) if text is not None),
        ],
        "static_xds": final["static_xds"],
        "deconvolution": last_result["imaging_dict"],
        "n_cycles": n_cycles,
        "timing_finalization": final["timing_finalization"],
        "peak_memory": records["peak_memory"],
        "taylor_normalization_xds": taylor_normalization_xds,
        "chi_squared_xds": xr.Dataset(
            {
                "CHI_SQUARED": (dims, np.array(chi_squared)),
                "N_VALID": (dims, np.array(n_valid)),
            },
            coords={
                "n_model_updates": ("residual_update", list(after)),
                "image_frequency": ("image_channel", image_frequency),
            },
        ),
    }


def _compute_graph(
    stage,
    memory_stages,
    tasks,
    map_node,
    map_params,
    reduce_node,
    reduce_params,
    append_node,
    append_params,
    graph_options,
    records,
    stage_kind="setup",
):
    """Compute one graph and record its times and its memory.

    ``tasks`` has the parameters that differ from one map task to the next, and
    ``memory_stages`` the names of the stages of the map nodes and of the append node.
    ``records`` is changed in place."""
    result, seconds = compute_continuum_graph(
        ps_xdt=None,
        map_node=map_node,
        node_task_data_mapping=dict(enumerate(tasks)),
        cycle_input_params=map_params,
        reduce_node=reduce_node,
        reduce_input_params=reduce_params,
        append_node=append_node,
        append_input_params=append_params,
        disk_chunk_sizes=None,
        processing_set_data_group_name=map_params["processing_set_data_group_name"],
        task_priorities=None,
        **graph_options,
    )
    accumulate_graph_timings(records["timing"], seconds)
    records["timing_graphs"].append(
        graph_timing_record(stage, result, seconds, stage_kind=stage_kind)
    )
    of_maps, of_append = memory_stages
    _record_peak(records["peak_memory"], of_maps, result["timing_node_tasks"])
    for name in ("timing_append_node", "timing_model_update"):
        _record_peak(records["peak_memory"], of_append, result.get(name))
    return result


def _record_peak(peak_memory, stage, timing_df):
    """Record the largest resident memory of the processes that ran a stage. It is the largest
    since their start, so a stage has at least that of the stages before it."""
    if timing_df is not None:
        peak = int(timing_df["peak_resident_bytes"].max())
        peak_memory[stage] = max(peak, peak_memory.get(stage, 0))


def _tasks(image_channels, n_tasks, work=None):
    """The image channels, which stand side by side in the band, divided into tasks: with
    ``work``, a number for each image channel, so that the largest sum of a task is as small
    as possible, else with as many image channels each."""
    parts = np.array_split(np.arange(len(image_channels)), n_tasks)
    if work is not None:
        parts = np.split(np.arange(len(image_channels)), _ends_of_tasks(work, n_tasks))
    return [
        {"image_channels": [image_channels[number] for number in part]}
        for part in parts
    ]


def _ends_of_tasks(work, n_tasks):
    """Where to divide a list of numbers into ``n_tasks`` parts, none of them empty, with the
    smallest largest sum."""
    n = len(work)
    total = np.append(0.0, np.cumsum(work, dtype=float))
    # largest[i] is the largest sum with the first i numbers in the parts so far.
    largest, starts = np.append(np.inf, total[1:]), []
    for _ in range(n_tasks - 1):
        # [i, j]: the next part has the numbers from j to i.
        of_next = np.maximum(largest, total[:, None] - total)
        of_next[np.triu_indices(n + 1)] = np.inf
        starts.append(of_next.argmin(axis=1))
        largest = of_next.min(axis=1)
    ends = [n]
    for of_part in reversed(starts):
        ends.insert(0, int(of_part[ends[0]]))
    return ends[:-1]


def _finish_image(image_store, static_xds, config, ps_xdt):
    """Give the image store its small variables and its attributes, take out what is not
    kept, and open it. With FITS output the files take its place, and there is no image to
    return."""
    from xradio.image import open_image

    from astroviper.utils.io.image_store import (
        imaging_data_variables_and_dims_double_precision,
    )

    keep = config["image_data_variables_keep"]
    kept = {
        imaging_data_variables_and_dims_double_precision[key]["name"] for key in keep
    }
    store = zarr.open_group(image_store, mode="r+", use_consolidated=False)
    for name in list(store.array_keys()):
        if len(cache_array_dims(store[name])) > 1 and name not in kept:
            del store[name]
    small_xds = static_xds.drop_vars(set(static_xds.data_vars) - kept)
    names = {*store.array_keys(), *small_xds.data_vars}
    for name, axis in _AXES_OF_TERMS.items():
        if name in store and axis not in small_xds.coords:
            n_terms = store[name].shape[cache_array_dims(store[name]).index(axis)]
            small_xds = small_xds.assign_coords({axis: np.arange(n_terms)})
    small_xds.attrs = {
        **static_xds.attrs,
        "data_groups": {
            group_name: {
                role: name
                for role, name in data_group.items()
                if role in ("date", "description") or name in names
            }
            for group_name, data_group in static_xds.attrs["data_groups"].items()
        },
    }
    small_xds.to_zarr(image_store, mode="a", consolidated=False)
    zarr.consolidate_metadata(image_store)
    if config["output_image_format"] != "fits":
        return open_image(image_store)

    fits_store = config["fits_store"]
    part_store = f"{fits_store}.part"
    try:
        observation = next(iter(ps_xdt.values())).attrs.get("observation_info", {})
        _write_continuum_fits(
            part_store,
            open_image(image_store),
            keep,
            not config["single_precision_image"],
            observation.get("telescope_name") or "UNKNOWN",
            static_xds.frequency.attrs,
            restoring_beam=config["restoring_beam"],
        )
        shutil.rmtree(image_store)
        if os.path.lexists(fits_store):
            shutil.rmtree(fits_store)
        os.replace(part_store, fits_store)
    finally:
        shutil.rmtree(part_store, ignore_errors=True)
    logger.debug(f"The FITS images are in {fits_store}.")
    return None
