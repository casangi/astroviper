"""Check workflow capabilities and output-policy relationships."""

import numpy as np

from astroviper.processing_functions import fft
from astroviper.processing_functions.imaging.config_check.common import (
    makes_channel_images,
    require_boolean,
    require_integer,
    require_mapping,
    selected_frequency_mask,
)
from astroviper.utils.param_docs import shares_param_docs
from astroviper.utils.value_checks import require_finite_real

# ========================================================================
# Configuration checks
# ========================================================================


@shares_param_docs
def check_driver_workflow(config, *, mode, require_complete=False):
    """Validate workflow settings without modifying the configuration.

    Parameters
    ----------
    config : mapping
        Workflow configuration. Only supplied keys are checked. Residual-update
        and model-update settings are checked by their separate validators.
    mode : ImagingMode
        Imaging kind (cube or continuum) and field layout.

    require_complete : bool, optional
        Require all coordinates and cycle controls needed by a distributed driver.
        Lower-level entry points check only the configuration they receive.

    Raises
    ------
    TypeError
        If the primary-beam limit is not a real scalar.
    ValueError
        If memory mode, backend, output policy, FFT library or restoring beam is
        invalid, or if the pixels of a restored image are not square.
    NotImplementedError
        If no imager has the mode (a continuum mosaic), or for the first round of
        ``find_continuum`` in a mosaic.
    """
    # ========================================================================
    # 1. Supported workflows and restoration
    # ========================================================================

    # --- Supported imaging mode ---
    # Reject a mode that no imager has before creating outputs or a graph.
    mode.require_supported()
    require_mapping("config", config)

    # --- First round of find_continuum ---
    # Its statistics are those of an image of one field.
    if mode.field_layout == "mosaic" and (
        config.get("find_continuum_first_round")
        or config.get("find_continuum_first_round_params") is not None
    ):
        raise NotImplementedError(
            "find_continuum_first_round is not implemented for a mosaic."
        )

    # --- Processing-set memory mode ---
    # Both current imaging workflows require the general in-memory path.
    if "memory_mode" in config and config["memory_mode"] != "in_memory":
        raise ValueError("Only memory_mode='in_memory' is implemented.")

    # --- Continuum compute backend ---
    # Continuum graph execution currently implements Dask only.
    if (
        mode.imaging_kind == "continuum"
        and "compute_backend" in config
        and config["compute_backend"] != "dask"
    ):
        raise ValueError("Continuum imaging supports only compute_backend='dask'.")

    # --- Shared restoration product selector ---
    # Cube and continuum use the same three explicit output choices. Reject
    # the retired Boolean rather than silently changing the requested products.
    if "primary_beam_correction" in config:
        raise ValueError(
            "Use restoration_output; primary_beam_correction is not accepted."
        )
    if "restoration_output" in config:
        from astroviper.processing_functions.imaging.config_check.predicates import (
            check_restoration_output,
        )

        check_restoration_output(config["restoration_output"])

    # --- FFT library of the restore ---
    # Refuse an unknown or missing library before any product is restored.
    if "fft_backend" in config:
        fft.check_fft_backend(config["fft_backend"])

    # --- Primary-beam cutoff ---
    # The fractional cutoff must be one finite value in the interval [0, 1].
    if "primary_beam_limit" in config:
        from astroviper.processing_functions.imaging.config_check.predicates import (
            check_primary_beam_limit,
        )

        check_primary_beam_limit(config["primary_beam_limit"])

    # --- Restoring beam ---
    # A target beam is used only by a restore. A major axis not smaller than
    # the image is arcseconds or degrees given as radians, or a common beam
    # inflated by a failed PSF fit.
    if config.get("restoring_beam") is not None:
        from astroviper.processing_functions.imaging.config_check.predicates import (
            check_restoring_beam,
            check_restoring_beam_within_image,
        )

        check_restoring_beam(config["restoring_beam"])
        if "restore" in config and not config["restore"]:
            raise ValueError("restoring_beam requires restore=True.")
        image_params = require_mapping("image_params", config.get("image_params", {}))
        if "image_size" in image_params and "cell_size" in image_params:
            check_restoring_beam_within_image(
                config["restoring_beam"],
                image_params["image_size"],
                image_params["cell_size"],
            )

    # --- Square pixels ---
    # A dirty image and a model image may have others.
    if config.get("restore", False) or config.get("auto_mask_params") is not None:
        image_params = require_mapping("image_params", config.get("image_params", {}))
        if "cell_size" in image_params:
            from astroviper.processing_functions.imaging.config_check.predicates import (
                require_square_pixels,
            )

            require_square_pixels(image_params["cell_size"])

    # --- Cutoff of a primary-beam corrected restore to a target ---
    # Below 1e-3 the float32 rounding of the residual divided by the primary
    # beam spreads over the corrected image. The cube restores at its cycle
    # control cutoff, or at 0.2 for 0, as image_cube_single_field does.
    if config.get("restoring_beam") is not None and config.get(
        "restoration_output", "apparent"
    ) in ("primary_beam_corrected", "both"):
        from astroviper.processing_functions.imaging.config_check.predicates import (
            check_restoring_beam_primary_beam_limit,
        )

        if mode.imaging_kind == "cube":
            controls = require_mapping(
                "cycle_control_params", config.get("cycle_control_params", {})
            )
            check_restoring_beam_primary_beam_limit(
                controls.get("primary_beam_limit", 0.0) or 0.2
            )
        else:
            check_restoring_beam_primary_beam_limit(
                config.get("primary_beam_limit", 0.2)
            )

    # ========================================================================
    # 2. Configuration structure and backend settings
    # ========================================================================

    # --- Required configuration groups ---
    # A distributed driver must not defer missing input groups to a worker.
    if require_complete:
        for name in ("image_params", "imaging_weights_params", "cycle_control_params"):
            if name not in config:
                raise KeyError(f"Imaging configuration must contain {name!r}.")
            require_mapping(name, config[name])

    # --- Boolean switches ---
    # False-like strings and integers must not silently enable a different path.
    for name in (
        "input_checked",
        "calculate_auto_sensitivity",
        "report_statistics",
        "prepared_continuum_image",
        "single_precision_image",
        "restore",
        "calculate_parameters_only",
        "overwrite",
        "clear_cache",
        "vizualize_graph",
        "write_visibility_model_to_ps",
        "write_imaging_weights_to_ps",
    ):
        if name in config:
            require_boolean(name, config[name])

    # --- I/O engine of the node tasks ---
    if "io_engine" in config and config["io_engine"] not in ("chunk", "xradio"):
        raise ValueError("io_engine must be 'chunk' or 'xradio'.")

    # --- Supported graph backend ---
    # Cube supports Dask and MPI; continuum is restricted to its Dask path above.
    if "compute_backend" in config and config["compute_backend"] not in ("dask", "mpi"):
        raise ValueError(
            f"compute_backend must be 'dask' or 'mpi', got {config['compute_backend']!r}."
        )
    # --- Threads and their memory ---
    # They are read long after this, to choose the number of tasks.
    if config.get("thread_info") is not None:
        thread_info = require_mapping("thread_info", config["thread_info"])
        if not {"n_threads", "memory_per_thread"} <= set(thread_info):
            raise ValueError(
                "thread_info must have the keys 'n_threads' and 'memory_per_thread' (GiB), "
                f"got {sorted(thread_info)}."
            )
    # --- MPI cluster options ---
    # Retain options on every backend; only the cube MPI path consumes them.
    if config.get("mpi_cluster_setup") is not None:
        require_mapping("mpi_cluster_setup", config["mpi_cluster_setup"])

    # ========================================================================
    # 3. Acceleration and execution capabilities
    # ========================================================================

    # --- Imaging-cycle acceleration ---
    # An unsupported method must not silently select a plain imaging cycle.
    if "cycle_acceleration" in config:
        acceleration = config["cycle_acceleration"]
        if not isinstance(acceleration, str) or acceleration not in (
            "none",
            "conjugate_gradient",
            "nesterov_momentum",
        ):
            raise ValueError(
                "cycle_acceleration must be 'none', 'conjugate_gradient', or 'nesterov_momentum'."
            )

    # --- Momentum coefficient ---
    # Zero selects a plain step; a coefficient at or above one is not supported.
    if "momentum_coefficient" in config:
        check_momentum_coefficient(config["momentum_coefficient"])

    # --- Gridders that make the images themselves ---
    # They cannot supply or cache uv-grid products; the role constants of the
    # gridder say which uv grids it makes.
    kernel = config.get("gridding_kernel_params")
    if kernel is not None:
        require_mapping("gridding_kernel_params", kernel)
    from astroviper.processing_functions.imaging.config_check.gridding import (
        check_gridder,
    )

    gridder = config.get("gridder", "anti_alias")
    gridder_class = check_gridder(gridder)
    if (
        mode.imaging_kind == "continuum"
        and "visibility" not in gridder_class.grid_roles
        and config.get("visibility_memory_mode", "recompute") != "recompute"
    ):
        raise ValueError(
            f"gridder={gridder!r} makes no visibility grid to keep: continuum "
            "imaging requires visibility_memory_mode='recompute'."
        )
    absent_grids = {
        role
        for role in ("visibility", "uv_sampling")
        if role not in gridder_class.grid_roles
        and role not in gridder_class.grid_uv_sampling_roles
    }
    if absent_grids:
        kept = config.get("image_data_variables_keep")
        kept_grids = absent_grids & set(() if kept is None else kept)
        if kept_grids:
            raise ValueError(
                f"gridder={gridder!r} does not produce the requested uv grids: "
                f"{sorted(kept_grids)}."
            )

    # --- Field-name interface ---
    # Delphi uses the name for its phase centre. Other drivers of one field retain
    # the argument for field selection; their input must already contain one field.
    field_name = config.get("field_name")
    if field_name is not None and not isinstance(field_name, str):
        raise TypeError("field_name must be a string or None.")

    # --- Unsupported interface options ---
    # Reject requested execution paths without an implementation.
    if config.get("vizualize_graph", False) and (
        mode.imaging_kind == "continuum" or config.get("compute_backend") == "mpi"
    ):
        raise ValueError(
            "vizualize_graph is not implemented for this imaging mode/backend."
        )
    if mode.imaging_kind == "continuum" and config.get(
        "write_visibility_model_to_ps", False
    ):
        raise ValueError("Continuum write_visibility_model_to_ps is not implemented.")

    # ========================================================================
    # 4. Cache and input write-back policies
    # ========================================================================

    # --- Continuum cache policies ---
    # Only these storage policies have node-task implementations.
    if mode.imaging_kind == "continuum":
        policies = {
            "weight_memory_mode": ("in_memory", "in_place"),
            "visibility_memory_mode": ("in_memory", "in_place", "recompute"),
            "wideband_primary_beam_memory_mode": ("in_memory", "in_place", "recompute"),
        }
        for name, allowed in policies.items():
            if name in config and config[name] not in allowed:
                raise ValueError(f"{name} must be one of {allowed}.")
        if (
            config.get("write_imaging_weights_to_ps", False)
            and config.get("weight_memory_mode", "in_place") != "in_place"
        ):
            raise ValueError(
                "write_imaging_weights_to_ps requires weight_memory_mode='in_place'."
            )
        if (
            config.get("image_chunking") is not None
            or config.get("image_sharding") is not None
        ):
            raise ValueError(
                "Continuum image_chunking and image_sharding are not implemented."
            )

    # --- Cube write-back policies ---
    # The implemented in-memory cube path does not write model/weights to input.
    if mode.imaging_kind == "cube":
        for name in ("write_visibility_model_to_ps", "write_imaging_weights_to_ps"):
            if config.get(name, False):
                raise ValueError(
                    f"{name} is not implemented for the in-memory cube workflow."
                )

    # ========================================================================
    # 5. Output format and storage layout
    # ========================================================================

    # --- Concurrent sharded output ---
    # Partial shards need the direct writer; the standard writer cannot share them.
    if config.get("image_sharding") and not config.get("io_engine", "chunk") == "chunk":
        raise ValueError("image_sharding requires io_engine='chunk'.")

    # --- Output format and layout ---
    # FITS requires the direct cube writer and cannot use Zarr chunk/shard options.
    output_format = config.get("output_image_format", "zarr")
    if output_format not in ("zarr", "fits"):
        raise ValueError("output_image_format must be 'zarr' or 'fits'.")
    if output_format == "fits":
        if config.get("io_engine", "chunk") != "chunk":
            raise ValueError("FITS output requires io_engine='chunk'.")
        if config.get("image_chunking") or config.get("image_sharding"):
            raise ValueError(
                "FITS output does not support image_chunking or image_sharding."
            )

    # --- Output representation ---
    # Check known coordinates, variable roles and codecs before creating files.
    from astroviper.processing_functions.imaging.config_check.output import (
        check_kept_variables,
        check_output_codec,
        check_output_layout,
    )
    from astroviper.utils.io.chunk_io.fits_blocks import check_fits_coordinates

    image_params = require_mapping("image_params", config.get("image_params", {}))
    if mode.imaging_kind == "continuum" and "continuum_mode" in image_params:
        raise ValueError(
            "continuum_mode must be supplied at the top level, not inside image_params."
        )
    if output_format == "fits":
        # A continuum image has one plane at the reference frequency.
        check_fits_coordinates(
            image_params
            if mode.imaging_kind == "cube"
            else {k: v for k, v in image_params.items() if k != "frequency_coords"}
        )
    check_kept_variables(
        config, mode=mode, fits=output_format == "fits", distributed=require_complete
    )
    check_output_layout(config)
    check_output_codec(config)

    # ========================================================================
    # 6. Input selection, partitioning, and resource limits
    # ========================================================================

    # --- Measurement Set opening options ---
    # These keys are owned by the reader; an override would be ineffective.
    if config.get("msv2_open_options") is not None:
        options = require_mapping("msv2_open_options", config["msv2_open_options"])
        reserved = set(options) & {"array_backend", "scan_intents"}
        if reserved:
            raise ValueError(f"msv2_open_options may not set {sorted(reserved)}.")

    # --- Graph partition count ---
    # Frequency is the only implemented distributed imaging dimension.
    if config.get("n_mapping_parallelism") is not None:
        parallelism = require_mapping(
            "n_mapping_parallelism", config["n_mapping_parallelism"]
        )
        if set(parallelism) != {"frequency"}:
            raise ValueError("n_mapping_parallelism must contain only 'frequency'.")
        if parallelism["frequency"] is not None:
            require_integer(
                "n_mapping_parallelism['frequency']",
                parallelism["frequency"],
                minimum=1,
            )

    # --- Threading, reduction, and resource limits ---
    # Reject invalid scalar limits before a graph or worker is started.
    if "processing_function_threads" in config:
        require_integer(
            "processing_function_threads",
            config["processing_function_threads"],
            minimum=1,
        )
    if "reduce_mode" in config and config["reduce_mode"] not in (
        "tree",
        "single_node",
        "tree_n",
    ):
        raise ValueError("reduce_mode must be 'tree', 'single_node', or 'tree_n'.")
    if "reduce_n_batch" in config:
        require_integer("reduce_n_batch", config["reduce_n_batch"], minimum=2)
    for name in ("task_time_kill_switch_seconds", "monitor_resources_seconds"):
        if config.get(name) is not None:
            value = require_finite_real(name, config[name], scalar=True)
            if value < 0:
                raise ValueError(f"{name} must be non-negative.")
    if (
        "disk_chunk_sizes" in config
        and isinstance(config["disk_chunk_sizes"], str)
        and config["disk_chunk_sizes"] != "Auto"
    ):
        raise ValueError("disk_chunk_sizes must be 'Auto', a mapping, or None.")

    # ========================================================================
    # 7. Workflow diagnostics and shared settings
    # ========================================================================

    # --- MVC Asp significance support ---
    # MVC zeros the residual outside primary-beam support. Without a clean mask
    # or an automatic mask, Asp's outside-mask noise estimate is zero or sees
    # sidelobes, so its significance extension cannot use the intended noise
    # reference.
    # This is a diagnostic, not a prohibition of MVC Asp. Type-check the flag
    # before using it, including when this checker is called independently.
    from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
        DECONVOLVERS,
    )

    deconvolver = DECONVOLVERS.get(config.get("deconvolver"))
    if (
        mode.imaging_kind == "continuum"
        and deconvolver is not None
        and "asp_scale_significance" in deconvolver.own_controls
    ):
        controls = config.get(
            "cycle_control_params", config.get("deconvolve_params", {})
        )
        require_mapping("cycle/deconvolution controls", controls)
        significance = controls.get("asp_scale_significance", True)
        require_boolean("asp_scale_significance", significance)
        if (
            makes_channel_images(config, mode=mode)
            and significance
            and config.get("clean_mask") is None
            and config.get("auto_mask_params") is None
        ):
            import toolviper.utils.logger as logger

            logger.warning(
                "continuum_mode='mvc' with deconvolver='asp' and "
                "asp_scale_significance=True but no clean_mask: MVC sets the "
                "residual to 0 outside the primary-beam support, where Asp then "
                "measures the noise of its significance test, so that test measures "
                "no noise, or after the residual-shaped components only their "
                "sidelobes. Give a clean_mask or auto_mask_params that leaves more "
                "pixels of the primary-beam support outside it than the image has "
                "outside that support."
            )

    # --- Shared primary-beam limit ---
    # A per-cycle copy must not silently override the public application limit.
    controls = config.get("cycle_control_params", {})
    if "primary_beam_limit" in config and "primary_beam_limit" in controls:
        if config["primary_beam_limit"] != controls["primary_beam_limit"]:
            raise ValueError(
                "cycle_control_params['primary_beam_limit'] conflicts with the application primary_beam_limit."
            )


# ========================================================================
# Graph partition coverage
# ========================================================================


def check_channel_partitions(mapping, processing_set, *, image_params, mode):
    """Require exclusive and complete channel coverage before graph construction.

    Parameters
    ----------
    mapping : mapping
        GraphVIPER task mapping containing each child's positional selection.
    processing_set : mapping
        Selected Measurement Set datasets/DataTrees supplying frequency axes.
    image_params : mapping
        The common image frequency axis and, for continuum, Taylor basis.
    mode : ImagingMode
        Imaging kind and field layout.
    """

    mode.require_supported()

    # --- Intended selection ---
    # The workflow's selection policy defines which original channels appear once.
    image_frequencies = np.asarray(image_params["frequency_coords"])
    expected = {}
    counts = {}
    for name, child in processing_set.items():
        frequencies = np.asarray(child.frequency.values)
        selected = selected_frequency_mask(frequencies, image_frequencies)
        expected[name] = selected
        counts[name] = np.zeros(len(frequencies), dtype=int)

    # --- Exclusive task coverage ---
    # Repeated physical frequencies in different MSes are distinct samples;
    # repeating the same original channel index in two tasks is an error.
    for task_id, task in mapping.items():
        if "image_params" in task:
            check_configuration_consistency(
                image_params,
                task["image_params"],
                names=("n_taylor_terms", "reference_frequency"),
            )
        for name, selection in task.get("data_selection", {}).items():
            if selection is None:
                continue
            if name not in counts:
                raise ValueError(
                    f"Channel partition {task_id} refers to unknown Measurement Set {name!r}."
                )
            indices = np.arange(len(counts[name]))[
                selection.get("frequency", slice(None))
            ]
            np.add.at(counts[name], np.atleast_1d(indices), 1)

    # --- Complete coverage ---
    # Neither missing channels, repeated channels, nor extra channels are allowed.
    for name in counts:
        if not np.array_equal(counts[name], expected[name].astype(int)):
            missing = np.flatnonzero(expected[name] & (counts[name] == 0)).tolist()
            repeated = np.flatnonzero(counts[name] > 1).tolist()
            extra = np.flatnonzero(~expected[name] & (counts[name] > 0)).tolist()
            raise ValueError(
                f"Channel partition preflight failed for {name!r}: missing={missing}, repeated={repeated}, extra={extra}."
            )


# ========================================================================
# Configuration consistency between stages
# ========================================================================


def check_configuration_consistency(reference, candidate, *, names=None):
    """Reject changes to shared configuration across workflow stages.

    Parameters
    ----------
    reference, candidate : mapping
        Configurations at two stage boundaries. Inputs are not modified.
    names : iterable of str, optional
        Keys to compare; otherwise compare the shared imaging configuration.
    """

    if names is None:
        names = (
            "image_params",
            "imaging_weights_params",
            "cycle_control_params",
            "deconvolver",
            "single_precision_image",
            "imager",
        )
    for name in names:
        if (name in reference) != (name in candidate):
            raise ValueError(f"Workflow configuration changed presence of {name!r}.")
        if name not in reference:
            continue
        first, second = reference[name], candidate[name]
        if isinstance(first, dict) and isinstance(second, dict):
            check_configuration_consistency(
                first, second, names=set(first) | set(second)
            )
        elif not np.array_equal(first, second):
            raise ValueError(f"Workflow configuration changed {name!r} between stages.")


def check_momentum_coefficient(value):
    """Require finite scalar momentum in [0, 1), including for direct calls.

    Parameters
    ----------
    value : float
        Finite scalar momentum coefficient in [0, 1).

    Notes
    -----
    Zero selects a plain step. The supported momentum recurrence requires a
    coefficient below one; refuse malformed inputs before creating state.
    """
    try:
        coefficient = require_finite_real("momentum_coefficient", value, scalar=True)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "momentum_coefficient must be a real number in [0, 1)."
        ) from error
    if not 0 <= coefficient < 1:
        raise ValueError("momentum_coefficient must lie in [0, 1).")


def check_continuum_graph_arguments(append_node, append_input_params):
    """Require an append task and its parameters together before building a graph.

    Parameters
    ----------
    append_node : callable or None
        Optional task appended to the reduction graph.
    append_input_params : mapping or None
        Parameters for that task; must be supplied exactly when the task is
        supplied.

    Notes
    -----
    These are arguments of each new graph construction, so an earlier check of
    imaging parameters does not cover them.
    """
    if append_node is None and append_input_params is not None:
        raise ValueError("append_input_params was supplied without an append_node.")
    if append_node is not None and append_input_params is None:
        raise ValueError("append_node was supplied without append_input_params.")


def check_input_storage(config, *, input_is_msv2, allow_msv2=True):
    """Check storage capabilities using the format detected by the I/O layer.

    Parameters
    ----------
    config : mapping
        Input path, execution-engine switch, requested writes to input data, and, for
        imaging with beam models, the pointing and the options of the MSv2 engine.
    input_is_msv2 : bool
        Format classification already determined by the caller.
    allow_msv2 : bool, optional
        Whether this workflow supports read-only MSv2 input.

    Notes
    -----
    MSv2 is read through XRADIO's xradio_msv2 engine and is never written by an
    imaging run. Keep format detection and optional-engine imports at the
    calling layer; this validator performs no I/O.
    """
    if not input_is_msv2:
        return
    store = config.get("ps_store", "input")
    if not allow_msv2:
        raise ValueError(
            f"{store} is a Measurement Set v2; convert it with xradio.measurement_set.convert_msv2_to_processing_set and use the processing set."
        )
    if config.get("write_visibility_model_to_ps", False) or config.get(
        "write_imaging_weights_to_ps", False
    ):
        raise ValueError(
            f"write_visibility_model_to_ps and write_imaging_weights_to_ps must be False for a Measurement Set v2 ps_store ({store}): an imaging run never writes into its input Measurement Set."
        )
    options = config.get("msv2_open_options") or {}
    if (
        config.get("beam_models") is not None
        and config.get("pointing", "pointing_table") == "pointing_table"
        and not options.get("with_pointing", True)
    ):
        raise ValueError(
            f"pointing='pointing_table' needs the pointing table of {store}, which "
            "msv2_open_options={'with_pointing': False} leaves out. Use "
            "pointing='phase_center' if every antenna points at the phase centre."
        )


# ========================================================================
# Convergence-record helper arguments
# ========================================================================


def check_imaging_merge_strategy(merge_strategy):
    """Require a merge policy before inspecting convergence-record contents.

    Parameters
    ----------
    merge_strategy : {'update', 'latest', 'error'}
        Requested strategy for combining overlapping convergence records.

    Notes
    -----
    Invalid policies are configuration errors even when records are empty or
    disjoint. Actual duplicate keys remain a runtime check of the merge.
    """
    if merge_strategy not in ("update", "latest", "error"):
        raise ValueError(f"Unknown merge_strategy: {merge_strategy!r}")
