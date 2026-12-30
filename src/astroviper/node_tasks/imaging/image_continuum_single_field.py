from astroviper.node_tasks.imaging.task_input import (
    load_task_visibilities,
    make_task_image,
)
from astroviper.processing_functions.image_analysis.make_mask import (
    DEFAULT_PRIMARY_BEAM_LIMIT,
)
from astroviper.processing_functions.imaging.utils.clean_mask import install_clean_mask
from astroviper.utils.data_group_tools import set_data_group_roles_xds
from astroviper.utils.io.continuum_cache import (
    CONTINUUM_WEIGHT_CACHE_GROUP,
    CONTINUUM_WEIGHT_CACHE_VARIABLE,
    MFS_VISIBILITY_GRID_CACHE_GROUP,
    MVC_LOCAL_BEAM_STATIC_VARIABLES,
    MVC_OBSERVED_NORMALIZATION_CACHE,
    MVC_OBSERVED_VISIBILITY_CACHE,
    MVC_VISIBILITY_GRID_CACHE_GROUP,
    WIDEBAND_PRIMARY_BEAM_CACHE_GROUP,
    WIDEBAND_PRIMARY_BEAM_CACHE_VARIABLE,
    cache_array_dims,
    open_cache_group,
)
from astroviper.utils.param_docs import shares_param_docs
from astroviper.utils.task_records import (
    execution_identity,
    write_task_kill_switch_log,
)

# roles of a cached observed visibility grid
_VISIBILITY_GRID_ROLES = {
    "visibility": "VISIBILITY",
    "visibility_normalization": "VISIBILITY_NORMALIZATION",
}

###############################################################################
# Generic helper functions
###############################################################################


def prepare_continuum_result_for_transfer(result):
    """Clear cached accessors before continuum datasets cross worker boundaries.

    XRADIO accessors contain weak references that cannot be pickled. Walk
    result containers and dataset attributes, including the nested weight,
    primary-beam and visibility-grid caches. Only accessor caches are cleared;
    arrays and scientific metadata stay in place. Accessors are recreated
    lazily on the receiving worker. Repeated references are visited once.

    Parameters
    ----------
    result : object
        Node-task or reduce result: an ``xarray.Dataset``, or a ``dict``,
        ``list`` or ``tuple`` holding datasets at any depth; other values are
        left as they are. Changed in place: the cached accessors of its
        datasets are cleared.
    """
    import xarray as xr

    from astroviper.utils.data_tree import clear_cached_accessors

    seen = set()

    def clear(value):
        if not isinstance(value, xr.Dataset | dict | list | tuple):
            return
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, xr.Dataset):
            clear_cached_accessors(value)
            clear(value.attrs)
        elif isinstance(value, dict):
            for child in value.values():
                clear(child)
        else:
            for child in value:
                clear(child)

    clear(result)


def _add_task_execution_metadata(timing_df, task_start):
    """Add the common wall-clock and worker identity columns in place."""
    for key, value in {"start_unixtime": task_start, **execution_identity()}.items():
        timing_df[key] = value


def _write_continuum_weights_in_place(
    ps_xdt, image_store, io_engine, persisted_imaging_weights=None
):
    """Write task-local weights into the output cache or staged Processing Set."""
    import os

    import numpy as np

    if persisted_imaging_weights:
        from astroviper.utils.imaging_weight_persistence import (
            require_staged_weight_io,
            weight_region_selection,
        )

        xradio = require_staged_weight_io()
        for name, child in ps_xdt.items():
            transaction = persisted_imaging_weights[name]
            weight_name = next(
                group["weight_imaging"]
                for group in child.dataset.attrs["data_groups"].values()
                if group.get("weight_imaging") in child.dataset
            )
            weight = child.dataset[weight_name].transpose(*transaction["dimensions"])
            xradio.write_data_variable_region(
                transaction["store"],
                group_path=name,
                variable_name="WEIGHT_IMAGING",
                selection=weight_region_selection(child.dataset, transaction),
                data=weight.values,
                transaction=transaction,
            )
        return

    from astroviper.utils.io.continuum_cache import (
        stored_coordinate_indexer,
        write_cache_region,
    )

    cache_root = open_cache_group(
        image_store,
        "imaging_weights",
        "r+",
        "The in-place continuum weight cache is not initialized.",
    )
    for ms_name, ms_xdt in ps_xdt.items():
        data_groups = ms_xdt.dataset.attrs.get("data_groups", {})
        weight_name = next(
            (
                group.get("weight_imaging")
                for group in data_groups.values()
                if group.get("weight_imaging") in ms_xdt.dataset
            ),
            None,
        )
        if weight_name is None:
            raise RuntimeError(
                f"No calculated imaging weights are available for {ms_name!r}."
            )

        weight = ms_xdt.dataset[weight_name]
        if ms_name not in cache_root:
            raise KeyError(f"No in-place weight cache exists for {ms_name!r}.")
        ms_cache = cache_root[ms_name]
        if CONTINUUM_WEIGHT_CACHE_VARIABLE not in ms_cache:
            raise KeyError(
                f"In-place weight array {CONTINUUM_WEIGHT_CACHE_VARIABLE!r} "
                f"has not been initialized for {ms_name!r}."
            )

        target = ms_cache[CONTINUUM_WEIGHT_CACHE_VARIABLE]
        dimensions = cache_array_dims(target)
        if weight.dims != dimensions:
            raise ValueError(
                f"Calculated imaging-weight dimensions for {ms_name!r} are "
                f"{weight.dims}; expected {dimensions}."
            )

        indexers = []
        for dimension in dimensions:
            if dimension not in weight.coords or dimension not in ms_cache:
                raise KeyError(
                    f"Coordinate {dimension!r} required to write in-place "
                    f"weights for {ms_name!r} is missing."
                )
            indexers.append(
                stored_coordinate_indexer(
                    ms_cache[dimension][:],
                    weight.coords[dimension].values,
                    dimension,
                )
            )

        write_cache_region(
            io_engine,
            target,
            os.path.join(
                image_store,
                CONTINUUM_WEIGHT_CACHE_GROUP,
                ms_name,
                CONTINUUM_WEIGHT_CACHE_VARIABLE,
            ),
            indexers,
            np.asarray(weight.values),
        )


def _load_continuum_weights_in_place(
    ps_xdt,
    image_store,
    processing_set_data_group_name,
    persisted_imaging_weights=None,
):
    """Load this task's weight partition from the cache or staged Processing Set."""
    import numpy as np
    import xarray as xr

    if persisted_imaging_weights:
        from astroviper.utils.imaging_weight_persistence import (
            require_staged_weight_io,
            weight_region_selection,
        )

        xradio = require_staged_weight_io()
        weights = {}
        for name, child in ps_xdt.items():
            transaction = persisted_imaging_weights[name]
            dims = transaction["dimensions"]
            values = xradio.read_data_variable_region(
                transaction["store"],
                group_path=name,
                variable_name="WEIGHT_IMAGING",
                selection=weight_region_selection(child.dataset, transaction),
                transaction=transaction,
            )
            weights[name] = xr.Dataset(
                {
                    "WEIGHT_IMAGING": xr.DataArray(
                        values,
                        dims=dims,
                        coords={dim: child.dataset[dim] for dim in dims},
                    )
                },
                attrs={"weight_imaging_name": "WEIGHT_IMAGING"},
            )
        return _attach_imaging_weights_continuum(
            ps_xdt,
            weights,
            processing_set_data_group_name=processing_set_data_group_name,
            weight_imaging_name="WEIGHT_IMAGING",
        )

    from astroviper.utils.io.continuum_cache import stored_coordinate_indexer

    cache_root = open_cache_group(
        image_store,
        "imaging_weights",
        "r",
        "The in-place continuum weight cache is missing.",
    )
    weight_datasets = {}

    for ms_name, ms_xdt in ps_xdt.items():
        if ms_name not in cache_root:
            raise KeyError(f"No cached imaging weights exist for {ms_name!r}.")
        ms_cache = cache_root[ms_name]
        target = ms_cache[CONTINUUM_WEIGHT_CACHE_VARIABLE]
        dimensions = cache_array_dims(target)
        indexers = []
        coordinates = {}
        for dimension in dimensions:
            if dimension not in ms_xdt.dataset.coords or dimension not in ms_cache:
                raise KeyError(
                    f"Coordinate {dimension!r} required to load cached weights "
                    f"for {ms_name!r} is missing."
                )
            selected = np.asarray(ms_xdt.dataset.coords[dimension].values)
            indexers.append(
                stored_coordinate_indexer(
                    ms_cache[dimension][:],
                    selected,
                    dimension,
                )
            )
            coordinates[dimension] = ms_xdt.dataset.coords[dimension]

        values = target.oindex[tuple(indexers)]
        weight_datasets[ms_name] = xr.Dataset(
            {
                "WEIGHT_IMAGING": xr.DataArray(
                    values,
                    dims=dimensions,
                    coords=coordinates,
                    attrs=dict(target.attrs),
                )
            },
            attrs={
                "weight_imaging_name": "WEIGHT_IMAGING",
                "processing_set_data_group_name": processing_set_data_group_name,
            },
        )

    _attach_imaging_weights_continuum(
        ps_xdt,
        weight_datasets,
        processing_set_data_group_name=processing_set_data_group_name,
        weight_imaging_name="WEIGHT_IMAGING",
    )


def _extract_mvc_primary_beam_xds(img_xds, task_coords, task_id):
    """Extract and validate one task's channel-dependent MVC primary beam."""
    import numpy as np
    import xarray as xr

    image_data_groups = img_xds.attrs.get("data_groups", {})
    if "residual" not in image_data_groups:
        raise KeyError("MVC setup did not create the residual image data group.")
    primary_beam_name = image_data_groups["residual"].get("primary_beam")
    if primary_beam_name is None or primary_beam_name not in img_xds:
        raise KeyError("The MVC residual data group has no primary beam.")

    primary_beam = img_xds[primary_beam_name]
    if "frequency" not in primary_beam.dims:
        raise ValueError("The MVC primary beam must retain its frequency dimension.")
    expected_frequency = np.asarray(task_coords["frequency"]["data"], dtype=np.float64)
    actual_frequency = np.asarray(
        primary_beam.coords["frequency"].values,
        dtype=np.float64,
    )
    if not np.array_equal(actual_frequency, expected_frequency):
        raise ValueError(
            "The MVC primary-beam frequencies do not match the map-task frequencies."
        )

    return xr.Dataset(
        {
            primary_beam_name: xr.Variable(
                dims=primary_beam.dims,
                data=primary_beam.data,
                attrs=primary_beam.attrs.copy(),
            )
        },
        coords={
            dim: primary_beam.coords[dim]
            for dim in primary_beam.dims
            if dim in primary_beam.coords
        },
        attrs={
            "primary_beam_name": primary_beam_name,
            "task_id": int(task_id),
            "continuum_mode": "mvc",
        },
    )


def _write_wideband_primary_beam_in_place(primary_beam_xds, image_store, io_engine):
    """Write one task's MVC primary beam into its disjoint cache channels."""
    import os

    import numpy as np

    from astroviper.utils.io.continuum_cache import (
        stored_coordinate_indexer,
        write_cache_region,
    )

    cache = open_cache_group(
        image_store,
        "wideband_primary_beam",
        "r+",
        "The in-place MVC primary-beam cache has not been initialized.",
    )
    target = cache[WIDEBAND_PRIMARY_BEAM_CACHE_VARIABLE]
    primary_beam_name = primary_beam_xds.attrs.get(
        "primary_beam_name",
        WIDEBAND_PRIMARY_BEAM_CACHE_VARIABLE,
    )
    primary_beam = primary_beam_xds[primary_beam_name]
    dimensions = cache_array_dims(target)
    if primary_beam.dims != dimensions:
        raise ValueError(
            f"MVC primary-beam dimensions are {primary_beam.dims}; "
            f"expected {dimensions}."
        )
    frequency_indexer = stored_coordinate_indexer(
        cache["frequency"][:],
        primary_beam.coords["frequency"].values,
        "frequency",
    )
    write_cache_region(
        io_engine,
        target,
        os.path.join(
            image_store,
            WIDEBAND_PRIMARY_BEAM_CACHE_GROUP,
            WIDEBAND_PRIMARY_BEAM_CACHE_VARIABLE,
        ),
        (slice(None), frequency_indexer, slice(None), slice(None), slice(None)),
        np.asarray(primary_beam.values),
    )


def _load_wideband_primary_beam_in_place(img_xds, image_store):
    """Load only this task's MVC primary-beam channels from the image cache."""
    import numpy as np
    import xarray as xr

    from astroviper.utils.io.continuum_cache import stored_coordinate_indexer

    cache = open_cache_group(
        image_store,
        "wideband_primary_beam",
        "r",
        "The in-place MVC primary-beam cache is missing.",
    )
    target = cache[WIDEBAND_PRIMARY_BEAM_CACHE_VARIABLE]
    frequency_values = np.asarray(img_xds.coords["frequency"].values, dtype=np.float64)
    frequency_indexer = stored_coordinate_indexer(
        cache["frequency"][:],
        frequency_values,
        "frequency",
    )
    data = target.oindex[
        (
            slice(None),
            frequency_indexer,
            slice(None),
            slice(None),
            slice(None),
        )
    ]
    dimensions = ("time", "frequency", "polarization", "l", "m")
    primary_beam = xr.DataArray(
        data,
        dims=dimensions,
        coords={dim: img_xds.coords[dim] for dim in dimensions},
        attrs=dict(target.attrs),
        name=WIDEBAND_PRIMARY_BEAM_CACHE_VARIABLE,
    )
    return xr.Dataset(
        {WIDEBAND_PRIMARY_BEAM_CACHE_VARIABLE: primary_beam},
        attrs={
            "primary_beam_name": WIDEBAND_PRIMARY_BEAM_CACHE_VARIABLE,
            "continuum_mode": "mvc",
        },
    )


def _write_mfs_visibility_grid_in_place(observed_grid_xds, image_store, io_engine):
    """Write the globally reduced observed MFS grid into its prepared cache."""
    import os

    import xarray as xr

    if not isinstance(observed_grid_xds, xr.Dataset):
        raise TypeError(
            "observed_grid_xds must be an xarray.Dataset; received "
            f"{type(observed_grid_xds).__name__}."
        )

    open_cache_group(
        image_store,
        "mfs_visibility_grid",
        "r+",
        "The in-place MFS visibility-grid cache is not initialized.",
    )

    if io_engine == "chunk":
        from astroviper.utils.io import chunk_io

        chunk_io.write_zarr(
            os.path.join(image_store, MFS_VISIBILITY_GRID_CACHE_GROUP),
            [str(name).lower() for name in observed_grid_xds.data_vars],
            {},
            observed_grid_xds,
        )
        return
    observed_grid_xds.to_zarr(
        image_store,
        group=MFS_VISIBILITY_GRID_CACHE_GROUP,
        mode="r+",
        consolidated=False,
    )


def _load_mfs_visibility_grid_in_place(image_store):
    """Load the globally reduced observed MFS Taylor grid from the image store."""
    import xarray as xr

    open_cache_group(
        image_store,
        "mfs_visibility_grid",
        "r",
        "The in-place MFS visibility-grid cache is missing.",
    )

    observed_grid_xds = xr.open_zarr(
        image_store,
        group=MFS_VISIBILITY_GRID_CACHE_GROUP,
        consolidated=False,
    )
    observed_grid_xds.load()
    observed_grid_xds.close()
    return observed_grid_xds


def _extract_mvc_observed_visibility_grid(img_xds):
    """Remove and return the first-cycle MVC observed UV-grid cache payload."""
    import copy

    required = (
        MVC_OBSERVED_VISIBILITY_CACHE,
        MVC_OBSERVED_NORMALIZATION_CACHE,
    )
    missing = [name for name in required if name not in img_xds]
    if missing:
        raise KeyError(
            f"The first MVC map result is missing cache variables {missing}."
        )

    observed_grid_xds = img_xds[list(required)].rename(
        {
            MVC_OBSERVED_VISIBILITY_CACHE: "VISIBILITY",
            MVC_OBSERVED_NORMALIZATION_CACHE: "VISIBILITY_NORMALIZATION",
        }
    )
    # The processing function already made these buffers independent before its
    # in-place IFFT, so transfer their ownership without copying them a second time.
    observed_grid_xds.attrs = copy.deepcopy(img_xds.attrs)
    set_data_group_roles_xds(observed_grid_xds, "residual", _VISIBILITY_GRID_ROLES)
    observed_grid_xds.attrs["visibility_grid_source"] = "observed_data"
    img_xds = img_xds.drop_vars(required)
    return img_xds, observed_grid_xds


def _write_mvc_visibility_grid_in_place(observed_grid_xds, image_store, io_engine):
    """Write one task's disjoint MVC observed UV planes into the cache store."""
    import os

    import numpy as np

    from astroviper.utils.io.continuum_cache import (
        stored_coordinate_indexer,
        write_cache_region,
    )

    cache = open_cache_group(
        image_store,
        "mvc_visibility_grid",
        "r+",
        "The in-place MVC visibility-grid cache is not initialized.",
    )
    frequency_indexer = stored_coordinate_indexer(
        cache["frequency"][:],
        observed_grid_xds.coords["frequency"].values,
        "frequency",
    )
    group_path = os.path.join(image_store, MVC_VISIBILITY_GRID_CACHE_GROUP)
    write_cache_region(
        io_engine,
        cache["VISIBILITY"],
        os.path.join(group_path, "VISIBILITY"),
        (slice(None), frequency_indexer, slice(None), slice(None), slice(None)),
        np.asarray(observed_grid_xds["VISIBILITY"].values),
    )
    write_cache_region(
        io_engine,
        cache["VISIBILITY_NORMALIZATION"],
        os.path.join(group_path, "VISIBILITY_NORMALIZATION"),
        (slice(None), frequency_indexer, slice(None)),
        np.asarray(observed_grid_xds["VISIBILITY_NORMALIZATION"].values),
    )


def _load_mvc_visibility_grid_in_place(img_xds, image_store):
    """Load only this task's MVC observed UV planes from the image cache."""
    import copy

    import numpy as np
    import xarray as xr

    from astroviper.utils.io.continuum_cache import stored_coordinate_indexer

    cache = open_cache_group(
        image_store,
        "mvc_visibility_grid",
        "r",
        "The in-place MVC visibility-grid cache is missing.",
    )
    frequency_values = np.asarray(img_xds.coords["frequency"].values, dtype=np.float64)
    frequency_indexer = stored_coordinate_indexer(
        cache["frequency"][:], frequency_values, "frequency"
    )
    visibility = cache["VISIBILITY"].oindex[
        (slice(None), frequency_indexer, slice(None), slice(None), slice(None))
    ]
    normalization = cache["VISIBILITY_NORMALIZATION"].oindex[
        (slice(None), frequency_indexer, slice(None))
    ]
    observed_grid_xds = xr.Dataset(
        {
            "VISIBILITY": xr.DataArray(
                visibility,
                dims=("time", "frequency", "polarization", "u", "v"),
                coords={
                    "time": img_xds.coords["time"],
                    "frequency": img_xds.coords["frequency"],
                    "polarization": img_xds.coords["polarization"],
                },
            ),
            "VISIBILITY_NORMALIZATION": xr.DataArray(
                normalization,
                dims=("time", "frequency", "polarization"),
                coords={
                    "time": img_xds.coords["time"],
                    "frequency": img_xds.coords["frequency"],
                    "polarization": img_xds.coords["polarization"],
                },
            ),
        },
        attrs=copy.deepcopy(img_xds.attrs),
    )
    set_data_group_roles_xds(observed_grid_xds, "residual", _VISIBILITY_GRID_ROLES)
    observed_grid_xds.attrs["visibility_grid_source"] = "observed_data"
    return observed_grid_xds


def _recompute_wideband_primary_beam(
    img_xds,
    primary_beam_params,
    single_precision_image,
    task_id,
):
    """Re-evaluate the shared primary beam for one MVC task's channels."""
    import copy

    import numpy as np

    from astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam import (
        make_continuum_primary_beam_single_field,
    )

    pb_img_xds = img_xds.copy(deep=False)
    pb_img_xds.attrs = copy.deepcopy(img_xds.attrs)
    pb_img_xds.attrs["type"] = "image_dataset"
    pb_img_xds.xr_img.add_data_group(
        new_data_group_name="residual",
        new_data_group={
            "description": "Task-local recomputed MVC primary beam.",
        },
    )
    make_continuum_primary_beam_single_field(
        pb_img_xds,
        primary_beam_params=primary_beam_params,
        image_data_group_in_name="residual",
        image_data_group_out_name="residual",
        float_dtype=(np.float32 if single_precision_image else np.float64),
    )
    return _extract_mvc_primary_beam_xds(
        pb_img_xds,
        {"frequency": {"data": img_xds.coords["frequency"].values}},
        task_id,
    )


def _continuum_imager_name(input_params):
    """The registry name of the continuum imager that a graph node's
    parameters name.

    Parameters
    ----------
    input_params : dict
        Node parameters; ``input_params["imager"]`` is the registry name of
        the imager that the application resolved (default
        ``"continuum_mvc_single_field"``, MVC).

    Returns
    -------
    str
        The imager's key in
        :data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`.

    Raises
    ------
    ValueError
        If the name is not that of a continuum imager.
    """
    from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
        check_imager,
    )

    name = input_params.get("imager", "continuum_mvc_single_field")
    check_imager(name, imaging_kind="continuum")
    return name


def _unwrap_continuum_reduce_result(input_data, node_name):
    """Return a copy of the dictionary produced by the continuum reduce stage.

    The copy is shallow (its datasets are the reduce stage's), so the node
    tasks that fill it return a new dictionary instead of the one they were
    given.
    """
    if isinstance(input_data, list | tuple):
        if len(input_data) != 1:
            raise ValueError(
                f"{node_name} expects exactly one reduced input, "
                f"but received {len(input_data)}."
            )
        input_data = input_data[0]

    if not isinstance(input_data, dict):
        raise TypeError(
            f"{node_name} expects the dictionary returned by the reduce "
            f"stage, not {type(input_data).__name__}."
        )

    if "image" not in input_data:
        raise KeyError(
            f"The continuum reduce result supplied to {node_name} "
            "does not contain 'image'."
        )

    return dict(input_data)


def _resolve_continuum_append_configuration(input_params, *, input_checked=False):
    """Resolve residual-preparation settings without changing caller inputs."""
    import numpy as np

    image_params = input_params["image_params"]

    if not (input_checked or input_params.get("input_checked", False)):
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_residual_update,
        )

        # The append entry owns model/workflow checks. This helper prepares
        # residual products, so validate only its residual configuration once.
        check_residual_update(input_params, mode=CONTINUUM_SINGLE_FIELD)
    n_taylor_terms = image_params["n_taylor_terms"]
    reference_frequency = image_params["reference_frequency"]
    single_precision_image = input_params.get("single_precision_image", True)

    return {
        "image_params": image_params,
        "n_taylor_terms": n_taylor_terms,
        "n_psf_taylor_terms": 2 * n_taylor_terms - 1,
        "reference_frequency": reference_frequency,
        "complex_dtype": (np.complex64 if single_precision_image else np.complex128),
        "processing_function_threads": int(
            input_params.get("processing_function_threads", 1)
        ),
        "fft_backend": input_params.get("fft_backend", "scipy"),
        "kernels": input_params.get("kernels"),
        "image_data_variables_keep": input_params.get(
            "image_data_variables_keep",
            [],
        ),
        "image_data_group_in_name": input_params.get(
            "image_data_group_in_name",
            "residual",
        ),
        "gridding_kernel_params": input_params.get("gridding_kernel_params"),
        "gridder": input_params.get("gridder", "anti_alias"),
        "imager_params": input_params.get("imager_params"),
    }


def _read_only_view(variable):
    """``variable`` on a read-only view of its array.

    The static products of the first imaging cycle are shared by every later
    cycle: a stage that wrote into one of them would raise.
    """
    view = variable.values.view()
    view.flags.writeable = False
    return variable.copy(data=view)


def _install_static_continuum_products(
    img_xds,
    static_xds,
    image_data_group_name="residual",
):
    """Install read-only views of the cached PSF, PB, and beam-fit products
    into a residual image, ``img_xds``, in place."""

    static_variable_names = [
        "POINT_SPREAD_FUNCTION",
        "PRIMARY_BEAM",
        "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
        "MAX_SIDELOBE_POINT_SPREAD_FUNCTION",
    ]

    # A requested normalization can be cached without the full MFS sampling grid.
    sampling_products = ("UV_SAMPLING", "UV_SAMPLING_NORMALIZATION")
    present_sampling = [name for name in sampling_products if name in static_xds]
    if "UV_SAMPLING" in static_xds and "UV_SAMPLING_NORMALIZATION" not in static_xds:
        raise KeyError(
            "The static MFS sampling grid requires UV_SAMPLING_NORMALIZATION."
        )
    static_variable_names.extend(present_sampling)

    for name in static_variable_names:
        if name not in static_xds:
            raise KeyError(f"static_xds does not contain {name!r}.")

        if name not in img_xds:
            source = static_xds[name]

            if "frequency" in source.dims and "frequency" in img_xds.dims:
                frequency_users = [
                    variable_name
                    for variable_name, variable in img_xds.data_vars.items()
                    if "frequency" in variable.dims
                ]

                if frequency_users:
                    raise ValueError(
                        "Cannot replace the chunk frequency coordinate while "
                        f"variables still use it: {frequency_users}."
                    )

                for variable_name in [
                    name
                    for name, variable in img_xds.variables.items()
                    if "frequency" in variable.dims
                ]:
                    del img_xds[variable_name]

            source_coords = {
                dim: source.coords[dim]
                for dim in source.dims
                if dim in source.coords and dim not in img_xds.coords
            }

            if source_coords:
                img_xds.coords.update(source_coords)

            img_xds[name] = _read_only_view(source.variable)

    set_data_group_roles_xds(
        img_xds,
        image_data_group_name,
        {name.lower(): name for name in static_variable_names},
    )


def _attach_imaging_weights_continuum(
    ps_xdt,
    weight_datasets,
    processing_set_data_group_name="corrected",
    weight_imaging_name="WEIGHT_IMAGING",
):
    """Attach cached imaging weights to a loaded processing-set chunk.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Freshly loaded processing-set chunk. Changed in place: the cached
        imaging weights are attached to its measurement sets.

    weight_datasets : dict
        Mapping from processing-set child name to an xarray Dataset containing
        ``weight_imaging_name``.

    processing_set_data_group_name : str, optional
        Processing-set data group receiving the logical
        ``"weight_imaging"`` registration.

    weight_imaging_name : str, optional
        Fallback name of the cached imaging-weight variable. Each cached
        dataset's ``weight_imaging_name`` attribute takes precedence.

    Returns
    -------
    None
    """
    attached = 0

    for ms_name, ms_xdt in ps_xdt.items():
        if ms_name not in weight_datasets:
            raise KeyError(
                f"No cached imaging weights were found for processing-set "
                f"child {ms_name!r}. Available children are "
                f"{list(weight_datasets)}."
            )

        weight_xds = weight_datasets[ms_name]
        cached_weight_name = weight_xds.attrs.get(
            "weight_imaging_name",
            weight_imaging_name,
        )

        if cached_weight_name not in weight_xds:
            raise KeyError(
                f"Cached dataset for {ms_name!r} does not contain "
                f"{cached_weight_name!r}."
            )

        weight_da = weight_xds[cached_weight_name]

        if (
            weight_da.dims
            != ms_xdt[
                ms_xdt.attrs["data_groups"][processing_set_data_group_name]["weight"]
            ].dims
        ):
            raise ValueError(
                f"Cached imaging weights for {ms_name!r} have dimensions "
                f"{weight_da.dims}, which do not match the visibility-weight "
                "dimensions."
            )

        for dim, size in weight_da.sizes.items():
            if dim not in ms_xdt.sizes:
                raise ValueError(
                    f"Cached imaging weights for {ms_name!r} contain unknown "
                    f"dimension {dim!r}."
                )

            if ms_xdt.sizes[dim] != size:
                raise ValueError(
                    f"Cached imaging weights for {ms_name!r} have size "
                    f"{size} along {dim!r}; the loaded processing-set chunk "
                    f"has size {ms_xdt.sizes[dim]}."
                )

        # Use a direct Variable assignment to avoid coordinate alignment.
        ms_xdt[cached_weight_name] = weight_da.variable.copy(deep=False)

        if processing_set_data_group_name not in ms_xdt.attrs.get("data_groups", {}):
            raise KeyError(
                f"Processing-set child {ms_name!r} does not contain data group "
                f"{processing_set_data_group_name!r}."
            )

        set_data_group_roles_xds(
            ms_xdt,
            processing_set_data_group_name,
            {"weight_imaging": cached_weight_name},
        )

        attached += 1

    if attached == 0:
        raise RuntimeError(
            "No imaging-weight datasets were attached to the processing-set chunk."
        )


def _unregister_imaging_weights_continuum(
    ps_xdt,
    processing_set_data_group_name="corrected",
):
    """Remove the imaging-weight registration from a loaded processing-set chunk.

    Imaging weights that an earlier run kept or left registered in the
    Processing Set, or that another tool wrote, were not made with this run's
    ``imaging_weights_params``. Without their registration the setup of the
    first imaging cycle calculates the imaging weights.

    Parameters
    ----------
    ps_xdt : xarray.DataTree
        Freshly loaded processing-set chunk. Changed in place: its data group
        registers no imaging weights.

    processing_set_data_group_name : str, optional
        Processing-set data group whose ``"weight_imaging"`` registration is
        removed.

    Returns
    -------
    None
    """
    import toolviper.utils.logger as logger

    from astroviper.utils.data_group_tools import modify_data_groups_xds

    for ms_name, ms_xdt in ps_xdt.items():
        data_group = ms_xdt.attrs["data_groups"][processing_set_data_group_name]

        if "weight_imaging" in data_group:
            logger.debug(
                f"Not using the imaging weights {data_group['weight_imaging']!r} "
                f"registered in {ms_name!r}; they are calculated."
            )
            modify_data_groups_xds(
                ms_xdt.dataset,
                data_group_out_name=processing_set_data_group_name,
                data_group_out={
                    role: name
                    for role, name in data_group.items()
                    if role != "weight_imaging"
                },
                description="Imaging weights not prepared by this run unregistered.",
            )


###############################################################################
# Node task level functionality related to the residual update
###############################################################################


@shares_param_docs
def residual_update_continuum_single_field(
    image_params,
    imaging_weights_params,
    task_coords,
    data_selection,
    image_store,
    input_data_store,
    imager="continuum_mvc_single_field",
    model_xds=None,
    processing_set_data_group_name="corrected",
    instrument_polarization_basis="linear",
    single_precision_image=True,
    processing_function_threads=1,
    fft_backend="scipy",
    image_data_variables_keep=None,
    memory_mode="in_memory",
    weight_memory_mode="in_place",
    persisted_imaging_weights=None,
    visibility_memory_mode="recompute",
    wideband_primary_beam_memory_mode="recompute",
    io_engine="chunk",
    data_group=None,
    is_first_cycle=True,
    make_primary_beam_taylor=True,
    model_uv_xds=None,
    task_id=0,
    cycle_control_params=None,
    imager_params=None,
    input_data=None,
    task_time_kill_switch_seconds=None,
    weight_datasets=None,
    weight_cache_is_active=False,
    primary_beam_xds=None,
    observed_visibility_grid_xds=None,
    gridding_kernel_params=None,
    *,
    primary_beam_params=None,
    kernels: str | dict | None = None,
    input_checked: bool = False,
    spectral_weight_scales=None,
    calculate_auto_sensitivity: bool = False,
    gridder="anti_alias",
):
    """Compute one frequency chunk's continuum products in memory.

    This node task constructs the per-chunk image dataset, loads the corresponding
    visibility partition, and calls the continuum residual processing function.

    This node can write temporary weight, visibility-grid, and PB caches;
    final image publication occurs in the append node.
    MFS returns chunk-local UV-domain products for numerical reduction. MVC
    normalizes and inverse-transforms its exclusively owned channel grids,
    applies the channel primary-beam convention, and forms additive Taylor
    numerators locally. Polarization conversion, final global normalization,
    and the model update remain append operations; restoration runs once in
    the finalization node.

    The MFS dataset typically contains

    - ``VISIBILITY``;
    - ``VISIBILITY_NORMALIZATION``;
    - ``UV_SAMPLING``;
    - ``UV_SAMPLING_NORMALIZATION``;

    or, with the direct Fourier transform
    (``gridder="direct_fourier_transform"``), the unnormalised Taylor images
    ``SKY_RESIDUAL`` and ``POINT_SPREAD_FUNCTION`` in place of the two grids.

    MVC instead returns ``MVC_RESIDUAL_TAYLOR_NUMERATOR``,
    ``MVC_RESIDUAL_WEIGHT_SUM`` and, in the first imaging cycle for
    ``local_beam_moments``, the additive moments of the per-pixel spectral fit
    (``MVC_RESIDUAL_BEAM_SQUARED_TAYLOR_SUM``,
    ``MVC_RESIDUAL_WEIGHT_TAYLOR_SUM``, ``MVC_RESIDUAL_BEAM_CHANNEL_COUNT``).
    The global append caches those moments for later cycles, replacing the
    channel counts with Boolean Taylor-order support. During the first
    imaging cycle the map task also returns the additive Taylor PSF numerator,
    PSF weight sum, weighted PB sum, PB Taylor numerator, and PB-fit weight
    moments.

    Parameters
    ----------
    primary_beam_params : dict, optional
        The primary beam of the imager, the power pattern that gives the clean
        mask and the primary beam correction. ``None`` is the textbook obscured
        Airy disk of the antennas of the data, without a cut: their dish and
        blockage diameters are looked up with
        :func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_diameters`.
        ``effective_dish_diameter`` and ``blockage_diameter`` (metres) replace
        these diameters, and ``max_rad_1GHz`` (radians at 1 GHz, scaled as
        1 / frequency) is a cut, beyond which the beam is zero.
        ``telescope`` selects a beam by name and not from the antennas:
        ``"alma"``, ``"aca"``, ``"ngvla"`` or ``"vla_nvss"``, the Airy disk of
        :func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_model`,
        of which the diameters and the cut can be replaced;
        or ``"vla"``, the EVLA beam polynomial of CASA's ``PBMath1DEVLA``,
        with the coefficients CASA picks for each channel (of its two 10052 MHz
        rows, the first), at the exact radius and zero beyond 58 arcmin at
        1 GHz, past the 5 percent power level its polynomials were fitted to; it
        refuses the diameters.
        ``beam_model``, alone, is an analytic dict
        or a beam-polynomial dataset as ``simulate_processing_set`` takes it in
        ``beam_models`` (``"vla"`` is
        ``read_beam_polynomial_coefficients("EVLA_")``). The beam is the square
        of the voltage pattern the simulator applies for the model, computed by
        the same function
        (:func:`~astroviper.processing_functions.antenna_beams.symmetric_beams.symmetric_beam_response`);
        an Airy disk (``func="airy"``) the imager interpolates from a radial
        table, within 1e-9 of it.
        The CASA variants, to compare with the ``.pb`` of ``tclean``, are such
        models: ``airy_disk_model(telescope, func="casa_airy")`` and
        ``read_beam_polynomial_coefficients("EVLA_", n_sample=10000)``.
        Aperture (Zernike) models are not supported: they are not azimuthally
        symmetric and turn on the sky with the parallactic angle.
    imager : str
        Registry name of the continuum imager (a key of
        :data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`)
        whose methods run the stages: ``"continuum_mvc_single_field"`` (MVC, the
        default) or ``"continuum_single_field"`` (MFS). The application
        resolves it once from its ``continuum_mode``.
    model_xds : xarray.Dataset, optional
        Accumulated image-domain Taylor model used for MVC prediction.
    weight_datasets : dict, optional
        Prepared imaging weights for this map task only, supplied through
        ``node_task_data_mapping`` to avoid copying every task's weights into
        every map-node parameter dictionary.
    weight_cache_is_active : bool, optional
        ``True`` when this run's imaging weights are already written to the
        disposable cache or staged Processing Set targets (global weighting with
        ``weight_memory_mode="in_place"`` or ``"in_processing_set"``); the first
        imaging cycle then uses them. Otherwise it uses ``weight_datasets`` or calculates the
        imaging weights: weights that an earlier run or another tool
        registered are not used.
    primary_beam_xds : xarray.Dataset, optional
        Cached primary beam for this MVC partition.
    observed_visibility_grid_xds : xarray.Dataset, optional
        Task-local cached observed visibility grid used by later residual-update
        cycles. The distributed application supplies this only for in-memory MVC
        caching; other modes and first cycles leave it unset.
    image_params : dict
        Image geometry and output coordinates: ``image_size``, ``cell_size``,
        ``phase_direction``, ``time_coords``, ``polarization_coords`` and the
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
        Distributed single-field imagers require exactly one image time plane and
        an explicit ``fft_padding``. Designed kernels, including the default,
        require padding at least 1.05; CASA's fixed kernel permits 1.0.
        Continuum imaging also requires ``frequency_coords``,
        ``n_taylor_terms`` (CASA ``nterms``), and ``reference_frequency`` in Hz.
        ``spectral_reference`` sets the spectral frame (default ``"lsrk"``).

    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
        ``weighting_scope`` is ``"local"`` (default) for a density per
        frequency channel or ``"global"`` for one density across all selected
        channels in distributed continuum imaging. Natural weighting is
        independent of this scope.

    task_coords : dict
        Per-chunk coordinate mapping; ``task_coords[<parallel dim>]`` supplies
        this chunk's parallel coordinate values (``"data"``) and its
        ``"slice"`` into the full output array (for cube imaging the
        parallel dim is ``frequency``).

    data_selection : dict
        Visibility selection injected by GraphViper.

    image_store : str
        Path/URL of the on-disk Zarr image cube.

    input_data_store : str
        Processing-set store used when ``input_data`` is not supplied.

    processing_set_data_group_name : str, optional
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).

    instrument_polarization_basis : str, optional
        Correlation (instrument) polarization basis the gridding is performed in:
        ``"linear"`` or ``"circular"``. The residual update grids and degrids the
        correlations of this basis and the model update deconvolves in the
        Stokes basis, in which the image is written. The Stokes planes requested
        in ``image_params["polarization_coords"]`` fix the correlations that are
        loaded and gridded: the two parallel hands give ``I, Q`` (linear) or
        ``I, V`` (circular), all four correlations give ``I, Q, U, V``. A sample
        is used only if none of its loaded correlations is flagged.

    single_precision_image : bool, optional
        If ``True`` the image-domain arrays (gridded uv grids and sky/PSF/model
        images) are single precision (``complex64`` / ``float32``) and the model
        update runs in single precision; the visibilities always stay double
        precision. If ``False`` the image-domain arrays are double precision.

    processing_function_threads : int, optional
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

    fft_backend : str, optional
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.

    image_data_variables_keep : list of str, optional
        Logical image-variable keys to retain on disk (e.g. ``"sky_residual"``,
        ``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``).
        The distributed cube writer does not publish UV grids; standalone
        processing functions may retain their working grids in memory.

    memory_mode : str, optional
        Currently only ``"in_memory"`` is supported.

    weight_memory_mode : {"in_memory", "in_place", "in_processing_set"}, optional
        Storage policy for calculated continuum imaging weights. ``"in_memory"``
        retains task-local weights in RAM for subsequent graphs. ``"in_place"``
        uses a disposable output-store cache and is the default. ``"in_processing_set"``
        writes and reloads task-local regions in staged Processing Set arrays.
        Only after imaging succeeds are WEIGHT_IMAGING and its provenance registered
        and retained in the input Processing Set; failed runs remove their staging
        targets. Existing persisted weights are protected against replacement.
        Every run calculates its own weights; retained weights are not reused
        automatically. No completed full-array cache is copied. If XRADIO lacks
        the staged Processing Set weight API (casangi/xradio#661), the run raises
        ``NotImplementedError`` before it opens input or creates output.

    visibility_memory_mode : {"in_memory", "in_place", "recompute"}, optional
        Continuum residual-update storage policy for observed visibility grids.
        ``"in_memory"`` retains the first-cycle grid in driver memory, while
        ``"in_place"`` stores it temporarily in the image Zarr store. Later
        cycles grid only the predicted-model contribution and subtract it from
        the cached observed grid. ``"recompute"`` instead reloads the original
        observed visibilities and grids their visibility-domain residual every
        cycle. MFS caches the globally reduced Taylor UV grid; MVC caches each
        map task's exclusively owned frequency-resolved UV planes.

    wideband_primary_beam_memory_mode : {"recompute"}, optional
        Must be ``"recompute"``. Continuum imaging regenerates frequency-dependent
        channel beams for each residual update and retains only the fitted
        ``PRIMARY_BEAM`` polynomial when primary_beam is requested for output.
        That request also retains MVC's frequency-independent COMMON_PRIMARY_BEAM.
        Channel-beam cache policies are disabled.

    io_engine : {"chunk", "xradio"}, optional
        I/O engine of the node tasks. ``"chunk"`` reads and writes Zarr chunk
        blobs (and FITS data blocks) directly by byte offset
        (:mod:`astroviper.utils.io.chunk_io`); ``"xradio"`` reads with XRADIO's
        loaders and xarray and writes with zarr-python. A Measurement Set v2
        and CASA or FITS images are read through XRADIO by both. Default
        ``"chunk"``.

    data_group : dict, optional
        Role-to-variable mapping used by the chunk loader.

    is_first_cycle : bool, optional
        Indicates whether this is the first imaging cycle.

    make_primary_beam_taylor : bool, optional
        Collect the first-cycle inputs needed for primary-beam Taylor products.
        Distributed MFS and MVC form additive Taylor-fit inputs in map tasks,
        fit the globally reduced beam in the first append node, and keep the
        fitted diagnostic outside the iterative image and static cache.

    model_uv_xds : xarray.Dataset, optional
        Precomputed Taylor-domain model visibility grids used for degridding.
        Ignored during the first imaging cycle.

    task_id : int, optional
        Identifier of the parallel chunk being processed.

    cycle_control_params : dict, optional
        CLEAN cycle controls. An **imaging cycle** (below simply a cycle)
        is one **residual update** (degrid the model, form residual
        visibilities, grid and inverse FFT them into the residual image)
        followed by one **model update** (deconvolve the residual image into
        the sky model). Every limit and threshold is applied independently to
        each image plane: a plane stops when it meets its own criterion. Cube
        imaging runs the cycle loop separately for every frequency channel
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
          the full value, and no budget is shared or split between planes.
        - ``max_cycles`` [CASA ``nmajor``] : Maximum number of cycles.
          ``max_cycles = N`` performs at most ``N`` model updates and
          ``N + 1`` residual updates: the first makes the dirty image, and
          every model update is followed by a residual update, whose residual
          the stop test checks; the last one's residual is written.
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
          strings.
        - ``threshold_tolerance`` : Relative tolerance of the threshold stop,
          a finite number ``>= 0``: a plane whose threshold is above 0 stops
          with imaging stop code 2, and gets no iterations while other planes of
          its channel go on, once the peak of its residual inside the clean mask
          is at most ``threshold * (1 + threshold_tolerance)``; the model update
          of a plane that goes on still cleans down to ``threshold_per_cycle``,
          floored at the threshold itself. Default 0.02 (``THRESHOLD_TOLERANCE`` of
          :mod:`~astroviper.processing_functions.imaging.utils.cycle_control_heuristics`).
          No CASA equivalent.
        - ``threshold_sigma`` [CASA ``nsigma``] : Noise based stopping threshold
          per plane, as a multiple of the plane's robust residual rms
          (``1.4826 * MAD``). The effective threshold of a plane is
          ``max(threshold, threshold_sigma * rms)`` and it floors
          ``threshold_per_cycle`` in the same way. ``0`` disables it. Reserved:
          accepted but not yet implemented.
        - ``primary_beam_limit`` [CASA ``pblimit`` / ``pbmask``] : Primary beam
          gain must be finite and strictly above this absolute cutoff in ``[0, 1]``
          for cleaning and flat-sky output in cube, MFS and MVC imaging. The default
          is 0.2. A corrected restore requires at least 1e-3. With restoration
          disabled or apparent-only, zero admits every finite, positive response.
        - ``gain`` [CASA ``gain``] : CLEAN loop gain, the fraction of the
          selected peak flux subtracted from the residual image at each
          deconvolution iteration (``0 < gain <= 1``).
        - ``psf_sidelobe_factor`` [CASA ``cyclefactor``] : Multiplier applied to
          the measured peak PSF sidelobe level (``max_psf_sidelobe``) when
          setting how deep one model update cleans (see
          ``threshold_per_cycle``). Larger values trigger the next residual
          update sooner; smaller values clean deeper before each residual
          update.
        - ``max_iter_per_cycle`` [CASA ``cycleniter``] : Maximum number of
          deconvolution iterations a plane may run in one cycle's model update
          before the next residual update is triggered. ``max_iter_per_cycle =
          -1`` lets the adaptive ``threshold_per_cycle`` govern the depth
          instead; otherwise the count is clamped to never exceed the plane's
          remaining ``max_iter``.
        - ``min_psf_fraction`` [CASA ``minpsffraction``] : Lower clamp on the PSF
          fraction defined below. Raising it limits how deep a single model
          update cleans.
        - ``max_psf_fraction`` [CASA ``maxpsffraction``] : Upper clamp on the
          same PSF fraction; it guarantees a minimum amount of cleaning per
          model update even when the PSF sidelobe level is high.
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
          cycles go on (see ``max_cycles_divergence``). Default 1, the first
          such iteration; ``-1`` disables the two limits.
        - ``max_cycles_divergence`` : Divergence stop of the cycle control. A
          plane whose last ``max_cycles_divergence`` model updates all ended
          diverged (see ``max_iter_divergence``) gets no more iterations and
          is stopped with imaging stop code 5 by the stop test after the next
          residual update (unless a stop that takes precedence applies there:
          an empty mask, ``max_iter`` spent, the threshold or the entropy
          stop, codes 7, 1, 2 and 10), while the other planes of its channel
          carry on.
          Default ``-1``, off.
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
          ``asp_residual_component_positive_only``, the default, the largest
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
          deconvolvers of cube imaging only: ``deconvolver="asp"`` and
          continuum imaging raise ``ValueError``. Default ``False``. No CASA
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
          Asp only. Default ``True``. No CASA equivalent.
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
          below ``threshold_per_cycle``. Asp only. Default ``True``. No CASA
          equivalent.

        A plane whose model updates do no iteration any more (two in a row)
        is stopped with the no progress stop code at the next stop test, so
        an all-zero plane cannot keep its channel cycling.

        Derived per plane before each model update (not set by the caller):
        ``psf_fraction = clamp(max_psf_sidelobe * psf_sidelobe_factor,
        min_psf_fraction, max_psf_fraction)`` is the fraction of the current
        peak residual down to which one model update cleans, and
        ``threshold_per_cycle = max(psf_fraction * peak_residual, threshold)``
        is the stopping threshold of that model update, where
        ``peak_residual`` is the plane's peak residual inside the clean mask
        after the residual update of the same cycle (the peak of the stop
        test), and
        ``max_iter_per_cycle_updated = min(max_iter_per_cycle,
        max_iter_remaining)`` is the iteration limit of that model update (0
        for a plane the entropy or divergence stop has ended), where
        ``max_iter_remaining`` is what is left of ``max_iter``.

    imager_params : dict or None, optional
        Options that only the selected imager reads, keyed by name (its
        ``own_params``). ``continuum_mvc_single_field`` has
        ``mvc_model_update_approximation``, ``"local_beam_moments"`` when
        left out. ``None`` takes every default.

    input_data : dict, optional
        Preloaded visibility data for this chunk.

    task_time_kill_switch_seconds : float, optional
        Abort the distributed calculation if this task exceeds the specified wall
        time.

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
        at 1.05) is refused. The kernel of the
        former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,
        not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``
        uses no kernel: ``gridding_kernel_params`` must then be ``None``.
    kernels : str, dict or None, optional
        Implementations of the compute kernels: the DFT prediction (``dft``),
        the DFT imaging (``dft_image``), the Hogbom and Asp model updates
        (``hogbom``, ``asp``), the uv <-> lm FFTs (``fft``), the gridder
        (``grid``) and the imaging-weight gridder (``weights``). It does not
        choose the gridding convolution kernel (the table that ``grid``
        convolves with). ``None`` (default) calls the reference kernels, as
        without this parameter. A string selects implementations: an optional
        leading ``<impl>`` for every kernel that has it, then ``<kernel>=<impl>``
        tokens, such as ``"fast"`` or ``"fast,hogbom=gpu"``; kernels not named
        stay ``"ref"``. ``fast`` and ``gpu`` give the reference's results
        bit for bit except ``dft=fast``, ``dft=gpu``, ``fft=gpu``,
        ``dft_image=fast`` and ``dft_image=gpu``, which agree to rounding, and
        ``grid=fast`` and ``grid=gpu``, which give ``grid=ref1``'s bits on the
        calls they take; a call they decline (a float32 ``weight`` or a strided
        ``vis_data``, for example: see :mod:`astroviper._kernels.fast.grid`) runs
        the reference as given, on ``processing_function_threads`` threads.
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

    spectral_weight_scales : dict, optional
        Resolved imaging-weight multiplier per MS, computed once by the driver.
    calculate_auto_sensitivity : bool, optional
        On the first cycle, return additive weight statistics for automatic
        cycle limits with zero threshold. Uses loaded weights, not visibility
        or UVW data; no driver preflight scan is performed.
    gridder : str, optional
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default), convolutional gridding with the
        anti-aliasing kernel of ``gridding_kernel_params`` (by default the
        ``least_misfit`` kernel of support 9, oversampling 300 and linear
        lookup), or ``"direct_fourier_transform"``, which replaces the gridding
        and the FFTs by the exact direct Fourier transform over the unpadded
        image, w term included: with the phase
        ``2 pi (u l + v m + w (n - 1))`` and ``n = sqrt(1 - l**2 - m**2)``, the
        model visibilities are ``sum M exp(+i phase) / n`` over the model pixels
        and the image is ``n sum W V exp(-i phase) / sum W`` over the samples,
        so that a source of flux density ``S`` has the value ``n S``. It uses no
        kernel and no ``fft_padding``. Its cost is proportional to the samples
        times the image pixels (30 to 40 s per residual update of 451,500
        samples, four correlations and 160 x 160 pixels on one core), so give
        it several ``processing_function_threads``; its results do not depend
        on their number. Its ``VISIBILITY_NORMALIZATION`` and
        ``UV_SAMPLING_NORMALIZATION`` hold the sum of the imaging weights, the
        anti-alias gridder's that sum times the kernel's stencil sums.

    Returns
    -------
    dict
        Dictionary containing

        ``"image"``
            MFS Taylor UV products or additive MVC Taylor contributions.

        ``"timing_node_tasks"``
            One-row dataframe summarizing task timing information."""

    if cycle_control_params is None:
        cycle_control_params = {}
    if not input_checked:
        # The node checks its workflow and I/O settings; the imaging settings
        # are checked by the processing function
        # residual_update_continuum_single_field, which it hands input_checked.
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_driver_workflow,
        )

        check_driver_workflow(locals(), mode=CONTINUUM_SINGLE_FIELD)

    from astroviper.utils.imaging_weight_persistence import check_weight_storage_targets

    check_weight_storage_targets(weight_memory_mode, persisted_imaging_weights)

    import time

    import numpy as np
    import toolviper.utils.logger as logger
    import xarray as xr
    from toolviper.utils.memory_management import get_rss_gb

    import astroviper.processing_functions as pf
    from astroviper.processing_functions.imaging.utils import (
        CONTINUUM_IMAGING_TIMING_PHASES,
        IMAGING_TIMING_TOTAL_KEY,
    )
    from astroviper.utils.timing import print_timing_summary

    # =============================================================
    # Initialization
    # =============================================================

    task_start = time.time()

    logger.debug(
        "Memory usage at start of residual_update_continuum_single_field: "
        + str(get_rss_gb())
        + " GB"
    )

    if image_data_variables_keep is None:
        image_data_variables_keep = [
            "sky_model",
            "sky_residual",
            "point_spread_function",
            "primary_beam",
        ]

    start = time.time()
    img_xds = make_task_image(image_params, task_coords, instrument_polarization_basis)
    T_make_empty_image = time.time() - start

    # Load this map task's visibility partition.
    start = time.time()

    omit_observed_visibility = (
        visibility_memory_mode in ("in_memory", "in_place") and not is_first_cycle
    )

    ps_xdt = load_task_visibilities(
        img_xds,
        input_data,
        io_engine,
        input_data_store,
        data_selection,
        task_coords,
        processing_set_data_group_name,
        instrument_polarization_basis,
        data_group,
        load_correlated_data=not omit_observed_visibility,
        processing_function_threads=processing_function_threads,
    )
    scale_prepared = (
        spectral_weight_scales is not None
        and imaging_weights_params.get("weighting", "natural") != "natural"
    )
    if spectral_weight_scales is not None and not scale_prepared:
        for name, ms in ps_xdt.items():
            ms.attrs["spectral_weight_scale"] = spectral_weight_scales[name]
    T_load = time.time() - start

    # =============================================================
    # Load Imaging Cache
    # =============================================================

    if weight_datasets is not None:
        _attach_imaging_weights_continuum(
            ps_xdt,
            weight_datasets,
            processing_set_data_group_name=(processing_set_data_group_name),
            weight_imaging_name="WEIGHT_IMAGING",
        )

    elif weight_cache_is_active:
        _load_continuum_weights_in_place(
            ps_xdt,
            image_store,
            processing_set_data_group_name,
            None if scale_prepared else persisted_imaging_weights,
        )

    elif is_first_cycle and not weight_cache_is_active:
        # This run has not prepared imaging weights, so setup calculates them.
        _unregister_imaging_weights_continuum(
            ps_xdt,
            processing_set_data_group_name=(processing_set_data_group_name),
        )

    if scale_prepared:
        for name, ms in ps_xdt.items():
            role = ms.attrs["data_groups"][processing_set_data_group_name][
                "weight_imaging"
            ]
            # Always start from the unscaled cache, including on retries.
            ms[role] = ms[role] * spectral_weight_scales[name]
        if is_first_cycle and persisted_imaging_weights:
            _write_continuum_weights_in_place(
                ps_xdt, image_store, io_engine, persisted_imaging_weights
            )

    from astroviper.processing_functions.imaging.imager_registry import IMAGERS
    from astroviper.utils.io.continuum_cache import kept_caches

    kept = kept_caches(
        IMAGERS[imager].caches,
        {
            "visibility_memory_mode": visibility_memory_mode,
            "wideband_primary_beam_memory_mode": wideband_primary_beam_memory_mode,
        },
    )

    # =============================================================
    # Resolve the task-local MVC primary beam
    # =============================================================

    if "wideband_primary_beam" in dict(IMAGERS[imager].caches) and not is_first_cycle:
        task_id = int(task_id)

        if wideband_primary_beam_memory_mode == "in_place":
            primary_beam_xds = _load_wideband_primary_beam_in_place(
                img_xds,
                image_store,
            )
        elif wideband_primary_beam_memory_mode == "recompute":
            primary_beam_xds = _recompute_wideband_primary_beam(
                img_xds,
                primary_beam_params,
                single_precision_image,
                task_id,
            )
        elif primary_beam_xds is None:
            raise ValueError(
                "Later MVC imaging cycles with "
                "wideband_primary_beam_memory_mode='in_memory' require a task-local "
                "primary_beam_xds."
            )

        if not isinstance(primary_beam_xds, xr.Dataset):
            raise TypeError(
                "The cached MVC primary beam for task "
                f"{task_id} must be an xarray.Dataset; received "
                f"{type(primary_beam_xds).__name__}."
            )

        primary_beam_name = primary_beam_xds.attrs.get(
            "primary_beam_name",
            "PRIMARY_BEAM",
        )

        if primary_beam_name not in primary_beam_xds:
            raise KeyError(
                "The cached MVC primary-beam dataset for task "
                f"{task_id} does not contain "
                f"{primary_beam_name!r}."
            )

        primary_beam = primary_beam_xds[primary_beam_name]

        if "frequency" not in primary_beam.dims:
            raise ValueError(
                "The cached MVC primary beam must contain a frequency dimension."
            )

        expected_frequency = np.asarray(
            task_coords["frequency"]["data"],
            dtype=np.float64,
        )

        actual_frequency = np.asarray(
            primary_beam.coords["frequency"].values,
            dtype=np.float64,
        )

        if not np.array_equal(
            actual_frequency,
            expected_frequency,
        ):
            raise ValueError(
                "The cached MVC primary-beam frequencies do not "
                "match the frequencies assigned to this map task: "
                f"cached={actual_frequency}, "
                f"task={expected_frequency}."
            )

    # A later map task's kept MVC grid: from the image store, or received in memory.
    if not is_first_cycle and kept.get("mvc_visibility_grid") == "in_place":
        observed_visibility_grid_xds = _load_mvc_visibility_grid_in_place(
            img_xds,
            image_store,
        )
    elif (
        not is_first_cycle
        and kept.get("mvc_visibility_grid") == "in_memory"
        and observed_visibility_grid_xds is None
    ):
        raise ValueError(
            "Later MVC imaging cycles with visibility_memory_mode='in_memory' "
            "require a task-local observed_visibility_grid_xds."
        )

    # =============================================================
    # Run processing function
    # =============================================================

    # Run the continuum processing function.
    timing_df = pf.imaging.residual_update_continuum_single_field(
        ps_xdt,
        img_xds,
        image_params,
        imaging_weights_params,
        processing_set_data_group_name=(processing_set_data_group_name),
        instrument_polarization_basis=(instrument_polarization_basis),
        single_precision_image=single_precision_image,
        processing_function_threads=(processing_function_threads),
        fft_backend=fft_backend,
        image_data_variables_keep=(image_data_variables_keep),
        visibility_memory_mode=visibility_memory_mode,
        observed_visibility_grid_xds=observed_visibility_grid_xds,
        is_first_cycle=is_first_cycle,
        make_primary_beam_taylor=make_primary_beam_taylor,
        model_uv_xds=model_uv_xds,
        model_xds=model_xds,
        primary_beam_xds=primary_beam_xds,
        imager=imager,
        task_id=task_id,
        primary_beam_limit=cycle_control_params.get(
            "primary_beam_limit", DEFAULT_PRIMARY_BEAM_LIMIT
        ),
        imager_params=imager_params,
        gridding_kernel_params=gridding_kernel_params,
        primary_beam_params=primary_beam_params,
        kernels=kernels,
        input_checked=input_checked,
        gridder=gridder,
    )

    auto_weight_sums = None
    if is_first_cycle and calculate_auto_sensitivity:
        from astroviper.processing_functions.imaging.weight_statistics import (
            continuum_correlation_weight_sums,
        )

        auto_weight_sums = continuum_correlation_weight_sums(
            ps_xdt, processing_set_data_group_name
        )

    # Retain the task-local frequency-dependent PB for MVC
    pb_xds = None
    mvc_observed_visibility_grid_xds = None

    if is_first_cycle and "wideband_primary_beam" in kept:
        pb_xds = _extract_mvc_primary_beam_xds(img_xds, task_coords, task_id)
        if kept["wideband_primary_beam"] == "in_place":
            _write_wideband_primary_beam_in_place(pb_xds, image_store, io_engine)
            pb_xds = None

    if is_first_cycle and "mvc_visibility_grid" in kept:
        img_xds, mvc_observed_visibility_grid_xds = (
            _extract_mvc_observed_visibility_grid(img_xds)
        )
        if kept["mvc_visibility_grid"] == "in_place":
            _write_mvc_visibility_grid_in_place(
                mvc_observed_visibility_grid_xds,
                image_store,
                io_engine,
            )
            mvc_observed_visibility_grid_xds = None

    if IMAGERS[imager].images_channels:
        # Taylor numerators and normalization sums have already been formed by
        # this map task.  Keep the channel PB only in pb_xds for later model
        # prediction and do not send any frequency-sized image through reduce.
        frequency_variables = [
            name
            for name, data_array in img_xds.data_vars.items()
            if "frequency" in data_array.dims
        ]
        img_xds = img_xds.drop_vars(frequency_variables, errors="ignore")
        if "frequency" in img_xds.dims:
            img_xds = img_xds.drop_dims("frequency", errors="ignore")

    # Preserve the first-cycle imaging weights for reuse by later imaging cycles.
    # They may have been loaded from the processing set or calculated in setup.
    return_weight_datasets = {}

    T_write_imaging_weights = 0.0
    imaging_weights_calculated = bool(
        is_first_cycle
        and "imaging_weights_calculated" in timing_df
        and timing_df["imaging_weights_calculated"].iloc[0]
    )
    if imaging_weights_calculated:
        import xarray as xr

        for ms_name, ms_xds in ps_xdt.items():
            data_group = ms_xds.attrs["data_groups"][processing_set_data_group_name]

            weight_name = data_group.get("weight_imaging")

            if weight_name is None or weight_name not in ms_xds:
                raise RuntimeError(
                    f"No imaging weights were available for {ms_name!r} "
                    "after first-cycle setup."
                )

            weight_da = ms_xds[weight_name]

            return_weight_datasets[ms_name] = xr.Dataset(
                {
                    weight_name: xr.Variable(
                        dims=weight_da.dims,
                        data=weight_da.data,
                        attrs=weight_da.attrs.copy(),
                    )
                },
                attrs={
                    "weight_imaging_name": weight_name,
                    "processing_set_data_group_name": (processing_set_data_group_name),
                    "task_id": int(task_id),
                },
            )

        if weight_memory_mode in ("in_place", "in_processing_set"):
            start = time.time()
            _write_continuum_weights_in_place(
                ps_xdt, image_store, io_engine, persisted_imaging_weights
            )
            T_write_imaging_weights = time.time() - start
            return_weight_datasets = {}

    # No output image writing is performed here. The Taylor products stay in
    # memory and flow directly into the GraphViper reduction stage.

    # Visibility data are no longer needed once the local Taylor products have
    # been constructed. Keep img_xds alive because it is the map-task output.
    ps_xdt = None

    logger.debug(
        "Memory usage after residual_update_continuum_single_field: "
        + str(get_rss_gb())
        + " GB"
    )

    task_total_time = time.time() - task_start

    timing_df["T_make_empty_image"] = T_make_empty_image
    timing_df["T_load"] = T_load
    timing_df["T_write_imaging_weights"] = T_write_imaging_weights
    timing_df["T_write"] = T_write_imaging_weights

    # Keep this column for compatibility with the existing timing schema while
    # making it explicit that no writing occurred.
    timing_df["T_image_cube_task"] = task_total_time

    _add_task_execution_metadata(timing_df, task_start)
    hostname = timing_df["hostname"].iloc[0]

    if (
        task_time_kill_switch_seconds is not None
        and task_total_time > task_time_kill_switch_seconds
    ):
        log_path = write_task_kill_switch_log(
            timing_df,
            task_total_time,
            task_time_kill_switch_seconds,
            image_store,
            task_id,
            hostname,
        )

        message = (
            f"task_time_kill_switch tripped: task {task_id} on {hostname} took "
            f"{task_total_time:.1f}s > "
            f"{task_time_kill_switch_seconds}s threshold. "
            f"Aborting the run. Timing log written to: {log_path}"
        )

        logger.error(message)
        raise RuntimeError(message)

    print_timing_summary(
        timing_df,
        CONTINUUM_IMAGING_TIMING_PHASES,
        total_key=IMAGING_TIMING_TOTAL_KEY,
        printer=logger.debug,
    )

    return_dict = {
        "image": img_xds,
        "timing_node_tasks": timing_df,
    }

    if is_first_cycle and "spectral_weighting" in img_xds.attrs:
        return_dict["spectral_weighting"] = img_xds.attrs.pop("spectral_weighting")

    if auto_weight_sums is not None:
        return_dict["auto_weight_sums"] = auto_weight_sums

    # Return weights computed locally in the first imaging cycle to the driver.
    if return_weight_datasets:
        return_dict["task_id"] = int(task_id)
        return_dict["weight_datasets"] = return_weight_datasets

    # Return primary beams per channel if present
    if pb_xds is not None:
        return_dict["task_id"] = int(task_id)
        return_dict["pb_xds"] = pb_xds

    if mvc_observed_visibility_grid_xds is not None:
        return_dict["task_id"] = int(task_id)
        return_dict["observed_visibility_grid_xds"] = mvc_observed_visibility_grid_xds

    prepare_continuum_result_for_transfer(return_dict)
    return return_dict


@shares_param_docs
def grid_imaging_weight_density_continuum_node(
    image_params,
    imaging_weights_params,
    task_coords,
    data_selection,
    input_data_store,
    processing_set_data_group_name="corrected",
    instrument_polarization_basis="linear",
    single_precision_gridding=False,
    processing_function_threads=1,
    io_engine="chunk",
    data_group=None,
    input_data=None,
    task_id=0,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """Grid one visibility partition's contribution to the global weight density.

    This node task implements the map stage of the distributed continuum
    imaging-weight calculation. It loads one processing-set partition, creates
    the corresponding local image geometry, and calls
    ``grid_imaging_weight_density_continuum`` to produce the partition-local
    weight-density grid and sum-of-weight contribution.

    The node does not calculate Briggs factors, degrid imaging weights, or
    create ``WEIGHT_IMAGING``. Those operations occur only after all local
    density contributions have been combined by the GraphViper reduce stage.

    Parameters
    ----------
    image_params : dict
        Image geometry and output coordinates: ``image_size``, ``cell_size``,
        ``phase_direction``, ``time_coords``, ``polarization_coords`` and the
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
        Distributed single-field imagers require exactly one image time plane and
        an explicit ``fft_padding``. Designed kernels, including the default,
        require padding at least 1.05; CASA's fixed kernel permits 1.0.
        Continuum imaging also requires ``frequency_coords``,
        ``n_taylor_terms`` (CASA ``nterms``), and ``reference_frequency`` in Hz.
        ``spectral_reference`` sets the spectral frame (default ``"lsrk"``).
    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
        ``weighting_scope`` is ``"local"`` (default) for a density per
        frequency channel or ``"global"`` for one density across all selected
        channels in distributed continuum imaging. Natural weighting is
        independent of this scope.
    task_coords : dict
        Per-chunk coordinate mapping; ``task_coords[<parallel dim>]`` supplies
        this chunk's parallel coordinate values (``"data"``) and its
        ``"slice"`` into the full output array (for cube imaging the
        parallel dim is ``frequency``).
    data_selection : dict
        Selection passed to the Processing Set loader.
    input_data_store : str
        Path or URL of the input Processing Set.
    processing_set_data_group_name : str, optional
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
    instrument_polarization_basis : {"linear", "circular"}, optional
        Correlation (instrument) polarization basis the gridding is performed in:
        ``"linear"`` or ``"circular"``. The residual update grids and degrids the
        correlations of this basis and the model update deconvolves in the
        Stokes basis, in which the image is written. The Stokes planes requested
        in ``image_params["polarization_coords"]`` fix the correlations that are
        loaded and gridded: the two parallel hands give ``I, Q`` (linear) or
        ``I, V`` (circular), all four correlations give ``I, Q, U, V``. A sample
        is used only if none of its loaded correlations is flagged.
    single_precision_gridding : bool, optional
        Use single-precision density-grid storage when true.
    processing_function_threads : int, optional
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
    io_engine : {"chunk", "xradio"}, optional
        I/O engine of the node tasks. ``"chunk"`` reads and writes Zarr chunk
        blobs (and FITS data blocks) directly by byte offset
        (:mod:`astroviper.utils.io.chunk_io`); ``"xradio"`` reads with XRADIO's
        loaders and xarray and writes with zarr-python. A Measurement Set v2
        and CASA or FITS images are read through XRADIO by both. Default
        ``"chunk"``.
    data_group : dict or None, optional
        Resolved data-group role mapping. Its correlated-data variable is
        omitted from ordinary loads because global density gridding uses only
        UVW, weights, and flags. It also configures the chunk loader.
    input_data : xarray.DataTree or mapping or None, optional
        Preloaded Processing Set partition; when supplied, skip disk loading.
    task_id : int, optional
        Identifier of the parallel chunk being processed.

    kernels : str, dict or None, optional
        Implementations of the compute kernels: the DFT prediction (``dft``),
        the DFT imaging (``dft_image``), the Hogbom and Asp model updates
        (``hogbom``, ``asp``), the uv <-> lm FFTs (``fft``), the gridder
        (``grid``) and the imaging-weight gridder (``weights``). It does not
        choose the gridding convolution kernel (the table that ``grid``
        convolves with). ``None`` (default) calls the reference kernels, as
        without this parameter. A string selects implementations: an optional
        leading ``<impl>`` for every kernel that has it, then ``<kernel>=<impl>``
        tokens, such as ``"fast"`` or ``"fast,hogbom=gpu"``; kernels not named
        stay ``"ref"``. ``fast`` and ``gpu`` give the reference's results
        bit for bit except ``dft=fast``, ``dft=gpu``, ``fft=gpu``,
        ``dft_image=fast`` and ``dft_image=gpu``, which agree to rounding, and
        ``grid=fast`` and ``grid=gpu``, which give ``grid=ref1``'s bits on the
        calls they take; a call they decline (a float32 ``weight`` or a strided
        ``vis_data``, for example: see :mod:`astroviper._kernels.fast.grid`) runs
        the reference as given, on ``processing_function_threads`` threads.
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

    Returns
    -------
    dict
        Dictionary containing

        ``"weight_density"``
            An :class:`xarray.Dataset` containing
            ``WEIGHT_DENSITY_GRID`` and ``SUM_WEIGHT``.

        ``"timing_node_tasks"``
            One-row timing dataframe for this map task.

        ``"task_id"``
            Integer task identifier.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_driver_workflow,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)
        from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
            check_weight_density_method,
        )

        check_weight_density_method(imaging_weights_params)
        check_driver_workflow(locals(), mode=CONTINUUM_SINGLE_FIELD)

    import time

    import pandas as pd
    import toolviper.utils.logger as logger

    from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights import (
        grid_imaging_weight_density_continuum,
    )

    task_id = int(task_id)
    task_start = time.time()

    start = time.time()
    img_xds = make_task_image(image_params, task_coords, instrument_polarization_basis)
    T_make_empty_image = time.time() - start

    start = time.time()
    ps_xdt = load_task_visibilities(
        img_xds,
        input_data,
        io_engine,
        input_data_store,
        data_selection,
        task_coords,
        processing_set_data_group_name,
        instrument_polarization_basis,
        data_group,
        load_correlated_data=False,
        processing_function_threads=processing_function_threads,
    )
    T_load = time.time() - start

    # ------------------------------------------------------------------
    # Grid the partition-local density contribution.
    # ------------------------------------------------------------------
    start = time.time()

    weight_density_xds = grid_imaging_weight_density_continuum(
        ps_xdt,
        img_xds,
        imaging_weights_params,
        ms_data_group_in_name=processing_set_data_group_name,
        single_precision_gridding=single_precision_gridding,
        processing_function_threads=processing_function_threads,
        input_checked=True,
        kernels=kernels,
    )

    T_grid_weight_density = time.time() - start

    # ------------------------------------------------------------------
    # Validate the map-task output before returning it to the reducer.
    # ------------------------------------------------------------------
    required_variables = (
        "WEIGHT_DENSITY_GRID",
        "SUM_WEIGHT",
    )

    missing_variables = [
        name for name in required_variables if name not in weight_density_xds
    ]

    if missing_variables:
        raise RuntimeError(
            "The weight-density processing function did not create all "
            f"required products. Missing: {missing_variables}."
        )

    if "frequency" not in weight_density_xds.coords:
        raise RuntimeError(
            "The partition-local weight-density result does not contain "
            "a frequency coordinate."
        )

    task_total_time = time.time() - task_start

    timing_df = pd.DataFrame(
        {
            "task_id": [task_id],
            "T_load": [T_load],
            "T_make_empty_image": [T_make_empty_image],
            "T_grid_weight_density": [T_grid_weight_density],
            "T_weight_density_node": [task_total_time],
            "n_frequency_channels": [
                weight_density_xds.attrs.get(
                    "n_input_frequency_channels",
                    weight_density_xds.sizes.get("frequency", 0),
                )
            ],
            "n_weight_density_planes": [weight_density_xds.sizes.get("frequency", 0)],
        }
    )
    _add_task_execution_metadata(timing_df, task_start)

    logger.debug(
        "Finished continuum weight-density task "
        f"{task_id}: "
        f"{weight_density_xds.sizes.get('frequency', 0)} channels, "
        f"{task_total_time:.3f} s."
    )

    # The visibility partition is not needed after its density
    # contribution has been constructed.
    ps_xdt = None
    img_xds = None

    result = {
        "task_id": task_id,
        "weight_density": weight_density_xds,
        "timing_node_tasks": timing_df,
    }
    prepare_continuum_result_for_transfer(result)
    return result


@shares_param_docs
def degrid_imaging_weights_continuum_node(
    image_params,
    imaging_weights_params,
    global_weighting_xds,
    task_coords,
    data_selection,
    input_data_store,
    image_store,
    processing_set_data_group_name="corrected",
    instrument_polarization_basis="linear",
    processing_function_threads=1,
    weight_memory_mode="in_place",
    persisted_imaging_weights=None,
    io_engine="chunk",
    data_group=None,
    input_data=None,
    task_id=0,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """Create final imaging weights for one visibility partition.

    This node implements the map stage of the second distributed continuum
    weighting graph. It loads one processing-set partition, selects the
    corresponding planes from the globally reduced weight-density products,
    degrids the global Briggs weighting solution onto the local visibility
    samples, and either returns the weights or writes them to the temporary
    output-image cache or staged Processing Set targets according to
    ``weight_memory_mode``, together with timing metadata.

    No density gridding or Briggs-factor calculation is performed here.

    Parameters
    ----------
    image_params : dict
        Image geometry and output coordinates: ``image_size``, ``cell_size``,
        ``phase_direction``, ``time_coords``, ``polarization_coords`` and the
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
        Distributed single-field imagers require exactly one image time plane and
        an explicit ``fft_padding``. Designed kernels, including the default,
        require padding at least 1.05; CASA's fixed kernel permits 1.0.
        Continuum imaging also requires ``frequency_coords``,
        ``n_taylor_terms`` (CASA ``nterms``), and ``reference_frequency`` in Hz.
        ``spectral_reference`` sets the spectral frame (default ``"lsrk"``).
    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
        ``weighting_scope`` is ``"local"`` (default) for a density per
        frequency channel or ``"global"`` for one density across all selected
        channels in distributed continuum imaging. Natural weighting is
        independent of this scope.
    global_weighting_xds : xarray.Dataset
        Reduced continuum density grid and global Briggs factors.
    task_coords : dict
        Per-chunk coordinate mapping; ``task_coords[<parallel dim>]`` supplies
        this chunk's parallel coordinate values (``"data"``) and its
        ``"slice"`` into the full output array (for cube imaging the
        parallel dim is ``frequency``).
    data_selection : dict
        Selection passed to the Processing Set loader.
    input_data_store : str
        Path or URL of the input Processing Set.
    image_store : str
        Path/URL of the on-disk Zarr image cube.
    processing_set_data_group_name : str, optional
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
    instrument_polarization_basis : {"linear", "circular"}, optional
        Correlation (instrument) polarization basis the gridding is performed in:
        ``"linear"`` or ``"circular"``. The residual update grids and degrids the
        correlations of this basis and the model update deconvolves in the
        Stokes basis, in which the image is written. The Stokes planes requested
        in ``image_params["polarization_coords"]`` fix the correlations that are
        loaded and gridded: the two parallel hands give ``I, Q`` (linear) or
        ``I, V`` (circular), all four correlations give ``I, Q, U, V``. A sample
        is used only if none of its loaded correlations is flagged.
    processing_function_threads : int, optional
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
    weight_memory_mode : {"in_memory", "in_place", "in_processing_set"}, optional
        Storage policy for calculated continuum imaging weights. ``"in_memory"``
        retains task-local weights in RAM for subsequent graphs. ``"in_place"``
        uses a disposable output-store cache and is the default. ``"in_processing_set"``
        writes and reloads task-local regions in staged Processing Set arrays.
        Only after imaging succeeds are WEIGHT_IMAGING and its provenance registered
        and retained in the input Processing Set; failed runs remove their staging
        targets. Existing persisted weights are protected against replacement.
        Every run calculates its own weights; retained weights are not reused
        automatically. No completed full-array cache is copied. If XRADIO lacks
        the staged Processing Set weight API (casangi/xradio#661), the run raises
        ``NotImplementedError`` before it opens input or creates output.
    io_engine : {"chunk", "xradio"}, optional
        I/O engine of the node tasks. ``"chunk"`` reads and writes Zarr chunk
        blobs (and FITS data blocks) directly by byte offset
        (:mod:`astroviper.utils.io.chunk_io`); ``"xradio"`` reads with XRADIO's
        loaders and xarray and writes with zarr-python. A Measurement Set v2
        and CASA or FITS images are read through XRADIO by both. Default
        ``"chunk"``.
    data_group : dict or None, optional
        Resolved data-group role mapping. Ordinary weight degridding loads
        UVW, weights, and flags. Relative-error weighting also loads the
        correlated-data variable to estimate signal power in this partition.
    input_data : xarray.DataTree or mapping or None, optional
        Preloaded Processing Set partition; when supplied, skip disk loading.
    task_id : int, optional
        Identifier of the parallel chunk being processed.

    kernels : str, dict or None, optional
        Implementations of the compute kernels: the DFT prediction (``dft``),
        the DFT imaging (``dft_image``), the Hogbom and Asp model updates
        (``hogbom``, ``asp``), the uv <-> lm FFTs (``fft``), the gridder
        (``grid``) and the imaging-weight gridder (``weights``). It does not
        choose the gridding convolution kernel (the table that ``grid``
        convolves with). ``None`` (default) calls the reference kernels, as
        without this parameter. A string selects implementations: an optional
        leading ``<impl>`` for every kernel that has it, then ``<kernel>=<impl>``
        tokens, such as ``"fast"`` or ``"fast,hogbom=gpu"``; kernels not named
        stay ``"ref"``. ``fast`` and ``gpu`` give the reference's results
        bit for bit except ``dft=fast``, ``dft=gpu``, ``fft=gpu``,
        ``dft_image=fast`` and ``dft_image=gpu``, which agree to rounding, and
        ``grid=fast`` and ``grid=gpu``, which give ``grid=ref1``'s bits on the
        calls they take; a call they decline (a float32 ``weight`` or a strided
        ``vis_data``, for example: see :mod:`astroviper._kernels.fast.grid`) runs
        the reference as given, on ``processing_function_threads`` threads.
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

    Returns
    -------
    dict
        Task identifier, task-local weight datasets or disk-cache references,
        and one-row node timing metadata. Relative-error weighting adds
        per-MS sums of valid sample count, statistical weight, weighted
        visibility power and spatial imaging weight.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_driver_workflow,
            check_residual_update,
        )

        check_residual_update(locals(), mode=CONTINUUM_SINGLE_FIELD)
        from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
            check_weight_density_method,
        )

        check_weight_density_method(imaging_weights_params)
        check_driver_workflow(locals(), mode=CONTINUUM_SINGLE_FIELD)

    from astroviper.utils.imaging_weight_persistence import check_weight_storage_targets

    check_weight_storage_targets(weight_memory_mode, persisted_imaging_weights)

    import time

    import pandas as pd
    import toolviper.utils.logger as logger
    import xarray as xr

    from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights import (
        degrid_imaging_weights_continuum,
    )

    task_id = int(task_id)
    task_start = time.time()

    if not isinstance(global_weighting_xds, xr.Dataset):
        raise TypeError(
            "global_weighting_xds must be an xarray.Dataset; received "
            f"{type(global_weighting_xds).__name__}."
        )

    start = time.time()
    img_xds = make_task_image(image_params, task_coords, instrument_polarization_basis)
    T_make_empty_image = time.time() - start

    start = time.time()
    spectral_weighting = imaging_weights_params.get("spectral_weighting")
    ps_xdt = load_task_visibilities(
        img_xds,
        input_data,
        io_engine,
        input_data_store,
        data_selection,
        task_coords,
        processing_set_data_group_name,
        instrument_polarization_basis,
        data_group,
        load_correlated_data=spectral_weighting
        in ("relative_error", "relative_error_channel"),
        processing_function_threads=processing_function_threads,
    )
    T_load = time.time() - start

    # -------------------------------------------------------------
    # Degrid the global weighting products.
    # -------------------------------------------------------------
    start = time.time()

    degrid_imaging_weights_continuum(
        ps_xdt,
        img_xds,
        global_weighting_xds,
        imaging_weights_params,
        ms_data_group_in_name=processing_set_data_group_name,
        ms_data_group_out_name=processing_set_data_group_name,
        ms_data_group_out_modified={
            "weight_imaging": "WEIGHT_IMAGING",
        },
        overwrite=True,
        processing_function_threads=processing_function_threads,
        input_checked=True,
        kernels=kernels,
    )

    T_degrid_imaging_weights = time.time() - start
    channel_diagnostics = None
    T_channel_relative_error = 0.0
    if spectral_weighting == "relative_error_channel":
        from astroviper.processing_functions.imaging.relative_error_weighting import (
            apply_output_channel_weights,
        )

        start = time.time()
        channel_diagnostics = apply_output_channel_weights(
            ps_xdt, img_xds, processing_set_data_group_name
        )
        T_channel_relative_error = time.time() - start

    # -------------------------------------------------------------
    # Extract only the task-local imaging-weight arrays.
    # -------------------------------------------------------------
    start = time.time()

    weight_datasets = {}
    power_sums = {}

    for ms_name, ms_xds in ps_xdt.items():
        data_groups = ms_xds.attrs.get("data_groups", {})

        if processing_set_data_group_name not in data_groups:
            raise KeyError(
                f"Processing-set child {ms_name!r} does not contain "
                f"data group {processing_set_data_group_name!r}."
            )

        data_group = data_groups[processing_set_data_group_name]
        weight_name = data_group.get("weight_imaging")

        if weight_name is None:
            raise KeyError(
                f"The degridding stage did not register "
                f"'weight_imaging' for child {ms_name!r}."
            )

        if weight_name not in ms_xds:
            raise KeyError(
                f"The registered imaging-weight variable "
                f"{weight_name!r} is absent from child {ms_name!r}."
            )

        if spectral_weighting == "relative_error":
            from astroviper.processing_functions.imaging.relative_error_weighting import (
                selected_power_sums,
            )

            power_sums[ms_name] = selected_power_sums(
                ms_xds, data_group, include_imaging_weights=True
            )

        weight_da = ms_xds[weight_name]

        # Create an independent lightweight dataset containing only the
        # per-visibility imaging weights. The visibility partition itself
        # must not remain reachable from the map result.
        weight_datasets[ms_name] = xr.Dataset(
            {
                weight_name: xr.Variable(
                    dims=weight_da.dims,
                    data=weight_da.data,
                    attrs=weight_da.attrs.copy(),
                )
            },
            attrs={
                "weight_imaging_name": weight_name,
                "processing_set_data_group_name": (processing_set_data_group_name),
                "task_id": task_id,
            },
        )

    if not weight_datasets:
        raise RuntimeError(
            f"No imaging-weight datasets were produced for task {task_id}."
        )

    T_extract_imaging_weights = time.time() - start
    T_write_imaging_weights = 0.0
    n_processing_set_children = len(weight_datasets)

    if weight_memory_mode in ("in_place", "in_processing_set"):
        start = time.time()
        _write_continuum_weights_in_place(
            ps_xdt, image_store, io_engine, persisted_imaging_weights
        )
        T_write_imaging_weights = time.time() - start
        weight_datasets = {}

    task_total_time = time.time() - task_start

    timing_df = pd.DataFrame(
        {
            "task_id": [task_id],
            "T_load": [T_load],
            "T_make_empty_image": [T_make_empty_image],
            "T_degrid_imaging_weights": [T_degrid_imaging_weights],
            "T_channel_relative_error": [T_channel_relative_error],
            "T_extract_imaging_weights": [T_extract_imaging_weights],
            "T_write_imaging_weights": [T_write_imaging_weights],
            "T_imaging_weight_degrid_node": [task_total_time],
            "n_frequency_channels": [img_xds.sizes.get("frequency", 0)],
            "n_processing_set_children": [n_processing_set_children],
        }
    )
    _add_task_execution_metadata(timing_df, task_start)

    logger.debug(
        "Finished continuum imaging-weight degrid task "
        f"{task_id}: {n_processing_set_children} processing-set children, "
        f"{task_total_time:.3f} s."
    )

    ps_xdt = None
    img_xds = None

    result = {
        "task_id": task_id,
        "weight_datasets": weight_datasets,
        "timing_node_tasks": timing_df,
    }
    if power_sums:
        result["power_sums"] = power_sums
    if channel_diagnostics is not None:
        result["spectral_weighting"] = channel_diagnostics
    prepare_continuum_result_for_transfer(result)
    return result


###############################################################################
# Node task level functionality related to the append node
###############################################################################


def _prepare_continuum_image(
    img_xds,
    input_params,
    *,
    initialize_static_products,
    input_checked=False,
):
    """Convert globally reduced MFS or MVC products to image-domain products.

    For ``continuum_mode='mfs'``, the reduced visibility grids already represent
    Taylor residual terms. They are inverse Fourier-transformed directly into
    ``SKY_RESIDUAL(taylor_term)``. With the direct Fourier transform
    (``gridder="direct_fourier_transform"``) the reduced residual and PSF
    are already Taylor images and are only divided by their normalization.

    For ``continuum_mode='mvc'``, map tasks have already normalized and inverse
    Fourier-transformed their exclusively owned channels, applied the channel
    primary-beam convention, and constructed additive Taylor numerators. The
    reducer sums those compact products; this function performs only their
    global normalization and constructs the effective primary beam.

    MFS retains its direct Taylor-weighted PSF path.  MVC constructs its Taylor
    PSFs from the channel PSF cube. Both restoring beams are fitted only during
    the first imaging cycle; later cycles reinstall the cached static products.
    Primary-beam Taylor polynomials are not installed in iterative images.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Globally reduced image dataset produced by the distributed reduce stage.
        Changed in place: it becomes the image-domain dataset of Taylor
        residuals and static products, in the Stokes basis.

    input_params : dict
        Parameters supplied to the append node. Must contain ``image_params``.
        For later cycles, it must also contain ``static_xds``. A
        ``restoring_beam`` that does not contain the fitted PSF beam
        (:func:`~astroviper.processing_functions.image_analysis.common_beam.correcting_beam`),
        or any ``restoring_beam`` when the fit failed, raises
        ``ValueError`` right after the fit.

    initialize_static_products : bool
        If true, construct and cache the global PSF, restoring-beam fit, and
        reference/common primary beam. This is true only for the first imaging
        cycle. Globally reduced MVC counts become fixed-order Boolean support.

    input_checked : bool, optional
        Skip residual configuration checks performed by an upper layer.
        The input_params dictionary flag is also honored. Product checks
        on the reduced image remain active.

    Returns
    -------
    None

    static_xds : xarray.Dataset
        Cached PSF, primary beam, beam-fit parameters, and maximum sidelobe.

    psf_fit_return_df : pandas.DataFrame or None
        PSF Gaussian-fit timing information. It is non-null only when static
        products are initialized.
    """
    import copy

    import numpy as np

    from astroviper.processing_functions.image_analysis.common_beam import (
        correcting_beam,
    )
    from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
        transform_polarization_basis,
    )
    from astroviper.processing_functions.imaging.imaging_setup.fit_point_spread_function_continuum import (
        point_spread_function_gaussian_fit_continuum,
    )
    from astroviper.processing_functions.imaging.utils.taylor_planes import (
        check_continuum_taylor_layout,
    )

    config = _resolve_continuum_append_configuration(
        input_params, input_checked=input_checked
    )

    n_taylor_terms = config["n_taylor_terms"]
    n_psf_taylor_terms = config["n_psf_taylor_terms"]
    reference_frequency = config["reference_frequency"]
    image_data_group_name = config["image_data_group_in_name"]

    from astroviper.processing_functions.imaging.imager_registry import IMAGERS

    imager = IMAGERS[_continuum_imager_name(input_params)]

    if not initialize_static_products and "static_xds" not in input_params:
        raise KeyError(
            "static_xds must be supplied when static products are "
            "not initialized in this node."
        )
    static_xds = None if initialize_static_products else input_params["static_xds"]

    # The MFS map tasks return Taylor-weighted uv grids (or, with the direct
    # Fourier transform, sums of Taylor images) and the MVC map tasks return
    # Taylor images: the imager makes the residual Taylor images from either.
    imager.combine(
        img_xds,
        config,
        static_xds,
        initialize_static_products=initialize_static_products,
    )

    psf_fit_return_df = None

    # ------------------------------------------------------------------
    # First imaging cycle: form and cache global static products.
    # ------------------------------------------------------------------

    if initialize_static_products:
        # register name of data group
        psf_name = img_xds.attrs["data_groups"][image_data_group_name][
            "point_spread_function"
        ]

        if psf_name not in img_xds:
            raise RuntimeError(
                f"The global PSF inverse FFT did not create {psf_name!r}."
            )

        psf = img_xds[psf_name]

        check_continuum_taylor_layout(
            psf,
            name=psf_name,
            term_dimension="psf_taylor_order",
            expected_count=n_psf_taylor_terms,
        )

        # Update attributes
        img_xds[psf_name].attrs.update(
            {
                "type": "point_spread_function",
                "n_taylor_terms": int(n_taylor_terms),
                "n_psf_taylor_terms": int(n_psf_taylor_terms),
                "reference_frequency": float(reference_frequency),
            }
        )

        # Fit point spread function
        psf_fit_return_df = point_spread_function_gaussian_fit_continuum(
            img_xds,
            image_data_group_in_name=image_data_group_name,
            image_data_group_out_name=image_data_group_name,
            processing_function_threads=config["processing_function_threads"],
        )

        # The restore takes the residual from the PSF beam to a target, so a
        # failed fit or a target that does not contain the PSF beam is refused
        # before any model update. The restore applies the beam of the first
        # polarization to every polarization.
        if input_params.get("restoring_beam") is not None:
            beam_name = img_xds.attrs["data_groups"][image_data_group_name][
                "beam_fit_params_point_spread_function"
            ]
            beam = img_xds[beam_name].isel(polarization=[0])
            values = np.asarray(beam.values, dtype=np.float64)
            if not (
                np.isfinite(values).all()
                and (values[..., 0] > 0.0).all()
                and (values[..., 1] > 0.0).all()
            ):
                raise ValueError(
                    "The PSF fit failed (beam "
                    f"{values.reshape(-1, 3).tolist()} rad): the restore needs "
                    "the PSF beam to take the residual to restoring_beam "
                    f"{list(map(float, input_params['restoring_beam']))} rad."
                )
            correcting_beam(beam, input_params["restoring_beam"])

        # ----------------------------------------------------------
        # Construct or validate the PB used by the model-update/static API.
        # ----------------------------------------------------------

        # Static variables shared with the model-update controls.
        static_image_variable_names = (
            "POINT_SPREAD_FUNCTION",
            "PRIMARY_BEAM",
        )
        static_image_variable_names += (
            "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
            "MAX_SIDELOBE_POINT_SPREAD_FUNCTION",
        )
        static_image_variable_names, static_variable_names = imager.static_products(
            img_xds, config, static_image_variable_names
        )

        missing = [name for name in static_variable_names if name not in img_xds]

        if missing:
            raise KeyError(
                "The first continuum global node could "
                "not construct all static products. "
                f"Missing: {missing}."
            )

        # The image and the cache share the static products: a PSF, its beam and
        # a primary beam are the same in the correlation and the Stokes basis,
        # and no stage changes them.
        for name in static_variable_names:
            img_xds[name] = _read_only_view(img_xds[name].variable)
        static_xds = img_xds[list(static_variable_names)].copy(deep=False)
        # The image's data groups and validation records change in place later.
        static_xds.attrs = copy.deepcopy(img_xds.attrs)
        for name in (
            "MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR",
            "MFS_PRIMARY_BEAM_FIT_MOMENTS",
            *MVC_LOCAL_BEAM_STATIC_VARIABLES,
        ):
            if name in img_xds:
                del img_xds[name]

    # ------------------------------------------------------------------
    # Later imaging cycles: reinstall static products.
    # ------------------------------------------------------------------

    else:
        # Write static variables into img_xds
        _install_static_continuum_products(
            img_xds,
            static_xds,
            image_data_group_name=image_data_group_name,
        )

    # This transformation is performed exactly once, after the global
    # inverse FFT. The map/reduce products must remain in correlation basis.
    transform_polarization_basis(
        img_xds,
        new_polarization_basis="stokes",
        overwrite=True,
    )

    # transform_polarization_basis may place polarization after the spatial
    # dimensions. Restore the canonical layouts required by cycle control,
    # masking, deconvolution, and restoration.
    canonical_dimension_orders = {
        "SKY_RESIDUAL": (
            "time",
            "taylor_term",
            "polarization",
            "l",
            "m",
        ),
        "POINT_SPREAD_FUNCTION": (
            "time",
            "psf_taylor_order",
            "polarization",
            "l",
            "m",
        ),
        "PRIMARY_BEAM": (
            "time",
            "frequency",
            "polarization",
            "l",
            "m",
        ),
        "PRIMARY_BEAM_TAYLOR": (
            "time",
            "taylor_term",
            "polarization",
            "l",
            "m",
        ),
        "SKY_MODEL": (
            "time",
            "taylor_term",
            "polarization",
            "l",
            "m",
        ),
    }

    for variable_name, expected_dims in canonical_dimension_orders.items():
        if variable_name not in img_xds:
            continue

        data_array = img_xds[variable_name]

        if set(data_array.dims) != set(expected_dims):
            raise ValueError(
                f"{variable_name!r} has dimensions "
                f"{data_array.dims}; expected the dimension set "
                f"{expected_dims}."
            )

        img_xds[variable_name] = data_array.transpose(*expected_dims)

    return static_xds, psf_fit_return_df


def _prepare_post_update_continuum_model_state(
    model_update_xds, input_params, previous_model_xds=None, *, input_checked=False
):
    """Accumulate the model and prepare MFS Fourier state inside the append node.

    The distributed application supplies the previous image-domain model as
    append input and only forwards the two state objects returned here. All
    numerical accumulation, polarization conversion, and Fourier preparation
    are delegated to processing functions.

    Parameters
    ----------
    model_update_xds : xarray.Dataset
        Image dataset produced by the current model-update cycle. Its
        ``SKY_MODEL`` is the model, to which the model update added its
        components in place, or with ``previous_model_xds`` the accelerated
        step to add to that model.
    input_params : dict
        Append-node configuration. Later cycles must provide ``model_xds``.
    previous_model_xds : xarray.Dataset, optional
        The model the accelerated step is added to.
    input_checked : bool, optional
        Pass the append node's checked configuration to Fourier preparation.

    Returns
    -------
    model_xds : xarray.Dataset
        Fully accumulated image-domain Taylor model.
    model_uv_xds : xarray.Dataset or None
        Fourier-domain MFS Taylor model, or ``None`` for MVC.
    """
    is_first_cycle = bool(input_params.get("is_first_cycle", True))

    if not is_first_cycle and input_params.get("model_xds") is None:
        raise KeyError(
            "Later continuum append nodes require input_params['model_xds']."
        )

    from astroviper.processing_functions.imaging.imager_registry import IMAGERS

    imager = IMAGERS[_continuum_imager_name(input_params)]
    model_xds = imager.accumulate_model(
        model_update_xds,
        previous_model_xds=previous_model_xds,
        model_state_variables=imager.model_state_variables,
        input_checked=input_checked or input_params.get("input_checked", False),
    )

    model_uv_xds = imager.prepare_model_uv(
        model_xds, input_params=input_params, input_checked=input_checked
    )

    return model_xds, model_uv_xds


def _stop_codes_after_model_update(cycle_control_state, deconvolution):
    """Imaging stop codes of the residual each plane's model update ended with.

    Cycle control decides on the residual of the next residual update
    and only books a model update (``record_model_update``), so after the
    model update ``stop_code_imaging`` still holds the codes of the check
    before it. The plain-step planes are chosen before the next residual
    exists, so the stop test is made, on a copy of the state, on the
    deconvolver's own residual: the latest ``peakres`` and ``masksum`` in
    ``deconvolution``, with the budgets and the no progress and divergence
    runs the model update has booked. The entropy is not followed, as that
    test belongs to the residual of a residual update. Neither
    ``cycle_control_state`` nor ``deconvolution`` changes. Returns a
    ``(time, polarization)`` array.
    """
    import copy

    from astroviper.processing_functions.imaging.utils import check_convergence

    probe = copy.deepcopy(cycle_control_state)
    probe["entropy_stop"] = False
    check_convergence(probe, copy.deepcopy(deconvolution))
    return probe["stop_code_imaging"][:, 0, :]


def _accelerate_continuum_model_increment(
    model_update_xds,
    residual_before_model_update,
    cycle_control_state,
    deconvolution,
    input_params,
):
    """Replace the model of the model update by the accelerated model step.

    The model update added its components to the previous model
    (``input_params["model_xds"]``, none in the first imaging cycle) in place;
    its increment is its model minus that model, positionally.
    The plain increment is taken where the cycle control stop test, made on
    the residual the model update ended with
    (:func:`_stop_codes_after_model_update`), would stop a plane: by the
    conjugate gradient on planes whose residual is below the global
    threshold (within ``threshold_tolerance``), by Nesterov momentum on every
    plane with a stop code. Both take it on planes whose residual entropy
    the entropy stop follows. Returns the image dataset with the step as
    ``SKY_MODEL`` and the acceleration state for the next imaging cycle.
    """
    import numpy as np
    import xarray as xr

    from astroviper.processing_functions.imaging.model_update.cycle_acceleration import (
        conjugate_gradient_model_step,
        nesterov_momentum_model_step,
    )
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_CONTINUE,
        IMAGING_THRESHOLD,
    )

    stop_codes = xr.DataArray(
        _stop_codes_after_model_update(cycle_control_state, deconvolution),
        dims=("time", "polarization"),
    )
    entropy_followed = np.isfinite(cycle_control_state["max_entropy"][:, 0, :])
    state_xds = input_params.get("cycle_acceleration_state_xds")
    model_increment = model_update_xds["SKY_MODEL"]
    previous_model_xds = input_params.get("model_xds")
    if previous_model_xds is not None:
        previous_model = previous_model_xds["SKY_MODEL"]
        model_increment = model_increment.copy(
            data=model_increment.values
            - previous_model.transpose(*model_increment.dims).values
        )
    if input_params["cycle_acceleration"] == "conjugate_gradient":
        residual_name = model_update_xds.attrs["data_groups"][
            input_params.get("image_data_group_in_name", "residual")
        ]["sky"]
        model_step, state_xds = conjugate_gradient_model_step(
            residual_before_model_update,
            model_update_xds[residual_name],
            model_increment,
            plain_step_planes=(stop_codes == IMAGING_THRESHOLD) | entropy_followed,
            cycle_acceleration_state_xds=state_xds,
        )
    elif input_params["cycle_acceleration"] == "nesterov_momentum":
        model_step, state_xds = nesterov_momentum_model_step(
            residual_before_model_update,
            model_increment,
            plain_step_planes=(stop_codes != IMAGING_CONTINUE) | entropy_followed,
            cycle_acceleration_state_xds=state_xds,
            momentum_coefficient=input_params["momentum_coefficient"],
            input_checked=input_params.get("input_checked", False),
        )
    else:
        raise ValueError(
            "cycle_acceleration must be 'none', 'conjugate_gradient' or "
            f"'nesterov_momentum'; received {input_params['cycle_acceleration']!r}."
        )
    return model_update_xds.assign(SKY_MODEL=model_step), state_xds


def _book_accelerated_model_flux(deconvolve_dict, model_step, previous_model_xds):
    """Book the flux of the accelerated model step in the convergence record.

    The model update books ``model_flux`` as the flux of the model it made.
    The acceleration adds another step to the previous model instead, so the
    latest ``model_flux`` of each plane is set to its latest
    ``start_model_flux`` (the flux of the previous model) plus the
    Taylor-term-zero flux of ``model_step``: the flux of the model the next
    model update starts from. The latest ``model_flux_positive``
    and ``model_flux_negative`` become those of that model, the previous
    model (``None`` in the first imaging cycle) plus ``model_step``. Every
    plane of a model update has an entry in ``deconvolve_dict``; entries
    without ``model_flux`` or ``start_model_flux`` are left as they are.
    """
    import numpy as np

    from astroviper.processing_functions.image_analysis.image_statistics import (
        cube_flux_by_sign,
    )

    def taylor_term_zero(model):
        if "taylor_term" in model.dims:
            model = model.isel(taylor_term=0, drop=True)
        return model.transpose("time", "polarization", "l", "m").values

    model = taylor_term_zero(model_step)
    step_flux = np.sum(model, axis=(-2, -1))
    if previous_model_xds is not None:
        model = model + taylor_term_zero(previous_model_xds["SKY_MODEL"])
    model_flux_by_sign = cube_flux_by_sign(model)

    for key, fields in deconvolve_dict.items():
        model_flux = fields.get("model_flux")
        start_model_flux = fields.get("start_model_flux")
        if model_flux is None or start_model_flux is None:
            continue
        model_flux = model_flux if isinstance(model_flux, list) else [model_flux]
        start_model_flux = (
            start_model_flux
            if isinstance(start_model_flux, list)
            else [start_model_flux]
        )
        if not model_flux or not start_model_flux:
            continue
        fields["model_flux"] = model_flux[:-1] + [
            float(start_model_flux[-1]) + float(step_flux[key.time, key.pol])
        ]
        for field, values in zip(
            ("model_flux_positive", "model_flux_negative"),
            model_flux_by_sign,
            strict=True,
        ):
            if field in fields:
                signed = fields[field]
                signed = signed if isinstance(signed, list) else [signed]
                fields[field] = signed[:-1] + [float(values[key.time, key.pol])]


def _prepare_cached_mfs_residual_grid(input_data, input_params):
    """Cache the first MFS observed grid or form a later residual grid.

    Returns the newly captured observed-grid cache during the first cycle and
    ``None`` otherwise. For later cycles the reduced model grid in
    ``input_data["image"]`` is replaced by the observed-minus-model residual.
    """
    import copy

    visibility_memory_mode = input_params.get(
        "visibility_memory_mode",
        "recompute",
    )
    if visibility_memory_mode == "recompute":
        return None
    if visibility_memory_mode not in ("in_memory", "in_place"):
        raise ValueError(
            "visibility_memory_mode must be 'in_memory', 'in_place', or "
            f"'recompute'; received {visibility_memory_mode!r}."
        )

    from astroviper.processing_functions.imaging.imager_registry import IMAGERS

    imager = IMAGERS[_continuum_imager_name(input_params)]
    if "mfs_visibility_grid" not in dict(imager.caches):
        # MVC caches are task-local and have already been applied before each
        # map task's inverse FFT and Taylor construction.
        return None

    image_data_group_name = input_params.get(
        "image_data_group_in_name",
        "residual",
    )
    image_xds = input_data["image"]
    is_first_cycle = bool(input_params.get("is_first_cycle", True))

    if is_first_cycle:
        data_groups = image_xds.attrs.get("data_groups", {})
        if image_data_group_name not in data_groups:
            raise KeyError(
                "The first MFS reduction does not contain image data group "
                f"{image_data_group_name!r}."
            )
        data_group = data_groups[image_data_group_name]
        cache_names = [
            data_group.get("visibility"),
            data_group.get("visibility_normalization"),
        ]
        if any(name is None for name in cache_names):
            raise KeyError(
                "The first MFS reduction does not register both visibility and "
                "visibility_normalization products."
            )
        missing = [name for name in cache_names if name not in image_xds]
        if missing:
            raise KeyError(
                f"The first MFS reduction cannot cache missing variables {missing}."
            )
        # The inverse FFT works in place on the grid of image_xds, so the grid
        # that stays in memory is a copy.
        observed_grid_xds = image_xds[cache_names].copy(
            deep=visibility_memory_mode == "in_memory"
        )
        observed_grid_xds.attrs = copy.deepcopy(image_xds.attrs)
        observed_grid_xds.attrs["visibility_grid_source"] = "observed_data"
        if visibility_memory_mode == "in_place":
            image_store = input_params.get("image_store")
            if not image_store:
                raise KeyError(
                    "In-place MFS visibility caching requires "
                    "input_params['image_store']."
                )
            _write_mfs_visibility_grid_in_place(
                observed_grid_xds,
                image_store,
                input_params.get("io_engine", "chunk"),
            )
            return None
        return observed_grid_xds

    if visibility_memory_mode == "in_memory":
        observed_grid_xds = input_params.get("observed_visibility_grid_xds")
    else:
        image_store = input_params.get("image_store")
        if not image_store:
            raise KeyError(
                "In-place MFS visibility caching requires input_params['image_store']."
            )
        observed_grid_xds = _load_mfs_visibility_grid_in_place(image_store)

    if observed_grid_xds is None:
        raise KeyError("The cached observed-data MFS visibility grid is missing.")

    from astroviper.processing_functions.imaging.residual_update.make_residual_visibility_grid import (
        form_residual_grid_from_cache,
    )

    form_residual_grid_from_cache(
        observed_grid_xds,
        image_xds,
        image_data_group_in_observed=image_data_group_name,
        image_data_group_in_model=image_data_group_name,
        grid_kind="MFS",
    )
    return None


@shares_param_docs
def continuum_cycle_append_node(
    input_data,
    input_params,
    *,
    input_checked: bool = False,
):
    """Prepare the reduced residual and choose model update or finalization.

    This node is executed exactly once per outer cycle control after all frequency chunks
    have been combined by the GraphViper reduce stage. Unlike the map node tasks,
    which operate independently on individual frequency partitions, this node has
    access to the globally accumulated continuum products.

    The node performs the following steps:

    1. inverse FFTs reduced MFS UV grids, or finalizes reduced MVC Taylor
       contributions;
    2. normalizes the residual image and PSF using the accumulated imaging-weight
       products;
    3. converts the image from the instrument correlation basis to the requested
       Stokes basis;
    4. installs the static continuum products (for example, the primary beam and
       fitted restoring beam parameters);
    5. updates the automatic mask with ``input_params["auto_mask_params"]``;
    6. checks convergence on the refreshed residual without consuming budgets;
    7. either updates the model and prepares its state for the next graph, or
       returns the verified residual for the separate finalization graph.

    Restoration-only products and unchanged static state return only in cycle
    one. Later cycle graphs receive only the static quantities used by imaging.
    Finalization/restoration runs once after refreshed-residual stopping.

    The accumulated image-domain model and the optional Fourier-domain MFS model
    are returned to the distributed application as state objects. The application
    forwards them to the next graph without performing numerical model operations.

    With ``input_params["cycle_acceleration"]`` set to ``"conjugate_gradient"`` or
    ``"nesterov_momentum"``, the model increment is replaced by the accelerated
    model step before accumulation, and the latest ``model_flux``,
    ``model_flux_positive`` and ``model_flux_negative`` of each plane in the
    convergence record describe the model after that step; its residual
    statistics, component counts and iteration history describe the model
    update's own increment and residual. The
    state of that acceleration is read from
    ``input_params["cycle_acceleration_state_xds"]`` and returned as
    ``"cycle_acceleration_state_xds"`` in the same way.

    This node performs no distributed processing. It operates on the single,
    globally reduced continuum dataset produced by the GraphViper reduce stage.

    Parameters
    ----------
    input_data : dict or list of dict
        Reduced continuum graph result, optionally wrapped by GraphVIPER.
    input_params : dict
        Cycle state, image/deconvolution configuration, cached products, and
        output-product policy supplied by the distributed driver.

    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.

    Returns
    -------
    dict
        Updated continuum image, model state, static products, convergence
        state, caches, and timing metadata for the next driver cycle.
    """

    if not (input_checked or input_params.get("input_checked", False)):
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_driver_workflow,
            check_model_update,
        )

        check_model_update(input_params, mode=CONTINUUM_SINGLE_FIELD)
        check_driver_workflow(input_params, mode=CONTINUUM_SINGLE_FIELD)

    import time

    from astroviper.utils.io.continuum_cache import single_leaf_cache_mapping

    input_data = _unwrap_continuum_reduce_result(
        input_data,
        "continuum_cycle_append_node",
    )

    is_first_cycle = bool(input_params.get("is_first_cycle", True))

    observed_visibility_grid_xds = _prepare_cached_mfs_residual_grid(
        input_data,
        input_params,
    )
    observed_visibility_grid_mapping = single_leaf_cache_mapping(
        input_data,
        "mvc_visibility_grid",
    )

    # prepare continuum image, this is doing 1.-4.
    pb_cache_mapping = single_leaf_cache_mapping(
        input_data,
        "wideband_primary_beam",
        fallback=input_params.get("pb_cache_mapping"),
    )

    restoration_xds = None
    if is_first_cycle:
        try:
            from astroviper.processing_functions.imaging.imager_registry import IMAGERS

            imager = IMAGERS[_continuum_imager_name(input_params)]
        except ValueError:
            # _prepare_continuum_image refuses a name that is no continuum imager.
            pass
        else:
            restoration_xds = imager.fit_primary_beam_taylor(input_data, input_params)

    img_xds = input_data["image"]
    static_xds, psf_fit_return_df = _prepare_continuum_image(
        img_xds,
        input_params,
        initialize_static_products=is_first_cycle,
        input_checked=input_checked or input_params.get("input_checked", False),
    )

    install_clean_mask(
        img_xds,
        input_params.get("clean_mask"),
        input_params.get("image_data_group_in_name", "residual"),
    )

    auto_mask_state = None
    T_auto_mask = 0.0
    if input_params.get("auto_mask_params") is not None:
        import numpy as np

        from astroviper.processing_functions.imaging.imager_registry import IMAGERS

        imager = IMAGERS[_continuum_imager_name(input_params)]
        start = time.time()
        cycle_control_params = input_params["cycle_control_params"]
        image_data_group_name = input_params.get("image_data_group_in_name", "residual")
        previous_state = input_params.get("auto_mask_state")
        threshold_reached = None
        if previous_state is not None:
            threshold = np.asarray(cycle_control_params["threshold"], dtype=float)
            threshold_per_cycle = np.full(
                previous_state["planes_stopped"].shape, np.inf
            )
            for key, fields in input_params["deconvolution"].items():
                threshold_per_cycle[key.time, key.chan, key.pol] = fields[
                    "threshold_per_cycle"
                ][-1]
            threshold_reached = (threshold > 0) & (threshold_per_cycle <= threshold)
        auto_mask_state = imager.auto_mask(
            img_xds,
            input_params["auto_mask_params"],
            auto_mask_state=previous_state,
            primary_beam_limit=cycle_control_params.get(
                "primary_beam_limit", DEFAULT_PRIMARY_BEAM_LIMIT
            ),
            threshold_reached=threshold_reached,
            processing_function_threads=input_params.get(
                "processing_function_threads", 1
            ),
            image_data_group_in_name=image_data_group_name,
            image_data_group_out_name=image_data_group_name,
            fft_backend=input_params.get("fft_backend", "scipy"),
            input_checked=True,
        )
        T_auto_mask = time.time() - start

    model_update_input_params = dict(input_params)
    model_update_input_params.pop("static_xds", None)

    # A residual-update reduce has no deconvolution work of its own, but keeps
    # the result schema stable by returning an empty imaging_dict. Do not let
    # that placeholder hide the history supplied by the previous model update.
    reduced_deconvolution = input_data.get("deconvolution")
    previous_deconvolution = input_params.get("deconvolution")
    if (
        reduced_deconvolution is not None
        and not reduced_deconvolution
        and previous_deconvolution is not None
        and previous_deconvolution
    ):
        input_data["deconvolution"] = previous_deconvolution

    # Preserve imaging weights collected during the first imaging-cycle reduce.
    weight_cache_mapping = single_leaf_cache_mapping(
        input_data,
        "imaging_weights",
    )

    cycle_acceleration = input_params.get("cycle_acceleration", "none")
    if cycle_acceleration != "none":
        start = time.time()
        residual_name = img_xds.attrs["data_groups"][
            input_params.get("image_data_group_in_name", "residual")
        ]["sky"]
        # The model update can overwrite the residual in place.
        residual_before_model_update = img_xds[residual_name].copy(deep=True)
        T_cycle_acceleration = time.time() - start

    # Run the model update.
    return_dict = model_update_continuum_single_field(
        input_data,
        model_update_input_params,
        input_checked=True,
    )

    # The model, or with cycle acceleration the step to add to the previous one.
    model_update_xds = return_dict["image"]
    previous_model_xds = None
    if cycle_acceleration != "none":
        start = time.time()
        if not return_dict.get("residual_converged", False):
            model_update_xds, return_dict["cycle_acceleration_state_xds"] = (
                _accelerate_continuum_model_increment(
                    model_update_xds,
                    residual_before_model_update,
                    return_dict["cycle_control_state"],
                    return_dict["deconvolution"],
                    input_params,
                )
            )
            previous_model_xds = input_params.get("model_xds")
            if return_dict.get("deconvolution") is not None:
                _book_accelerated_model_flux(
                    return_dict["deconvolution"],
                    model_update_xds["SKY_MODEL"],
                    previous_model_xds,
                )
        del residual_before_model_update
        T_cycle_acceleration += time.time() - start

    # The append stage owns all numerical state preparation needed by the next
    # residual-update graph. The distributed application only forwards these
    # returned objects.
    start = time.time()
    if return_dict.get("residual_converged", False) and not is_first_cycle:
        model_xds = input_params["model_xds"]
        model_uv_xds = input_params.get("model_uv_xds")
    else:
        model_xds, model_uv_xds = _prepare_post_update_continuum_model_state(
            model_update_xds,
            input_params,
            previous_model_xds=previous_model_xds,
            input_checked=True,
        )
    T_prepare_model_state = time.time() - start

    return_dict["model_xds"] = model_xds
    return_dict["model_uv_xds"] = model_uv_xds
    return_dict["auto_mask_state"] = auto_mask_state

    timing_model_update = return_dict.get("timing_model_update")
    if timing_model_update is not None:
        timing_model_update["T_prepare_model_state"] = T_prepare_model_state
        if auto_mask_state is not None:
            timing_model_update["T_auto_mask"] = T_auto_mask
        if cycle_acceleration != "none":
            timing_model_update["T_cycle_acceleration"] = T_cycle_acceleration

    # model_update_continuum_single_field constructs its own return dictionary,
    # so explicitly carry the first-cycle imaging-weight cache through the
    # append node to the distributed driver.
    if "spectral_weighting" in input_data:
        return_dict["spectral_weighting"] = input_data["spectral_weighting"]
    if weight_cache_mapping is not None:
        return_dict["weight_cache_mapping"] = weight_cache_mapping

    # do the same with the channelized primary beams, if present
    if pb_cache_mapping is not None:
        return_dict["pb_cache_mapping"] = pb_cache_mapping

    if observed_visibility_grid_xds is not None:
        return_dict["observed_visibility_grid_xds"] = observed_visibility_grid_xds
    if observed_visibility_grid_mapping is not None:
        return_dict["observed_visibility_grid_mapping"] = (
            observed_visibility_grid_mapping
        )

    if is_first_cycle:
        return_dict["static_xds"] = static_xds
        if restoration_xds is not None:
            return_dict["restoration_xds"] = restoration_xds
    else:
        return_dict.pop("static_xds", None)

    return_dict["timing_psf_fit"] = (
        None if psf_fit_return_df is None else psf_fit_return_df.reset_index(drop=True)
    )

    prepare_continuum_result_for_transfer(return_dict)
    return return_dict


@shares_param_docs
def continuum_finalize_node(
    input_data,
    input_params,
    *,
    input_checked: bool = False,
):
    """Finalize continuum products and optionally restore the model.

    Reuse the verified residual when ``prepared_continuum_image=True``.
    Otherwise prepare reduced MFS UV grids or MVC Taylor contributions first.
    Reuse static products and remove unrequested intermediates; do not perform
    another model update, change iteration budgets, or write the image store.

    Parameters
    ----------
    input_data : dict or list of dict
        Reduced or already prepared continuum graph result.
    input_params : dict
        Static products, accumulated model, restoration options, cache state,
        and output-product policy supplied by the distributed driver.

    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.

    Returns
    -------
    dict
        Final in-memory image and model, any supplied convergence metadata and
        caches, and restoration timing records. Unchanged static state is not
        returned.
    """

    checked = input_checked or input_params.get("input_checked", False)
    if not checked:
        # The node checks its workflow and I/O settings; the restore's
        # settings are checked by the imager's imaging_conclude, which it
        # hands input_checked.
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_driver_workflow,
        )

        check_driver_workflow(input_params, mode=CONTINUUM_SINGLE_FIELD)

    import time

    finalization_start = time.time()

    from astroviper.utils.data_group_tools import modify_data_groups_xds

    input_data = _unwrap_continuum_reduce_result(
        input_data,
        "continuum_finalize_node",
    )

    # sanity check whether products from previous cycles are present
    if "static_xds" not in input_params:
        raise KeyError("continuum_finalize_node requires input_params['static_xds'].")

    if "model_xds" not in input_params:
        raise KeyError("continuum_finalize_node requires input_params['model_xds'].")

    if input_params.get("prepared_continuum_image", False):
        img_xds = input_data["image"]
        static_xds = input_params["static_xds"]
    else:
        _prepare_cached_mfs_residual_grid(input_data, input_params)

        img_xds = input_data["image"]
        static_xds, _ = _prepare_continuum_image(
            img_xds,
            input_params,
            initialize_static_products=False,
            input_checked=checked,
        )

    model_xds = input_params["model_xds"]
    from astroviper.processing_functions.imaging.imager_registry import IMAGERS

    imager = IMAGERS[_continuum_imager_name(input_params)]
    imager.install_model(img_xds, model_xds)

    beam_fit_start = time.time()
    restoration_xds = input_params.get("restoration_xds")
    if restoration_xds is not None:
        from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
            transform_polarization_basis,
        )

        beam_image = restoration_xds.assign(PRIMARY_BEAM=static_xds.PRIMARY_BEAM)
        transform_polarization_basis(
            beam_image, new_polarization_basis="stokes", overwrite=True
        )
        primary_beam_taylor = beam_image.PRIMARY_BEAM_TAYLOR
        img_xds["PRIMARY_BEAM_TAYLOR"] = primary_beam_taylor
        residual_group_name = input_params.get("image_data_group_in_name", "residual")
        residual_group = dict(img_xds.attrs["data_groups"][residual_group_name])
        residual_group["primary_beam_taylor"] = "PRIMARY_BEAM_TAYLOR"
        modify_data_groups_xds(
            img_xds,
            data_group_out_name=residual_group_name,
            data_group_out=residual_group,
            description="Primary-beam Taylor polynomial installed for final products.",
        )

    T_primary_beam_taylor = time.time() - beam_fit_start

    img_xds.attrs["continuum_bandwidth"] = input_params.get(
        "continuum_bandwidth", img_xds.attrs.get("continuum_bandwidth", 0.0)
    )
    if "public_frequency_attrs" in input_params:
        img_xds.frequency.attrs = dict(input_params["public_frequency_attrs"])
    finalization_timing = imager.imaging_conclude(
        img_xds,
        restore=input_params.get("restore", False),
        restoration_output=input_params.get(
            "restoration_output", "primary_beam_corrected"
        ),
        restoring_beam=input_params.get("restoring_beam"),
        image_data_group_in_residual_name=input_params.get(
            "image_data_group_in_name", "residual"
        ),
        primary_beam_limit=input_params.get("cycle_control_params", {}).get(
            "primary_beam_limit", DEFAULT_PRIMARY_BEAM_LIMIT
        ),
        deconvolver=input_params.get("deconvolver", "hogbom"),
        processing_function_threads=input_params.get("processing_function_threads", 1),
        fft_backend=input_params.get("fft_backend", "scipy"),
        input_checked=checked,
    )
    input_data["timing_restore"] = (
        finalization_timing[["T_restore"]].reset_index(drop=True)
        if input_params.get("restore", False)
        else None
    )
    input_data["image"] = img_xds
    input_data.pop("static_xds", None)

    # Preserve the final accumulated model as a separate driver-visible
    # state object as well as installing it in the output image.
    input_data["model_xds"] = img_xds[["SKY_MODEL"]]

    finalization_timing = finalization_timing.assign(
        T_image_cube_task=time.time() - finalization_start,
        T_primary_beam_taylor=T_primary_beam_taylor,
    )
    _add_task_execution_metadata(finalization_timing, finalization_start)
    input_data["timing_finalization"] = finalization_timing
    prepare_continuum_result_for_transfer(input_data)
    return input_data


@shares_param_docs
def model_update_continuum_single_field(
    input_data,
    input_params,
    *,
    input_checked: bool = False,
):
    """Stop test and model update of one imaging cycle, in memory.

    The append stage of the graph runs it on the reduced image: it makes the
    stop test on the residual, takes the per-cycle limits from cycle control,
    calls :meth:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum.model_update`
    and books its iterations. It reads and writes no files.

    Parameters
    ----------
    input_data : dict
        Output of the preceding GraphViper reduce stage. It must contain

        ``input_data["image"]``
            Globally reduced continuum image dataset.

        It may additionally contain

        ``input_data["timing_node_tasks"]``
            Timing information accumulated during the distributed map/reduce
            stages.

    input_params : dict
        Append-node configuration. Expected entries are

        ``cycle_control_params``
            Global CLEAN cycle control parameters.

        Optional entries are

        ``deconvolver``
            Deconvolver name. Defaults to ``"hogbom"``.

        ``processing_function_threads``
            Number of threads passed to the model-update processing function.

        ``cycle_control_state``
            Existing cycle control state. If omitted, a new one is made from
            ``cycle_control_params``.

        ``image_data_group_in_name``
            Residual image data-group name. Defaults to ``"residual"``.

        ``image_data_group_out_name``
            Model image data-group name. Defaults to ``"model"``.

        ``cycle_acceleration``
            The acceleration of the imaging cycles. Defaults to ``"none"``.

        ``model_xds``
            The model of the preceding imaging cycle. The model update adds
            its components to a copy of it, as the cube's adds them to its
            model; without it the model starts from zero.

    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.

    Returns
    -------
    dict
        Dictionary containing

        ``"image"``
            Updated continuum image dataset containing the new sky model.

        ``"timing_node_tasks"``
            Timing dataframe including the model-update stage.

        ``"cycle_control_state"``
            Updated cycle control state.

        ``"residual_converged"``
            True only when refreshed residual statistics confirm a stop,
            including exhausted budgets. A model-update stop is provisional.
    """
    if not (input_checked or input_params.get("input_checked", False)):
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
            check_driver_workflow,
            check_model_update,
        )

        check_model_update(input_params, mode=CONTINUUM_SINGLE_FIELD)
        check_driver_workflow(input_params, mode=CONTINUUM_SINGLE_FIELD)

    import copy
    import time

    import pandas as pd
    import toolviper.utils.logger as logger

    from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
        DECONVOLVERS,
    )
    from astroviper.processing_functions.imaging.utils import (
        check_convergence,
        check_refreshed_residual_divergence,
        copy_residual_statistics,
        ensure_planes,
        get_per_cycle_limits,
        make_cycle_control_state_from_params,
        merge_imaging_dicts,
        plane_threshold,
        record_cycle_time,
        record_model_update,
        resolve_max_cycles,
        update_counts,
    )

    node_start = time.time()

    # GraphViper append normally supplies the preceding graph result directly.
    # Accept a singleton list as well, in case the append execution wrapper
    # retains the reduce-style list convention.
    if isinstance(input_data, list | tuple):
        if len(input_data) != 1:
            raise ValueError(
                "The continuum model-update append node expects exactly one "
                f"reduced input, but received {len(input_data)}."
            )
        input_data = input_data[0]

    # Sanity checks
    if not isinstance(input_data, dict):
        raise TypeError(
            "input_data must be the dictionary returned by the continuum "
            f"reduce stage, not {type(input_data).__name__}."
        )

    if "image" not in input_data:
        raise KeyError(
            "The continuum reduce result does not contain the required 'image' entry."
        )

    if "cycle_control_params" not in input_params:
        raise KeyError("input_params must contain 'cycle_control_params'.")

    # Prepare control parameters
    img_xds = input_data["image"]
    # Stopping statistics and model updates must use the same clean support.
    # Resolve the public beam cutoff once into a local control view; measuring
    # residuals outside that support can keep cleaning running on pixels the
    # model update cannot address. Preserve the caller's original configuration.
    cycle_control_params = {
        "primary_beam_limit": DEFAULT_PRIMARY_BEAM_LIMIT,
        **input_params["cycle_control_params"],
    }
    deconvolver = input_params.get("deconvolver", "hogbom")
    processing_function_threads = input_params.get(
        "processing_function_threads",
        1,
    )

    image_data_group_in_name = input_params.get(
        "image_data_group_in_name",
        "residual",
    )
    image_data_group_out_name = input_params.get(
        "image_data_group_out_name",
        "model",
    )

    # This state is separate from input_checked and from persisted diagnostics.
    hessian_cache = dict(input_params.get("hessian_cache") or {})
    if "spectral_diagnostics" in input_params:
        img_xds.attrs.setdefault("input_validation", {})["spectral_design"] = (
            copy.deepcopy(input_params["spectral_diagnostics"])
        )

    # -------------------------------------------------------------
    # Obtain the cycle control state.
    # -------------------------------------------------------------
    cycle_control_state = input_params.get("cycle_control_state")
    if cycle_control_state is None:
        cycle_control_state = make_cycle_control_state_from_params(cycle_control_params)

    # A fresh map/reduce graph does not contain the preceding append node's
    # convergence history. Accept that persistent state through input_params so
    # later cycle controls retain the measured peak and PSF sidelobe.
    combined_deconvolve_dict = input_data.get(
        "deconvolution",
        input_params.get("deconvolution"),
    )

    if combined_deconvolve_dict is None:
        combined_deconvolve_dict = {}

    timing = {
        "T_cycle_control": 0.0,
        "T_model_update": 0.0,
        "T_convergence": 0.0,
    }

    # The refreshed residual verifies the current accumulated model. This
    # check consumes neither iterations nor a model-update cycle; a threshold
    # stop reported by the preceding model update may be revoked here.
    start = time.time()
    ensure_planes(
        cycle_control_state, img_xds.sizes["time"], 1, img_xds.sizes["polarization"]
    )
    from astroviper.processing_functions.imaging.imager_registry import IMAGERS

    imager = IMAGERS[_continuum_imager_name(input_params)]
    residual_imaging_dict = imager.residual_imaging_dict(
        img_xds, image_data_group_in_name, cycle_control_params
    )
    # The residual update of this cycle ran in the map tasks before this one:
    # its time is that of the longest of them.
    residual_timing = input_data.get("timing_node_tasks")
    if residual_timing is not None and "T_image_cube_task" in residual_timing:
        record_cycle_time(
            residual_imaging_dict,
            "t_residual_update",
            residual_timing["T_image_cube_task"].max(),
        )
    # MVC's minor-cycle Hessian is approximate. Compare successive exact,
    # visibility-refreshed Taylor-zero residuals and stop a runaway before
    # another model update, unless the deconvolver can raise the peak of a
    # healthy residual.
    if (
        imager.approximate_hessian
        and not DECONVOLVERS[deconvolver].peak_residual_can_rise
    ):
        diverged = check_refreshed_residual_divergence(
            cycle_control_state, residual_imaging_dict
        )
        if diverged:
            details = ", ".join(
                f"(time={idx[0]}, polarization={idx[2]}): {previous:.6g} -> "
                f"{current:.6g}"
                for idx, previous, current in diverged
            )
            logger.warning(
                "MVC stopped because the exact refreshed Taylor-term-zero "
                "residual peak grew by more than a factor of 3 in one imaging "
                f"cycle ({details}). This is a divergence safeguard, not a "
                "converged solution; the resulting image is not scientifically "
                "usable."
            )
    if cycle_control_state["max_cycles"] == "auto":
        import numpy as np

        from astroviper.processing_functions.imaging.weight_statistics import (
            continuum_sensitivity,
        )

        sensitivity = None
        if any(
            plane_threshold(cycle_control_state, pol) <= 0
            for pol in range(img_xds.sizes["polarization"])
        ):
            if "auto_weight_sums" not in input_data:
                raise KeyError(
                    "Automatic continuum cycle limits with zero threshold require reduced auto_weight_sums."
                )
            sensitivity = np.broadcast_to(
                continuum_sensitivity(
                    input_data["auto_weight_sums"], img_xds.polarization.values
                ),
                (img_xds.sizes["time"], 1, img_xds.sizes["polarization"]),
            )
        resolve_max_cycles(
            cycle_control_state, residual_imaging_dict, sensitivity=sensitivity
        )

    stopcode, stopdesc = check_convergence(cycle_control_state, residual_imaging_dict)
    if stopcode.imaging != 0:
        # No processing-function update follows convergence. Validate the
        # actual final products here, with the same content-verified cache.
        from astroviper.processing_functions.imaging.config_check import (
            CONTINUUM_SINGLE_FIELD,
        )
        from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
            check_model_products,
        )

        img_xds.attrs.setdefault("input_validation", {})["model_products"] = (
            check_model_products(
                img_xds,
                input_params,
                mode=CONTINUUM_SINGLE_FIELD,
                image_data_group_in_name=image_data_group_in_name,
                image_data_group_out_name=image_data_group_out_name,
                hessian_cache=hessian_cache,
            )
        )
        import xarray as xr

        from astroviper.utils.data_group_tools import modify_data_groups_xds

        img_xds["SKY_MODEL"] = xr.zeros_like(img_xds["SKY_RESIDUAL"])
        modify_data_groups_xds(
            img_xds,
            data_group_out_name=image_data_group_out_name,
            data_group_out={"sky": "SKY_MODEL"},
            description="Zero model increment after refreshed residual verification.",
        )
        timing["T_convergence"] = time.time() - start
        timing["T_model_update_node_task"] = time.time() - node_start
        result = {
            "image": img_xds,
            "timing_node_tasks": input_data.get("timing_node_tasks"),
            "timing_model_update": pd.DataFrame(
                {key: [value] for key, value in timing.items()}
            ),
            "deconvolution": combined_deconvolve_dict,
            "cycle_control_state": cycle_control_state,
            "stopcode": stopcode,
            "stopdesc": stopdesc,
            "residual_statistics": residual_imaging_dict,
            "residual_converged": True,
            "is_first_cycle": False,
            "hessian_cache": hessian_cache,
        }
        prepare_continuum_result_for_transfer(result)
        return result

    # Reuse the shared controls with fresh statistics on every cycle, rather
    # than using the preceding approximate model-update residual history.
    max_iter_per_cycle_updated, threshold_per_cycle = get_per_cycle_limits(
        cycle_control_state, residual_imaging_dict
    )

    timing["T_cycle_control"] = time.time() - start

    deconvolve_params = {
        **cycle_control_params,
        "max_iter_per_cycle_updated": max_iter_per_cycle_updated,
        "threshold_per_cycle": threshold_per_cycle,
    }

    # -------------------------------------------------------------
    # Run the model-update processing function.
    #
    # img_xds is already in memory and is modified in place. The model
    # update adds its components to a copy of the previous model, as the
    # cube's adds them to its model.
    # -------------------------------------------------------------
    start = time.time()

    previous_model_xds = input_params.get("model_xds")
    if previous_model_xds is not None:
        residual = img_xds["SKY_RESIDUAL"]
        previous_model = previous_model_xds["SKY_MODEL"].transpose(*residual.dims)
        model = residual.copy(data=previous_model.values.copy())
        model.attrs = previous_model.attrs.copy()
        img_xds["SKY_MODEL"] = model

    (
        deconvolve_dict,
        model_update_return_df,
    ) = imager.model_update(
        img_xds,
        deconvolver,
        deconvolve_params,
        processing_function_threads=processing_function_threads,
        image_data_group_in_name=image_data_group_in_name,
        image_data_group_out_name=image_data_group_out_name,
        kernels=input_params.get("kernels"),
        input_checked=True,
        product_config=input_params,
        hessian_cache=hessian_cache,
    )
    copy_residual_statistics(deconvolve_dict, residual_imaging_dict)

    timing["T_model_update"] = time.time() - start
    record_cycle_time(deconvolve_dict, "t_model_update", timing["T_model_update"])

    # -------------------------------------------------------------
    # Update convergence bookkeeping.
    # -------------------------------------------------------------
    start = time.time()

    # The model update decides nothing: its iterations, its stop code and the
    # no progress and divergence runs are booked for the stop test on the next
    # refreshed residual. stopcode and stopdesc stay those of the check above.
    update_counts(cycle_control_state, deconvolve_dict)
    record_model_update(cycle_control_state, deconvolve_dict)

    combined_deconvolve_dict = merge_imaging_dicts(
        [
            combined_deconvolve_dict,
            deconvolve_dict,
        ]
    )

    timing["T_convergence"] = time.time() - start
    timing["T_model_update_node_task"] = time.time() - node_start

    logger.debug(
        "Continuum model update finished with "
        f"major stop code {stopcode.imaging}: {stopdesc}"
    )

    node_timing_df = pd.DataFrame({key: [value] for key, value in timing.items()})

    if model_update_return_df is not None:
        node_timing_df = pd.concat(
            [
                node_timing_df.reset_index(drop=True),
                model_update_return_df.reset_index(drop=True),
            ],
            axis=1,
        )

    # Preserve the map/reduce timing separately rather than mixing rows from
    # different types of node task.
    result = {
        "image": img_xds,
        "timing_node_tasks": input_data.get("timing_node_tasks"),
        "timing_model_update": node_timing_df,
        "deconvolution": combined_deconvolve_dict,
        "residual_converged": False,
        "residual_statistics": residual_imaging_dict,
        "cycle_control_state": cycle_control_state,
        "stopcode": stopcode,
        "stopdesc": stopdesc,
        "is_first_cycle": False,
        "hessian_cache": hessian_cache,
    }
    prepare_continuum_result_for_transfer(result)
    return result
