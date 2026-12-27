"""Steps that the cube and continuum imaging drivers share."""


def read_only_mappings_as_dicts(value):
    """``value`` with every ``types.MappingProxyType`` in it, through dicts,
    lists and tuples, as a dict. A container that holds none is returned itself."""
    import types

    if isinstance(value, (dict, types.MappingProxyType)):
        converted = {
            key: read_only_mappings_as_dicts(item) for key, item in value.items()
        }
        unchanged = isinstance(value, dict) and all(
            converted[key] is item for key, item in value.items()
        )
    elif isinstance(value, (list, tuple)):
        converted = [read_only_mappings_as_dicts(item) for item in value]
        unchanged = all(new is item for new, item in zip(converted, value, strict=True))
        if isinstance(value, tuple):
            converted = tuple(converted)
    else:
        return value
    return value if unchanged else converted


def make_empty_image_xds(
    image_params,
    image_data_variables_keep,
    application_name,
    timing,
    **sky_image_options,
):
    """The empty image dataset of a driver, with the data groups of its kept variables and,
    for a list of point sources, the coordinate ``sky_dir_label``.

    Parameters
    ----------
    image_params : dict
        The image's ``phase_direction``, ``image_size``, ``cell_size``,
        ``frequency_coords``, ``polarization_coords`` and ``time_coords``, and
        optionally its ``direction_reference``.
    image_data_variables_keep : list of str
        The image variables the run keeps.
    application_name : str
        The driver, named in the description of each data group.
    timing : dict
        The driver's timing, which gets ``T_make_empty_image_xds``.
    **sky_image_options
        Further arguments of ``xradio.image.make_empty_sky_image``.

    Returns
    -------
    xarray.Dataset
    """
    import time

    from xradio.image import make_empty_sky_image

    from astroviper.utils.data_group_tools import modify_data_groups_xds
    from astroviper.utils.io.image_store import image_data_groups_for_kept_variables

    start = time.time()
    img_xds = make_empty_sky_image(
        phase_center=image_params["phase_direction"],
        image_size=image_params["image_size"],
        cell_size=image_params["cell_size"],
        frequency_coords=image_params["frequency_coords"],
        pol_coords=image_params["polarization_coords"],
        time_coords=image_params["time_coords"],
        direction_reference=image_params.get("direction_reference", "fk5"),
        do_sky_coords=False,
        **sky_image_options,
    )
    timing["T_make_empty_image_xds"] = time.time() - start

    # Register the image data groups for the kept variables so the on-disk
    # store carries the same group layout the node tasks build in memory
    # (make_empty_sky_image only stamps an empty "base" placeholder, which is
    # dropped here in favor of the real groups).
    img_xds.attrs.get("data_groups", {}).pop("base", None)
    for data_group_name, data_group in image_data_groups_for_kept_variables(
        image_data_variables_keep
    ).items():
        modify_data_groups_xds(
            img_xds,
            data_group_out_name=data_group_name,
            data_group_out=data_group,
            description=f"Created by the {application_name} driver; "
            "populated by its node tasks.",
        )
    if "point_source_ra_dec" in image_data_variables_keep:
        img_xds = img_xds.assign_coords(sky_dir_label=["ra", "dec"])
    return img_xds


def make_frequency_parallel_coords(img_xds, n_frequency_chunks):
    """The parallel coordinates of a driver's node tasks, on frequency.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The empty image dataset.
    n_frequency_chunks : int
        The number of frequency chunks, one node task each.

    Returns
    -------
    parallel_coords : dict
        ``{"frequency": ...}`` of ``make_parallel_coord``.
    frequency_boundaries : dict or None
        The frequency boundaries of the image channels.
    """
    import toolviper.utils.logger as logger
    from graphviper.graph_tools.coordinate_utils import make_parallel_coord

    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        calculate_frequency_boundaries,
    )

    frequency_boundaries = calculate_frequency_boundaries(img_xds.frequency.values)

    parallel_coords = {}
    parallel_coords["frequency"] = make_parallel_coord(
        coord=img_xds.frequency, n_chunks=n_frequency_chunks
    )
    logger.info(
        "Number of frequency chunks ... : "
        + str(len(parallel_coords["frequency"]["data_chunks"]))
    )
    return parallel_coords, frequency_boundaries


def map_tasks_to_input(parallel_coords, ps_xdt, img_xds, frequency_boundaries, timing):
    """The node-task data mapping, with the frequency boundaries of each task.

    Parameters
    ----------
    parallel_coords : dict
        The parallel coordinates of the node tasks.
    ps_xdt : xarray.DataTree
        The input processing set.
    img_xds : xarray.Dataset
        The empty image dataset.
    frequency_boundaries : dict or None
        The frequency boundaries of the image channels.
    timing : dict
        The driver's timing, which gets ``T_interpolate_data_coords``.

    Returns
    -------
    dict
        The mapping of ``interpolate_data_coords_onto_parallel_coords``; each
        task's frequency coordinate holds the boundaries of its channels (None
        for a one-channel image) and, for a one-channel image, those of each
        measurement set it reads.
    """
    import time

    from graphviper.graph_tools.coordinate_utils import (
        interpolate_data_coords_onto_parallel_coords,
    )

    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        calculate_observation_frequency_boundaries,
        select_frequency_boundaries,
    )

    start = time.time()
    observation_frequency_boundaries = calculate_observation_frequency_boundaries(
        img_xds.frequency.values, ps_xdt
    )
    node_task_data_mapping = interpolate_data_coords_onto_parallel_coords(
        parallel_coords, ps_xdt
    )
    for task in node_task_data_mapping.values():
        coordinate = task["task_coords"]["frequency"]
        coordinate["frequency_boundaries"] = select_frequency_boundaries(
            frequency_boundaries, coordinate["data"]
        )
        if observation_frequency_boundaries:
            coordinate["observation_frequency_boundaries"] = {
                name: observation_frequency_boundaries[name]
                for name, selection in task["data_selection"].items()
                if selection is not None
            }

    timing["T_interpolate_data_coords"] = time.time() - start
    return node_task_data_mapping


def select_correlations(node_task_data_mapping, correlation_selections):
    """Add each measurement set's correlation selection to the tasks that read it.

    Parameters
    ----------
    node_task_data_mapping : dict
        The node-task data mapping, changed in place.
    correlation_selections : dict
        ``{measurement set name: selection}``: the positions of the needed
        correlations (``correlation_selection``), or None to select nothing.
    """
    for ms_name, selection in correlation_selections.items():
        if selection is None:
            continue
        for task in node_task_data_mapping.values():
            if task["data_selection"].get(ms_name) is not None:
                task["data_selection"][ms_name]["polarization"] = selection


def select_integrations(
    node_task_data_mapping, ps_xdt, reaches_image, sample_step, pointing
):
    """Let each task of a mosaic load only the integrations whose beams reach its image.

    A task gets for each Measurement Set

    - in ``data_selection[ms_name]["time"]`` a short list of slices, with one integration
      more on both sides: the motion of an antenna follows from neighbouring integrations,
    - in ``data_selection[ms_name]["pointing_xds"]`` the part of the pointing table for them:
      a list of slices, ``"time"``, and the step of the whole table in s, ``"sample_step"``
      (:func:`~astroviper.utils.io.measurement_set_v4.select_pointing_samples`). Without
      this key it loads the whole table,

    and in ``task_coords["frequency"]["beam_radius"]`` how far (rad) the beam of each of its
    channels reaches from its pointing. A Measurement Set without such an integration leaves
    the task.

    Parameters
    ----------
    node_task_data_mapping : dict
        The node-task data mapping, changed in place.
    ps_xdt : xarray.DataTree
        The input processing set. Of the pointing tables only the times are read.
    reaches_image : dict of xarray.DataArray, [time, image_frequency] bool
        From
        :func:`~astroviper.processing_functions.imaging.config_check.mosaic.find_times_that_reach_image`,
        with all channels of the image.
    sample_step : dict of float, s
        The step of the pointing table of each Measurement Set, from
        :func:`~astroviper.processing_functions.coordinates.observation_geometry.add_observation_geometry`.
        One whose geometry is stored with the data has no step here.
    pointing : {"pointing_table", "phase_center"}
        The tasks load no pointing table for ``"phase_center"``.
    """
    from astroviper.processing_functions.coordinates.observation_geometry import (
        pointing_samples_of_times,
    )
    from astroviper.utils.index_slices import slices_of_places

    for ms_name, reaches in reaches_image.items():
        tasks = []
        times = []
        for task in node_task_data_mapping.values():
            if ms_name not in task["data_selection"]:
                continue
            channels = task["task_coords"]["frequency"]["slice"]
            task["task_coords"]["frequency"]["beam_radius"] = (
                reaches.beam_radius.values[channels].tolist()
            )
            of_task = slices_of_places(
                reaches.values[:, channels].any(axis=1), n_beside=1
            )
            if of_task:
                tasks.append(task["data_selection"])
                times.append(of_task)
            else:
                del task["data_selection"][ms_name]
        samples = None
        if pointing == "pointing_table" and ms_name in sample_step:
            samples = pointing_samples_of_times(
                ps_xdt[ms_name]["pointing_xds"].dataset,
                ps_xdt[ms_name].time,
                times,
                sample_step[ms_name],
            )
        for number, selection in enumerate(tasks):
            selection[ms_name]["time"] = times[number]
            if samples is not None:
                selection[ms_name]["pointing_xds"] = {
                    "time": samples[number],
                    "sample_step": sample_step[ms_name],
                }


def get_data_group_of_tasks(node_task_data_mapping, ps_xdt, data_group_name):
    """The role->variable mapping that the loaders of all node tasks get.

    It is that of the first measurement set that a task reads: the input checks
    require those that are read, and only those, to name the same variables.

    Parameters
    ----------
    node_task_data_mapping : dict
        The node-task data mapping.
    ps_xdt : xarray.DataTree
        The input processing set.
    data_group_name : str
        The data group to image.

    Returns
    -------
    dict
    """
    read = {
        ms_name
        for task in node_task_data_mapping.values()
        for ms_name in task["data_selection"]
    }
    first_ms = next(ms_xdt for ms_name, ms_xdt in ps_xdt.items() if ms_name in read)
    return first_ms.dataset.attrs["data_groups"][data_group_name]


def check_task_inputs(
    node_task_data_mapping, ps_xdt, config, *, image_params, mode, timing
):
    """Check the channel partitions of the node tasks, then preflight the input.

    Parameters
    ----------
    node_task_data_mapping : dict
        The node-task data mapping.
    ps_xdt : xarray.DataTree
        The input processing set.
    config : dict
        The driver's ``locals()``, which the preflight reads. An entry
        ``report_known_sky_image`` is checked against the empty image ``img_xds``.
    image_params : dict
        The image parameters the partitions are checked against.
    mode : ImagingMode
        The driver's imaging mode.
    timing : dict
        The driver's timing, which gets ``T_input_preflight``.

    Returns
    -------
    dict
        The spectral diagnostics of ``preflight_imaging_inputs``.
    """
    import time

    from astroviper.node_tasks.imaging.config_check import preflight_imaging_inputs
    from astroviper.processing_functions.imaging.config_check.param_check_driver_workflow import (
        check_channel_partitions,
    )

    check_channel_partitions(
        node_task_data_mapping,
        ps_xdt,
        image_params=image_params,
        mode=mode,
    )
    preflight_start = time.time()
    if config.get("report_known_sky_image") is not None:
        check_known_sky_image(config["report_known_sky_image"], config["img_xds"])
    spectral_diagnostics = preflight_imaging_inputs(ps_xdt, config, mode=mode)
    timing["T_input_preflight"] = time.time() - preflight_start
    return spectral_diagnostics


def check_known_sky_image(known_sky_image, img_xds):
    """Check that the report of a run can compare its image with this known sky, which it
    does only after the imaging.

    Parameters
    ----------
    known_sky_image : str
        ``report_known_sky_image`` of the application.
    img_xds : xarray.Dataset
        The empty image of the run.

    Raises
    ------
    ValueError
        From
        :func:`~astroviper.distributed_applications.imaging.reports_generation.known_sky_report.open_known_sky`.
    """
    from astroviper.distributed_applications.imaging.reports_generation.known_sky_report import (
        open_known_sky,
    )

    try:
        open_known_sky(known_sky_image, img_xds)
    except ValueError as error:
        raise ValueError(
            f"report_known_sky_image={known_sky_image!r}: {error}"
        ) from error


def log_driver_timing(timing, phases, total_key):
    """Log the summary of a driver's timing.

    Parameters
    ----------
    timing : dict
        The driver's timing.
    phases : list
        The driver's layout of its timing (``format_timing_summary``).
    total_key : str
        The key of the total in ``timing``.
    """
    import toolviper.utils.logger as logger

    from astroviper.utils.timing import format_timing_summary

    logger.info(
        format_timing_summary(
            timing,
            phases,
            total_key=total_key,
            title="AstroVIPER distributed-application timing (driver, seconds)",
            total_label="TOTAL (driver wall time)",
        )
    )


def load_clean_mask(clean_mask, image_size):
    """Load and validate an optional two-dimensional CLEAN mask.

    Parameters
    ----------
    clean_mask : str or os.PathLike or None
        Path of a NumPy ``.npy`` file holding one image plane.
    image_size : sequence of int
        Expected ``(l, m)`` shape of the plane.

    Returns
    -------
    numpy.ndarray or None
        C-contiguous bool plane, ``True`` where the file holds a value greater
        than 0.5; ``None`` when ``clean_mask`` is ``None``.

    Raises
    ------
    ValueError
        If the plane does not have shape ``image_size``, holds non-finite values
        or selects no pixel.
    """
    if clean_mask is None:
        return None

    import numpy as np

    clean_mask_array = np.squeeze(np.asarray(np.load(clean_mask)))
    expected_shape = tuple(int(value) for value in image_size)
    if clean_mask_array.ndim != 2 or clean_mask_array.shape != expected_shape:
        raise ValueError(
            "clean_mask must contain one 2-D image plane with shape "
            f"{expected_shape}; received {clean_mask_array.shape}."
        )
    if not np.all(np.isfinite(clean_mask_array)):
        raise ValueError("clean_mask contains non-finite values.")

    clean_mask_array = np.ascontiguousarray(clean_mask_array > 0.5)
    if not np.any(clean_mask_array):
        raise ValueError("clean_mask does not select any pixels.")
    return clean_mask_array
