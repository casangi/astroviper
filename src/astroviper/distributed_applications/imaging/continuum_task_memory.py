"""The memory of the stages of a continuum image with beam models, and how their work is
divided into tasks.

:func:`divide_continuum_work` chooses the numbers of tasks, of data blocks and of planes that
are cleaned at the same time, so that each stage fits into the memory of a worker. The bytes of
:func:`continuum_stage_bytes` are the arrays that a stage holds at its peak: upper limits near
the measured peaks of the resident memory.
"""

import functools
import math

import numpy as np

from astroviper.distributed_applications.imaging.task_memory import (
    ALL_OF_TABLES,
    CARD_START_BYTES,
    JONES_WORK_BYTES,
    has_model_updates,
    mask_box,
    phase_center_lm,
)

_GIB = 1024**3
# A worker with the libraries that its first task loads. Between the nodes of a run they had 309
# to 327 MB.
_PROCESS_BYTES = int(0.32 * _GIB)
# Each further thread of a worker: its heap in the C library, and what it holds while the first
# tasks of all threads load the tables of astropy at the same time.
_THREAD_BYTES = 48_000_000
# The most that the C library kept of arrays below 32 MB after they were freed, for images of
# 1024 and 2048 pixels. In the workers of a cluster it keeps nothing: Dask starts them with a
# setting for it (MALLOC_TRIM_THRESHOLD_).
_KEPT_BYTES = int(0.25 * _GIB)
# Of each task what does not grow with the image or the data: blocks of rows, the tables of the
# matrices on their raster, and what the C library keeps of small arrays.
_TASK_BYTES = 50_000_000
# The data of a task over the size of the visibilities, weights and flags in the store, measured
# with 8 to 72 data channels: with the chunks that they are read from and their imaging weights,
# and in a residual update with the visibilities of the model and of the residual, in single and
# in double precision. For the weights of the whole band no visibilities are read.
_DATA_OF_SETUP = 1.7
_DATA_OF_RESIDUAL_UPDATE = {True: 3.3, False: 4.2}
# Beside them the setup makes the matrices of the weights, in blocks of samples: so many times
# their size in the store, and at most so many bytes.
_WEIGHT_MATRIX = (3.5, 40_000_000)
# The functions of the regions need weights for parts of an image channel. On the longest
# baseline the phase of a source at the distance of one region changes by up to this many turns
# over a part (make_region_weights).
_TURNS_OF_PART = 1.5
# The time that a task needs for the data of an image channel, over that for the images of one
# block of them. (Three epochs of VLASS with images of 7200 x 7200 pixels.)
_DATA_TIME = 17
_REGIONS = "point spread functions of the regions"
_WEIGHTS = "weights of the whole band"


class _Cluster:
    """The workers of a run.

    Parameters
    ----------
    thread_info : dict or None
        As for the applications.
    process_bytes : int
        The memory of a worker process with one thread, without its tasks.
    """

    def __init__(self, thread_info, process_bytes):
        from astroviper.utils.data_partitioning import get_thread_info

        thread_info = thread_info or get_thread_info()
        # A user can leave the workers out. Then each thread has its own.
        self.workers = thread_info.get("workers") or [
            (1, thread_info["memory_per_thread"])
        ] * int(thread_info["n_threads"])
        self.n_threads = sum(n_threads for n_threads, _ in self.workers)
        most_threads = max(n_threads for n_threads, _ in self.workers)
        self.process_bytes = process_bytes + (most_threads - 1) * _THREAD_BYTES

    def tasks_at_a_time(self, n_tasks):
        """The most of ``n_tasks`` that a worker has at the same time."""
        share = math.ceil(n_tasks / len(self.workers))
        return max(min(n_threads, share) for n_threads, _ in self.workers)

    def room(self, n_tasks):
        """The bytes that each of ``n_tasks`` may take."""
        share = math.ceil(n_tasks / len(self.workers))
        return min(
            (size * _GIB - self.process_bytes) / min(n_threads, share)
            for n_threads, size in self.workers
        )

    def divide(self, n_parts, blocks_that_fit):
        """The number of tasks for ``n_parts`` that ends first, and its number of blocks.

        ``blocks_that_fit(room)`` is the smallest number of data blocks of a part whose task fits
        into ``room`` bytes, or ``None``. The result is ``(1, None)`` if no task fits."""
        best = (math.inf, 1, None)
        for n_tasks in range(1, min(n_parts, self.n_threads) + 1):
            n_blocks = blocks_that_fit(self.room(n_tasks))
            if n_blocks is None:
                break
            seconds = math.ceil(n_parts / n_tasks) * (_DATA_TIME + n_blocks)
            best = min(best, (seconds, n_tasks, n_blocks))
        return best[1:]


def divide_continuum_work(ps_xdt, img_xds, image_channels, config):
    """Choose the numbers of tasks, data blocks and planes of a run, before anything is
    written.

    A graph has at most one task for each image channel and for each Dask thread, so that all of
    its tasks can run at the same time. Of the numbers that fit into the memory it gets the one
    that ends first: a task with less memory reads the data of an image channel in more blocks,
    and each block has images of its own.

    Parameters
    ----------
    ps_xdt : mapping
        Lazy Measurement Sets ``{name: node}``. Their sizes and types are read.
    img_xds : xarray.Dataset
        Image of the run. Its coordinates ``l``, ``m`` and ``polarization`` are read.
    image_channels : list of dict
        ``data_selection`` of each image channel, as the map nodes take them. Changed in place:
        ``n_data_blocks`` is the number of blocks of its data in a residual update.
    config : mapping
        The parameters of :func:`continuum_stage_bytes`, with ``imager``, ``thread_info``,
        ``n_mapping_parallelism``, ``processing_set_data_group_name`` and
        ``compute_resources`` (:func:`~astroviper.utils.data_partitioning.get_compute_resources`).

    Returns
    -------
    division : dict
        ``n_setup_tasks``, ``n_region_tasks``, ``n_residual_update_tasks`` and
        ``n_planes_at_once``.
    stages : pandas.DataFrame
        A row for each stage, with its name as the index: ``n_tasks``, ``tasks_at_a_time`` (the
        most that a worker has) and ``estimated_bytes``, the memory of a worker process with
        them.

    Raises
    ------
    ValueError
        If a stage does not fit into the memory of a worker with one task at a time, one data
        channel in a block and one plane at once. With a number of tasks in
        ``n_mapping_parallelism`` this is a warning.
    """
    import pandas as pd
    import toolviper.utils.logger as logger

    from astroviper.node_tasks.imaging.image_continuum_wide_field import data_blocks
    from astroviper.processing_functions.imaging.imager_registry import imaging_mode

    # Dask's threads in the process of the application, or workers of their own.
    resources = config["compute_resources"]
    scheduler = resources["scheduler"]
    is_one_process = scheduler != "distributed"
    thread_info = config["thread_info"]
    if thread_info is None and scheduler in ("synchronous", "threads"):
        # Dask can use fewer task slots than the number of CPUs, even
        # when a single task uses several processing threads.
        slots = 1 if scheduler == "synchronous" else resources.get("n_worker_slots")
        if slots:
            size = resources.get("memory_total_bytes")
            if not size:
                from astroviper.utils.data_partitioning import get_thread_info

                size = get_thread_info()["workers"][0][1] * _GIB
            thread_info = {"workers": [(slots, size / _GIB)]}
    cluster = _Cluster(thread_info, _process_bytes(config, is_one_process))
    selections = [channel["data_selection"] for channel in image_channels]
    n_channel = len(selections)
    requested = (config["n_mapping_parallelism"] or {}).get("frequency")
    group_name = config["processing_set_data_group_name"]
    is_mosaic = imaging_mode(config["imager"]).field_layout == "mosaic"
    of_run = {
        "pointing_lm": phase_center_lm(ps_xdt, img_xds, group_name)
        if is_mosaic
        else None,
        "n_row": max(
            sum(
                ps_xdt[name].sizes["time"] * ps_xdt[name].sizes["baseline_id"]
                for name in of_channel
            )
            for of_channel in selections
        ),
    }
    n_correlations = _n_correlations(ps_xdt, selections)
    needs = continuum_stage_bytes(img_xds, config, n_correlations, **of_run)
    # A task keeps the observations of at most two consecutive image channels.
    observations = [_observation_bytes(ps_xdt, selection) for selection in selections]
    held = max(
        a + b for a, b in zip([0] + observations[:-1], observations, strict=True)
    )
    needs["setup"] += held
    needs["residual update"] += held
    of_sums = needs["sum of two tasks"] / 2
    # Once for each Measurement Set: a look into a tree takes a millisecond.
    stored = {
        name: _stored_bytes(ps_xdt[name], group_name)
        for name in {name for of_channel in selections for name in of_channel}
    }
    of_residual_update = _DATA_OF_RESIDUAL_UPDATE[config["single_precision_image"]]

    @functools.cache
    def of_block(n_blocks, of_stored=of_residual_update):
        """The largest of the blocks of all image channels, in bytes."""
        return of_stored * max(
            sum(
                stored[name][0]
                + stored[name][1] * (of_ms["frequency"].stop - of_ms["frequency"].start)
                for name, of_ms in block.items()
            )
            for of_channel in selections
            for block in data_blocks(of_channel, n_blocks)
        )

    most_blocks = max(
        of_ms["frequency"].stop - of_ms["frequency"].start
        for of_channel in selections
        for of_ms in of_channel.values()
    )

    def blocks_of_residual_update(room, of_images=needs["residual update"]):
        numbers = range(1, most_blocks + 1)
        return next((n for n in numbers if of_images + of_block(n) <= room), None)

    def one_block(n_bytes):
        return lambda room: 1 if n_bytes <= room else None

    # The setup takes the data of an image channel at once: its Taylor terms belong to their
    # mean frequency.
    of_setup = of_block(1, _DATA_OF_SETUP)
    of_data, most = _WEIGHT_MATRIX
    needs["setup"] += of_setup + min(of_block(1, of_data), most)
    n_tasks = {"setup": cluster.divide(n_channel, one_block(needs["setup"]))[0]}
    n_tasks["residual update"], n_blocks = cluster.divide(
        n_channel, blocks_of_residual_update
    )
    if requested is not None:
        n_tasks = dict.fromkeys(n_tasks, min(int(requested), n_channel))
        n_blocks = blocks_of_residual_update(cluster.room(n_tasks["residual update"]))
    n_blocks = n_blocks or (most_blocks if requested is None else 1)
    needs["residual update"] += of_block(n_blocks)
    for channel in image_channels:
        channel["n_data_blocks"] = n_blocks
    if _REGIONS in needs:
        size = config["cycle_control_params"]["psf_region_size"]
        needs[_REGIONS] += sum(
            _region_weights_bytes(ps_xdt, of_channel, size) for of_channel in selections
        )
        squares, _ = _regions(img_xds, config)
        n_tasks[_REGIONS], _ = cluster.divide(len(squares), one_block(needs[_REGIONS]))
    # The density of the weights in the uv plane, which each task of an image channel gets.
    of_density = 8 * img_xds.sizes["l"] * img_xds.sizes["m"]
    if _WEIGHTS in needs:
        needs[_WEIGHTS] += of_setup
        n_tasks[_WEIGHTS] = n_channel
    # A node that is alone in its graph has the memory of a worker.
    n_planes = min(config["processing_function_threads"], img_xds.sizes["polarization"])
    while n_planes > 1 and needs["model update"] > cluster.room(1):
        n_planes -= 1
        fewer = continuum_stage_bytes(
            img_xds, config, n_correlations, n_planes, **of_run
        )
        needs["model update"] = fewer["model update"]

    rows, too_large = {}, []
    for stage, n_bytes in needs.items():
        of_stage = n_tasks.get(stage, 1)
        at_a_time, room = cluster.tasks_at_a_time(of_stage), cluster.room(of_stage)
        beside = 0
        if stage == _WEIGHTS and is_one_process:
            # The driver makes the copies for all tasks before the first of them starts.
            beside = of_stage * of_density
        elif of_stage > cluster.n_threads:
            # The sums of finished tasks wait for others, one for each level of the tree.
            waiting = of_density if stage == _WEIGHTS else of_sums
            beside = math.ceil(math.log2(of_stage)) * waiting
        rows[stage] = {
            "n_tasks": of_stage,
            "tasks_at_a_time": at_a_time,
            "estimated_bytes": int(
                cluster.process_bytes + at_a_time * n_bytes + beside
            ),
        }
        needed = n_bytes + beside / at_a_time
        if needed > room:
            too_large.append(
                f"the stage {stage!r} needs {needed / _GIB:.3g} GiB for a task, and there "
                f"are {max(room, 0) / _GIB:.3g} GiB for it"
            )
    if too_large:
        smallest = min(size for _, size in cluster.workers)
        message = (
            f"The memory of a worker, {smallest:.3g} GiB, is too small: "
            f"{'; '.join(too_large)}. An image with fewer pixels, Stokes planes or "
            "n_taylor_terms needs less, and so does single_precision_image=True."
        )
        if requested is None:
            raise ValueError(
                f"{message} n_mapping_parallelism={{'frequency': <number of tasks>}} starts "
                "the tasks without this check."
            )
        logger.warning(message)
    division = {
        "n_setup_tasks": n_tasks["setup"],
        "n_region_tasks": n_tasks.get(_REGIONS, 1),
        "n_residual_update_tasks": n_tasks["residual update"],
        "n_planes_at_once": n_planes,
    }
    return division, pd.DataFrame.from_dict(rows, orient="index")


def _process_bytes(config, is_one_process):
    """The memory of a worker process without its tasks."""
    n_bytes = _PROCESS_BYTES
    if is_one_process:
        n_bytes += _KEPT_BYTES
    kernels = config["kernels"]
    if kernels is not None:
        from astroviper._kernels import parse_kernels

        if "gpu" in parse_kernels(kernels).selection.values():
            n_bytes += CARD_START_BYTES
    return n_bytes


def _n_correlations(ps_xdt, selections):
    """The most correlations that the image needs of a Measurement Set."""
    return max(
        ps_xdt[name].polarization.values[of_ms.get("polarization", slice(None))].size
        for of_channel in selections
        for name, of_ms in of_channel.items()
    )


def _observation_bytes(ps_xdt, selection):
    """The geometry cached by a task, before times outside the image are dropped.
    Each antenna has two angles and three components of its zenith, in double
    precision. Count the phase centre, time and field of the integration too."""
    n_bytes = 0
    for name, of_ms in selection.items():
        ms_xdt = ps_xdt[name]
        n_time = ms_xdt.sizes["time"]
        times = of_ms.get("time", slice(None))
        if isinstance(times, slice):
            times = [times]
        if isinstance(times, list) and all(isinstance(part, slice) for part in times):
            count = sum(len(range(*part.indices(n_time))) for part in times)
        else:
            count = np.size(times)
        antennas = ms_xdt["antenna_xds"].sizes["antenna_name"]
        n_bytes += count * (40 * antennas + 64) + 16 * antennas
    return n_bytes


def _stored_bytes(ms_xdt, group_name):
    """The bytes of ``uvw`` in the store, and those of the visibilities, weights and flags of
    one data channel with all of its correlations, as the chunks of the store have them."""
    data_group = ms_xdt.attrs["data_groups"][group_name]
    n_row = ms_xdt.sizes["time"] * ms_xdt.sizes["baseline_id"]
    of_number = sum(
        ms_xdt[data_group[role]].dtype.itemsize
        for role in ("correlated_data", "weight", "flag")
    )
    of_uvw = 3 * n_row * ms_xdt[data_group["uvw"]].dtype.itemsize
    return of_uvw, n_row * ms_xdt.sizes["polarization"] * of_number


def _region_weights_bytes(ps_xdt, data_selection, psf_region_size):
    """The weights of an image channel for the functions of the regions: ``uvw`` in double
    precision, and a weight for each part of the channel."""
    from scipy.constants import speed_of_light
    from scipy.spatial.distance import pdist

    n_bytes = 0
    for name, of_ms in data_selection.items():
        ms_xdt = ps_xdt[name]
        position = ms_xdt["antenna_xds"].ANTENNA_POSITION
        longest = np.nanmax(pdist(position.transpose("antenna_name", ...).values))
        frequency = ms_xdt.frequency.values[of_ms["frequency"]]
        turns = np.ptp(frequency) * longest * psf_region_size / speed_of_light
        n_part = min(frequency.size, max(1, math.ceil(turns / _TURNS_OF_PART)))
        n_row = ms_xdt.sizes["time"] * ms_xdt.sizes["baseline_id"]
        n_bytes += n_row * (24 + 4 * n_part)
    return n_bytes


def continuum_stage_bytes(
    img_xds, config, n_correlations, n_planes_at_once=None, pointing_lm=None, n_row=1
):
    """Largest memory of a task in each stage, without its visibilities.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image of the run. Its coordinates are read.
    config : mapping
        The parameters of the application: ``image_params``, ``gridder``, ``beam_models``,
        ``beam_params``, ``visibility_prediction_params`` with the number of
        :func:`~astroviper.processing_functions.imaging.config_check.wide_field.prediction_params_of_tasks`,
        ``gridding_kernel_params``, ``deconvolver``, ``cycle_control_params`` with
        ``psf_region_size``, ``imaging_weights_params``, ``clean_mask_array`` (the mask of the
        user or ``None``), ``auto_mask_params``, ``restore``, ``restoration_output``,
        ``restoring_beam``, ``single_precision_image``, ``processing_function_threads``,
        ``fft_backend`` and ``kernels``.
    n_correlations : int
        Correlations that the image needs.
    n_planes_at_once : int or None, optional
        The most Stokes planes that a model update cleans at the same time; ``None`` for as many
        as threads.
    pointing_lm : numpy.ndarray, [n, 2], optional
        Direction cosines of the phase centres about the centre of the image; ``None`` for one
        at its centre.
    n_row : int, optional
        The most rows, a time and a baseline, of a data channel. The degridder predicts one
        channel after the other.

    Returns
    -------
    dict
        ``{stage: bytes}``: ``"weights of the whole band"`` with this scope of the weights,
        ``"setup"``, ``"images of the setup"``, ``"residual update"``, ``"sum of two tasks"``,
        ``"model update"``, ``"conclusion"``, and with regions ``"point spread functions of the
        regions"``.

    Notes
    -----
    Two sizes are not known before the run. The list of the pixels of the sky model is not
    counted: up to 50 bytes for each of its pixels, Stokes planes and Taylor terms. And the
    major axis of the clean beam counts as 10 pixels. If it has many more and a region is only a
    few beams wide, the functions of a region need more memory.
    """
    from astroviper.processing_functions.imaging.config_check.common import (
        imaging_weighting_scope,
    )
    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )

    n_plane, *image_shape = (img_xds.sizes[axis] for axis in ("polarization", "l", "m"))
    pixels = math.prod(image_shape)
    n_terms = config["image_params"]["n_taylor_terms"]
    has_regions = config["cycle_control_params"].get("psf_region_size") is not None
    real = 4 if config["single_precision_image"] else 8
    # The sums of a residual update, and of the setup: the orders of the point spread function
    # and the response.
    sums = real * n_terms * n_plane * pixels
    has_one_order = has_regions and config["restoring_beam"] is None
    n_orders = 1 if has_one_order else 2 * n_terms - 1
    setup_sums = real * (n_orders + 1) * pixels
    n_uv = padded_grid_size(image_shape, config["image_params"].get("fft_padding", 1.2))
    if pointing_lm is None:
        pointing_lm = np.zeros((1, 2))
    gridding, sampling, tables = _gridding_bytes(
        config, img_xds, pointing_lm, n_uv, n_correlations
    )
    # The conclusion takes Q and U together: the terms of their model, their residual and each
    # of their restored images.
    n_images = 2
    if config["restore"]:
        n_images += 2 if config["restoration_output"] == "both" else 1
    n_together = 2 if n_plane > 2 else 1
    of_images = n_together * n_terms * n_images + 4
    stages = {}
    if imaging_weighting_scope(config["imaging_weights_params"]) == "global":
        # Two densities in the uv plane, for their sum.
        stages[_WEIGHTS] = 2 * 8 * pixels
    stages |= {
        # The tables are made after the point spread function.
        "setup": setup_sums + max(sampling, real * pixels + tables),
        # The point spread functions, with 5 bytes for the primary beam and the numbers of
        # terms. The search for the main lobe, before the fit of the clean beam, makes an image
        # of it for each plane, and for one plane three images and 6 bytes of masks and labels.
        "images of the setup": (real * (n_orders + n_plane + 3) + 11) * pixels,
        # The model is predicted before the residual gets its images.
        "residual update": sums
        + tables
        + max(
            gridding,
            _degridding_bytes(img_xds, config, pointing_lm, (n_row, 2, n_correlations)),
        ),
        "sum of two tasks": 2 * sums,
        "model update": sums + _model_update_bytes(img_xds, config, n_planes_at_once),
        "conclusion": real * of_images * pixels,
    }
    if has_regions:
        stages[_REGIONS] = _region_bytes(img_xds, config)
    return {name: int(n_bytes) + _TASK_BYTES for name, n_bytes in stages.items()}


def _gridding_bytes(config, img_xds, pointing_lm, n_uv, n_correlations):
    """The bytes of the images of the correlations, and of a point spread function, each with
    what the gridder holds beside them, and those of the tables of a gridder with a beam."""
    from astroviper.processing_functions.imaging.gridders.gridder_bytes import (
        KEPT_BYTES,
        gridder_bytes,
    )
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )

    is_single = config["single_precision_image"]
    itemsize = 8 if is_single else 16
    image_shape = [img_xds.sizes[axis] for axis in ("l", "m")]
    pixels = math.prod(image_shape)
    of_image = 1.05 * itemsize * pixels
    # A point spread function has one plane for all correlations, and it is real.
    of_psf = itemsize // 2 * pixels
    if config["gridder"] == "direct_fourier_transform":
        return n_correlations * of_image, of_image + of_psf, 0
    applies_beam = GRIDDERS[config["gridder"]].applies_beam
    if config["gridder"] != "w_projection" and not applies_beam:
        # The uv planes of all correlations.
        uv_plane = itemsize * math.prod(int(n) for n in n_uv)
        return n_correlations * (uv_plane + of_image), uv_plane + of_psf, 0

    tables, of_beams, has_jones_matrices = 0, n_uv, False
    if applies_beam:
        of_beams, tables = _tables_of_gridder(config, img_xds, pointing_lm)
        has_jones_matrices = tables > 0
    # What it holds beside the images of the correlations, and beside that of the function,
    # which all gridders with layers make like w_projection.
    beside = []
    for gridder, n_image, dtype, size in (
        (
            config["gridder"],
            n_correlations,
            np.complex64 if is_single else np.complex128,
            of_beams,
        ),
        ("w_projection", 1, np.float32 if is_single else np.float64, n_uv),
    ):
        n_bytes, _ = gridder_bytes(
            gridder,
            (1, 1, n_image, *image_shape),
            dtype,
            size,
            # The visibilities are counted with their size in the store.
            (1, 1, n_image),
            has_jones_matrices=has_jones_matrices and gridder == config["gridder"],
            processing_function_threads=config["processing_function_threads"],
            kernels=config["kernels"],
        )
        if gridder == "w_projection":
            # What the C library keeps of its kernel table: the process of the application
            # has that already, and a worker of a cluster keeps nothing.
            n_bytes -= KEPT_BYTES
        beside.append(n_bytes)
    return (
        n_correlations * itemsize * pixels + beside[0],
        of_psf + beside[1],
        tables,
    )


def _models_at_ends(img_xds, config):
    """The numbers of the image channels with the lowest and the highest frequency, and the
    packed beam models at each of them. The uv planes are largest at the lowest frequency, and
    the tables of the beams at one of both."""
    from astroviper.processing_functions.antenna_beams.jones_beams import (
        pack_beam_models,
        packed_model_at_channels,
    )
    from astroviper.processing_functions.imaging.config_check.wide_field import (
        resolve_imaging_beam_params,
    )
    from astroviper.utils.io.antenna_response_model import load_beam_models

    beam_params = resolve_imaging_beam_params(config["beam_params"])
    frequency = img_xds.frequency.values
    ends = [int(frequency.argmin()), int(frequency.argmax())]
    models = pack_beam_models(
        load_beam_models(config["beam_models"]),
        frequency[ends],
        beam_params["frequency_interpolation"],
        beam_params["beyond_valid_radius"],
    )
    return [
        (channel, [packed_model_at_channels(model, [number]) for model in models])
        for number, channel in enumerate(ends)
    ]


def _tables_of_gridder(config, img_xds, pointing_lm):
    """The size of the uv planes of a gridder with a beam, and the bytes of its tables with the
    arrays that they are made of, 0 for the small one of a round beam."""
    from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_image import (
        aw_projection_sizes,
    )

    elements = (config["gridding_kernel_params"] or {}).get("mueller_selection")
    n_uv, tables = zip(
        *(
            aw_projection_sizes(
                img_xds.isel(frequency=[channel]),
                pointing_lm,
                models,
                0 if elements is None else len(elements),
                processing_function_threads=config["processing_function_threads"],
            )
            for channel, models in _models_at_ends(img_xds, config)
        ),
        strict=True,
    )
    if not any(tables):
        return n_uv[0], 0
    return n_uv[0], int(ALL_OF_TABLES * max(tables)) + JONES_WORK_BYTES


def _degridding_bytes(img_xds, config, pointing_lm, visibility_shape):
    """What the degridder of the faint pixels of the sky model holds, 0 if the sky model cannot
    get enough pixels for it. A channel of the data is there twice, once for each of the two
    tables beside it."""
    from astroviper.processing_functions.imaging.config_check.wide_field import (
        most_model_pixels,
        resolve_visibility_prediction_params,
    )
    from astroviper.processing_functions.imaging.residual_update.degrid_sky_model import (
        degridder_bytes,
    )

    params = resolve_visibility_prediction_params(
        config["visibility_prediction_params"], {}
    )
    controls = config["cycle_control_params"]
    if params["predict"] == "dft" or not has_model_updates(controls):
        return 0
    n_pixels = most_model_pixels(
        img_xds, config["clean_mask_array"], config["deconvolver"], controls["max_iter"]
    )
    if n_pixels <= params["n_dft_pixels"]:
        return 0
    return max(
        degridder_bytes(
            img_xds.isel(frequency=[channel]),
            pointing_lm,
            models,
            params["convolution_function_tolerance"],
            visibility_shape,
            2,
            config["processing_function_threads"],
            kernels=config["kernels"],
        )
        for channel, models in _models_at_ends(img_xds, config)
    )


def _region_bytes(img_xds, config):
    """What the functions of one region take: the grids of all orders and their images, and the
    grid of an image channel."""
    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )

    _, window = _regions(img_xds, config)
    n_orders = 2 * config["image_params"]["n_taylor_terms"] - 1
    # The padding of make_taylor_region_functions.
    grid = math.prod(int(n) for n in padded_grid_size(window, 1.2))
    return 16 * (n_orders * (grid + math.prod(window)) + grid)


def _regions(img_xds, config):
    """The squares of the regions, and the pixels of their functions along ``l`` and ``m``."""
    from astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions import (
        region_psf_bytes,
        region_squares,
    )

    size = config["cycle_control_params"]["psf_region_size"]
    _, window = region_psf_bytes(
        img_xds,
        size,
        np.inf,
        np.zeros((1, 2)),
        n_taylor_terms=config["image_params"]["n_taylor_terms"],
    )
    return region_squares(img_xds, size), [int(n) for n in window]


def _model_update_bytes(img_xds, config, n_planes_at_once):
    """What the append node of an imaging cycle holds beside the Taylor terms of the residual."""
    from astroviper.processing_functions.image_analysis.make_auto_mask import (
        WIDE_FIELD_AUTO_MASK,
        auto_mask_bytes,
    )
    from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_bytes import (
        deconvolver_bytes,
    )
    from astroviper.processing_functions.imaging.model_update.model_update_by_regions_bytes import (
        clean_terms_by_regions_bytes,
    )

    n_plane, *image_shape = (img_xds.sizes[axis] for axis in ("polarization", "l", "m"))
    pixels = math.prod(image_shape)
    n_terms = config["image_params"]["n_taylor_terms"]
    dtype = np.dtype(np.float32 if config["single_precision_image"] else np.float64)
    real = dtype.itemsize
    controls = config["cycle_control_params"]
    threads = config["processing_function_threads"]
    # The primary beam, and the masks: those of the terms before and after, and of the planes.
    held = real + n_plane
    of_auto_mask = 0
    if config["auto_mask_params"] is not None:
        held += 2 * n_terms * n_plane
        of_auto_mask = auto_mask_bytes(
            (1, 1, n_plane, *image_shape),
            dtype,
            {**WIDE_FIELD_AUTO_MASK, **config["auto_mask_params"]},
            fft_backend=config["fft_backend"],
        )
    # The size of the residual over its terms, and copies of one plane and of the masks.
    of_statistics = (real * n_plane + n_plane + real + 2) * pixels
    if controls.get("psf_region_size") is not None:
        squares, window = _regions(img_xds, config)
        of_clean = clean_terms_by_regions_bytes(
            config["deconvolver"],
            squares,
            window,
            (n_terms, n_plane, *image_shape),
            dtype,
            controls,
            threads,
            n_planes_at_once=n_planes_at_once,
            kernels=config["kernels"],
        )
    else:
        held += real * (2 * n_terms - 1)
        # The moments of the residual and the components of the plane at work.
        of_clean = 2 * real * n_terms * pixels
        of_clean += deconvolver_bytes(
            config["deconvolver"],
            (1, n_terms, 1, *image_shape),
            dtype,
            controls,
            mask_box=mask_box(config["clean_mask_array"]),
            processing_function_threads=threads,
            kernels=config["kernels"],
        )
    # Where each of two levels of a model update may place components.
    of_clean += 2 * n_plane * pixels
    return held * pixels + max(of_auto_mask, of_statistics, of_clean)
