from astroviper.node_tasks.imaging.task_input import (
    load_task_visibilities,
    make_task_image,
)
from astroviper.utils.param_docs import shares_param_docs
from astroviper.utils.task_records import (
    execution_identity,
    write_task_kill_switch_log,
)

# Dimensions of an image variable.
_IMAGE_DIMS = ("time", "frequency", "polarization", "l", "m")


def _log_task_io_failure(
    phase, error, task_id, image_store, data_selection, task_coords
):
    """Log a NON-FATAL node-task I/O failure; return its timing-row marker columns.

    A chunk whose data cannot be read or whose result cannot be written (e.g. a
    Lustre client eviction that outlives the reader/writer retry schedules, or a
    corrupt input shard) must not abort the whole multi-node run: the caller
    logs it here, marks the task's row in the timing frame with these columns
    (``task_failed_phase`` / ``task_error`` / ``failed_channel_start`` /
    ``failed_n_channels``), and the run continues with the failed channels left
    at the image store's fill value. Failures stay queryable per run from the saved
    node-task frame.

    ``error`` is the ``repr`` of the exception: the exception itself would keep the
    images of a chunk in memory. ``task_coords`` is the whole task's for a load failure
    and one on-disk chunk's (see :func:`chunk_task_coords`) for a write failure.
    """
    import socket

    import toolviper.utils.logger as logger

    hostname = socket.gethostname()
    chan_start = _image_channel_start(task_coords, data_selection)
    n_channels = len(task_coords["frequency"]["data"])
    logger.error(
        f"node task {task_id} on {hostname}: {phase} FAILED for channels "
        f"[{chan_start}, {chan_start + n_channels}) of {image_store}; skipping "
        "them and continuing the run. Error: "
        f"{error}"
    )
    return {
        "hostname": hostname,
        "task_id": task_id,
        "n_channels": n_channels,
        "task_failed_phase": phase,
        "task_error": error[:500],
        "failed_channel_start": chan_start,
        "failed_n_channels": n_channels,
    }


def _image_channel_start(task_coords, data_selection):
    """Image channel number of this task's first channel: the start of the
    task's ``frequency`` slice into the image, else (a task without one) the
    ``data_selection`` offset of :func:`_global_channel_offset`. The
    ``data_selection`` slice indexes one MSv4's own channels, so it is the image
    channel only for an image of a single spectral window."""
    frequency_slice = task_coords["frequency"].get("slice")
    if isinstance(frequency_slice, slice) and frequency_slice.start is not None:
        return int(frequency_slice.start)
    return _global_channel_offset(data_selection)


def _global_channel_offset(data_selection):
    """The start of the ``frequency`` slice in ``data_selection``, e.g.
    ``{'ms_name': {'frequency': slice(2, 4)}}`` -> 2; 0 when no frequency slice
    is present. This indexes the MSv4's own channels (see
    :func:`_image_channel_start`)."""
    for sel in (data_selection or {}).values():
        freq_sel = sel.get("frequency") if isinstance(sel, dict) else None
        if isinstance(freq_sel, slice) and freq_sel.start is not None:
            return int(freq_sel.start)
    return 0


def _remap_imaging_dict_to_global_channels(
    combined_imaging_dict, task_coords, data_selection
):
    """Shift a chunk-local deconvolve imaging_dict onto image channel numbers.

    The per-chunk ``image_cube_single_field`` labels channels ``0..N-1`` within
    the chunk; the offset is the image channel of the task's first channel
    (:func:`_image_channel_start`), so the planes of different spectral windows
    do not collide.

    Returns a new imaging_dict whose ``Key.chan`` values are image channel
    numbers. A no-op returning the input unchanged when the offset is 0.
    """

    return _shift_imaging_dict_channels(
        combined_imaging_dict, _image_channel_start(task_coords, data_selection)
    )


def _shift_imaging_dict_channels(imaging_dict, chan_offset):
    """Return ``imaging_dict`` with every ``Key.chan`` shifted by ``chan_offset``.

    The science function labels the channels of the cube it is handed
    ``0..N-1``; the node task images one channel at a time, so each
    per-channel dict comes back with ``chan == 0`` and is shifted onto its
    chunk-local channel here (and onto the global channel number afterwards by
    :func:`_remap_imaging_dict_to_global_channels`). Returns the input itself
    for a zero offset.
    """
    from astroviper.processing_functions.imaging.utils.imaging_dict import (
        Key,
    )

    if chan_offset == 0:
        return imaging_dict

    shifted = {}
    for key, value in imaging_dict.items():
        shifted[Key(time=key.time, pol=key.pol, chan=key.chan + chan_offset)] = value
    return shifted


def visibility_to_image_frequency_maps(ps_xdt, img_xds):
    """Map every measurement set's visibility channels onto the chunk's image channels.

    The map, ``{ms_name: int array of image channel indices}``, follows the same
    nearest-channel rule the gridders apply, so the per-channel loop hands the
    science function exactly the visibility channels it would grid onto that
    image channel.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        The loaded chunk: measurement-set name to its node.
    img_xds : xarray.Dataset
        The empty image of the chunk.

    Returns
    -------
    dict
        ``{ms_name: numpy.ndarray}``: the index in ``img_xds.frequency`` of the
        image channel of every visibility channel, from
        :func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.get_frequency_map`.
    """
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        get_frequency_map,
    )

    return {
        ms_name: get_frequency_map(img_xds, ms_xdt)
        for ms_name, ms_xdt in ps_xdt.items()
    }


def select_processing_set_channel(ps_xdt, frequency_maps, chan_index):
    """Slice the loaded chunk to the visibility channels that map onto ``chan_index``.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        The loaded chunk: measurement-set name to its node.
    frequency_maps : dict
        ``{ms_name: numpy.ndarray}``, the image channel of every visibility
        channel of each measurement set
        (:func:`visibility_to_image_frequency_maps`).
    chan_index : int
        Image channel of the chunk.

    Returns
    -------
    dict or None
        ``{ms_name: measurement-set node}`` holding zero-copy views of the
        loaded arrays (the mapped visibility channels of a measurement set are
        a contiguous run, so the frequency selection is a basic slice), each
        with its own deep-copied ``attrs`` so the data groups and variables the
        processing functions register (``WEIGHT_IMAGING``,
        ``VISIBILITY_CYCLE_RESIDUAL`` and their data groups)
        never leak between channels or back into the loaded chunk. Measurement
        sets without a visibility channel on this image channel are left out;
        ``None`` when none remain.
    """
    import copy

    import numpy as np

    selected = {}
    for ms_name, ms_xdt in ps_xdt.items():
        vis_chans = np.flatnonzero(frequency_maps[ms_name] == chan_index)
        if vis_chans.size == 0:
            continue
        first, last = int(vis_chans[0]), int(vis_chans[-1])
        if last - first + 1 == vis_chans.size:
            indexer = slice(first, last + 1)  # contiguous run: a view, no copy
        else:
            indexer = vis_chans  # not expected; fancy indexing copies
        ms_chan = ms_xdt.isel(frequency=indexer)
        ms_chan.attrs = copy.deepcopy(ms_xdt.attrs)
        selected[ms_name] = ms_chan
    return selected or None


def whole_processing_set_channel(ps_xdt):
    """The whole loaded chunk, for an image channel no visibility channel maps onto.

    No visibility channel maps onto it with the chunk's image axis; the science
    function then maps the chunk's visibility channels onto that one image
    channel with its own rule (see
    :func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.map_visibility_frequencies_to_image`):
    a visibility channel within half a visibility channel spacing of it, or
    the only visibility channel of the chunk at any distance, is gridded onto
    it, and one farther away raises ``ValueError``. So, unlike in a call with
    the whole image cube, where such a channel stays empty, a chunk of one
    visibility channel is imaged onto it.

    Like :func:`select_processing_set_channel`, returns ``{ms_name:
    measurement-set node}`` of zero-copy views of the loaded arrays, each with
    its own deep-copied ``attrs``, so the variables and data groups the
    processing functions register (``WEIGHT_IMAGING``,
    ``VISIBILITY_CYCLE_RESIDUAL`` and their data groups) stay off the loaded chunk
    and die with the channel. Handing over the loaded chunk itself would
    register them on it, and the next channel's views would carry them into
    the science function's no-overwrite checks (``ValueError: Output data
    variable WEIGHT_IMAGING already exists``).

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        The loaded chunk: measurement-set name to its node.

    Returns
    -------
    dict
        ``{ms_name: measurement-set node}``: every node of ``ps_xdt``, over all
        its channels.
    """
    import copy

    selected = {}
    for ms_name, ms_xdt in ps_xdt.items():
        ms_chan = ms_xdt.isel(frequency=slice(None))
        ms_chan.attrs = copy.deepcopy(ms_xdt.attrs)
        selected[ms_name] = ms_chan
    return selected


def select_image_channel(img_xds, chan_index):
    """One-channel slice of the empty chunk image with its own ``attrs`` copy.

    The science function registers data groups on it in place.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The empty image of the chunk.
    chan_index : int
        Channel of ``img_xds``.

    Returns
    -------
    xarray.Dataset
        ``img_xds`` at channel ``chan_index`` (a ``frequency`` slice of one
        channel), with a deep copy of its ``attrs``.
    """
    import copy

    img_chan = img_xds.isel(frequency=slice(chan_index, chan_index + 1))
    img_chan.attrs = copy.deepcopy(img_xds.attrs)
    return img_chan


class _ImageChunkAccumulator:
    """Gather consecutive per-channel science results into one on-disk
    frequency chunk of ``n_channels`` channels starting at chunk-local channel
    ``start``.

    A one-channel chunk *is* the science result: nothing is allocated or
    copied, so a single-channel task, or ``image_chunking={"frequency": 1}``,
    adds no memory at all. A wider chunk gets one buffer per frequency-
    dependent variable (data variables and non-index coordinates such as
    ``velocity``), allocated at the chunk's channel count when the first result
    arrives. Every channel is moved into the buffers straight away, one variable
    after the other: a copied variable is taken out of the result, so that its
    memory is free before the next one is copied. Of the first
    result only the coordinates, attrs and static (frequency-independent)
    variables are kept as the template. The ``frequency`` coordinate is the task's
    own.

    An image that shows one plane for all polarizations in every channel, such as
    the primary beam, has one plane of each channel in the buffer, too. The zeros of
    a sky model with few sources are not written, so that they need no memory.
    """

    def __init__(self, chunk_img_xds, start, n_channels, processing_function_threads=1):
        self.start = int(start)
        self.stop = self.start + int(n_channels)
        self._n = int(n_channels)
        self._threads = processing_function_threads
        frequency = chunk_img_xds.coords["frequency"].isel(
            frequency=slice(self.start, self.stop)
        )
        self._frequency = (("frequency",), frequency.values, dict(frequency.attrs))
        self._filled = 0
        self._single = None  # the result itself, for a one-channel chunk
        self._buffers = None  # {name: (dims, ndarray, attrs)}
        self._shapes = None  # {name: shape of the variable in the chunk}
        self._coord_names = None
        self._template = None  # first result minus its frequency-dependent arrays

    @property
    def complete(self):
        return self._filled == self._n

    def _in_chunk(self, var, shape):
        return tuple(
            self._n if dim == "frequency" else size
            for dim, size in zip(var.dims, shape, strict=True)
        )

    def insert(self, channel_xds, chan_index):
        """Take chunk-local channel ``chan_index`` (consecutive) from ``channel_xds``,
        which loses its images if the chunk has several channels."""
        import numpy as np

        from astroviper.processing_functions.imaging.utils.shared_planes import (
            one_of_shared_planes,
        )

        if channel_xds.sizes.get("frequency") != 1:
            raise ValueError(
                "expected a one-channel science result, got "
                f"{channel_xds.sizes.get('frequency')} channels"
            )
        expected = self.start + self._filled
        if chan_index != expected:
            raise ValueError(
                f"channel {chan_index} arrived out of order; expected {expected}"
            )
        if self._n == 1:
            self._single = channel_xds
            self._filled = 1
            return
        if self._buffers is None:
            self._buffers, self._shapes = {}, {}
            for name, var in channel_xds.variables.items():
                if name == "frequency" or "frequency" not in var.dims:
                    continue
                self._shapes[name] = self._in_chunk(var, var.shape)
                shape = self._shapes[name]
                if var.dims == _IMAGE_DIMS:
                    shape = self._in_chunk(var, one_of_shared_planes(var.values).shape)
                self._buffers[name] = (
                    var.dims,
                    np.zeros(shape, dtype=var.dtype),
                    dict(var.attrs),
                )
            self._coord_names = set(channel_xds.coords)
            self._template = channel_xds.drop_vars(list(self._buffers) + ["frequency"])
        for name in list(self._buffers):
            self._move(channel_xds, chan_index, name)
        self._filled += 1

    def _move(self, channel_xds, chan_index, name):
        """Copy one variable of a channel into its buffer and take it out of the channel."""
        import numpy as np

        from astroviper.processing_functions.imaging.utils.row_blocks import (
            copy_plane_into_zeros,
        )
        from astroviper.processing_functions.imaging.utils.shared_planes import (
            one_of_shared_planes,
        )

        dims, buffer, attrs = self._buffers[name]
        if name not in channel_xds.variables:
            raise RuntimeError(
                f"channel {chan_index} result is missing variable {name!r} "
                "present for the chunk's first channel"
            )
        var = channel_xds.variables[name]
        if var.dims != dims:
            raise RuntimeError(
                f"channel {chan_index} variable {name!r} has dims {var.dims}, "
                f"the chunk's first channel had {dims}"
            )
        if dims == _IMAGE_DIMS:
            values = one_of_shared_planes(var.values)
            if values.shape[2] > buffer.shape[2]:
                # The planes of the channels before were equal, and these are not.
                buffer = np.broadcast_to(buffer, self._shapes[name]).copy()
                self._buffers[name] = (dims, buffer, attrs)
            in_buffer = buffer[:, self._filled : self._filled + 1]
            values = np.broadcast_to(values, in_buffer.shape)
            for plane in np.ndindex(in_buffer.shape[:3]):
                copy_plane_into_zeros(in_buffer[plane], values[plane], self._threads)
        else:
            index = [slice(None)] * len(dims)
            index[dims.index("frequency")] = slice(self._filled, self._filled + 1)
            buffer[tuple(index)] = var.values
        if name in channel_xds.data_vars:
            del channel_xds[name]

    def assemble(self):
        """The finished chunk as one dataset (the result itself for one channel).

        An image with one plane for all polarizations is a read-only view.
        """
        import copy

        import numpy as np
        import xarray as xr

        if not self.complete:
            raise RuntimeError(
                f"chunk [{self.start}, {self.stop}) has {self._filled} of "
                f"{self._n} channels"
            )
        if self._n == 1:
            return self._single
        coords = {"frequency": self._frequency}
        coords.update(self._template.coords)
        data_vars = dict(self._template.data_vars)
        for name, (dims, buffer, attrs) in self._buffers.items():
            target = coords if name in self._coord_names else data_vars
            if buffer.shape != self._shapes[name]:
                buffer = np.broadcast_to(buffer, self._shapes[name])
            target[name] = (dims, buffer, attrs)
        return xr.Dataset(
            data_vars, coords=coords, attrs=copy.deepcopy(self._template.attrs)
        )


@shares_param_docs
def chunk_task_coords(task_coords, data_selection, local_start, local_stop):
    """``task_coords`` narrowed to chunk-local channels ``[local_start, local_stop)``.

    The ``frequency`` entry carries that range's coordinate values and its global
    ``slice`` (from the task's own slice, or the ``data_selection`` offset when the
    task carries none), which is what every writer uses to place the chunk in the
    image store.

    Parameters
    ----------
    task_coords : dict
        Per-chunk coordinate mapping; ``task_coords[<parallel dim>]`` supplies
        this chunk's parallel coordinate values (``"data"``) and its
        ``"slice"`` into the full output array (for cube imaging the
        parallel dim is ``frequency``).
    data_selection : dict or None
        Per-chunk ``{ms_name: {dim: slice}}`` selection; when
        ``task_coords["frequency"]`` has no ``"slice"`` with a start, the first
        ``frequency`` slice start in it (0 without one) is taken as the image
        channel of the task's first channel, exact for an image of one spectral
        window.
    local_start : int
        First chunk-local channel.
    local_stop : int
        Chunk-local channel after the last one.

    Returns
    -------
    dict
        A shallow copy of ``task_coords`` with a new ``"frequency"`` entry: a
        shallow copy of ``task_coords["frequency"]`` whose ``"data"`` are the
        values of channels ``[local_start, local_stop)`` (a NumPy array) and
        whose ``"slice"`` is the slice of their image channels.
    """
    import numpy as np

    frequency = dict(task_coords["frequency"])
    global_start = _image_channel_start(task_coords, data_selection)
    frequency["data"] = np.asarray(task_coords["frequency"]["data"])[
        local_start:local_stop
    ]
    frequency["slice"] = slice(global_start + local_start, global_start + local_stop)
    chunk_coords = dict(task_coords)
    chunk_coords["frequency"] = frequency
    return chunk_coords


def _channel_cycle_control_params(
    cycle_control_params, task_coords, data_selection, chan_index
):
    """``cycle_control_params`` of chunk-local channel ``chan_index``: a per
    channel ``threshold`` (one row of Stokes plane values per image channel)
    is replaced by the row of the channel's global number (see
    :func:`chunk_task_coords`); any other ``threshold`` leaves the dict as
    it is."""
    import numpy as np

    threshold = cycle_control_params.get("threshold")
    if np.ndim(threshold) != 2:
        return cycle_control_params
    channel = chunk_task_coords(
        task_coords, data_selection, chan_index, chan_index + 1
    )["frequency"]["slice"].start
    return {
        **cycle_control_params,
        "threshold": [float(value) for value in threshold[channel]],
    }


def _select_chunk_writer(
    graph_mode,
    io_engine,
    image_sharding,
    output_image_format,
    image_store,
    image_data_variables_keep,
    processing_function_threads,
    correlations,
):
    """The write path for this task's finished chunks, as a callable
    ``write(chunk_xds, chunk_task_coords)``.

    A variable of ``image_data_variables_keep`` that the run does not make
    (``mask`` of a run without deconvolution, for example) is skipped: only
    the kept variables a chunk holds are written, and the others keep the
    fill value of the image store. The uv grids and normalizations, which the
    chunk holds in the basis of ``correlations``, are written in its Stokes
    basis
    (:func:`~astroviper.processing_functions.image_analysis.transform_polarization_basis.correlation_variables_to_stokes`).
    """
    from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
        correlation_variables_to_stokes,
    )

    if not graph_mode:

        def write(chunk_xds, chunk_task_coords):
            correlation_variables_to_stokes(chunk_xds, correlations).to_zarr(
                image_store, consolidated=True
            )

        return write

    from astroviper.utils.io.image_store import write_result_chunk

    def write(chunk_xds, chunk_task_coords):
        write_result_chunk(
            io_engine,
            image_store,
            _variables_made(image_data_variables_keep, chunk_xds),
            chunk_task_coords,
            correlation_variables_to_stokes(chunk_xds, correlations),
            output_image_format=output_image_format,
            image_sharding=image_sharding,
            processing_function_threads=processing_function_threads,
        )

    return write


def _variables_made(image_data_variables_keep, chunk_xds):
    """The keys of ``image_data_variables_keep`` whose variable the chunk holds."""
    return [
        key for key in image_data_variables_keep if key.upper() in chunk_xds.data_vars
    ]


def _with_image_spectral_reference(img_xds, image_frequency_attrs):
    """``img_xds`` with the whole image's frequency attributes and the
    velocities their rest frequency gives. ``make_empty_sky_image`` takes the
    rest frequency from the middle of the frequencies it is given, which for a
    task are only its own channels."""
    from astropy.constants import c

    rest_frequency = float(image_frequency_attrs["rest_frequency"]["data"])
    velocity = (1.0 - img_xds["frequency"].values / rest_frequency) * c.value
    img_xds = img_xds.assign_coords(
        velocity=("frequency", velocity, dict(img_xds["velocity"].attrs))
    )
    img_xds.coords["frequency"].attrs.update(image_frequency_attrs)
    return img_xds


def _prepare_wide_field(
    ps_xdt,
    img_xds,
    beam_models,
    beam_model_map,
    beam_params,
    pointing,
    parallactic_angle_site,
    data_effects,
    sky_components,
    processing_set_data_group_name,
    processing_function_threads,
    *,
    is_mosaic,
    beam_radius=None,
    components_xds=None,
    kernels: str | dict | None = None,
):
    """Open the beam models of the task, give its data the geometry of the observation and
    what the prediction needs for ``data_effects``, and take the known sources out of the
    data. In a mosaic leave out the integrations whose beams do not reach the image. ``ps_xdt``
    is changed in place.

    ``beam_radius`` is that of ``find_times_that_reach_image``. ``components_xds`` has the
    frequencies of the axis of ``sky_components`` and the reference direction, if the
    frequencies are not those of ``img_xds``. ``kernels`` is that of
    :func:`image_cube_single_field`.

    Returns the opened beam models and the ``T_*`` times of the steps."""
    import time

    from astroviper.processing_functions.coordinates.observation_geometry import (
        add_observation_geometry,
    )
    from astroviper.processing_functions.simulation.subtract_sky_components import (
        subtract_sky_components,
    )
    from astroviper.processing_functions.visibility_prediction.data_effects import (
        add_data_effects,
    )
    from astroviper.processing_functions.visibility_prediction.image_point_sources import (
        image_reference_direction,
    )
    from astroviper.utils.io.antenna_response_model import load_beam_models

    start = time.time()
    beam_models = load_beam_models(beam_models)
    _, frame = image_reference_direction(img_xds)
    add_observation_geometry(
        ps_xdt,
        processing_set_data_group_name,
        frame,
        len(beam_models),
        beam_model_map,
        pointing,
        parallactic_angle_site,
    )
    # The motion of the antennas follows from neighbouring integrations.
    add_data_effects(ps_xdt, processing_set_data_group_name, data_effects)
    for ms_xdt in ps_xdt.values():
        if "EFFECTIVE_INTEGRATION_TIME" in ms_xdt.data_vars:
            del ms_xdt["EFFECTIVE_INTEGRATION_TIME"]  # Nothing else needs it.
    if is_mosaic:
        # The data that no channel of the task uses go out of the memory.
        _drop_times_outside_image(
            ps_xdt,
            img_xds,
            beam_models,
            beam_params,
            processing_function_threads,
            beam_radius,
        )
    timing = {"T_observation_geometry": time.time() - start}
    if sky_components is not None:
        start = time.time()
        subtract_sky_components(
            ps_xdt,
            img_xds if components_xds is None else components_xds,
            sky_components,
            beam_models,
            beam_params,
            processing_set_data_group_name,
            processing_function_threads,
            kernels=kernels,
        )
        timing["T_subtract_sky_components"] = time.time() - start
    return beam_models, timing


def _drop_times_outside_image(
    ps_xdt,
    img_xds,
    beam_models,
    beam_params,
    processing_function_threads,
    beam_radius=None,
):
    """Leave the integrations of a mosaic whose beams reach the image in none of its
    channels out of ``ps_xdt``, in place, and free the memory of their data. ``beam_radius``
    is that of :func:`_prepare_wide_field`."""
    from astroviper.processing_functions.coordinates.observation_geometry import (
        drop_times_outside_image,
    )
    from astroviper.processing_functions.imaging.config_check.mosaic import (
        find_times_that_reach_image,
    )
    from astroviper.utils.data_tree import release_data_tree

    before = dict(ps_xdt.items())
    reaches_image = find_times_that_reach_image(
        ps_xdt,
        img_xds,
        beam_models,
        beam_params,
        processing_function_threads,
        beam_radius,
    )
    drop_times_outside_image(ps_xdt, reaches_image)
    for ms_name, ms_xdt in before.items():
        if ms_name not in ps_xdt or ps_xdt[ms_name] is not ms_xdt:
            release_data_tree(ms_xdt)


def _concat_image_statistics(statistics_chunks):
    """Concatenate the per-chunk ``{image_variable_key: Dataset}`` statistics
    along ``frequency`` into the task's."""
    import xarray as xr

    if not statistics_chunks:
        return {}
    if len(statistics_chunks) == 1:
        return statistics_chunks[0]
    keys = list(statistics_chunks[0])
    return {
        key: xr.concat(
            [chunk[key] for chunk in statistics_chunks if key in chunk],
            dim="frequency",
        )
        for key in keys
    }


def _add_residual_entropy(
    statistics,
    chunk_xds,
    cycle_control_params,
    primary_beam_limit,
    processing_function_threads,
):
    """Add ``entropy``, the entropy of the residual of every plane, to the
    image statistics of the residual (``report_statistics``)."""
    from astroviper.processing_functions.image_analysis.image_statistics import (
        image_residual_entropy,
    )
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        validate_entropy_params,
    )

    if "sky_residual" not in statistics:
        return
    _, max_snr, spatial_bins, flux_bins = validate_entropy_params(cycle_control_params)
    entropy, _ = image_residual_entropy(
        chunk_xds,
        data_group_name="residual",
        spatial_bins=spatial_bins,
        flux_bins=flux_bins,
        max_snr=max_snr,
        primary_beam_limit=primary_beam_limit,
        processing_function_threads=processing_function_threads,
    )
    statistics["sky_residual"]["entropy"] = (
        ("time", "frequency", "polarization"),
        entropy,
    )


def _sensitivity(ps_chan, img_chan, data_group_name):
    """The noise of the Stokes planes of one image channel (Jy/beam), calculated from the
    imaging weights that the science function left in ``ps_chan``; NaN where it cannot be
    calculated (``report_statistics``)."""
    import numpy as np
    import toolviper.utils.logger as logger

    from astroviper.processing_functions.imaging.weight_statistics import (
        calculate_weight_statistics_single_field,
    )

    try:
        statistics = calculate_weight_statistics_single_field(
            ps_chan, img_chan, data_group_name
        )
    except Exception as exc:  # a number for the report never costs the run its images
        logger.debug(f"The noise is not calculated from the weights: {exc!r}")
        return np.full(img_chan.sizes["polarization"], np.nan)
    sensitivity = statistics["SENSITIVITY"].values[0]
    return np.where(np.isfinite(sensitivity), sensitivity, np.nan)


def _add_sensitivity(statistics, sensitivities):
    """Add ``sensitivity``, the noise of every plane calculated from the imaging weights,
    to the image statistics of the residual, from :func:`_sensitivity` of each channel
    of the chunk."""
    import numpy as np

    if "sky_residual" not in statistics:
        return
    residual = statistics["sky_residual"]
    shape = tuple(
        residual.sizes[name] for name in ("time", "frequency", "polarization")
    )
    residual["sensitivity"] = (
        ("time", "frequency", "polarization"),
        np.broadcast_to(np.stack(sensitivities), shape).copy(),
    )


def _log_uv_grid_coverage(uv_grid, task_id):
    """Warn when samples of the task lie beyond the uv grid."""
    import toolviper.utils.logger as logger

    from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
        largest_cell,
        uv_grid_limit,
    )

    if not uv_grid["n_outside"]:
        return
    u_limit, v_limit = uv_grid_limit(
        uv_grid["cell_size"], uv_grid["n_uv"], uv_grid["support"]
    )
    # A little less, because the text rounds it.
    keep = 0.999 * largest_cell(uv_grid["uv_max"], uv_grid["n_uv"], uv_grid["support"])
    logger.warning(
        f"node task {task_id}: {uv_grid['n_outside']} samples "
        f"({uv_grid['n_outside'] / uv_grid['n_samples']:.3%} of the samples, "
        f"{uv_grid['weight_outside'] / uv_grid['weight']:.3%} of the imaging weight"
        f"{'' if uv_grid['totals'] else ' of the channels with such samples'}) "
        f"lie beyond the uv grid (|u| < {u_limit:.6g}, |v| < {v_limit:.6g} "
        f"wavelengths with the cell {abs(uv_grid['cell_size'][0]):.6g} rad, the "
        f"padded grid {uv_grid['n_uv']} and the kernel support "
        f"{uv_grid['support']}) and are left out of the image and the point spread "
        f"function; a cell_size of at most {keep:.4g} rad keeps them all."
    )


def _combine_channel_timing_frames(timing_frames):
    """Fold the per-channel one-row timing frames into the chunk's one row.

    ``T_*`` columns and per-channel counts (``n_channels``) are summed;
    ``task_id`` is common to all channels; ``n_cycles`` becomes the largest
    number of imaging cycles any channel of the chunk ran (what one shared loop
    would have run for every channel) and ``n_cycles_total`` their sum (the
    imaging cycles actually run).
    """
    import pandas as pd

    columns = []
    for frame in timing_frames:
        for column in frame.columns:
            if column not in columns:
                columns.append(column)
    combined = {}
    for column in columns:
        values = [
            frame[column].iloc[0] for frame in timing_frames if column in frame.columns
        ]
        if column == "task_id":
            combined[column] = values[0]
        elif column == "n_cycles":
            combined[column] = max(values)
        else:
            combined[column] = sum(values)
    combined["n_cycles_total"] = sum(
        frame["n_cycles"].iloc[0] for frame in timing_frames if "n_cycles" in frame
    )
    return pd.DataFrame({key: [value] for key, value in combined.items()})


@shares_param_docs
def image_cube_single_field(
    image_params,
    imaging_weights_params,
    cycle_control_params,
    task_coords,
    data_selection,
    image_store,
    input_data_store,
    processing_set_data_group_name="corrected",
    deconvolver="hogbom",
    instrument_polarization_basis="linear",
    single_precision_image=True,
    processing_function_threads=1,
    fft_backend="scipy",
    image_data_variables_keep=None,
    restore=False,
    restoration_output="apparent",
    restoring_beam=None,
    psf_fitting_method="astroviper",
    gridding_kernel_params=None,
    primary_beam_params=None,
    clean_mask=None,
    auto_mask_params=None,
    memory_mode="in_memory",
    io_engine="chunk",
    data_group=None,
    task_id=0,
    input_data=None,
    lazy_input_data=None,
    graph_mode=True,
    image_chunking=None,
    image_sharding=None,
    output_image_format="zarr",
    task_time_kill_switch_seconds=None,
    report_statistics=False,
    find_continuum_first_round_params=None,
    *,
    image_frequency_attrs,
    kernels: str | dict | None = None,
    input_checked: bool = False,
    gridder="anti_alias",
    beam_models=None,
    beam_model_map=None,
    beam_params=None,
    visibility_prediction_params=None,
    pointing="pointing_table",
    parallactic_angle_site=None,
    data_effects=None,
    sky_components=None,
):
    """Image one frequency chunk of a single-field cube and write it to disk.

    Thin node task: builds the empty per-chunk
    image in the correlation (instrument) polarization basis, loads (or receives)
    this chunk's visibilities, runs the science
    :func:`~astroviper.processing_functions.imaging.image_cube_single_field.image_cube_single_field`
    **once per frequency channel**, writes every finished on-disk frequency
    chunk (``image_chunking["frequency"]`` channels; by default the whole
    task) to the image store as soon as its channels are imaged, and returns
    the timing and deconvolution metadata.

    Imaging one channel at a time gives every channel its own imaging cycle
    loop: a channel that has converged stops cycling -- no more degridding,
    gridding or FFTs for it -- while the others carry on, and ``max_cycles``
    counts per channel. Each call receives the visibility channels that map
    onto that image channel (zero-copy views of the loaded chunk) and a
    one-channel slice of the empty image; the science function itself handles
    full ``(time, frequency, polarization, l, m)`` cubes and is unchanged.
    Writing chunk by chunk keeps at most one chunk in memory next to the
    channel being imaged, and a one-channel chunk -- a single-channel task or
    ``image_chunking={"frequency": 1}`` -- is written without any copy.

    This function has a fully spelled-out signature so it can be called directly
    (standalone) outside of a graph.  When driven by
    :func:`graphviper.graph_tools.map.map`, graphviper adapts it automatically
    (via :func:`graphviper.graph_tools.map.make_graph_node_task`), expanding the
    single ``input_params`` dict it passes into these keyword arguments.

    Parameters
    ----------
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
    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
        ``weighting_scope`` is ``"local"`` (default) for a density per
        frequency channel or ``"global"`` for one density across all selected
        channels in distributed continuum imaging. Natural weighting is
        independent of this scope.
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
    task_coords : dict
        Per-chunk coordinate mapping; ``task_coords[<parallel dim>]`` supplies
        this chunk's parallel coordinate values (``"data"``) and its
        ``"slice"`` into the full output array (for cube imaging the
        parallel dim is ``frequency``).
    data_selection : dict
        Per-chunk ``{ms_name: {dim: slice}}`` selection injected by graphviper;
        used to load this chunk's data and to remap chunk-local channel numbers
        to global ones.
    image_store : str
        Path/URL of the on-disk Zarr image cube.
    input_data_store : str
        Path/URL of the processing-set Zarr store to load this chunk's
        visibilities from (used only when ``input_data`` and
        ``lazy_input_data`` are ``None``).
    processing_set_data_group_name : str, optional
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
    deconvolver : str, optional
        Deconvolution algorithm for the model update. One of ``"hogbom"`` (C++, threaded across planes), ``"hogbom_many_threads"``
        (C++, threaded across *and* within planes -- faster when there are
        few planes, e.g. single-channel imaging) or ``"asp"``. The regions of a
        mosaic (``psf_region_size``) are cleaned one plane after the other, where
        ``"hogbom"`` has one thread only.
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
        update runs in single precision. If ``False`` they are double precision.
        The visibilities that a gridder predicts always have double precision.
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
        ``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``, ``"mask"``).
        The distributed cube writer does not publish UV grids; standalone
        processing functions may retain their working grids in memory. If the sky
        model can have a list of point sources (``max_point_sources``), the
        distributed applications add ``"point_source_flux"`` and
        ``"point_source_ra_dec"``: the pixels of the model do not hold them.
    restore : bool, optional
        If ``True`` produce a restored image after deconvolution: the model
        convolved with the clean beam (the Gaussian fit to the PSF) plus the
        residual, written to the ``sky_restored`` (``SKY_RESTORED``) variable.
    restoration_output : {"apparent", "primary_beam_corrected", "both"}, optional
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
    psf_fitting_method : str, optional
        Beam-fit algorithm for the PSF: ``"astroviper"`` (default) or
        ``"casa"``, the C++ port of CASA's ``StokesImageUtil::FitGaussianPSF``
        (the fit behind ``tclean``'s restoring beam).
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
        symmetric and turn on the sky with the parallactic angle. Cube imaging
        takes them as ``beam_models``.
    clean_mask : numpy.ndarray or None, optional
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
    memory_mode : str, optional
        Only ``"in_memory"`` is implemented.  Default ``"in_memory"``.
    io_engine : {"chunk", "xradio"}, optional
        I/O engine of the node tasks. ``"chunk"`` reads and writes Zarr chunk
        blobs (and FITS data blocks) directly by byte offset
        (:mod:`astroviper.utils.io.chunk_io`); ``"xradio"`` reads with XRADIO's
        loaders and xarray and writes with zarr-python. A Measurement Set v2
        and CASA or FITS images are read through XRADIO by both. Default
        ``"chunk"``.
    data_group : dict, optional
        Resolved role->variable mapping for ``processing_set_data_group_name``
        (e.g. ``{"correlated_data": "VISIBILITY", "uvw": "UVW", ...}``), supplied
        by the distributed graph; only used when ``io_engine`` is ``"chunk"``.
    task_id : int, optional
        Identifier of the parallel chunk being processed.
    input_data : dict, optional
        Pre-loaded data for this chunk (supplied by the data-loading layer); when
        ``None`` (default) the data is loaded from ``input_data_store``. With
        ``beam_models`` each Measurement Set needs its sub-datasets, as the loaders
        keep them with ``load_sub_datasets=True``, or has the
        ``observation_geometry_xds`` of the same settings already; the given data stay
        as they are.
    lazy_input_data : dict, optional
        ``{ms_name: xarray.Dataset}``: this chunk's data, not yet read. For a
        Measurement Set v2 ``ps_store`` the distributed application opens the
        Measurement Set with XRADIO's ``xradio_msv2`` engine and gives every
        task, per MSv4 of its ``data_selection``, the data group's variables
        already restricted to that selection (lazily indexed arrays; see
        :func:`~astroviper.utils.io.measurement_set_v2_input.add_lazy_input_data`).
        The task reads them with
        :func:`~astroviper.utils.io.measurement_set_v2_input.load_processing_set_msv2`
        (used only when ``input_data`` is ``None``; ``io_engine`` and
        ``data_group`` are not consulted for the read). Any read error skips
        the chunk, as for the other inputs, except
        ``xradio.measurement_set.MSv2ChangedError``: the Measurement Set
        changed after the distributed application opened it, so the graph no
        longer describes it and the error is raised, aborting the run. ``None``
        (default): the data is loaded from ``input_data_store``.
    graph_mode : bool, optional
        If ``True`` (default) each kept variable's slice is written into the
        pre-allocated Zarr store with
        :func:`~astroviper.utils.io.image_store.write_result_chunk_to_disk_using_zarr`.  If
        ``False`` the whole chunk image is written with ``to_zarr``.
    image_chunking : dict, optional
        On-disk chunk shape of the image store as ``{dimension_name:
        chunk_size}`` (see the distributed application). Only its
        ``"frequency"`` entry matters here: finished channels are gathered into
        chunks of that many channels and every complete chunk is written -- and
        freed -- right away, so the task holds at most one chunk plus the
        channel being imaged (a one-channel chunk is written without any copy).
        ``None`` (default) writes the whole task as one chunk.
    image_sharding : dict, optional
        Shard shape of the (Zarr v3 sharded) image store as ``{dimension_name:
        shard_size}``; when set together with ``io_engine="chunk"`` the chunks are
        written with
        :func:`~astroviper.utils.io.chunk_io.write_zarr_sharded`.
        ``None`` (default) selects the unsharded writer.
    output_image_format : str, optional
        On-disk format of the image store this task writes into: ``"zarr"``
        (default) or ``"fits"``.  With ``"fits"`` the chunk is ``pwrite``-en
        directly into the pre-created XRADIO-conformant FITS files
        (:func:`~astroviper.utils.io.chunk_io.write_fits`;
        the driver created them with
        :func:`~astroviper.utils.io.chunk_io.create_empty_fits_images`).
    task_time_kill_switch_seconds : float, optional
        Watchdog: if a node task's total wall time exceeds this many seconds, it
        writes an error log with that task's full timing breakdown and then raises,
        aborting the whole distributed computation. Use to fail fast (and capture
        the offending task) when a node hits a pathological I/O / compute stall
        instead of hanging the run. ``None`` (default) disables the watchdog.
    report_statistics : bool, optional
        The statistics only a report of the run needs; the distributed
        application sets it when it makes one. With ``True`` the image
        statistics of the residual also hold ``entropy``, the entropy of the
        residual of every plane as the entropy stop works it out
        (:func:`~astroviper.processing_functions.image_analysis.image_statistics.image_residual_entropy`
        with the ``entropy_*`` settings of ``cycle_control_params``; not a
        number for a plane whose peak is above ``entropy_max_snr`` times its
        RMS) and ``sensitivity``, the noise of every plane in Jy/beam that its
        imaging weights give
        (:func:`~astroviper.processing_functions.imaging.weight_statistics.calculate_weight_statistics_single_field`;
        the noise of the image if the weights are absolute; with
        ``beam_models`` the convergence record of a plane has it), and a gridded
        task's timing row holds ``uv_grid_samples``,
        ``uv_grid_samples_outside``, ``uv_grid_weight``,
        ``uv_grid_weight_outside`` and ``uv_grid_uv_max``: its samples and
        those beyond the uv grid, which the gridders leave out, their imaging
        weights and the farthest sample (wavelengths)
        (:func:`~astroviper.processing_functions.imaging.utils.uv_grid_coverage.uv_grid_coverage`;
        without a report the task only logs a warning about them). Default
        ``False``.
    find_continuum_first_round_params : dict, optional
        Make findContinuum's first round of every chunk once it is written:
        the keyword arguments of
        :func:`~astroviper.node_tasks.imaging.find_continuum_first_round.find_continuum_first_round_chunk`,
        except that each of the ``windows`` carries its ``first_frequency``,
        ``channel_increment`` and ``n_channels``
        (:func:`~astroviper.processing_functions.imaging.find_continuum_ultra.settings.linear_spectral_axis`)
        and ``rest_frequency``
        (:func:`~astroviper.processing_functions.imaging.utils.spectral_windows.window_rest_frequency`)
        instead of its moment channel weights, which the task computes from
        them. Default ``None``: none.

    image_frequency_attrs : dict
        The attributes of the whole image's ``frequency`` coordinate (from the
        distributed application's empty image): the task's image takes them, and
        its velocities are computed from their ``rest_frequency``, so every task's
        velocities match the image store's.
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

    beam_models : list of str, dict or xarray.Dataset, or None, optional
        Beams of the antennas, as ``simulate_processing_set`` takes them
        (:mod:`~astroviper.processing_functions.antenna_beams.beam_models`): analytic
        dicts, beam polynomial datasets and aperture (Zernike) models, which have a
        full Jones matrix. The distributed application and the node task also take an
        aperture model as its path: ``<name>.arm.zarr`` for the default model of a
        store, or ``<name>.arm.zarr/<model>``. Give paths where you can: a dataset goes
        to every task through the graph, and a path is opened there. ``None`` (default):
        no beam enters the prediction of the visibilities, and the primary beam is that
        of ``primary_beam_params``.
        With beam models every pixel of the sky model is a point source, and its
        visibilities are the exact sum: through the Jones matrices of the two
        antennas, each with its own pointing and parallactic angle, with the ``w``
        term. If there are many pixels, a degridder predicts the faint ones
        (``visibility_prediction_params``). The gridder makes only the images. So the
        residual is zero where the sky model is right, also with beams that are
        different, turn on the sky or mix the polarizations.
        A model update can change the sky model too much, most of all where the
        emission is extended. Of such a change only the best part stays
        (:func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_model_step`).
        If the residual visibilities of a channel grow all the same, in two model
        updates one after the other, the channel gets the sky model back that fits the
        data best. It goes on with one level of the cleaning if it had two
        (``refinement_fraction``), else it stops. A channel that ends without reaching
        its ``threshold``, for example by ``max_cycles``, has the best one, too
        (:func:`~astroviper.processing_functions.imaging.residual_update.chi_squared.return_to_best_model`).
        ``PRIMARY_BEAM`` is then the effective primary beam
        (:mod:`~astroviper.processing_functions.imaging.normalization.weight_matrix`),
        the same in all Stokes planes. It is 0 where the beams of the antennas have
        ended: nothing is cleaned there. The residual, the sky model and the apparent
        restored image are the sky times this beam and have flat noise in Stokes I;
        the primary beam corrected image is the sky. In Q, U and V the noise is about
        the same where ``PRIMARY_BEAM`` is above 0.01. Near the first null of the beams
        a gridder without a beam, such as ``w_projection``, makes it many times larger,
        because the beams of the two receptors cancel there: do not use these planes
        there. Q and U of the images refer to north at each pixel. During the imaging
        cycles they refer to the axis ``m`` of the image, which is north at its centre:
        so do the thresholds, the automatic masks and the record of the cycles in these
        two planes. An image of I and Q has no U for the turn to north, which makes Q
        too small far from the centre, most near a pole
        (:func:`~astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north.turn_linear_polarization`).
        The time of the sum is proportional to the visibilities times the pixels of the
        sky model that are not zero. ``kernels`` chooses its implementation (``vis``),
        and ``single_precision_image`` sets the precision of its result. One thread of the
        reference does about 2e7 visibilities times pixels in a second. A model that holds
        noise, or the wide components of Asp, fills the image and makes every prediction
        slow: give a ``threshold`` of some times the noise, or a mask.
        The visibilities must be corrected for the parallactic angle of each antenna
        at the phase centre, which must be one, at the centre of the image. The
        processing functions need them with their geometry, from
        :func:`~astroviper.processing_functions.coordinates.observation_geometry.add_observation_geometry`,
        which the node task calls. A sample counts as flagged if in one correlation its
        weight is not positive or its visibility not finite, if its ``uvw`` is not finite,
        or if it is beyond the uv grid because the cells of the image are too large. A
        channel without a sample on the grid is refused.
        ``primary_beam_params`` must be ``None``. All gridders, weightings,
        deconvolvers and masks and the other options work as without beam models, also
        ``report`` and ``find_continuum_first_round`` of the application.
        A warning tells of channels without a valid sample, and of a strong source where
        ``PRIMARY_BEAM`` is below ``primary_beam_limit``: it is not cleaned, and its
        sidelobes stay in the whole image.
        The imager refuses a gridder without the ``w`` term if ``|w| (1 - n)`` is above
        0.16 turns at the farthest pixel that the sky model can use, given by
        ``primary_beam_limit`` or ``clean_mask``; above 0.07 turns the cycles are slow
        and the sky model can keep false components. The attribute
        ``measurement_equation`` of the image tells this phase, the radius up to which
        the beams were used, and what was assumed
        (:func:`~astroviper.processing_functions.imaging.config_check.wide_field.check_wide_field_data`).
        The gridders ``"aw_projection"`` and ``"a_projection"`` (``gridder``) give the
        data the beams, too, to image many pointings together.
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

    Returns
    -------
    dict
        Single dict with two keys:

        * ``"timing_node_tasks"`` : one-row :class:`pandas.DataFrame` with a
          ``T_*`` column per processing function (load, image build, weights,
          PSF, primary beam, gridding, FFT normalization, degridding,
          deconvolution, write, ...) summed over the chunk's channels, plus
          ``task_id``, ``n_channels``, ``n_cycles`` (the largest number of
          imaging cycles any channel of the chunk ran), ``n_cycles_total``
          (imaging cycles summed over the channels), ``T_channel_bookkeeping``
          (slicing the chunk per channel and gathering the results into
          on-disk chunks) and the total ``T_image_cube_task``. A write failure
          marks the row with ``task_failed_phase``, ``task_error``,
          ``failed_channel_start``, ``failed_n_channels`` (the first failed
          chunk) and ``n_failed_chunks``; chunks whose find_continuum first
          round failed are logged and counted in
          ``n_failed_first_round_chunks``.
        * ``"deconvolution"`` : the per-plane deconvolution
          ``imaging_dict``
          (:mod:`~astroviper.processing_functions.imaging.utils.imaging_dict`),
          with channels remapped to global channel numbers.
        * ``"image_statistics"`` : ``{image_variable_key: xarray.Dataset}`` of
          NaN-ignoring per-plane statistics of the image-domain variables
          present in memory (``sky_residual``, ``sky_restored``, ``sky_model``,
          ...; not ``sky_model`` when ``max_iter`` or ``max_cycles`` is 0),
          computed over ``(l, m)`` *before* the chunk is written. Each
          dataset has dims ``(time, frequency, polarization)`` for this chunk's
          frequencies and one variable per statistic (``mean``, ``median``,
          ``max``, ``min``, ``peak``, ``sum``, ``rms``, ``std``, ``mad_sigma``,
          ``n_pixels`` and their ``_masked`` twins restricted to the clean
          mask, or to ``PRIMARY_BEAM >= primary_beam_limit`` when no mask
          exists, e.g. ``max_iter=0``); see
          :func:`~astroviper.processing_functions.image_analysis.plane_statistics.calculate_plane_statistics`.
          The reduce concatenates the chunks along ``frequency``.
        * ``"find_continuum_first_round"`` (with
          ``find_continuum_first_round_params``, when a chunk was written):
          the rows of the chunks written, concatenated (``channels``, the
          per-channel rows and ``tiles``, see
          :func:`~astroviper.node_tasks.imaging.find_continuum_first_round.find_continuum_first_round_chunk`),
          and ``write_failed``, whether a chunk could not be written or its
          first round could not be made.
    """
    return run_cube_imaging_task(
        "cube_single_field",
        image_params=image_params,
        imaging_weights_params=imaging_weights_params,
        cycle_control_params=cycle_control_params,
        task_coords=task_coords,
        data_selection=data_selection,
        image_store=image_store,
        input_data_store=input_data_store,
        processing_set_data_group_name=processing_set_data_group_name,
        deconvolver=deconvolver,
        instrument_polarization_basis=instrument_polarization_basis,
        single_precision_image=single_precision_image,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        image_data_variables_keep=image_data_variables_keep,
        restore=restore,
        restoration_output=restoration_output,
        restoring_beam=restoring_beam,
        psf_fitting_method=psf_fitting_method,
        gridding_kernel_params=gridding_kernel_params,
        primary_beam_params=primary_beam_params,
        clean_mask=clean_mask,
        auto_mask_params=auto_mask_params,
        memory_mode=memory_mode,
        io_engine=io_engine,
        data_group=data_group,
        task_id=task_id,
        input_data=input_data,
        lazy_input_data=lazy_input_data,
        graph_mode=graph_mode,
        image_chunking=image_chunking,
        image_sharding=image_sharding,
        output_image_format=output_image_format,
        task_time_kill_switch_seconds=task_time_kill_switch_seconds,
        report_statistics=report_statistics,
        find_continuum_first_round_params=find_continuum_first_round_params,
        image_frequency_attrs=image_frequency_attrs,
        kernels=kernels,
        input_checked=input_checked,
        gridder=gridder,
        beam_models=beam_models,
        beam_model_map=beam_model_map,
        beam_params=beam_params,
        visibility_prediction_params=visibility_prediction_params,
        pointing=pointing,
        parallactic_angle_site=parallactic_angle_site,
        data_effects=data_effects,
        sky_components=sky_components,
    )


def run_cube_imaging_task(
    imager,
    image_params,
    imaging_weights_params,
    cycle_control_params,
    task_coords,
    data_selection,
    image_store,
    input_data_store,
    processing_set_data_group_name,
    deconvolver,
    instrument_polarization_basis,
    single_precision_image,
    processing_function_threads,
    fft_backend,
    image_data_variables_keep,
    restore,
    restoration_output,
    restoring_beam,
    psf_fitting_method,
    gridding_kernel_params,
    primary_beam_params,
    clean_mask,
    auto_mask_params,
    memory_mode,
    io_engine,
    data_group,
    task_id,
    input_data,
    lazy_input_data,
    graph_mode,
    image_chunking,
    image_sharding,
    output_image_format,
    task_time_kill_switch_seconds,
    report_statistics,
    find_continuum_first_round_params,
    *,
    image_frequency_attrs,
    kernels: str | dict | None = None,
    input_checked,
    gridder,
    beam_models,
    beam_model_map,
    beam_params,
    visibility_prediction_params,
    pointing,
    parallactic_angle_site,
    data_effects,
    sky_components,
):
    """Image one frequency chunk of a cube with one imager, and write it to disk.

    The body of :func:`image_cube_single_field` and of
    :func:`~astroviper.node_tasks.imaging.image_cube_mosaic.image_cube_mosaic`, which hand
    over all their arguments.

    Parameters
    ----------
    imager : str
        Registry name of the imager (a key of
        :data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`), whose
        image has frequency channels. The node task and its processing function have the
        name ``"image_" + imager``.

    The other parameters are those of :func:`image_cube_single_field`.

    Returns
    -------
    dict
        As for :func:`image_cube_single_field`.
    """
    from astroviper.processing_functions.imaging.imager_registry import (
        IMAGERS,
        imaging_mode,
    )

    is_mosaic = imaging_mode(imager).field_layout == "mosaic"
    if not input_checked:
        # The node checks its workflow and I/O settings, and what its own steps with the
        # beams need; the imaging settings are checked by the processing function, which
        # it hands input_checked.
        from astroviper.processing_functions.imaging.config_check import (
            check_driver_workflow,
        )
        from astroviper.processing_functions.imaging.config_check.mosaic import (
            check_mosaic_params,
        )
        from astroviper.processing_functions.imaging.config_check.wide_field import (
            check_wide_field_params,
        )

        check_driver_workflow(locals(), mode=imaging_mode(imager))
        check_wide_field_params(locals())
        if is_mosaic:
            check_mosaic_params(locals())
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        can_have_point_sources,
        complete_cycle_control_params,
    )
    from astroviper.processing_functions.visibility_prediction.data_effects import (
        needs_integration_times,
    )

    cycle_control_params = complete_cycle_control_params(
        cycle_control_params,
        wide_field=beam_models is not None,
        deconvolver=deconvolver,
        has_point_sources=can_have_point_sources(image_params, output_image_format),
    )

    import time

    import toolviper.utils.logger as logger
    import xarray as xr
    from toolviper.utils.memory_management import get_rss_gb

    import astroviper.processing_functions as pf

    task_start = time.time()

    logger.debug(
        f"Memory usage at start of the node task of {imager}: {get_rss_gb()} GB"
    )

    if image_data_variables_keep is None:
        image_data_variables_keep = [
            "sky_residual",
            "point_spread_function",
            "primary_beam",
        ]

    start = time.time()
    img_xds = make_task_image(image_params, task_coords, instrument_polarization_basis)
    img_xds = _with_image_spectral_reference(img_xds, image_frequency_attrs)
    T_make_empty_image = time.time() - start

    start = time.time()
    try:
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
            lazy_input_data=lazy_input_data,
            processing_function_threads=processing_function_threads,
            load_sub_datasets=beam_models is not None,
            load_pointing_table=pointing == "pointing_table",
            load_integration_times=needs_integration_times(data_effects),
        )
    except Exception as exc:
        # A Measurement Set v2 that changed after the distributed application
        # opened it no longer matches the graph: every remaining task would be
        # inconsistent, which a skipped chunk would hide, so the run aborts.
        from astroviper.utils.io.measurement_set_v2_input import is_fatal_load_error

        if is_fatal_load_error(exc):
            raise
        # A chunk whose data cannot be read is skipped -- logged + marked in the
        # timing frame -- instead of aborting the whole run (dask/MPI would
        # otherwise tear down every node after this task exhausts its retries).
        import pandas as pd

        row = _log_task_io_failure(
            "load", repr(exc), task_id, image_store, data_selection, task_coords
        )
        row.update(
            {
                "T_make_empty_image": T_make_empty_image,
                "T_load": time.time() - start,
                "T_image_cube_task": time.time() - task_start,
                "start_unixtime": task_start,
            }
        )
        return {
            "timing_node_tasks": pd.DataFrame({k: [v] for k, v in row.items()}),
            "deconvolution": {},
            "image_statistics": {},
        }
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        without_frequency_mapping_metadata,
    )
    from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
        UV_GRID_COLUMNS,
        count_uv_grid_coverage,
        uv_grid_of_task,
        weight_of_samples,
    )
    from astroviper.utils.data_tree import (
        clear_cached_accessors,
        move_into_tree,
        release_data_tree,
    )

    T_load = time.time() - start
    # An error here is one of the settings or of the data, not of a read: it stops the run.
    timing_wide_field = {}
    if beam_models is not None:
        if input_data is not None:
            # Other tasks can hold the same data, and the next step changes them.
            of_all_tasks, ps_xdt = ps_xdt, xr.DataTree()
            for ms_name, ms_xdt in of_all_tasks.items():
                own_xdt = ms_xdt.copy(deep=sky_components is not None)
                move_into_tree(ps_xdt, ms_name, own_xdt)
            of_all_tasks = own_xdt = None
        beam_models, timing_wide_field = _prepare_wide_field(
            ps_xdt,
            img_xds,
            beam_models,
            beam_model_map,
            beam_params,
            pointing,
            parallactic_angle_site,
            data_effects,
            sky_components,
            processing_set_data_group_name,
            processing_function_threads,
            is_mosaic=is_mosaic,
            beam_radius=task_coords["frequency"].get("beam_radius"),
            kernels=kernels,
        )
    if is_mosaic:
        from astroviper.processing_functions.imaging.config_check.mosaic import (
            psf_region_size,
        )
        from astroviper.processing_functions.visibility_manipulation.join_measurement_sets import (
            join_measurement_sets,
        )

        start = time.time()
        if "psf_region_size" not in cycle_control_params:
            # Each channel alone would have regions of another size. The application gives
            # one size to all of its tasks.
            cycle_control_params = {
                **cycle_control_params,
                "psf_region_size": psf_region_size(
                    ps_xdt,
                    img_xds,
                    beam_models,
                    beam_params,
                    cycle_control_params,
                    processing_function_threads,
                ),
            }
        timing_wide_field["T_observation_geometry"] += time.time() - start
        start = time.time()
        joined = join_measurement_sets(ps_xdt)
        release_data_tree(ps_xdt)
        ps_xdt = joined
        joined = None
        timing_wide_field["T_join_measurement_sets"] = time.time() - start

    # ---- Imaging cycle loops, one frequency channel at a time ----
    # The science function is called once per image channel, with the
    # visibility channels that map onto it (zero-copy views of the loaded
    # chunk) and a one-channel slice of the empty image, so every channel runs
    # its own imaging cycle loop: a channel that has converged stops cycling
    # (no further degridding, gridding or FFTs for it) while the others carry
    # on, and ``max_cycles`` counts per channel. Finished channels are gathered
    # into on-disk frequency chunks (``image_chunking["frequency"]`` channels;
    # by default the whole task) and every complete chunk has its plane
    # statistics taken, is written and is freed right away, so the task never
    # holds more than one chunk plus the channel being imaged -- and with
    # one-channel chunks nothing is ever copied. The science function itself
    # handles full cubes -- looping over a dimension belongs here, never
    # inside a processing function (processing_functions/AGENTS.md).
    from astroviper.processing_functions.image_analysis.plane_statistics import (
        DEFAULT_STATISTICS_VARIABLES,
        calculate_plane_statistics,
    )
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        merge_imaging_dicts,
    )

    n_chan = img_xds.sizes["frequency"]
    # Channels per written chunk: the on-disk frequency chunk, clipped to this
    # task (the cube's last task may be shorter). The whole-image ``to_zarr``
    # of graph_mode=False is not chunk-aware, so there the task is one chunk.
    if graph_mode and image_chunking and image_chunking.get("frequency"):
        chunk_channels = min(int(image_chunking["frequency"]), n_chan)
    else:
        chunk_channels = n_chan
    write_chunk = _select_chunk_writer(
        graph_mode,
        io_engine,
        image_sharding,
        output_image_format,
        image_store,
        image_data_variables_keep,
        processing_function_threads,
        img_xds.polarization.values,
    )
    # Masked statistics use the clean MASK when present; a max_iter=0 run has
    # none, so the fallback mask PRIMARY_BEAM >= primary_beam_limit (the same
    # valid-sky cutoff the deconvolver would use) applies.
    primary_beam_limit = cycle_control_params.get("primary_beam_limit", 0.2)
    # With max_iter=0 or max_cycles=0 no model update runs: SKY_MODEL is zero.
    no_model_update = (
        cycle_control_params["max_iter"] == 0 or cycle_control_params["max_cycles"] == 0
    )
    statistics_variables = tuple(
        key
        for key in DEFAULT_STATISTICS_VARIABLES
        if not (no_model_update and key == "sky_model")
    )
    image_channel = (
        pf.imaging.image_cube_mosaic
        if is_mosaic
        else pf.imaging.image_cube_single_field
    )
    gridded_group_name = (
        IMAGERS[imager].gridded_data_group_name or processing_set_data_group_name
    )
    frequency_maps = visibility_to_image_frequency_maps(ps_xdt, img_xds)
    # The samples beyond the uv grid are counted (and, for a report, shared
    # out over all the samples) as each channel is imaged; nothing changes.
    try:
        uv_grid = uv_grid_of_task(
            image_params, gridding_kernel_params, gridder, report_statistics
        )
    except Exception as exc:  # a count never costs the run its images
        logger.debug(f"The samples beyond the uv grid are not counted: {exc!r}")
        uv_grid = None
    timing_frames = []
    imaging_dicts = []
    statistics_chunks = []
    sensitivities = []  # of the channels of the current chunk, for a report
    write_failures = []  # (repr of the error, chunk task_coords) per failed write
    accumulator = None
    T_channel_bookkeeping = 0.0
    T_image_statistics = 0.0
    T_find_continuum_first_round = 0.0
    first_round_rows = []
    first_round_failures = []  # the same per chunk whose first round failed
    first_round_params = None
    if find_continuum_first_round_params is not None:
        import numpy as np

        from astroviper.node_tasks.imaging.find_continuum_first_round import (
            find_continuum_first_round_chunk,
        )
        from astroviper.processing_functions.imaging.find_continuum_ultra.settings import (
            moment_channel_weights,
        )

        # The graph carries each window's axis, not its weights.
        first_round_params = dict(
            find_continuum_first_round_params,
            windows=[
                dict(
                    window,
                    moment_channel_weights=moment_channel_weights(
                        window["first_frequency"],
                        window["channel_increment"],
                        window["n_channels"],
                        window["rest_frequency"],
                    ),
                )
                for window in find_continuum_first_round_params["windows"]
            ],
        )
    T_write = 0.0
    for chan_index in range(n_chan):
        start = time.time()
        ps_chan = select_processing_set_channel(ps_xdt, frequency_maps, chan_index)
        use_whole_chunk = ps_chan is None
        if use_whole_chunk:
            # No visibility channel maps onto this image channel: hand over
            # views of the whole chunk (see whole_processing_set_channel for
            # what the science function grids onto it).
            logger.debug(
                f"Image channel {chan_index} of task {task_id} has no visibility "
                "channels; imaging it from the full chunk."
            )
            ps_chan = whole_processing_set_channel(ps_xdt)
        img_chan = select_image_channel(img_xds, chan_index)
        if use_whole_chunk:
            # Preserve the existing empty-channel fallback's single-plane rule.
            # Its input deliberately includes channels assigned to other planes.
            img_chan.frequency.attrs = dict(img_chan.frequency.attrs)
            img_chan.frequency.attrs.pop("frequency_boundaries", None)
        elif is_mosaic:
            # So a channel has the same data, whatever the other channels of the task.
            _drop_times_outside_image(
                ps_chan,
                img_chan,
                beam_models,
                beam_params,
                processing_function_threads,
            )
        if accumulator is None:
            accumulator = _ImageChunkAccumulator(
                img_xds,
                chan_index,
                min(chunk_channels, n_chan - chan_index),
                processing_function_threads,
            )
        weight_of_data = None
        if beam_models is not None and uv_grid is not None and not use_whole_chunk:
            weight_of_data = {
                ms_name: weight_of_samples(ms_chan, processing_set_data_group_name)
                for ms_name, ms_chan in ps_chan.items()
            }
        if chan_index == n_chan - 1:
            # The science function replaces the weights, and a mosaic has left out some
            # integrations: what the loaded chunk holds beside the views of this last
            # channel is not needed any more. Severing its parent<->child links
            # lets it die by reference counting here.
            release_data_tree(ps_xdt)
            ps_xdt = None
        T_channel_bookkeeping += time.time() - start

        timing_chan, imaging_dict_chan = image_channel(
            ps_chan,
            img_chan,
            image_params,
            imaging_weights_params,
            _channel_cycle_control_params(
                cycle_control_params, task_coords, data_selection, chan_index
            ),
            processing_set_data_group_name=processing_set_data_group_name,
            deconvolver=deconvolver,
            instrument_polarization_basis=instrument_polarization_basis,
            single_precision_image=single_precision_image,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            image_data_variables_keep=image_data_variables_keep,
            restore=restore,
            restoration_output=restoration_output,
            restoring_beam=restoring_beam,
            psf_fitting_method=psf_fitting_method,
            gridding_kernel_params=gridding_kernel_params,
            primary_beam_params=primary_beam_params,
            clean_mask=clean_mask,
            auto_mask_params=auto_mask_params,
            task_id=task_id,
            kernels=kernels,
            # The first channel checks the imaging settings of an unchecked
            # call; the others have the same settings.
            input_checked=input_checked or chan_index > 0,
            gridder=gridder,
            beam_models=beam_models,
            beam_params=beam_params,
            visibility_prediction_params=visibility_prediction_params,
            data_effects=data_effects,
            # The application gives one warning for all channels of the run.
            log_warnings=False,
        )

        start = time.time()
        if uv_grid is not None and not use_whole_chunk:
            try:
                count_uv_grid_coverage(
                    uv_grid, ps_chan, gridded_group_name, weight_of_data
                )
            except Exception as exc:  # a count never costs the run its images
                logger.debug(
                    f"The samples beyond the uv grid were not counted: {exc!r}"
                )
                uv_grid = None
        if report_statistics and beam_models is None:
            # With beam models the convergence record has the noise.
            sensitivities.append(
                _sensitivity(ps_chan, img_chan, processing_set_data_group_name)
            )
        timing_frames.append(timing_chan)
        imaging_dicts.append(
            _shift_imaging_dict_channels(imaging_dict_chan, chan_index)
        )
        accumulator.insert(img_chan, chan_index)
        # Drop this channel's objects right away: cached accessors, and the
        # links of a measurement set to its sub-datasets, would otherwise pin
        # its arrays until a full garbage-collection pass. So after the last
        # channel no visibility, weight, flag or uvw is left for the
        # statistics and the write of the last chunk.
        clear_cached_accessors(img_chan)
        for ms_chan in ps_chan.values():
            clear_cached_accessors(ms_chan)
            release_data_tree(ms_chan)
        # The loop variable would otherwise keep this channel's last
        # measurement set, with its visibilities and imaging weights, alive
        # through the statistics and the write.
        ms_chan = None
        weight_of_data = None
        img_chan = None
        ps_chan = None
        if not accumulator.complete:
            T_channel_bookkeeping += time.time() - start
            continue

        # ---- A whole on-disk frequency chunk is done: statistics, write, free ----
        chunk_xds = accumulator.assemble()
        chunk_xds = without_frequency_mapping_metadata(chunk_xds)
        chunk_coords = chunk_task_coords(
            task_coords, data_selection, accumulator.start, accumulator.stop
        )
        accumulator = None
        T_channel_bookkeeping += time.time() - start

        # Per-plane (l, m) statistics of every image-domain variable in memory,
        # taken BEFORE the write so they describe exactly what goes to disk
        # (and survive a skipped write). Channels carry their global frequency
        # values, so the chunks -- and the reduce -- concatenate along
        # ``frequency``.
        start = time.time()
        statistics = calculate_plane_statistics(
            chunk_xds,
            image_data_variables=statistics_variables,
            primary_beam_limit=primary_beam_limit,
            processing_function_threads=processing_function_threads,
        )
        if report_statistics:
            _add_residual_entropy(
                statistics,
                chunk_xds,
                cycle_control_params,
                primary_beam_limit,
                processing_function_threads,
            )
            if sensitivities:
                _add_sensitivity(statistics, sensitivities)
                sensitivities = []
        statistics_chunks.append(statistics)
        T_image_statistics += time.time() - start

        chunk_written = True
        start = time.time()
        try:
            write_chunk(chunk_xds, chunk_coords)
        except Exception as exc:
            # A chunk whose result cannot be written is skipped -- logged +
            # marked in the timing row below -- instead of aborting the whole
            # run; its channels keep the image store's fill value, and the
            # task's other chunks are still written.
            write_failures.append((repr(exc), chunk_coords))
            chunk_written = False
        T_write += time.time() - start
        # The first round describes only what is on disk. A chunk whose first
        # round fails gives no rows, which leaves the first round incomplete,
        # and the run continues.
        if first_round_params is not None and chunk_written:
            start = time.time()
            try:
                channels = chunk_coords["frequency"]["slice"]
                first_round_rows.append(
                    find_continuum_first_round_chunk(
                        chunk_xds,
                        np.arange(channels.start, channels.stop),
                        **first_round_params,
                    )
                )
            except Exception as exc:
                first_round_failures.append((repr(exc), chunk_coords))
            T_find_continuum_first_round += time.time() - start
        clear_cached_accessors(chunk_xds)
        chunk_xds = None

    start = time.time()
    timing_df = _combine_channel_timing_frames(timing_frames)
    combined_imaging_dict = merge_imaging_dicts(imaging_dicts)
    image_statistics = _concat_image_statistics(statistics_chunks)
    timing_df["T_channel_bookkeeping"] = T_channel_bookkeeping + (time.time() - start)

    # The deconvolve dict's channels are chunk-local (0-based); remap them to
    # global channel numbers so the reduce can merge chunks correctly.
    combined_imaging_dict = _remap_imaging_dict_to_global_channels(
        combined_imaging_dict, task_coords, data_selection
    )

    # Two reference-cycle classes pin this task's gigabytes past `= None`
    # (each survives until a full garbage collection otherwise):
    # 1. DataTree parent<->child links (the loaded chunk's tree, released
    #    before the last channel's science call; released here only when the
    #    loop did not run), and
    # 2. the xarray cached-accessor cycle on the image dataset
    #    (_cache['xr_img'] <-> xradio ImageXds._xds, created by the
    #    img_xds.xr_img.* calls in the processing functions).
    # Sever both so everything dies by refcount right here. Both helpers are
    # no-ops on None, the load-layer dict path and cache-less datasets.
    release_data_tree(ps_xdt)
    clear_cached_accessors(img_xds)
    img_xds = None
    ps_xdt = None

    logger.debug(f"Memory usage after the node task of {imager}: {get_rss_gb()} GB")

    # Fold the node-task timings (image build, load, write, total) into the
    # per-chunk timing frame produced by the science function.
    task_total_time = time.time() - task_start
    timing_df["T_make_empty_image"] = T_make_empty_image
    timing_df["T_load"] = T_load
    for key, seconds in timing_wide_field.items():
        timing_df[key] = seconds
    timing_df["T_image_statistics"] = T_image_statistics
    timing_df["T_find_continuum_first_round"] = T_find_continuum_first_round
    timing_df["T_write"] = T_write
    timing_df["T_image_cube_task"] = task_total_time
    if uv_grid is not None:
        _log_uv_grid_coverage(uv_grid, task_id)
        if report_statistics:
            for key, column in UV_GRID_COLUMNS.items():
                timing_df[column] = uv_grid[key]
    # Wall-clock anchor so the task-stream analysis can place this task on the
    # run's common timeline without needing the resource monitor (whose own
    # anchor, recorded a hair earlier around the whole task, overwrites this
    # column when monitor_resources_seconds is set).
    timing_df["start_unixtime"] = task_start
    # The host and the worker thread, for the reports and to find a slow host.
    identity = execution_identity()
    hostname = identity["hostname"]
    for key, value in identity.items():
        timing_df[key] = value

    if write_failures:
        # Log every failed chunk; the timing row records the first one plus
        # the count, so failures stay queryable per run.
        markers = [
            _log_task_io_failure(
                "write", error, task_id, image_store, data_selection, chunk_coords
            )
            for error, chunk_coords in write_failures
        ]
        for key in (
            "task_failed_phase",
            "task_error",
            "failed_channel_start",
            "failed_n_channels",
        ):
            timing_df[key] = markers[0][key]
        timing_df["n_failed_chunks"] = len(write_failures)
    for error, chunk_coords in first_round_failures:
        _log_task_io_failure(
            "find_continuum first round",
            error,
            task_id,
            image_store,
            data_selection,
            chunk_coords,
        )
    if first_round_failures:
        timing_df["n_failed_first_round_chunks"] = len(first_round_failures)

    # Timing kill switch: if this task overran the watchdog threshold, dump its
    # full timing breakdown to an error log and raise -- aborting the whole
    # distributed computation (fail fast on a pathological node/I-O stall rather
    # than hang the run). A task already skipped for a write failure is exempt:
    # its (long) retry schedule must not re-escalate into the abort this
    # skip-and-log path exists to avoid.
    if (
        not write_failures
        and task_time_kill_switch_seconds is not None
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
        msg = (
            f"task_time_kill_switch tripped: task {task_id} on {identity['hostname']} took "
            f"{task_total_time:.1f}s > {task_time_kill_switch_seconds}s threshold. "
            f"Aborting the run. Timing log written to: {log_path}"
        )
        logger.error(msg)
        raise RuntimeError(msg)

    # Debug: phase-grouped timing breakdown for this chunk. The generic
    # formatter lives in the top-level utils; the imaging phase layout
    # parameterizes it.
    from astroviper.processing_functions.imaging.utils import (
        IMAGING_TIMING_PHASES,
        IMAGING_TIMING_TOTAL_KEY,
    )
    from astroviper.utils.timing import print_timing_summary

    print_timing_summary(
        timing_df,
        IMAGING_TIMING_PHASES,
        total_key=IMAGING_TIMING_TOTAL_KEY,
        printer=logger.debug,
    )

    result = {
        "timing_node_tasks": timing_df,
        "deconvolution": combined_imaging_dict,
        "image_statistics": image_statistics,
    }
    if first_round_rows:
        import numpy as np

        result["find_continuum_first_round"] = {
            **{
                key: np.concatenate([rows[key] for rows in first_round_rows])
                for key in first_round_rows[0]
            },
            "write_failed": bool(write_failures or first_round_failures),
        }
    return result
