"""Memory that a node task of the cube applications needs beside its images.

The applications choose the number of their tasks with it
(:func:`~astroviper.distributed_applications.imaging.image_cube_single_field.calculate_mapping_parallelism_for_cube_imaging`).
The bytes of the visibilities are measured peaks of the resident memory, rounded up. Those of
the model update, of the gridder and of the degridder come from functions beside their code.
"""

import numpy as np

_GIB = 1024**3
# The start of the graphics card with its kernels, once in a process: measured up to 500 MB
# when the kernels are compiled for the first time, and 190 to 290 MB later. The bytes of the
# kernels do not have it.
CARD_START_BYTES = int(0.5 * _GIB)
# The visibilities of a task with beam models over their size in the store: the arrays of all
# its channels and the chunks that they are read from, and the work copies of the one channel
# that it images at a time. Measured with one to eight channels, for one field and a mosaic,
# two and four correlations, single and double precision. The gridder was at work: what it
# makes for the data counts twice if it applies the beams.
_LOADED_DATA = 2.3
_WORK_COPIES = 2.2
# What does not grow with the images or the data, and the work arrays for the products of
# Jones matrices in the weight matrix.
_WIDE_FIELD_BYTES = int(0.1 * _GIB)
JONES_WORK_BYTES = int(0.1 * _GIB)
# The tables of the beams with the arrays that they are made of, over their size.
ALL_OF_TABLES = 1.2


def memory_beside_images(ps_xdt, img_xds, config, mode):
    """What a node task of a cube application needs beside its images.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Lazy Measurement Sets ``{name: node}`` of the run.
    img_xds : xarray.Dataset
        Image of the whole run.
    config : mapping
        The parameters of the application, with ``clean_mask`` as an array and
        ``cycle_control_params`` with the defaults of
        :func:`~astroviper.processing_functions.imaging.utils.cycle_control.complete_cycle_control_params`,
        and ``correlation_coords``, the correlations that a task loads.
    mode : ImagingMode
        One field or a mosaic.

    Returns
    -------
    dict
        The arguments ``bytes_beside_images``, ``deconvolver_bytes`` and
        ``degridder_bytes`` of
        :func:`~astroviper.distributed_applications.imaging.image_cube_single_field.calculate_mapping_parallelism_for_cube_imaging`.
    """
    beside_images, of_degridder, of_deconvolver, of_regions = {}, 0, 0, None
    if config["beam_models"] is not None:
        beside_images, of_degridder, of_regions = wide_field_bytes(
            ps_xdt, img_xds, config, mode
        )
    kernels = config["kernels"]
    if kernels is not None:
        from astroviper._kernels import parse_kernels

        if "gpu" in parse_kernels(kernels).selection.values():
            beside_images["start of the graphics card"] = (0, CARD_START_BYTES)
    if has_model_updates(config["cycle_control_params"]):
        of_deconvolver = _model_update_bytes(img_xds, config, of_regions)
        if config["beam_models"] is not None:
            of_models = _kept_models_bytes(img_xds, config)
            of_deconvolver += of_models
            of_degridder += of_models
    return {
        "bytes_beside_images": beside_images,
        "deconvolver_bytes": of_deconvolver,
        "degridder_bytes": of_degridder,
    }


def has_model_updates(cycle_control_params):
    """Whether a run with these controls can change its sky model."""
    return bool(cycle_control_params["max_iter"] and cycle_control_params["max_cycles"])


def _most_model_pixels(img_xds, config):
    from astroviper.processing_functions.imaging.config_check.wide_field import (
        most_model_pixels,
    )

    return most_model_pixels(
        img_xds,
        config["clean_mask"],
        config["deconvolver"],
        config["cycle_control_params"]["max_iter"],
    )


def _kept_models_bytes(img_xds, config):
    """Largest size of the two sky models that the imaging cycles with beam models keep: the
    best one, and the one before the last model update. Of each pixel that is not zero they
    have the position, 4 bytes, and the value, or the whole plane if this is less."""
    n_pixel = _most_model_pixels(img_xds.isel(polarization=[0]), config)
    of_value = _image_dtype(config)().itemsize
    of_plane = min(
        n_pixel * (4 + of_value), img_xds.sizes["l"] * img_xds.sizes["m"] * of_value
    )
    return 2 * img_xds.sizes["polarization"] * of_plane


def _model_update_bytes(img_xds, config, of_regions):
    """Largest memory of a model update beside the images of its channel. ``of_regions`` is
    that of the deconvolver with the PSFs of the regions of a mosaic, ``None`` without."""
    from astroviper.processing_functions.image_analysis.make_auto_mask import (
        auto_mask_bytes,
        complete_auto_mask_params,
    )
    from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_bytes import (
        deconvolver_bytes,
    )
    from astroviper.processing_functions.imaging.model_update.fit_point_sources_bytes import (
        fit_point_sources_bytes,
    )

    shape = _residual_shape(img_xds)
    dtype = _image_dtype(config)
    controls = config["cycle_control_params"]
    # One byte for each pixel.
    of_box = int(np.prod(shape)) if controls.get("clean_box") is not None else 0
    n_bytes = of_regions
    if of_regions is None:
        n_bytes = deconvolver_bytes(
            config["deconvolver"],
            shape,
            dtype,
            controls,
            mask_box=mask_box(config["clean_mask"]),
            processing_function_threads=config["processing_function_threads"],
            kernels=config["kernels"],
        )
    if controls.get("refinement_fraction") is not None:
        # One byte for each pixel: where a step of a model update may place a component.
        # One more for the mask inside a clean box.
        n_bytes += int(np.prod(shape)) + of_box
    if controls.get("max_point_sources"):
        # The fit of the point sources ends before the deconvolver starts.
        of_fit = fit_point_sources_bytes(
            shape[-2:],
            controls["max_point_sources"],
            dtype,
            config["processing_function_threads"],
        )
        n_bytes = max(n_bytes, of_fit + of_box)
    mask_params = config["auto_mask_params"]
    if mask_params is not None:
        mask_params = complete_auto_mask_params(
            mask_params, wide_field=config["beam_models"] is not None
        )
        # The mask is ready before the deconvolver starts.
        of_mask = auto_mask_bytes(
            shape,
            dtype,
            mask_params,
            fft_backend=config["fft_backend"],
            processing_function_threads=config["processing_function_threads"],
        )
        n_bytes = max(n_bytes, of_mask)
    return n_bytes


def _residual_shape(img_xds):
    """Shape of the residual of one channel."""
    return tuple(
        1 if axis == "frequency" else img_xds.sizes[axis]
        for axis in ("time", "frequency", "polarization", "l", "m")
    )


def _image_dtype(config):
    return np.float32 if config["single_precision_image"] else np.float64


def mask_box(clean_mask):
    """Rows and columns of the smallest box around the pixels of a clean mask."""
    if clean_mask is None:
        return None
    pixels = [np.flatnonzero(clean_mask.any(axis=axis)) for axis in (1, 0)]
    return [int(np.ptp(places)) + 1 if places.size else 0 for places in pixels]


def wide_field_bytes(ps_xdt, img_xds, config, mode):
    """Memory of a task with beam models beside its images and its deconvolver.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Lazy Measurement Sets ``{name: node}`` of the run. Their sizes, types, frequencies
        and phase centres are read.
    img_xds : xarray.Dataset
        Image of the whole run, with a reference direction.
    config : mapping
        Of the parameters of :func:`memory_beside_images`: ``beam_models``, also paths,
        ``beam_params``, ``gridder``, ``gridding_kernel_params``,
        ``visibility_prediction_params``, ``deconvolver``, ``cycle_control_params``,
        ``clean_mask``, ``processing_set_data_group_name``, ``correlation_coords``,
        ``instrument_polarization_basis``, ``single_precision_image``,
        ``processing_function_threads`` and ``kernels``.
    mode : ImagingMode

    Returns
    -------
    beside_images : dict
        ``{name: (for_each_channel, once)}`` with the bytes for each image channel of a task
        and for the task: ``"visibilities"``, those of the image channel with the most of
        them; ``"gridder"`` and ``"tables of the beams"`` of a gridder with the beams of the
        antennas; ``"PSFs of the regions"`` of a mosaic; ``"residual before a model
        update"``, a copy of the residual image, on which the model update works if there are
        regions; and ``"libraries"``, which do not grow. A task images one channel at a time.
    degridder : int
        What the degridder of the sky model needs more. It is 0 if the sky model cannot get
        enough pixels for it.
    model_update : int or None
        What the deconvolver needs with the PSFs of the regions of a mosaic, ``None`` without
        regions.
    """
    visibilities, visibility_shape = _visibility_bytes(
        ps_xdt,
        img_xds,
        config["processing_set_data_group_name"],
        len(config["correlation_coords"]),
    )
    gridder, tables, degridder, region_psfs, model_update = _beam_bytes(
        ps_xdt, img_xds, config, mode, visibility_shape
    )
    residual = 0
    if has_model_updates(config["cycle_control_params"]):
        n_pixels = np.prod([img_xds.sizes[axis] for axis in ("polarization", "l", "m")])
        residual = int(n_pixels) * np.dtype(_image_dtype(config)).itemsize
    beside_images = {
        "visibilities": visibilities,
        "gridder": (0, gridder),
        "tables of the beams": (0, tables),
        "PSFs of the regions": (0, region_psfs),
        "residual before a model update": (0, residual),
        "libraries": (0, _WIDE_FIELD_BYTES),
    }
    return beside_images, degridder, model_update


def _visibility_bytes(ps_xdt, img_xds, group_name, n_correlations):
    """Bytes of the visibilities for each image channel of a task, and once. And the shape
    ``(n_row, n_frequency, n_correlation)`` of all data of the image channel with the most of
    them; a row is a time and a baseline."""
    from graphviper.graph_tools.coordinate_utils import map_to_nearest_coordinate

    # The chunks of the store have all its correlations.
    stored, used, n_row, n_sample = np.zeros((4, img_xds.sizes["frequency"]))
    for ms_xdt in ps_xdt.values():
        data_group = ms_xdt.attrs["data_groups"][group_name]
        n_baseline = ms_xdt.sizes["time"] * ms_xdt.sizes["baseline_id"]
        of_sample = sum(
            ms_xdt[data_group[role]].dtype.itemsize
            for role in ("correlated_data", "weight", "flag")
        )
        channel = map_to_nearest_coordinate(
            ms_xdt.frequency.values, img_xds.frequency.values
        )
        n_channel = np.bincount(channel[channel >= 0], minlength=stored.size)
        of_uvw = 3 * ms_xdt[data_group["uvw"]].dtype.itemsize * (n_channel > 0)
        samples = n_channel * of_sample
        stored += n_baseline * (samples * ms_xdt.sizes["polarization"] + of_uvw)
        used += n_baseline * (samples * n_correlations + of_uvw)
        n_row += n_baseline * (n_channel > 0)
        n_sample += n_baseline * n_channel
    most = n_sample.argmax()
    n_row = max(1, int(n_row[most]))
    visibility_shape = (n_row, int(np.ceil(n_sample[most] / n_row)), n_correlations)
    of_visibilities = int(_LOADED_DATA * stored.max()), int(_WORK_COPIES * used.max())
    return of_visibilities, visibility_shape


def _beam_bytes(ps_xdt, img_xds, config, mode, visibility_shape):
    """What depends on the beams of the antennas: bytes of the gridder and of its tables, 0 for
    one without these beams, what the degridder of the sky model needs more, bytes of the PSFs
    of the regions, and those of a model update with them."""
    from graphviper.graph_tools.coordinate_utils import map_to_nearest_coordinate

    from astroviper.processing_functions.antenna_beams.jones_beams import (
        pack_beam_models,
        packed_model_at_channels,
    )
    from astroviper.processing_functions.antenna_beams.round_beam import make_round_beam
    from astroviper.processing_functions.imaging.config_check.wide_field import (
        resolve_imaging_beam_params,
        resolve_visibility_prediction_params,
    )
    from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_image import (
        aw_projection_sizes,
    )
    from astroviper.processing_functions.imaging.gridders.gridder_bytes import (
        gridder_bytes,
    )
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.residual_update.degrid_sky_model import (
        degridder_bytes,
    )
    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        beam_reaches_image,
    )
    from astroviper.utils.io.antenna_response_model import load_beam_models

    beam_params = resolve_imaging_beam_params(config["beam_params"])
    # The beams are widest at the lowest frequency.
    frequency = np.array(
        [img_xds.frequency.values.min(), img_xds.frequency.values.max()]
    )
    of_both = pack_beam_models(
        load_beam_models(config["beam_models"]),
        frequency,
        beam_params["frequency_interpolation"],
        beam_params["beyond_valid_radius"],
    )
    models = [packed_model_at_channels(model, [0]) for model in of_both]
    all_models = np.arange(len(models))
    threads = config["processing_function_threads"]
    pointing_lm = phase_center_lm(
        ps_xdt, img_xds, config["processing_set_data_group_name"]
    )
    n_pixels = _most_model_pixels(img_xds, config)
    of_gridder = tables = of_degridder = region_psfs = 0
    model_update = None
    try:
        if GRIDDERS[config["gridder"]].applies_beam:
            # The elevation changes the radius of a beam by little.
            radius, power_beam = make_round_beam(
                of_both, all_models, frequency, np.pi / 4, threads
            )
            # A task leaves out the other pointings of a mosaic.
            pointing_lm = pointing_lm[
                beam_reaches_image(img_xds, pointing_lm, radius[-1])
            ]
            elements = (config["gridding_kernel_params"] or {}).get("mueller_selection")
            n_element = 0 if elements is None else len(elements)
            n_uv, tables = aw_projection_sizes(
                img_xds,
                pointing_lm,
                models,
                n_element,
                processing_function_threads=threads,
            )
            of_gridder, _ = gridder_bytes(
                config["gridder"],
                (1, 1, *(img_xds.sizes[axis] for axis in ("polarization", "l", "m"))),
                np.complex64 if config["single_precision_image"] else np.complex128,
                n_uv,
                visibility_shape,
                has_jones_matrices=n_element > 0,
                to_stokes=img_xds.sizes["polarization"] == 4,
                processing_function_threads=threads,
                kernels=config["kernels"],
            )
            if mode.field_layout == "mosaic":
                region_psfs, model_update = _region_bytes(
                    img_xds, config, radius, power_beam, pointing_lm
                )
        prediction = resolve_visibility_prediction_params(
            config["visibility_prediction_params"],
            {
                "": {
                    "mueller_selection": beam_params["mueller_selection"],
                    "circular_receptors": config["instrument_polarization_basis"]
                    == "circular",
                    "beam_model_map": all_models,
                    "beam_models": models,
                }
            },
            visibility_shape[0] * visibility_shape[1],
        )
        if (
            prediction["predict"] == "gridded"
            and n_pixels > prediction["n_dft_pixels"]
            and has_model_updates(config["cycle_control_params"])
        ):
            # Each channel of the data in a channel of the image can need its own table.
            of_data = np.unique(
                np.concatenate([ms_xdt.frequency.values for ms_xdt in ps_xdt.values()])
            )
            channel = map_to_nearest_coordinate(of_data, img_xds.frequency.values)
            of_degridder = degridder_bytes(
                img_xds,
                pointing_lm,
                models,
                prediction["convolution_function_tolerance"],
                visibility_shape,
                np.bincount(channel[channel >= 0], minlength=1).max(),
                threads,
                kernels=config["kernels"],
            )
    except ValueError:
        # There can be no tables, or no pointing reaches the image. The checks of the data
        # know the beam models that the antennas have: they refuse the run, or the exact
        # sum predicts the sky model.
        pass
    return (
        of_gridder,
        int(ALL_OF_TABLES * tables) + (JONES_WORK_BYTES if tables else 0),
        # The gridder has no uv planes while the degridder works.
        max(0, of_degridder - of_gridder),
        region_psfs,
        model_update,
    )


def _region_bytes(img_xds, config, radius, power_beam, pointing_lm):
    """Bytes of the PSFs of the regions of a mosaic at its lowest frequency, and what the
    deconvolver needs with them; ``(0, None)`` without regions. ``power_beam`` is the round
    beam of the gridder at the lowest and at the highest frequency."""
    from astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions import (
        region_psf_bytes,
        region_squares,
    )
    from astroviper.processing_functions.imaging.imaging_setup.mosaic_beam import (
        region_size_of_beam,
    )
    from astroviper.processing_functions.imaging.model_update.model_update_by_regions_bytes import (
        model_update_by_regions_bytes,
    )

    controls = config["cycle_control_params"]
    size = controls.get("psf_region_size", region_size_of_beam(radius, power_beam[-1]))
    if size is None or not has_model_updates(controls):
        return 0, None
    of_psfs, psf_shape = region_psf_bytes(img_xds, size, radius[-1], pointing_lm)
    of_update = model_update_by_regions_bytes(
        config["deconvolver"],
        region_squares(img_xds, size),
        psf_shape,
        _residual_shape(img_xds),
        _image_dtype(config),
        controls,
        config["processing_function_threads"],
        kernels=config["kernels"],
    )
    return of_psfs, of_update


def phase_center_lm(ps_xdt, img_xds, group_name):
    """Direction cosines ``[n, 2]`` of the phase centres about the centre of the image."""
    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        direction_offset,
    )
    from astroviper.processing_functions.coordinates.observation_geometry import (
        phase_centers,
    )
    from astroviper.processing_functions.visibility_prediction.image_point_sources import (
        image_reference_direction,
    )

    direction, frame = image_reference_direction(img_xds)
    ra_dec = [
        np.unique(phase_centers(ms_xdt, group_name, frame), axis=0)
        for ms_xdt in ps_xdt.values()
    ]
    offset = direction_offset(direction, np.unique(np.concatenate(ra_dec), axis=0))
    # The other half of the sky has the same (l, m), with n below 0.
    return offset[offset[:, 2] > -1.0, :2]
