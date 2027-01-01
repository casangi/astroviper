"""Checks of the stored input before a run writes: its coordinates and structure and, with
beam models, its ``uvw``."""

# Rows of uvw that are read at once, 24 B each.
UVW_ROWS_PER_BLOCK = 2**21


def preflight_imaging_inputs(processing_set, config, *, mode):
    """Check nominal spectral support using metadata and equal sample weights.

    Parameters
    ----------
    processing_set : xarray.DataTree or mapping
        Lazy input Measurement Sets. Only coordinates, attributes, shapes, and
        dtypes are inspected; visibility, weight, flag, time-centroid, and UVW
        arrays remain unloaded.
    config : mapping
        Validated image, polarization, and data-group configuration.
    mode : ImagingMode
        Imaging kind and field layout.

    Returns
    -------
    dict
        Equal-weight spectral diagnostics, including their approximation and
        scope. Cube diagnostics describe each requested channel separately.

    Notes
    -----
    The approximation q_nu = 1 tests the nominal selected frequency coverage.
    It does not certify actual positive-weight support after flags, the final
    coefficient errors, or a PSF Hessian. No density gridding or spatial-PSF
    approximation is performed here. Data-dependent checks require arrays
    produced or loaded by the imaging tasks.
    """
    import numpy as np
    from graphviper.graph_tools.coordinate_utils import map_to_nearest_coordinate

    from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
        IMAGING_DATA_GROUP_ROLES,
        check_data_groups_agree,
        check_image_channels_have_data,
        check_input_metadata,
        check_selected_fields,
        check_selected_samples,
        check_spectral_sampling,
        warn_of_image_channels_beside_the_data,
    )
    from astroviper.processing_functions.imaging.utils.imaging_polarization import (
        correlation_selection,
        correlations_for_stokes,
    )

    image_params = config["image_params"]
    requested_frequencies = np.asarray(image_params["frequency_coords"])
    correlation_coords = correlations_for_stokes(
        image_params["polarization_coords"],
        config.get("instrument_polarization_basis", "linear"),
    )
    group_name = config.get("processing_set_data_group_name", "corrected")
    data_groups = {}
    fields = set()
    spectral_windows = set()
    samples = []
    output_channels = []

    # --- Input structure and selected frequency coordinates ---
    # Channel mapping follows imaging's coordinate selection. Array values are
    # irrelevant to this equal-weight approximation and must remain lazy.
    for ms_name, child in processing_set.items():
        source = child.dataset if hasattr(child, "dataset") else child
        check_input_metadata(source, config, mode=mode, measurement_set=ms_name)
        frequencies = np.asarray(source.frequency.values)
        image_channels = map_to_nearest_coordinate(frequencies, requested_frequencies)
        indices = np.flatnonzero(image_channels >= 0)
        output_channels.extend(image_channels[indices].tolist())
        if not indices.size:
            continue
        data_groups[ms_name] = source.attrs["data_groups"][group_name]
        correlation_selection(source.polarization.values, correlation_coords, ms_name)
        partition_info = (
            child.xr_ms.get_partition_info(data_group_name=group_name)
            if hasattr(child, "xr_ms")
            else source.attrs.get("partition_info", {})
        )
        fields.update(
            str(name) for name in np.atleast_1d(partition_info.get("field_name", []))
        )
        spectral_windows.update(
            str(name)
            for name in np.atleast_1d(
                partition_info.get(
                    "spectral_window_name", partition_info.get("spectral_window_id", [])
                )
            )
        )
        samples.extend(
            (ms_name, int(index), float(frequencies[index])) for index in indices
        )

    # --- Selection contract ---
    # Missing coordinates, mixed fields and data groups that name different
    # variables are known without inspecting flags.
    check_selected_fields(fields, mode=mode)
    if mode.imaging_kind == "cube":
        check_image_channels_have_data(
            [child.frequency.values for child in processing_set.values()],
            requested_frequencies,
        )
    check_selected_samples(samples)
    check_data_groups_agree(
        data_groups, IMAGING_DATA_GROUP_ROLES, group_name=group_name
    )
    context = {
        "field": sorted(fields),
        "spectral_window": sorted(spectral_windows),
        "channel_selection": [[name, index] for name, index, _ in samples],
        "polarization": np.asarray(image_params["polarization_coords"]).tolist(),
        "weight_assumption": "equal",
        "support_assumption": "selected_frequency_coordinates",
    }
    frequencies = np.array([frequency for _, _, frequency in samples])
    unit_weights = np.ones(frequencies.size, dtype=np.float64)
    precision = "float32" if config.get("single_precision_image", True) else "float64"

    # --- Equal-weight continuum approximation ---
    # The rank diagnostic is float64 regardless of requested image precision.
    if mode.imaging_kind == "continuum":
        if config.get("beam_models") is not None:
            # The Taylor terms are fitted to the image channels, not to the data channels.
            frequencies = requested_frequencies[np.unique(output_channels)]
            unit_weights = np.ones(frequencies.size, dtype=np.float64)
        return check_spectral_sampling(
            frequencies,
            unit_weights,
            n_taylor_terms=image_params["n_taylor_terms"],
            reference_frequency=image_params["reference_frequency"],
            precision=precision,
            context=context,
        )

    # --- Nominal cube channel coverage ---
    # A requested channel needs source coordinates assigned to it. This is not
    # a test for unflagged, positive-weight data, which metadata cannot establish.
    output_channels = np.asarray(output_channels)
    diagnostics = []
    for image_channel, frequency in enumerate(requested_frequencies):
        selected = output_channels == image_channel
        diagnostics.append(
            check_spectral_sampling(
                frequencies[selected],
                unit_weights[selected],
                n_taylor_terms=1,
                reference_frequency=float(frequency),
                precision=precision,
                context={
                    **context,
                    "channel_frequency_hz": float(frequency),
                    "channel_selection": [
                        [name, index]
                        for (name, index, _), matches in zip(
                            samples, selected, strict=True
                        )
                        if matches
                    ],
                },
                warn_reference_frequency=False,
            )
        )
    warn_of_image_channels_beside_the_data(diagnostics)
    return {"cube_channel_sampling": diagnostics}


def preflight_wide_field_inputs(processing_set, img_xds, config, *, mode):
    """Check what imaging with beam models needs of the stored data, before a run writes.

    Of the variables of the Measurement Sets only ``uvw`` is read, and where the direction
    of an antenna is not known the weights and flags, in blocks of times.

    Parameters
    ----------
    processing_set : xarray.DataTree or mapping
        Lazy input Measurement Sets with their sub-datasets. It is not changed.
    img_xds : xarray.Dataset
        The image of the whole run. Its coordinates and its reference direction are read.
    config : mapping
        The parameters of the run: ``beam_models`` (also paths), ``beam_model_map``,
        ``beam_params``, ``pointing``, ``parallactic_angle_site``, ``data_effects``,
        ``gridder``, ``gridding_kernel_params``, ``visibility_prediction_params``,
        ``image_params``, ``processing_function_threads``,
        ``processing_set_data_group_name``, ``deconvolver``, ``clean_mask`` as an array,
        and ``cycle_control_params`` with the defaults of
        :func:`~astroviper.processing_functions.imaging.utils.cycle_control.complete_cycle_control_params`.
    mode : ImagingMode
        One field or a mosaic.

    Returns
    -------
    measurement_equation : dict
        The attribute of this name of the image, from
        :func:`~astroviper.processing_functions.imaging.config_check.wide_field.check_wide_field_data`,
        and for an image with regions, a mosaic or a continuum image, ``psf_region_size``,
        their size (rad) for all tasks, from
        :func:`~astroviper.processing_functions.imaging.config_check.mosaic.psf_region_size`.
    phase_centers : xarray.Dataset or None
        For a mosaic, from
        :func:`~astroviper.processing_functions.imaging.config_check.mosaic.describe_phase_centers`.
    integrations : dict or None
        For a mosaic, what
        :func:`~astroviper.distributed_applications.imaging.driver_steps.select_integrations`
        needs: ``reaches_image``, from
        :func:`~astroviper.processing_functions.imaging.config_check.mosaic.find_times_that_reach_image`,
        and ``sample_step``, from
        :func:`~astroviper.processing_functions.coordinates.observation_geometry.add_observation_geometry`.

    Raises
    ------
    KeyError, ValueError
        As for that function, for
        :func:`~astroviper.processing_functions.imaging.config_check.wide_field.check_directions`,
        :func:`~astroviper.processing_functions.coordinates.observation_geometry.add_observation_geometry`,
        :func:`~astroviper.processing_functions.visibility_prediction.data_effects.check_data_effects`
        and for the checks of
        :mod:`~astroviper.processing_functions.antenna_beams.beam_checks`.
    """
    import numpy as np

    from astroviper.processing_functions.antenna_beams.beam_checks import (
        check_beam_models,
        check_elevations,
        check_mounts,
    )
    from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
        azimuth_axis_positions,
    )
    from astroviper.processing_functions.coordinates.observation_geometry import (
        add_observation_geometry,
        baseline_antennas,
    )
    from astroviper.processing_functions.coordinates.observatories import (
        observatory_position,
    )
    from astroviper.processing_functions.imaging.config_check.common import (
        selected_frequency_mask,
    )
    from astroviper.processing_functions.imaging.config_check.mosaic import (
        describe_phase_centers,
        find_times_that_reach_image,
        psf_region_size,
    )
    from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
        check_selected_samples,
    )
    from astroviper.processing_functions.imaging.config_check.wide_field import (
        check_directions,
        check_wide_field_data,
        resolve_imaging_beam_params,
    )
    from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
        uv_grid_of_image,
    )
    from astroviper.processing_functions.visibility_prediction.data_effects import (
        check_data_effects,
    )
    from astroviper.processing_functions.visibility_prediction.image_point_sources import (
        image_reference_direction,
    )
    from astroviper.utils.io.antenna_response_model import load_beam_models

    beam_models = load_beam_models(config["beam_models"])
    group_name = config.get("processing_set_data_group_name", "corrected")
    direction, frame = image_reference_direction(img_xds)

    # --- Geometry of the observation ---
    # The selection makes new trees, which take the geometry in place of the pointing
    # table. One call for all Measurement Sets: a list of beam models must fit them all.
    ps_xdt = {}
    for ms_name, ms_xdt in processing_set.items():
        selected = selected_frequency_mask(
            ms_xdt.frequency.values, img_xds.frequency.values
        )
        if selected.any():
            ps_xdt[ms_name] = ms_xdt.isel(frequency=np.flatnonzero(selected))
    check_selected_samples(ps_xdt)
    sample_step = add_observation_geometry(
        ps_xdt,
        group_name,
        frame,
        len(beam_models),
        config.get("beam_model_map"),
        config.get("pointing", "pointing_table"),
        config.get("parallactic_angle_site"),
    )
    check_data_effects(ps_xdt, group_name, config.get("data_effects"))

    # --- Beam models ---
    # One line in the log for each model, not for each Measurement Set.
    beam_model_of = {}
    for ms_xdt in ps_xdt.values():
        geometry_xds = ms_xdt["observation_geometry_xds"].dataset
        antennas = np.unique(np.concatenate(baseline_antennas(ms_xdt)))
        beam_model_of.update(
            zip(
                geometry_xds.antenna_name.values[antennas].tolist(),
                geometry_xds.BEAM_MODEL_MAP.values[antennas].tolist(),
                strict=True,
            )
        )
    packed_models = check_beam_models(
        beam_models,
        np.array(list(beam_model_of.values())),
        resolve_imaging_beam_params(config.get("beam_params")),
        np.sort(np.concatenate([xdt.frequency.values for xdt in ps_xdt.values()])),
        next(iter(ps_xdt.values())).polarization.values,
        np.array(list(beam_model_of)),
    )

    is_mosaic = mode.field_layout == "mosaic"
    reaches_image = phase_centers = integrations = None
    if is_mosaic:
        reaches_image = find_times_that_reach_image(
            ps_xdt,
            img_xds,
            beam_models,
            config.get("beam_params"),
            config.get("processing_function_threads", 1),
        )
        phase_centers = describe_phase_centers(ps_xdt, reaches_image)
        integrations = {"reaches_image": reaches_image, "sample_step": sample_step}
    check_directions(ps_xdt, group_name, reaches_image)

    uv_grid = uv_grid_of_image(
        config["image_params"], config["gridder"], config.get("gridding_kernel_params")
    )
    largest_w, uv_wavelengths = {}, {}
    for ms_name, ms_xdt in ps_xdt.items():
        geometry_xds = ms_xdt["observation_geometry_xds"].dataset
        antenna_xds = ms_xdt["antenna_xds"].dataset
        uvw = ms_xdt[ms_xdt.attrs["data_groups"][group_name]["uvw"]]
        if is_mosaic:
            # The tasks leave out the other integrations.
            used = np.flatnonzero(reaches_image[ms_name].any("image_frequency"))
            if not used.size:
                continue
            uvw, geometry_xds = uvw.isel(time=used), geometry_xds.isel(time=used)
        pointing = geometry_xds.POINTING_RA_DEC.values
        beam_model_map = geometry_xds.BEAM_MODEL_MAP.values
        check_mounts(
            antenna_xds.mount.values.astype(str),
            pointing,
            packed_models,
            beam_model_map,
        )
        position = antenna_xds.ANTENNA_POSITION.transpose("antenna_name", ...).values
        telescope_name = str(antenna_xds.attrs.get("overall_telescope_name", "unknown"))
        check_elevations(
            uvw.time.values,
            azimuth_axis_positions(
                position,
                observatory_position(telescope_name, position),
                geometry_xds.attrs["parallactic_angle_site"],
            ),
            pointing,
            frame,
            packed_models,
            beam_model_map,
        )
        antenna1, antenna2 = baseline_antennas(ms_xdt)
        # Without the scale of the aberration: 1e-4 does not matter for these checks.
        largest_w[ms_name], wavelengths = _read_uvw(
            uvw,
            antenna1 != antenna2,
            geometry_xds.PHASE_CENTER_RA_DEC.values if is_mosaic else None,
            direction,
            uv_grid,
        )
        if uv_grid is not None:
            uv_wavelengths[ms_name] = wavelengths
    measurement_equation = check_wide_field_data(
        ps_xdt,
        img_xds,
        {**config, "beam_models": beam_models},
        largest_w=largest_w,
        uv_wavelengths=uv_wavelengths,
        reaches_image=reaches_image,
        mode=mode,
    )
    if is_mosaic or mode.imaging_kind == "continuum":
        size = psf_region_size(
            {ms_name: ps_xdt[ms_name] for ms_name in largest_w},
            img_xds,
            beam_models,
            config.get("beam_params"),
            config["cycle_control_params"],
            config.get("processing_function_threads", 1),
        )
        if size is not None:
            measurement_equation["psf_region_size"] = size
    return measurement_equation, phase_centers, integrations


def _read_uvw(uvw, is_cross, phase_center, tangent_point, uv_grid):
    """The largest ``|w|`` (m) of a lazy ``uvw`` ([time, baseline_id, uvw_label]), read in
    blocks of times, and ``[n_time, 2]`` the wavelengths (m) at which the samples of the
    baselines ``is_cross`` are on ``uv_grid``
    (:func:`~astroviper.processing_functions.imaging.utils.uv_grid_coverage.wavelengths_on_uv_grid`),
    ``None`` without a grid.

    With the ``phase_center`` of each time ([n_time, 2], rad; else ``None``) those of an
    image that all of them share, whose centre is ``tangent_point`` ([2], rad)."""
    import numpy as np

    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        tangent_plane_uvw,
    )
    from astroviper.processing_functions.imaging.config_check.wide_field import (
        largest_abs_w,
    )
    from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
        wavelengths_on_uv_grid,
    )

    uvw = uvw.transpose("time", "baseline_id", "uvw_label")
    n_time = max(1, UVW_ROWS_PER_BLOCK // uvw.sizes["baseline_id"])
    largest, wavelengths = 0.0, []
    for start in range(0, uvw.sizes["time"], n_time):
        block = slice(start, start + n_time)
        values = uvw.isel(time=block).values
        if phase_center is not None:
            values, _ = tangent_plane_uvw(values, phase_center[block], tangent_point)
        largest = max(largest, largest_abs_w(values))
        if uv_grid is not None:
            wavelengths.append(wavelengths_on_uv_grid(values[:, is_cross], **uv_grid))
    return largest, np.concatenate(wavelengths) if wavelengths else None
