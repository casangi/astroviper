"""What an imaging node task starts from: its empty image and its visibilities."""


def make_task_image(image_params, task_coords, instrument_polarization_basis):
    """The empty image of a task, in the correlations that the gridder works in.

    Parameters
    ----------
    image_params : dict
        Image geometry and coordinates. The Stokes planes of
        ``polarization_coords`` give the correlations: the two parallel hands or
        all four.
    task_coords : dict
        Coordinates of the task: ``frequency`` with ``data`` and, from a
        distributed application, ``frequency_boundaries``.
    instrument_polarization_basis : {"linear", "circular"}
        Basis of the correlations.

    Returns
    -------
    xarray.Dataset
        Coordinates only. ``frequency`` has the interval of each channel in the
        attribute ``frequency_boundaries``.
    """
    from xradio.image import make_empty_sky_image

    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        task_frequency_boundaries,
    )
    from astroviper.processing_functions.imaging.utils.imaging_polarization import (
        correlations_for_stokes,
    )

    img_xds = make_empty_sky_image(
        phase_center=image_params["phase_direction"],
        image_size=image_params["image_size"],
        cell_size=image_params["cell_size"],
        frequency_coords=task_coords["frequency"]["data"],
        pol_coords=correlations_for_stokes(
            image_params["polarization_coords"], instrument_polarization_basis
        ),
        time_coords=image_params["time_coords"],
        direction_reference=image_params.get("direction_reference", "fk5"),
        spectral_reference=image_params.get("spectral_reference", "lsrk"),
        do_sky_coords=False,
    )
    img_xds.frequency.attrs["frequency_boundaries"] = task_frequency_boundaries(
        task_coords, image_params
    )
    return img_xds


def load_task_visibilities(
    img_xds,
    input_data,
    io_engine,
    input_data_store,
    data_selection,
    task_coords,
    processing_set_data_group_name,
    instrument_polarization_basis,
    data_group,
    *,
    load_correlated_data=True,
    processing_function_threads=1,
    lazy_input_data=None,
    load_sub_datasets=False,
    load_pointing_table=True,
    load_integration_times=False,
):
    """The visibilities of a task, with the intervals that its channels accept.

    Parameters
    ----------
    img_xds : xarray.Dataset
        The image of :func:`make_task_image`.
    input_data : xarray.DataTree, dict or None
        A partition that GraphVIPER already loaded and selected; ``None`` loads
        it.
    io_engine, input_data_store, data_selection, processing_set_data_group_name, instrument_polarization_basis, data_group, load_correlated_data, processing_function_threads, lazy_input_data, load_sub_datasets, load_pointing_table, load_integration_times
        As for :func:`~astroviper.node_tasks.load_data.load_processing_set`.
    task_coords : dict
        Coordinates of the task.

    Returns
    -------
    xarray.DataTree or dict
        ``input_data`` itself if given.
    """
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        attach_observation_frequency_boundaries,
    )

    observation_boundaries = task_coords["frequency"].get(
        "observation_frequency_boundaries"
    )
    ps_xdt = input_data
    if ps_xdt is None:
        from astroviper.node_tasks.load_data import load_processing_set

        ps_xdt = load_processing_set(
            io_engine,
            input_data_store,
            data_selection,
            processing_set_data_group_name,
            frequency_coords=task_coords["frequency"]["data"],
            frequency_boundaries=img_xds.frequency.attrs["frequency_boundaries"],
            observation_frequency_boundaries=observation_boundaries,
            instrument_polarization_basis=instrument_polarization_basis,
            data_group=data_group,
            load_correlated_data=load_correlated_data,
            processing_function_threads=processing_function_threads,
            lazy_input_data=lazy_input_data,
            load_sub_datasets=load_sub_datasets,
            load_pointing_table=load_pointing_table,
            load_integration_times=load_integration_times,
        )
    attach_observation_frequency_boundaries(ps_xdt, observation_boundaries)
    return ps_xdt
