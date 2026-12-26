"""Report of an :func:`~astroviper.distributed_applications.imaging.image_continuum_single_field.image_continuum_single_field` run."""

from __future__ import annotations


def image_continuum_single_field_report(
    return_dict,
    image_store,
    parameters,
    image_params,
    report="html",
    output_image_format="zarr",
    image_data_variables_keep=None,
    kernels=None,
    parameter_defaults=None,
    kernel_selection=None,
    known_sky_image=None,
    *,
    fft_backend,
    processing_function_threads,
):
    """Make the report of an ``image_continuum_single_field`` run.

    It has the sections of the report of a cube
    (:func:`~astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report.image_cube_single_field_report`)
    in the same order, with the Taylor terms in the place of the channels: the summary and
    all that a report has once are of Taylor term 0. A continuum image also has:

    - with at least two Taylor terms and a restored image, the spectral index of the
      brightest sources with its error from the noise
      (:class:`~astroviper.distributed_applications.imaging.reports_generation.taylor_images.SpectralIndex`);
    - in the comparison with a known sky, the Taylor terms from 1 on and the spectral index
      against those of the known sky, which are fitted to its spectrum as the imager fits
      them to the data
      (:class:`~astroviper.distributed_applications.imaging.reports_generation.taylor_images.KnownTaylorTerms`);
    - the time of each graph, one for the weights, one for each imaging cycle and one for
      the last residual.

    The residual in the report is the one that the restored image holds: the least-squares
    solution for the Taylor terms of what the model leaves, not the right-hand sides of the
    equations of the terms, which the run writes as ``SKY_RESIDUAL``.

    Parameters
    ----------
    return_dict : dict
        The return dict of ``image_continuum_single_field``. Its ``"image"`` is shown; if
        it was taken out, that of the Zarr store.
    image_store : str
        The image store the run wrote (a Zarr store, or the directory of FITS files of
        ``output_image_format="fits"``).
    parameters : dict
        The arguments of the ``image_continuum_single_field`` call.
    image_params : dict
        ``image_params`` of the call with the primary beam that the run took from the
        antennas
        (:func:`~astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam.resolve_continuum_primary_beam`).
    report : str, optional
        ``"html"`` (default), ``"pdf"`` or ``"notebook"``.
    output_image_format : str, optional
        ``"zarr"`` (default) or ``"fits"``, as in the run.
    image_data_variables_keep : list of str, optional
        The image variables the run wrote; ``None`` takes those of the image.
    kernels : str, dict or None, optional
        The ``kernels`` value the run's tasks were given (with the trace a run with a
        report adds, see
        :func:`~astroviper.distributed_applications.reports.report.report_kernels`).
    parameter_defaults : dict, optional
        ``{name: default}`` of ``image_continuum_single_field``'s signature: the parameters
        at their defaults are listed apart.
    kernel_selection : dict, optional
        ``{kernel: implementation}`` that ``kernels`` selects
        (``astroviper._kernels.parse_kernels``); ``None`` leaves the selection table out.
    known_sky_image : str, optional
        An image of the known sky in Jy/pixel, as
        :func:`~astroviper.distributed_applications.simulation.simulate_processing_set.simulate_processing_set`
        takes it (``sky_model_image``) or writes it (``sky_image_params``): with the cells
        of the image at the same places, and any number of them; a plane for each
        frequency, or one for all. ``None`` (default): no comparison.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        The run's ``fft_backend``: the FFT library of the comparison with the known sky.
    processing_function_threads : int
        The run's ``processing_function_threads`` as it resolved it: the threads of those
        FFTs.

    Returns
    -------
    str or None
        The path of the report written (``<name>_report.html`` or ``.pdf`` next to
        ``image_store``); ``None`` for ``"notebook"``.
    """
    import datetime

    from astroviper.distributed_applications.imaging.image_continuum_single_field import (
        DISTRIBUTED_APPLICATION_TIMING_PHASES,
    )
    from astroviper.distributed_applications.imaging.reports_generation.output_report import (
        add_output_image,
    )
    from astroviper.distributed_applications.imaging.reports_generation.run_report import (
        RunReport,
    )
    from astroviper.distributed_applications.imaging.reports_generation.taylor_images import (
        continuum_channels,
    )
    from astroviper.distributed_applications.reports.report import (
        Report,
        add_report_time,
        guarded,
        report_path,
    )
    from astroviper.processing_functions.imaging.utils import (
        CONTINUUM_IMAGING_TIMING_PHASES,
    )

    path = report_path(image_store, report)
    image = return_dict.get("image")
    if image is None:
        import xarray as xr

        image = xr.open_zarr(image_store)
    available = {str(name).lower() for name in image.data_vars}
    if image_data_variables_keep is not None:
        available = {str(key).lower() for key in image_data_variables_keep}
    channels = continuum_channels(return_dict, parameters, image_params, image)
    images, statistics = _images_of_run(image, parameters, channels)
    run = RunReport(
        _of_all_graphs(return_dict, image, parameters),
        parameters,
        images,
        parameters.get("restoring_beam"),
        statistics,
    )
    if known_sky_image is not None:
        run.compare_with(
            known_sky_image, fft_backend, processing_function_threads, channels
        )
    run.read_input()

    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    with Report(
        "image_continuum_single_field report",
        report,
        path,
        subtitle=f"Image store {image_store}, report made {stamp}.",
    ) as document:
        run.add_summary(document)
        run.add_comparison(document)
        run.add_images(document)
        run.add_quality(document)
        run.add_convergence(document)
        run.add_method(document, kernels, parameter_defaults, kernel_selection)
        run.add_processing(
            document,
            DISTRIBUTED_APPLICATION_TIMING_PHASES,
            "frequency chunk of a graph",
            CONTINUUM_IMAGING_TIMING_PHASES,
        )
        guarded(
            document,
            "The output image section",
            add_output_image,
            image_store,
            output_image_format,
            available,
        )
        add_report_time(document, return_dict)
    return path


def _images_of_run(image, parameters, channels):
    """The images of the run with their noise, and their statistics.

    Returns
    -------
    images : astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages
    statistics : dict
        As ``return_dict["image_statistics"]`` of a cube run, with the dimension
        ``taylor_term``.
    """
    from astroviper.distributed_applications.imaging.reports_generation.method_report import (
        primary_beam_limit,
    )
    from astroviper.distributed_applications.imaging.reports_generation.run_images import (
        RunImages,
    )
    from astroviper.distributed_applications.imaging.reports_generation.taylor_images import (
        SpectralIndex,
        TaylorNoise,
        statistics_of_taylor_images,
        taylor_images,
    )

    limit = primary_beam_limit(parameters)
    img_xds = taylor_images(
        image, parameters["deconvolver"], limit, channels.continuum_mode
    )
    noise = None
    if "SKY_RESIDUAL" in img_xds:
        noise = TaylorNoise(img_xds, channels, limit)
    images = RunImages(
        img_xds,
        primary_beam_limit=limit,
        noise=None if noise is None else noise.levels,
        noise_model=noise,
    )
    if "SKY_RESIDUAL" in image and noise is None:
        images.no_residual_text = (
            "The residual of the Taylor terms is left out: it needs the point spread "
            "function, which was not kept (point_spread_function)."
        )
    images.data_frequency = channels.frequency
    is_mvc = channels.continuum_mode == "mvc"
    images.primary_beam_text = (
        "The mean of the channels, weighted as their visibilities"
        if is_mvc
        else f"At the reference frequency {images.frequency[0] / 1e9:.6g} GHz"
    )
    if noise is not None and images.restored in img_xds and images.n_channels > 1:
        label = images.stokes[images.first_plane]
        images.spectral_index = SpectralIndex(
            [images.planes(images.restored, term, label).values for term in (0, 1)],
            noise,
            label,
            images.corrected,
        )
    return images, statistics_of_taylor_images(img_xds, limit, noise)


def _of_all_graphs(return_dict, image, parameters):
    """The return dict of the run as the sections take that of a cube.

    The timing of its node tasks is that of all graphs, not of the last one; its timing
    tells when the first graph started and the last one ended; the record of the
    deconvolution has the stop codes of the last residual, which decides whether a run
    ends; and it holds the statistics of the residual that the deconvolution works on.
    """
    import numpy as np

    from astroviper.distributed_applications.imaging.continuum_timing import (
        combine_graph_timing_frames,
    )
    from astroviper.distributed_applications.imaging.reports_generation.method_report import (
        primary_beam_limit,
    )
    from astroviper.distributed_applications.imaging.reports_generation.taylor_images import (
        statistics_of_the_deconvolution,
    )

    result = dict(return_dict)
    graphs = return_dict.get("timing_graphs") or []
    tasks = combine_graph_timing_frames(graphs, "timing_node_tasks")
    if tasks is not None:
        result["timing_node_tasks"] = tasks
    timing = dict(return_dict.get("timing_distributed_application") or {})
    for key, extreme in (
        ("compute_start_unixtime", np.nanmin),
        ("compute_end_unixtime", np.nanmax),
    ):
        times = [graph[key] for graph in graphs if graph.get(key) is not None]
        if times:
            timing[key] = float(extreme(times))
    result["timing_distributed_application"] = timing
    decisions = return_dict.get("residual_statistics") or {}
    result["deconvolution"] = {
        plane: {
            **fields,
            **{
                name: decisions[plane][name]
                for name in ("stop_code", "stop_description")
                if name in decisions.get(plane, {})
            },
        }
        for plane, fields in (return_dict.get("deconvolution") or {}).items()
    }
    if "SKY_RESIDUAL" in image:
        result["image_statistics"] = statistics_of_the_deconvolution(
            image,
            primary_beam_limit(parameters),
            parameters.get("continuum_mode", "mvc"),
        )
    return result
