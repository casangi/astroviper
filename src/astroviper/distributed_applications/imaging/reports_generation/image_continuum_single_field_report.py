"""Report of an :func:`~astroviper.distributed_applications.imaging.image_continuum_single_field.image_continuum_single_field` run."""

from __future__ import annotations

import os
import re

# The files of the images: "SKY_RESIDUAL.tt0.fits", "PRIMARY_BEAM.fits".
_FITS_FILE = re.compile(r"(?P<name>\w+?)(\.tt(?P<term>\d+))?\.fits")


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
    figure_formats=("png",),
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
    figure_formats : sequence of {"png", "pdf"}, optional
        The files that ``"html"`` and ``"pdf"`` write of each figure
        (:class:`~astroviper.distributed_applications.reports.report.Report`). Default
        ``("png",)``.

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
        file_name,
        guarded,
        report_path,
    )
    from astroviper.processing_functions.imaging.utils import (
        CONTINUUM_IMAGING_TIMING_PHASES,
    )

    path = report_path(image_store, report)
    image = return_dict.get("image")
    if image is None:
        image = _open_images(
            image_store, output_image_format, image_data_variables_keep
        )
    available = {str(name).lower() for name in image.data_vars}
    if image_data_variables_keep is not None:
        available = {str(key).lower() for key in image_data_variables_keep}
    channels = continuum_channels(
        return_dict, parameters, image_params, image
    )._replace(processing_function_threads=processing_function_threads)
    images, statistics = _images_of_run(
        image,
        parameters,
        channels,
        fft_backend=fft_backend,
        processing_function_threads=processing_function_threads,
    )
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
    application = (
        "image_continuum_mosaic"
        if "phase_centers" in return_dict
        else "image_continuum_single_field"
    )
    with Report(
        run.title,
        report,
        path,
        subtitle=f"{application}. Image store "
        f"{file_name(image_store)}, report made {stamp}.",
        figure_formats=figure_formats,
    ) as document:
        run.add_summary(document)
        if channels.normalization is not None:
            from astroviper.distributed_applications.imaging.reports_generation.taylor_term_report import (
                add_wide_field_terms,
            )

            guarded(
                document,
                "The Taylor terms and fit",
                add_wide_field_terms,
                return_dict,
                run.run_input,
            )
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


def _open_images(image_store, output_image_format, image_data_variables_keep):
    """The images of the output of a run, lazily opened, as ``return_dict["image"]`` has
    them.

    A FITS file holds one Taylor term of an image (``SKY_RESIDUAL.tt0.fits``), at the
    reference frequency."""
    import xarray as xr

    from astroviper.distributed_applications.imaging.reports_generation.run_images import (
        open_fits_image,
    )

    found = os.listdir(image_store) if os.path.isdir(image_store) else []
    files = {}
    if output_image_format == "fits":
        for parts in filter(None, map(_FITS_FILE.fullmatch, found)):
            term = -1 if parts["term"] is None else int(parts["term"])
            path = os.path.join(image_store, parts[0])
            files.setdefault(parts["name"], {})[term] = path
        found = files
    if not found:
        raise ValueError(
            f"The report needs the images of the run. There are none in {image_store}, and "
            'return_dict["image"] is missing.'
        )
    if output_image_format != "fits":
        return xr.open_zarr(image_store)
    kept_beams = [
        str(key).lower()
        for key in image_data_variables_keep or ()
        if str(key).lower().startswith("beam_fit_params")
    ]
    images, beams, frequency = [], {}, None
    for name, terms in sorted(files.items()):
        planes = []
        for term in sorted(terms):
            plane, of_file = open_fits_image(terms[term], name.lower(), kept_beams)
            frequency = plane["frequency"]
            if name != "PRIMARY_BEAM":
                plane = plane.isel(frequency=0, drop=True)
            planes.append(plane)
            if of_file is not None:
                beams.setdefault(of_file.name, of_file.isel(frequency=0, drop=True))
        if -1 not in terms:
            is_psf = name == "POINT_SPREAD_FUNCTION"
            axis = "psf_taylor_order" if is_psf else "taylor_term"
            axis = xr.DataArray(sorted(terms), dims=axis, name=axis)
            planes = [xr.concat(planes, axis, combine_attrs="override")]
        images += planes
    return xr.merge(
        [*images, xr.Dataset(beams)],
        join="override",
        compat="override",
        combine_attrs="override",
    ).assign_coords(frequency=frequency)


def _images_of_run(image, parameters, channels, **fft_options):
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
    from astroviper.distributed_applications.imaging.reports_generation.restored_noise import (
        RestoredNoise,
        with_fitted_beams,
    )
    from astroviper.distributed_applications.imaging.reports_generation.run_images import (
        RunImages,
    )
    from astroviper.distributed_applications.imaging.reports_generation.taylor_images import (
        TaylorNoise,
        spectral_index,
        statistics_of_taylor_images,
        taylor_images,
    )

    limit = primary_beam_limit(parameters)
    img_xds = taylor_images(
        image,
        parameters["deconvolver"],
        limit,
        channels.continuum_mode,
        normalization=channels.normalization,
        processing_function_threads=fft_options.get("processing_function_threads", 1),
    )
    restored_noise = noise = None
    if parameters.get("restoring_beam") is not None:
        # They tell the noise of the restored image.
        img_xds = with_fitted_beams(img_xds)
        restored_noise = RestoredNoise(
            img_xds, parameters["restoring_beam"], **fft_options
        )
    if "SKY_RESIDUAL" in img_xds:
        noise = TaylorNoise(img_xds, channels, limit, restored_noise)
    images = RunImages(
        img_xds,
        primary_beam_limit=limit,
        noise=None if noise is None else noise.levels,
        restored_noise=restored_noise,
        noise_model=noise,
        noise_of_weights=None if noise is None else noise.calculated_levels,
    )
    if "SKY_RESIDUAL" in image and noise is None:
        images.no_residual_text = (
            "The residual of the Taylor terms is left out: it needs the point spread "
            "function, which was not kept (point_spread_function)."
        )
    images.data_frequency = channels.frequency
    images.data_has_weight = channels.has_weight
    is_mvc = channels.continuum_mode == "mvc"
    images.primary_beam_text = (
        "The mean of the channels, weighted as their visibilities"
        if is_mvc
        else f"At the reference frequency {images.frequency[0] / 1e9:.6g} GHz"
    )
    if channels.normalization is not None:
        images.primary_beam_text = (
            "From the local response and noise of the antenna beams"
        )
    if noise is not None and images.restored in img_xds and images.n_channels > 1:
        label = images.stokes[images.first_plane]
        images.spectral_index = spectral_index(
            [
                images.planes(images.restored, term, label).values
                for term in range(images.n_channels)
            ],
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
