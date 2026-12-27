"""Report of the applications that make cubes, such as :func:`~astroviper.distributed_applications.imaging.image_cube_single_field.image_cube_single_field`."""

from __future__ import annotations

import itertools
import os

import numpy as np


def image_cube_single_field_report(
    return_dict,
    image_store,
    report="html",
    output_image_format="zarr",
    image_data_variables_keep=None,
    restoring_beam=None,
    planes_without_fit=None,
    parameters=None,
    kernels=None,
    parameter_defaults=None,
    kernel_selection=None,
    known_sky_image=None,
    *,
    fft_backend,
    processing_function_threads,
    application_name="image_cube_single_field",
    figure_formats=("png",),
):
    """Make the report of a run that made a cube, of one field or of a mosaic.

    The results come first. The sections are:

    1. a summary: a picture and a table of what was imaged, how, with which result and
       with how much work;
    2. with ``known_sky_image``, the comparison of the restored image and of the listed
       point sources with this sky
       (:func:`~astroviper.distributed_applications.imaging.reports_generation.known_sky_report.add_known_sky_comparison`);
    3. the images: restored image, residual and model of each Stokes plane, in each channel
       with data of a cube with at most 4 channels, else in the channel with the most flux
       with the value of each pixel that is farthest from 0 over the channels; the primary
       beam, that of a mosaic with its phase centres, epochs and integrations
       (:func:`~astroviper.distributed_applications.imaging.reports_generation.mosaic_report.add_phase_centers`);
       the brightest sources with their places, brightness, polarization, cut-outs and,
       for more than 3 channels, spectra; and the point sources that the sky model lists
       beside its pixels (``max_point_sources``), with their places, flux and polarization
       (:func:`~astroviper.distributed_applications.imaging.reports_generation.point_source_report.add_listed_sources`)
       and with rings in the images;
    4. their quality: the pixels of the residual against the noise, the noise at each place
       of a mosaic
       (:func:`~astroviper.distributed_applications.imaging.reports_generation.mosaic_report.add_noise_map`),
       the point spread function, the beams, the coverage of the uv plane, the samples
       beyond the uv grid, which the gridders leave out, and the statistics of the images;
    5. the convergence of the deconvolution: why each plane ended, its iterations, imaging
       cycles, mask and model, the first residual (the dirty image) against the last one,
       the clean mask and the components of Asp;
    6. how the image was made: the parameters of the call with what follows from them, the
       kernels that ran and the input;
    7. the processing section of every distributed application
       (:func:`~astroviper.distributed_applications.reports.report.add_processing_section`);
    8. the output image dataset and the time that the report took.

    What the run did not write or record is left out with a note.

    Parameters
    ----------
    return_dict : dict
        The return dict of the application. That of a mosaic has ``"phase_centers"``.
    image_store : str
        The image store it wrote (a Zarr store, or the directory of FITS
        files of ``output_image_format="fits"``).
    report : str, optional
        ``"html"`` (default), ``"pdf"`` or ``"notebook"``.
    output_image_format : str, optional
        ``"zarr"`` (default) or ``"fits"``, as in the run.
    image_data_variables_keep : list of str, optional
        The image variables the run kept; ``None`` takes the variables found
        in ``image_store``. FITS output has no file of a beam-fit-params
        variable: the restoring beams are those in the file of the restored
        image, and the fits of the point spread function are found in its own
        file or with the list.
    restoring_beam : list of float, optional
        The run's ``restoring_beam``; ``None`` (default) for a run without one,
        whose channels were each restored with their own PSF fit.
    planes_without_fit : dict, optional
        FITS output: which planes ``(frequency, polarization)`` of the file of
        each image variable had no beam fit before the run filled its
        ``BEAMS`` rows, as
        :func:`~astroviper.utils.io.chunk_io.fill_fits_beams_without_fit`
        returns them. ``None`` (default) takes the rows as they are.
    parameters : dict, optional
        The arguments of the ``image_cube_single_field`` call; ``None``
        (default) leaves them out with a note (and the run's threshold out of
        the deconvolution figures).
    kernels : str, dict or None, optional
        The ``kernels`` value the run's tasks were given (with the trace a
        run with a report adds, see
        :func:`~astroviper.distributed_applications.reports.report.report_kernels`); ``None`` (default)
        takes ``parameters["kernels"]``.
    parameter_defaults : dict, optional
        ``{name: default}`` of ``image_cube_single_field``'s signature: the
        parameters at their defaults are listed apart.
    kernel_selection : dict, optional
        ``{kernel: implementation}`` that ``kernels`` selects
        (``astroviper._kernels.parse_kernels``); ``None`` leaves the selection
        table out.
    known_sky_image : str, optional
        An image of the known sky in Jy/pixel, as
        :func:`~astroviper.distributed_applications.simulation.simulate_processing_set.simulate_processing_set`
        takes it (``sky_model_image``) or writes it (``sky_image_params``): with the
        cells of the image at the same places, and any number of them. Each channel takes
        its plane that is nearest in frequency. ``None`` (default): no comparison.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        The run's ``fft_backend``: the FFT library of the comparison with the
        known sky,
        ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW).
    processing_function_threads : int
        The run's ``processing_function_threads`` as it resolved it (see
        :func:`~astroviper.utils.data_partitioning.resolve_processing_function_threads`):
        the threads of those FFTs. numpy.fft takes no count: under
        ``"numpy"`` they run one thread.
    application_name : str, optional
        The name of the application that made the run, for the line under the title.
        Default ``"image_cube_single_field"``.
    figure_formats : sequence of {"png", "pdf"}, optional
        The files that ``"html"`` and ``"pdf"`` write of each figure
        (:class:`~astroviper.distributed_applications.reports.report.Report`). Default
        ``("png",)``.

    Returns
    -------
    str or None
        The path of the report written (``<name>_report.html`` or ``.pdf``
        next to ``image_store``); ``None`` for ``"notebook"``.
    """
    import datetime

    from astroviper.distributed_applications.imaging.image_cube_single_field import (
        DISTRIBUTED_APPLICATION_TIMING_PHASES,
    )
    from astroviper.distributed_applications.imaging.reports_generation.output_report import (
        add_output_image,
    )
    from astroviper.distributed_applications.reports.report import (
        Report,
        add_report_time,
        file_name,
        guarded,
        report_path,
    )

    path = report_path(image_store, report)
    available = _available_variables(
        image_store, output_image_format, image_data_variables_keep
    )
    run = open_run(
        return_dict,
        image_store,
        output_image_format,
        available,
        restoring_beam,
        planes_without_fit,
        parameters,
        fft_backend=fft_backend,
        processing_function_threads=processing_function_threads,
    )
    if known_sky_image is not None:
        run.compare_with(known_sky_image, fft_backend, processing_function_threads)
    run.read_input()

    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    with Report(
        run.title,
        report,
        path,
        subtitle=f"{application_name}. Image store {file_name(image_store)}, report made "
        f"{stamp}.",
        figure_formats=figure_formats,
    ) as document:
        run.add_summary(document)
        run.add_comparison(document)
        run.add_images(document)
        run.add_quality(document)
        run.add_convergence(document)
        run.add_method(document, kernels, parameter_defaults, kernel_selection)
        run.add_processing(
            document, DISTRIBUTED_APPLICATION_TIMING_PHASES, "frequency chunk"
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


def open_run(
    return_dict,
    image_store,
    output_image_format="zarr",
    image_data_variables_keep=None,
    restoring_beam=None,
    planes_without_fit=None,
    parameters=None,
    *,
    fft_backend,
    processing_function_threads,
):
    """Open the images of a run that made a cube, with their noise.

    Parameters
    ----------
    return_dict : dict
        Of the run.
    image_store : str
    output_image_format, image_data_variables_keep, restoring_beam
        As for :func:`image_cube_single_field_report`.
    planes_without_fit, parameters, fft_backend, processing_function_threads
        As there.

    Returns
    -------
    astroviper.distributed_applications.imaging.reports_generation.run_report.RunReport
        Its images are lazily opened.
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
    from astroviper.distributed_applications.imaging.reports_generation.run_report import (
        RunReport,
    )

    available = _available_variables(
        image_store, output_image_format, image_data_variables_keep
    )
    img_xds = _open_images(
        image_store, output_image_format, available, planes_without_fit
    )
    statistics = _statistics_with_calculated_noise(return_dict)
    limit, pixels_of_noise = primary_beam_limit(parameters), ""
    measurement_equation = return_dict.get("measurement_equation")
    noise_ends = measurement_equation is not None
    if noise_ends:
        # The run records the limit that it took.
        limit = float(measurement_equation.get("primary_beam_limit", limit))
        statistics = _statistics_of_pixels_with_noise(statistics, img_xds, limit)
        pixels_of_noise = f"where the primary beam is at least {limit:g}"
        if _counts_all_pixels(statistics.get("sky_residual")):
            pixels_of_noise = "of all pixels, also of those that no beam reaches"
    residual = statistics.get("sky_residual", {})
    restored_noise = None
    if restoring_beam is not None:
        # They tell the noise of the restored image.
        img_xds = with_fitted_beams(
            img_xds,
            (parameters or {}).get("psf_fitting_method", "astroviper"),
            processing_function_threads,
        )
        restored_noise = RestoredNoise(
            img_xds,
            restoring_beam,
            fft_backend=fft_backend,
            processing_function_threads=processing_function_threads,
            primary_beam_limit=limit if noise_ends else None,
        )
    images = RunImages(
        img_xds,
        primary_beam_limit=limit,
        noise=residual.get("mad_sigma"),
        restored_noise=restored_noise,
        noise_of_weights=residual.get("sensitivity"),
        noise_ends=noise_ends,
    )
    images.pixels_of_noise = pixels_of_noise
    return RunReport(
        {**return_dict, "image_statistics": statistics},
        parameters,
        images,
        restoring_beam,
    )


def _counts_all_pixels(statistics):
    """Whether the statistics of an image are not only those of the pixels where a beam
    reaches."""
    return statistics is not None and statistics.attrs.get("pixels_source") is None


def _statistics_of_pixels_with_noise(statistics, img_xds, limit):
    """The statistics of the images of a run with beam models of the antennas. They have noise
    only where the primary beam is at least ``limit``
    (:func:`~astroviper.processing_functions.image_analysis.make_mask.primary_beam_of_noise`).

    Without the attribute ``pixels_source`` those of the run count all pixels. They are then
    calculated again if the image store has the image and the primary beam.

    Parameters
    ----------
    statistics : dict of {str: xarray.Dataset}
        ``return_dict["image_statistics"]``.
    img_xds : xarray.Dataset
        The opened image store.
    limit : float

    Returns
    -------
    dict of {str: xarray.Dataset}
    """
    from astroviper.processing_functions.image_analysis.plane_statistics import (
        calculate_plane_statistics,
        concatenate_plane_statistics,
    )

    names = [
        name
        for name, of_image in statistics.items()
        if _counts_all_pixels(of_image) and name.upper() in img_xds
    ]
    if not names or "PRIMARY_BEAM" not in img_xds:
        return statistics
    of_channels = []
    for channel, name in itertools.product(range(img_xds.sizes["frequency"]), names):
        planes = img_xds[[name.upper(), "PRIMARY_BEAM"]].isel(frequency=[channel])
        planes = planes.compute()
        planes.attrs = {"data_groups": {"residual": {"primary_beam": "PRIMARY_BEAM"}}}
        planes["PRIMARY_BEAM"].attrs["method"] = "weight_matrix"
        of_channels.append(
            calculate_plane_statistics(planes, [name], primary_beam_limit=limit)
        )
    found = dict(statistics)
    for name, measured in concatenate_plane_statistics(of_channels).items():
        found[name] = statistics[name].assign(
            {
                quantity: (values.dims, values.values)
                for quantity, values in measured.items()
                if not quantity.endswith("_masked")
            }
        )
        found[name].attrs["pixels_source"] = measured.attrs["pixels_source"]
    return found


def _statistics_with_calculated_noise(return_dict):
    """The image statistics of a run. Those of the residual get the noise that the weights
    give (``sensitivity``) from the record of the deconvolution if it is there: a run with
    beam models calculates it with the beams."""
    statistics = return_dict.get("image_statistics") or {}
    noise_of_planes = {
        key: fields["sensitivity"]
        for key, fields in (return_dict.get("deconvolution") or {}).items()
        if np.isfinite(fields.get("sensitivity", np.nan))
    }
    if not noise_of_planes or "sky_residual" not in statistics:
        return statistics
    residual = statistics["sky_residual"].copy()
    dims = ("time", "frequency", "polarization")
    noise = np.full([residual.sizes[dim] for dim in dims], np.nan)
    for key, value in noise_of_planes.items():
        noise[key.time, key.chan, key.pol] = value
    residual["sensitivity"] = (dims, noise)
    return {**statistics, "sky_residual": residual}


def _available_variables(image_store, output_image_format, image_data_variables_keep):
    """The image variable keys written to ``image_store``."""
    if image_data_variables_keep is not None:
        return {str(key).lower() for key in image_data_variables_keep}
    if output_image_format == "fits":
        return {
            name[: -len(".fits")].lower()
            for name in os.listdir(image_store)
            if name.endswith(".fits")
        }
    import xarray as xr

    return {str(name).lower() for name in xr.open_zarr(image_store).data_vars}


def _open_images(image_store, output_image_format, available, planes_without_fit=None):
    """All images of the run as one lazily opened dataset, with the names of the
    variables of a Zarr store also for FITS output.

    The beams of FITS files have NaN in the planes without a fit."""
    import xarray as xr

    if output_image_format != "fits":
        return xr.open_zarr(image_store)
    from astroviper.distributed_applications.imaging.reports_generation.run_images import (
        open_fits_image,
    )

    kept_beams = [key for key in available if key.startswith("beam_fit_params")]
    images, beams = [], {}
    for key in sorted(available):
        path = os.path.join(image_store, key.upper() + ".fits")
        if not os.path.exists(path):
            continue
        image, of_file = open_fits_image(path, key, kept_beams)
        images.append(image)
        if of_file is not None and of_file.name not in beams:
            if key in (planes_without_fit or {}):
                without_fit = xr.DataArray(
                    planes_without_fit[key], dims=("frequency", "polarization")
                )
                of_file = of_file.where(~without_fit)
            beams[of_file.name] = of_file
    return xr.merge(
        [*images, xr.Dataset(beams)],
        join="override",
        compat="override",
        combine_attrs="override",
    )
