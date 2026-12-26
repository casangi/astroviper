"""Report of the applications that make cubes, such as :func:`~astroviper.distributed_applications.imaging.image_cube_single_field.image_cube_single_field`."""

from __future__ import annotations

import os

# The value of these images that is farthest from 0 over the channels is drawn for an image
# with many channels. The apparent restored image takes the place of the corrected one when
# only it was kept.
_IMAGES_OVER_THE_CHANNELS = (
    ("sky_restored_primary_beam_corrected", "sky_restored"),
    ("sky_residual",),
    ("sky_model",),
)


def image_cube_single_field_report(
    return_dict,
    image_store,
    report="html",
    output_image_format="zarr",
    image_data_variables_keep=None,
    thread_info=None,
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
    2. with ``known_sky_image``, the comparison of the restored image with this sky
       (:func:`~astroviper.distributed_applications.imaging.reports_generation.known_sky_report.add_known_sky_comparison`);
    3. the images: restored image, residual and model of each Stokes plane, in each channel
       with data of a cube with at most 4 channels, else in the channel with the most flux
       with the value of each pixel that is farthest from 0 over the channels; the primary
       beam, that of a mosaic with its phase centres, epochs and integrations
       (:func:`~astroviper.distributed_applications.imaging.reports_generation.mosaic_report.add_phase_centers`);
       and the brightest sources with their places, brightness, polarization, cut-outs and,
       for more than 3 channels, spectra;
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
    thread_info : dict, optional
        Passed to ``moments``.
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
        next to ``image_store``); ``None`` for ``"notebook"``. The moment maps
        of a cube with many channels are kept in ``<name>_report_files`` next to
        ``image_store``.
    """
    import datetime

    from astroviper.distributed_applications.imaging.image_cube_single_field import (
        DISTRIBUTED_APPLICATION_TIMING_PHASES,
    )
    from astroviper.distributed_applications.imaging.reports_generation.output_report import (
        add_output_image,
    )
    from astroviper.distributed_applications.imaging.reports_generation.run_report import (
        RunReport,
    )
    from astroviper.distributed_applications.reports.report import (
        Report,
        add_report_time,
        file_name,
        guarded,
        report_files_directory,
        report_path,
    )

    path = report_path(image_store, report)
    available = _available_variables(
        image_store, output_image_format, image_data_variables_keep
    )
    images = _images_of_run(
        return_dict,
        _open_images(image_store, output_image_format, available, planes_without_fit),
        parameters,
        restoring_beam,
        fft_backend=fft_backend,
        processing_function_threads=processing_function_threads,
    )
    run = RunReport(return_dict, parameters, images, restoring_beam)
    if known_sky_image is not None:
        run.compare_with(known_sky_image, fft_backend, processing_function_threads)
    run.read_input()

    def extremes():
        return _extremes_over_the_channels(
            image_store,
            output_image_format,
            available,
            report_files_directory(image_store),
            thread_info,
        )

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
        run.add_images(document, extremes)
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


def _images_of_run(return_dict, img_xds, parameters, restoring_beam, **fft_options):
    """The images of the run with their noise
    (:class:`~astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages`)."""
    from astroviper.distributed_applications.imaging.reports_generation.method_report import (
        primary_beam_limit,
    )
    from astroviper.distributed_applications.imaging.reports_generation.restored_noise import (
        RestoredNoise,
    )
    from astroviper.distributed_applications.imaging.reports_generation.run_images import (
        RunImages,
    )

    residual = (return_dict.get("image_statistics") or {}).get("sky_residual", {})
    restored_noise = None
    if restoring_beam is not None:
        restored_noise = RestoredNoise(img_xds, restoring_beam, **fft_options)
    return RunImages(
        img_xds,
        primary_beam_limit=primary_beam_limit(parameters),
        noise=residual.get("mad_sigma"),
        restored_noise=restored_noise,
        noise_of_weights=residual.get("sensitivity"),
    )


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


def _moment_input(image_store, output_image_format, key):
    """``(input_image_store, image_data_group_in_name, image_data_group_in_role)``
    of ``moments`` for the image variable ``key``."""
    if output_image_format == "fits":
        return os.path.join(image_store, key.upper() + ".fits"), "base", "sky"
    from astroviper.utils.io.image_store import imaging_data_variable_data_group_roles

    group, role = imaging_data_variable_data_group_roles[key]
    return image_store, group, role


def _extremes_over_the_channels(
    image_store, output_image_format, available, files_directory, thread_info
):
    """The value of each pixel that is farthest from 0 over the channels, with its sign.

    :func:`~astroviper.distributed_applications.image_analysis.moments.moments` makes the
    maps of the largest and of the smallest value, which are kept in ``files_directory``.

    Returns
    -------
    extremes : dict
        ``{image variable: planes (polarization, l, m)}``.
    caption : str
        Where the maps are.
    """
    import xarray as xr

    from astroviper.distributed_applications.image_analysis.moments import moments
    from astroviper.distributed_applications.reports.report import file_name

    extremes, stores = {}, []
    for keys in _IMAGES_OVER_THE_CHANNELS:
        key = next((key for key in keys if key in available), None)
        if key is None:
            continue
        input_image_store, group, role = _moment_input(
            image_store, output_image_format, key
        )
        # A store name ending in .img.zarr is the store written.
        store = os.path.join(files_directory, f"extremes_of_{key}.img.zarr")
        moments(
            input_image_store=input_image_store,
            moments_image_store=store,
            moments=["maximum", "minimum"],
            moment_axis="frequency",
            image_data_group_in_name=group,
            image_data_group_in_role=role,
            thread_info=thread_info,
            overwrite=True,
        )
        maps = xr.open_zarr(store).isel(time=0, frequency=0, drop=True)
        largest = maps["SKY_MOMENT_MAXIMUM"].load()
        smallest = maps["SKY_MOMENT_MINIMUM"].load()
        extremes[key.upper()] = xr.where(-smallest > largest, smallest, largest)
        stores.append(os.path.join(file_name(files_directory), file_name(store)))
    if not extremes:
        return None
    return (
        {name: planes.transpose(..., "l", "m") for name, planes in extremes.items()},
        "The maps of the largest and of the smallest value over the channels are kept in "
        + ", ".join(stores)
        + ".",
    )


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
