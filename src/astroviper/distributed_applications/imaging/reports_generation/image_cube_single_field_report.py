"""Report of an :func:`~astroviper.distributed_applications.imaging.image_cube_single_field.image_cube_single_field` run."""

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
):
    """Make the report of an ``image_cube_single_field`` or ``image_cube_mosaic`` run.

    The results come first. The sections are:

    1. a summary: a picture and a table of what was imaged, how, with which result and
       with how much work;
    2. with ``known_sky_image``, the comparison of the restored image with this sky
       (:func:`~astroviper.distributed_applications.imaging.reports_generation.known_sky_report.add_known_sky_comparison`);
    3. the images: restored image, residual and model of each Stokes plane, in each channel
       with data of a cube with at most 4 channels, else in the channel with the most flux
       with the value of each pixel that is farthest from 0 over the channels; the primary
       beam; and the brightest sources with their places, brightness, polarization,
       cut-outs and, for more than 3 channels, spectra;
    4. their quality: the pixels of the residual against the noise, the point spread
       function, the beams, the coverage of the uv plane, the samples beyond the uv grid,
       which the gridders leave out, and the statistics of the images;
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
        The return dict of ``image_cube_single_field``.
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
        variable, so the PSF beams of its restoring-beam section are found
        only with the list; the restoring beam is the header beam of the
        restored images.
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
        cells of the image at the same places, and any number of them; one plane for all
        channels or one for each. ``None`` (default): no comparison.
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
        Name of the application that made the run, for the title. Default
        ``"image_cube_single_field"``.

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
    from astroviper.distributed_applications.imaging.reports_generation.run_report import (
        RunReport,
    )
    from astroviper.distributed_applications.reports.report import (
        Report,
        add_report_time,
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
        f"{application_name} report",
        report,
        path,
        subtitle=f"Image store {image_store}, report made {stamp}.",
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
            _add_output_image,
            image_store,
            output_image_format,
            available,
        )
        add_report_time(document, return_dict)
    return path


def _images_of_run(return_dict, img_xds, parameters):
    """The images of the run with their noise
    (:class:`~astroviper.distributed_applications.imaging.reports_generation.run_images.RunImages`)."""
    from astroviper.distributed_applications.imaging.reports_generation.method_report import (
        primary_beam_limit,
    )
    from astroviper.distributed_applications.imaging.reports_generation.run_images import (
        RunImages,
    )

    residual = (return_dict.get("image_statistics") or {}).get("sky_residual")
    return RunImages(
        img_xds,
        primary_beam_limit=primary_beam_limit(parameters),
        noise=None if residual is None else residual.get("mad_sigma"),
    )


# The FITS header keys listed for every file of a FITS output.
FITS_HEADER_KEYS = (
    "BUNIT",
    "CTYPE1",
    "CTYPE2",
    "CTYPE3",
    "CTYPE4",
    "NAXIS1",
    "NAXIS2",
    "NAXIS3",
    "NAXIS4",
    "RADESYS",
    "SPECSYS",
    "RESTFRQ",
    "TELESCOP",
    "DATE-OBS",
    "CASAMBM",
    "BMAJ",
    "BMIN",
    "BPA",
)


def _add_output_image(document, image_store, output_image_format, available):
    """The output image dataset as XRADIO shows it: its dimensions,
    coordinates and data variables, the data groups, the coordinate system,
    the attributes of the sky images, the schema version and the check of
    the store against the image schema; the files and their main header keys
    for FITS output."""
    import pandas as pd
    import xradio.image

    from astroviper.distributed_applications.reports.report import (
        add_dataset_tables,
        add_schema_check,
        add_tree,
    )

    document.section("Output image dataset")
    document.text(
        f"Image store {image_store} ({output_image_format}); the variables kept: "
        + ", ".join(sorted(available))
        + "."
    )
    if output_image_format == "fits":
        from astropy.io import fits

        rows = {}
        for name in sorted(os.listdir(image_store)):
            if name.endswith(".fits"):
                header = fits.getheader(os.path.join(image_store, name))
                rows[name] = {key: header.get(key, "") for key in FITS_HEADER_KEYS}
        document.table(
            pd.DataFrame.from_dict(rows, orient="index").rename_axis("file").T,
            caption="The FITS files written, with their main header keys.",
        )
        files = {
            name[: -len(".fits")].lower(): os.path.join(image_store, name)
            for name in rows
        }
        img_xds = xradio.image.open_image(files)
    else:
        img_xds = xradio.image.open_image(image_store)
    add_dataset_tables(document, img_xds, "the output image dataset")
    add_tree(
        document,
        dict(img_xds.attrs.get("data_groups", {})),
        caption="The data groups of the image dataset: role -> data variable.",
    )
    add_tree(
        document,
        {
            key: value
            for key, value in img_xds.attrs.items()
            if key not in ("data_groups", "input_validation")
        },
        caption="The attributes of the image dataset (coordinate_system_info: the "
        "reference direction with its frame and equinox, the projection and its "
        "parameters, the native pole and the pixel transformation matrix).",
    )
    add_tree(
        document,
        {
            name: dict(variable.attrs)
            for name, variable in img_xds.data_vars.items()
            if variable.attrs.get("type") == "sky"
        },
        caption="The attributes of the images of the sky (type, units, telescope, "
        "observer, obsdate, pointing centre, object name, sub_type, beam_fit_params).",
    )
    document.text(
        f"Schema version {img_xds.attrs.get('schema_version')} (this XRADIO's "
        f"{getattr(xradio.image.schema, 'IMAGE_SCHEMA_VERSION', '?')})."
    )
    add_schema_check(document, xradio.image.check_image(img_xds), "The image dataset")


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


def _open_variable(image_store, output_image_format, key, planes_without_fit=None):
    """The image dataset holding the variable ``key`` (lazily opened); the
    beams of a FITS file NaN in its planes without a fit."""
    import xarray as xr

    if output_image_format == "fits":
        from xradio.image import open_image

        img_xds = open_image({key: os.path.join(image_store, key.upper() + ".fits")})
        if planes_without_fit is not None and key in planes_without_fit:
            beam_name = "BEAM_FIT_PARAMS_" + key.upper()
            img_xds[beam_name] = img_xds[beam_name].where(
                ~xr.DataArray(
                    planes_without_fit[key], dims=("frequency", "polarization")
                )
            )
        return img_xds
    return xr.open_zarr(image_store)


def _open_beam_fit_params(
    image_store, output_image_format, available, key, planes_without_fit=None
):
    """The beam-fit-params variable ``key`` (lazily opened), ``None`` when it
    was not written. FITS output holds the restoring beam in the header of the
    restored images, and the others in the ``BEAMS`` tables of the image files
    they label."""
    if output_image_format != "fits":
        if key not in available:
            return None
        return _open_variable(image_store, output_image_format, key)[key.upper()]
    from astropy.io import fits

    from astroviper.utils.io.chunk_io.fits_blocks import (
        RESTORED_VARIABLES,
        beams_table_variable,
    )

    if key == "beam_fit_params_sky_restored":
        image_keys = [
            image_key
            for image_key in sorted(RESTORED_VARIABLES & available)
            if "BMAJ"
            in fits.getheader(os.path.join(image_store, image_key.upper() + ".fits"))
        ]
    elif key in available:
        beam_variables = [
            name for name in available if name.startswith("beam_fit_params")
        ]
        image_keys = [
            image_key
            for image_key in sorted(available)
            if beams_table_variable(image_key, beam_variables) == key
        ]
    else:
        image_keys = []
    if not image_keys:
        return None
    img_xds = _open_variable(
        image_store, output_image_format, image_keys[0], planes_without_fit
    )
    return img_xds["BEAM_FIT_PARAMS_" + image_keys[0].upper()]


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
        stores.append(store)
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
    variables of a Zarr store also for FITS output."""
    import xarray as xr

    if output_image_format != "fits":
        return xr.open_zarr(image_store)
    images = []
    for key in sorted(available):
        name = key.upper()
        if os.path.exists(os.path.join(image_store, name + ".fits")):
            image = _open_variable(
                image_store, output_image_format, key, planes_without_fit
            )
            beams = "BEAM_FIT_PARAMS_" + name
            of_file = [beams] if key == "point_spread_function" else []
            images.append(image[[name, *(b for b in of_file if b in image)]])
    for key in (
        "beam_fit_params_sky_restored",
        "beam_fit_params_point_spread_function",
    ):
        beams = _open_beam_fit_params(
            image_store, output_image_format, available, key, planes_without_fit
        )
        if beams is not None:
            images.append(beams.rename(key.upper()).to_dataset())
    return xr.merge(
        images, join="override", compat="override", combine_attrs="override"
    )
