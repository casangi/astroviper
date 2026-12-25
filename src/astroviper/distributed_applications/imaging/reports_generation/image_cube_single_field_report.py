"""Report of an :func:`~astroviper.distributed_applications.imaging.image_cube_single_field.image_cube_single_field` run."""

from __future__ import annotations

import functools
import os

import numpy as np

# The maximum over frequency of these image variables is drawn, in this order:
# (image variable key, description). The apparent restored image takes the
# place of the primary beam corrected one when only it was kept.
_MOMENT_MAXIMUM_VARIABLES = (
    ("sky_residual", "residual"),
    ("sky_model", "model"),
    ("sky_restored_primary_beam_corrected", "primary beam corrected restored image"),
)

# The step labels of the node task timing for a gridder that makes the images
# itself, its FFTs included: {timing key: label}.
_IMAGE_STEP_LABELS = {
    "T_prep_uv_sampling_grid": "image of the uv sampling (PSF)",
    "T_prep_fft_norm": "normalize (PSF)",
    "T_degrid": "predict (model->vis)",
    "T_fft_degrid": "fft (degrid; part of predict)",
    "T_uv_sampling_grid": "uv-sampling grid (not used)",
    "T_vis_grid": "image (vis->image)",
    "T_fft_grid": "normalize (image)",
}
# The same for the direct Fourier transform, which has no kernel and no FFT.
_DFT_STEP_LABELS = {
    "T_prep_gcf": "gcf kernel (not used by the DFT)",
    "T_prep_uv_sampling_grid": "DFT of the uv sampling (PSF)",
    "T_prep_fft_norm": "normalize (PSF)",
    "T_gcf": "gcf kernel (not used by the DFT)",
    "T_degrid": "DFT predict (model->vis)",
    "T_fft_degrid": "fft (degrid; not used by the DFT)",
    "T_uv_sampling_grid": "uv-sampling grid (not used by the DFT)",
    "T_vis_grid": "DFT image (vis->image)",
    "T_fft_grid": "normalize (image)",
}

# The sources section: at most MAX_SOURCES local maxima of the restored image
# (the model without one) of at least SOURCE_FRACTION of its peak, at least a
# beam apart, each with a zoom of ZOOM_HALF_WIDTH_BEAMS beams (major axis, at
# least ZOOM_MIN_HALF_PIXELS pixels) on either side.
MAX_SOURCES = 8
SOURCE_FRACTION = 0.05
ZOOM_HALF_WIDTH_BEAMS = 3.0
ZOOM_MIN_HALF_PIXELS = 8

# The planes of the convergence figure and of the first residual table: at
# most this many, spread over the channels.
MAX_CONVERGENCE_PLANES = 24
MAX_FIRST_RESIDUAL_PLANES = 8

# At most this many MSv4s in the input summary, rows of the clean beam table
# (beyond it, the statistics over the channels), planes whose image statistics
# are tables (beyond it, figures per channel) and planes of the deconvolution
# record printed in full or tabulated (beyond them, the worst and the median).
MAX_SUMMARY_ROWS = 50
MAX_BEAM_ROWS = 32
MAX_STATISTICS_TABLE_PLANES = 8
# At most this many channels: what belongs to a channel is a table, not a figure.
MAX_CHANNELS_IN_TABLES = 2
MAX_RECORD_PRINTED_PLANES = 8
MAX_RECORD_TABLE_PLANES = 64

_ARCSEC = 180.0 / np.pi * 3600.0

# Why the deconvolution of a plane ended, and why a model update did, in words:
# {stop code: text} (astroviper.processing_functions.imaging.utils.cycle_control).
_IMAGING_STOP_TEXTS = {
    0: "not finished",
    1: "limit of the iterations reached",
    2: "threshold reached",
    4: "nothing left to subtract",
    5: "diverged",
    7: "no pixel in the mask",
    9: "limit of the cycles reached",
    10: "the residual looks like noise",
}
_MODEL_UPDATE_STOP_TEXTS = {
    0: "did not run",
    1: "iteration limit of the cycle",
    2: "threshold of the cycle",
    4: "divergence",
    5: "test of the deconvolver itself",
}

# The images of the zooms: {image variable: (title, quantity, unit, stretch, signed)}.
_ZOOM_PANELS = {
    "sky_restored": ("Restored image", "Brightness", "Jy/beam", "linear", None),
    "sky_restored_primary_beam_corrected": (
        "Restored image, corrected",
        "Brightness",
        "Jy/beam",
        "linear",
        None,
    ),
    "sky_model": ("Model", "Flux", "Jy/pixel", "asinh", None),
    "sky_residual": ("Residual", "Brightness", "Jy/beam", "linear", True),
}
# The sources (or regions of the mask) of one figure of zooms.
SOURCES_PER_FIGURE = 4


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

    The run section gives the parameters of the call
    (:func:`~astroviper.distributed_applications.reports.report.add_parameters_section`, with the image
    grid, the imaging transform, the w term and the uv grid worked out from
    them) and the kernels that ran
    (:func:`~astroviper.distributed_applications.reports.report.add_kernels_section`). The processing
    section is the one of every distributed application
    (:func:`~astroviper.distributed_applications.reports.report.add_processing_section`), its node task
    timing and phase times grouped by the phases of the imaging node task
    (``IMAGING_TIMING_PHASES``, its gridding steps named after the transforms
    of a gridder that makes the images itself). The
    results section holds the cross sections of the point spread function
    (Stokes I, centre channel) along the major axis, the minor axis and the
    diagonal between them with the fitted Gaussian, the pixels across its
    beam and the samples beyond the uv grid, which the gridders leave out;
    the restoring beam of a run with ``restoring_beam``, the axes of the PSF
    fit of every channel against it, the ratios of its axes to them and the
    channels whose residual was left unconvolved and unscaled; the maximum
    over frequency (the ``"maximum"`` moment of
    :func:`~astroviper.distributed_applications.image_analysis.moments.moments`)
    of the residual, the model and the primary beam corrected restored image
    (the apparent one when only it was kept) per Stokes plane, and with
    ``known_sky_image`` the known sky against the run's images; the brightest
    sources of the restored image of the centre channel (Stokes I) with
    their values in the restored images, the model and the residual, and
    zooms on them; every per-plane statistic of the residual, the model and
    the restored images, their sums over the pixels as fluxes in Jy; per
    channel the cycle control stop codes, the occurrences of the model
    update stop codes, the iterations, the imaging cycles, the peak residual
    at the start of the first model update and at the end with the
    threshold, the final residual entropy and the residual RMS; the peak
    residual, the thresholds, the iterations and the model flux of every
    imaging cycle; and the statistics of the first residual (the dirty
    image) against the final one. It ends with the time the report took.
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
        whose planes were each restored with their own PSF fit.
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
        A Zarr image store whose ``SKY`` variable is the known sky in
        Jy/pixel on the image grid (one plane for every channel, or one per
        channel), such as the sky a simulation predicted its visibilities
        from. The maximum over frequency then also shows, per Stokes plane
        of both, the known sky through the run's primary beam convolved with
        the restoring beam of each channel, the absolute difference of the
        restored image from it, and ``|F|`` (see :func:`_add_known_sky`).
        ``None`` (default): no comparison.
    fft_backend : {"numpy", "scipy", "pyfftw"}
        The run's ``fft_backend``: the FFT library of the convolutions with
        the restoring beam of the comparison with the known sky,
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
        are kept in ``<name>_report_files`` next to ``image_store``.
    """
    import datetime

    from astroviper.distributed_applications.imaging.image_cube_single_field import (
        DISTRIBUTED_APPLICATION_TIMING_PHASES,
    )
    from astroviper.distributed_applications.reports.report import (
        Report,
        add_kernels_section,
        add_parameters_section,
        add_processing_section,
        add_report_time,
        add_tree,
        report_files_directory,
        report_path,
    )

    path = report_path(image_store, report)
    files_directory = report_files_directory(image_store)
    available = _available_variables(
        image_store, output_image_format, image_data_variables_keep
    )
    if kernels is None and parameters is not None:
        kernels = parameters.get("kernels")
    grid = _grid(parameters)
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    with Report(
        f"{application_name} report",
        report,
        path,
        subtitle=f"Image store {image_store}, report made {stamp}.",
    ) as document:
        document.section("Run")
        add_parameters_section(
            document,
            parameters,
            defaults=parameter_defaults,
            derived=_derived_parameters(parameters, grid),
        )
        if return_dict.get("measurement_equation") is not None:
            add_tree(
                document,
                return_dict["measurement_equation"],
                caption="What the imaging with the beam models assumed, and how far "
                "it used them (return_dict['measurement_equation']).",
            )
        add_kernels_section(document, kernels, return_dict, kernel_selection)
        _guarded(
            document,
            "The input section",
            _add_input,
            parameters,
            image_store,
            output_image_format,
            available,
        )
        add_processing_section(
            document,
            return_dict,
            DISTRIBUTED_APPLICATION_TIMING_PHASES,
            task_name="frequency chunk",
            node_task_timing_phases=_node_task_timing_phases(grid),
        )
        document.section("Results")
        _add_point_spread_function(
            document, image_store, output_image_format, available, planes_without_fit
        )
        _guarded(
            document,
            "The clean beam table",
            _add_clean_beams,
            image_store,
            output_image_format,
            available,
            planes_without_fit,
        )
        _add_uv_grid_coverage(document, return_dict, grid)
        _add_restoring_beam(
            document,
            image_store,
            output_image_format,
            available,
            restoring_beam,
            planes_without_fit,
        )
        _add_moment_maximum(
            document,
            image_store,
            output_image_format,
            available,
            files_directory,
            thread_info,
        )
        if known_sky_image is not None:
            _guarded(
                document,
                "The comparison with the known sky",
                _add_known_sky,
                image_store,
                output_image_format,
                available,
                known_sky_image,
                fft_backend,
                processing_function_threads,
                planes_without_fit,
                return_dict.get("measurement_equation") is not None,
            )
        _guarded(
            document,
            "The clean mask section",
            _add_mask,
            image_store,
            output_image_format,
            available,
            parameters,
            planes_without_fit,
        )
        _guarded(
            document,
            "The sources section",
            _add_sources,
            image_store,
            output_image_format,
            available,
            planes_without_fit,
        )
        try:
            beam_areas = _beam_areas(
                image_store, output_image_format, available, planes_without_fit
            )
        except Exception as error:  # the statistics are drawn without fluxes
            document.note(f"The beam areas could not be read: {error!r}")
            beam_areas = {}
        _add_image_statistics(document, return_dict, beam_areas)
        _add_deconvolution(document, return_dict, parameters)
        _guarded(
            document,
            "The output image section",
            _add_output_image,
            image_store,
            output_image_format,
            available,
        )
        add_report_time(document, return_dict)
    return path


def _add_input(document, parameters, image_store, output_image_format, available):
    """The input processing set: its summary, the data groups of its MSv4s,
    and the field and phase direction against the image's."""
    from astropy.coordinates import SkyCoord
    from xradio.measurement_set import open_processing_set

    from astroviper.distributed_applications.reports.report import add_tree
    from astroviper.processing_functions.visibility_prediction.image_point_sources import (
        image_reference_direction,
    )
    from astroviper.utils.data_tree import release_data_tree
    from astroviper.utils.io.measurement_set_v2 import is_measurement_set_v2

    document.subsection("Input")
    if parameters is None:
        document.note("The input was not given to the report (no parameters).")
        return
    ps_store = parameters["ps_store"]
    if is_measurement_set_v2(ps_store):
        document.note(
            f"The input is a Measurement Set v2 ({ps_store}), read through XRADIO's "
            "engine: its processing set summary is not made here."
        )
        return
    group = parameters.get("processing_set_data_group_name")
    ps_xdt = open_processing_set(ps_store, scan_intents=parameters.get("scan_intents"))
    try:
        summary = ps_xdt.xr_ps.summary(data_group_name=group)
        document.table(
            summary.head(MAX_SUMMARY_ROWS).set_index("name"),
            caption=f"The processing set {ps_store} as the run selected it "
            f"(scan_intents {parameters.get('scan_intents')!r}): "
            "ps_xdt.xr_ps.summary() of the data group "
            f"{group!r}"
            + (
                f", the first {MAX_SUMMARY_ROWS} of {len(summary)} MSv4s"
                if len(summary) > MAX_SUMMARY_ROWS
                else ""
            )
            + ".",
        )
        names = list(ps_xdt.keys())
        add_tree(
            document,
            {
                name: dict(ps_xdt[name].attrs.get("data_groups", {}))
                for name in names[:MAX_SUMMARY_ROWS]
            },
            caption=f"The data groups of the MSv4s (the run imaged {group!r}).",
        )
        combined = ps_xdt.xr_ps.get_combined_field_and_source_xds(group)
        centre = combined.attrs.get("center_field_name")
        direction = combined.FIELD_PHASE_CENTER_DIRECTION
        frame = str(direction.attrs.get("frame", "icrs")).lower()
        field = SkyCoord(
            *direction.sel(field_name=centre).values, unit="rad", frame=frame
        )
        text = (
            f"The centre field {centre} (of {combined.sizes.get('field_name', 1)}) has "
            f"its phase centre at {field.to_string('hmsdms', precision=3)} ({frame})"
        )
        if available:
            img_xds = _open_variable(image_store, output_image_format, min(available))
            direction, image_frame = image_reference_direction(img_xds)
            image = SkyCoord(*direction, unit="rad", frame=image_frame)
            text += (
                f"; the image's phase direction is "
                f"{image.to_string('hmsdms', precision=3)} ({image_frame}), "
                f'{field.separation(image).arcsec:.4g}" from it'
            )
        document.text(text + ".")
    finally:
        release_data_tree(ps_xdt)


def _add_clean_beams(
    document, image_store, output_image_format, available, planes_without_fit=None
):
    """The PSF fit (the clean beam) of every channel and Stokes plane, in
    arcseconds and degrees."""
    import pandas as pd

    beams = _open_beam_fit_params(
        image_store,
        output_image_format,
        available,
        "beam_fit_params_point_spread_function",
        planes_without_fit,
    )
    if beams is None:
        return
    beams = beams.isel(time=0).transpose(
        "frequency", "polarization", "beam_params_label"
    )
    values = np.asarray(beams.values, dtype=np.float64)
    frequency = beams["frequency"].values
    stokes = [str(label) for label in beams["polarization"].values]
    rows = [
        (channel, frequency[channel] / 1e9, label, *beam)
        for channel in range(values.shape[0])
        for label, beam in zip(stokes, values[channel], strict=True)
    ]
    frame = pd.DataFrame(
        rows,
        columns=["channel", "frequency (GHz)", "Stokes", "major", "minor", "pa"],
    )
    frame["major"] *= _ARCSEC
    frame["minor"] *= _ARCSEC
    frame["pa"] = np.degrees(frame["pa"])
    frame = frame.rename(
        columns={
            "major": 'major (")',
            "minor": 'minor (")',
            "pa": "position angle (deg)",
        }
    ).set_index(["channel", "Stokes"])
    if len(frame) > MAX_BEAM_ROWS:
        described = frame.drop(columns="frequency (GHz)").groupby(level="Stokes")
        document.table(
            described.describe().T,
            caption="The clean beam (the PSF fit, BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION) "
            f"of the {values.shape[0]} channels: its statistics per Stokes plane.",
            float_format="{:.6g}",
        )
        return
    document.table(
        frame,
        caption="The clean beam (the PSF fit, BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION) "
        "of every channel and Stokes plane: FWHM of the major and minor axes and "
        "position angle.",
        float_format="{:.6g}",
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
    for name, variable in img_xds.data_vars.items():
        if variable.attrs.get("type") == "sky":
            add_tree(
                document,
                {name: dict(variable.attrs)},
                caption=f"The attributes of {name} (type, units, telescope, observer, "
                "obsdate, pointing centre, object name, sub_type, beam_fit_params).",
            )
    document.text(
        f"Schema version {img_xds.attrs.get('schema_version')} (this XRADIO's "
        f"{getattr(xradio.image.schema, 'IMAGE_SCHEMA_VERSION', '?')})."
    )
    add_schema_check(document, xradio.image.check_image(img_xds), "The image dataset")


def _guarded(document, title, function, *args):
    """``function(document, *args)``; a failure is noted in the report, which
    keeps its other sections."""
    try:
        return function(document, *args)
    except Exception as error:
        document.note(f"{title} could not be made: {error!r}")
        return None


def _grid(parameters):
    """What the report needs of the run's imaging transform, from its
    parameters: ``{"gridder", "kernel", "dft": bool, "cell_size", "n_uv",
    "support"}`` (the gridder's class; the last three for a gridded run with an
    image grid), or None without them."""
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )

    if parameters is None:
        return None
    gridder = GRIDDERS[parameters.get("gridder", "anti_alias")]
    kernel = gridder.resolve_gridding_kernel_params(
        parameters.get("gridding_kernel_params")
    )
    grid = {"gridder": gridder, "dft": kernel is None, "kernel": kernel}
    image_params = parameters.get("image_params") or {}
    if not grid["dft"] and {"image_size", "cell_size"} <= set(image_params):
        grid["cell_size"] = tuple(
            float(cell) for cell in np.ravel(image_params["cell_size"])
        )
        grid["n_uv"] = tuple(
            int(n)
            for n in padded_grid_size(
                np.ravel(image_params["image_size"]),
                image_params.get("fft_padding", 1.2),
            )
        )
        grid["support"] = int(kernel["support"])
    return grid


def _derived_parameters(parameters, grid):
    """The image grid, the imaging transform, the w term, the uv grid and the model
    visibilities of the run, worked out from its parameters."""
    from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
        uv_grid_limit,
    )

    if parameters is None:
        return None
    derived = {}
    image_params = parameters.get("image_params") or {}
    if {"image_size", "cell_size"} <= set(image_params):
        size = [int(n) for n in np.ravel(image_params["image_size"])]
        cell = np.abs(np.asarray(image_params["cell_size"], dtype=np.float64).ravel())
        derived["image"] = (
            f'{size[0]} x {size[1]} pixels of {cell[0] * _ARCSEC:.6g}" x '
            f"{cell[1] * _ARCSEC:.6g}\", {size[0] * cell[0] * _ARCSEC / 60:.4g}' x "
            f"{size[1] * cell[1] * _ARCSEC / 60:.4g}'"
        )
    if grid["dft"]:
        derived["imaging transform"] = (
            "the direct Fourier transform (gridder 'direct_fourier_transform'): "
            "every sample, no uv grid"
        )
        derived["w term"] = "applied (the exact transform)"
    else:
        has_beam = grid["gridder"].applies_beam
        if has_beam:
            elements = grid["kernel"]["mueller_selection"]
            transform = "which gives the data " + (
                "the mean round power beam of the antennas"
                if elements is None
                else f"the elements {elements} of the Mueller matrix of their beams"
            )
        else:
            transform = "with the gridding kernel " + ", ".join(
                f"{key} {value}" for key, value in grid["kernel"].items()
            )
        derived["imaging transform"] = f"the {grid['gridder'].name} gridder {transform}"
        derived["w term"] = (
            "applied, to the error of the gridding kernel"
            if grid["gridder"].applies_w_term
            else "not corrected (the gridder takes no w term)"
        )
        if "n_uv" in grid:
            u_limit, v_limit = uv_grid_limit(
                grid["cell_size"], grid["n_uv"], grid["support"]
            )
            derived["uv grid"] = (
                f"{grid['n_uv'][0]} x {grid['n_uv'][1]} cells (fft_padding "
                f"{image_params.get('fft_padding', 1.2)}); the samples within "
                f"|u| < {u_limit / 1e3:.6g} and |v| < {v_limit / 1e3:.6g} kilo "
                "wavelengths are gridded"
                + (" for the point spread function" if has_beam else "")
            )
    if parameters.get("beam_models") is not None:
        derived["model visibilities"] = (
            "through the beam models of the antennas, with the w term: the direct sum over "
            "the pixels of the sky model, or for its faint pixels the degridder "
            "(visibility_prediction_params)"
        )
    return derived


def _node_task_timing_phases(grid):
    """The phase layout of the node task timing: the imaging node task's,
    with the steps of a gridder that makes the images itself named as such."""
    from astroviper.processing_functions.imaging.utils import IMAGING_TIMING_PHASES

    if grid is None or "sky" not in grid["gridder"].grid_roles:
        return IMAGING_TIMING_PHASES
    labels = _DFT_STEP_LABELS if grid["dft"] else _IMAGE_STEP_LABELS
    return [
        (
            title,
            total_key,
            [(labels.get(key, label), key) for label, key in steps],
        )
        for title, total_key, steps in IMAGING_TIMING_PHASES
    ]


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


def _add_point_spread_function(
    document, image_store, output_image_format, available, planes_without_fit=None
):
    from astroviper.distributed_applications.reports.report_plots import (
        plot_point_spread_function,
    )

    document.subsection("Point spread function")
    if "point_spread_function" not in available:
        document.note("The point spread function was not kept (point_spread_function).")
        return
    img_xds = _open_variable(
        image_store, output_image_format, "point_spread_function", planes_without_fit
    )
    beam_name = "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"
    if beam_name not in img_xds:
        document.note(
            "The beam fit of the point spread function was not kept "
            "(beam_fit_params_point_spread_function)."
        )
        return
    channel = img_xds.sizes["frequency"] // 2
    polarization = [str(stokes) for stokes in img_xds["polarization"].values]
    plane = {
        "time": 0,
        "frequency": channel,
        "polarization": polarization.index("I"),
    }
    psf = img_xds["POINT_SPREAD_FUNCTION"].isel(plane).transpose("l", "m")
    beam = np.asarray(img_xds[beam_name].isel(plane).values, dtype=np.float64).ravel()
    if beam.size != 3 or not np.all(np.isfinite(beam)) or np.any(beam[:2] <= 0):
        document.note(f"The beam fit of the centre channel failed ({beam}).")
        return
    cell_size = (
        float(psf["l"].values[1] - psf["l"].values[0]),
        float(psf["m"].values[1] - psf["m"].values[0]),
    )
    frequency = float(img_xds["frequency"].values[channel])
    document.figure(
        plot_point_spread_function(
            psf.values,
            psf["l"].values,
            psf["m"].values,
            beam,
            subtitle=f"Stokes I, channel {channel} ({frequency / 1e9:.6g} GHz)",
        ),
        "point_spread_function",
    )
    cell = np.sqrt(abs(cell_size[0] * cell_size[1]))
    document.text(
        f"The beam spans {beam[0] / cell:.3g} x {beam[1] / cell:.3g} pixels (the "
        f'FWHM of its axes over the cell of {cell * _ARCSEC:.4g}").'
    )
    if beam[1] / cell < 4.0:
        document.note(
            "Fewer than 4 pixels across the minor axis: the Gaussian is fitted to "
            "few pixels of the main lobe, and the fit changes with the cell."
        )


def _add_uv_grid_coverage(document, return_dict, grid):
    """The samples beyond the uv grid, which the gridders leave out (the
    ``uv_grid_*`` columns of the node task timing of a run with a report)."""
    from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
        largest_cell,
        uv_grid_limit,
    )

    document.subsection("uv grid")
    if grid is not None and grid["dft"]:
        document.text(
            "The direct Fourier transform images every sample: no uv grid "
            "leaves samples out."
        )
        return
    frame = return_dict.get("timing_node_tasks")
    columns = [
        "uv_grid_samples",
        "uv_grid_samples_outside",
        "uv_grid_weight",
        "uv_grid_weight_outside",
    ]
    if frame is None or not set(columns) <= set(frame.columns):
        document.note(
            "The samples beyond the uv grid were not counted (the node tasks "
            "count them for a report)."
        )
        return
    samples, outside, weight, weight_outside = frame[columns].sum().to_numpy(float)
    limit = ""
    if grid is not None and "n_uv" in grid:
        u_limit, v_limit = uv_grid_limit(
            grid["cell_size"], grid["n_uv"], grid["support"]
        )
        limit = (
            f" (|u| < {u_limit / 1e3:.6g}, |v| < {v_limit / 1e3:.6g} kilo "
            "wavelengths at this cell)"
        )
    if not outside:
        document.text(
            f"Every one of the {int(samples)} samples lies on the uv grid{limit}."
        )
        return
    text = (
        f"{int(outside)} of {int(samples)} samples ({outside / samples:.3%}), "
        f"{weight_outside / weight:.3%} of the imaging weight, lie beyond the uv "
        f"grid{limit} and were left out of the image and the point spread "
        "function: the beam is broader than the data's."
    )
    uv_max = (
        frame["uv_grid_uv_max"].max() if "uv_grid_uv_max" in frame.columns else None
    )
    if uv_max and grid is not None and "n_uv" in grid:
        # The cell at which the farthest sample is gridded (same grid size).
        keep = largest_cell(uv_max, grid["n_uv"], grid["support"])
        text += (
            f" The samples reach {uv_max / 1e3:.6g} kilo wavelengths: a cell of at "
            f'most {keep * _ARCSEC:.4g}" keeps them all.'
        )
    document.note(text)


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


def _add_restoring_beam(
    document,
    image_store,
    output_image_format,
    available,
    restoring_beam,
    planes_without_fit=None,
):
    import pandas as pd

    from astroviper.distributed_applications.reports.report_plots import (
        plot_restoring_beam_axes,
    )
    from astroviper.processing_functions.image_analysis.common_beam import (
        correcting_covariance,
        growth_factor,
    )

    document.subsection("Restoring beam")
    restored_beam = _open_beam_fit_params(
        image_store, output_image_format, available, "beam_fit_params_sky_restored"
    )
    if restored_beam is None:
        document.note(
            "No restoring beam: "
            + (
                "no restored FITS image has a header beam (it needs restore=True "
                "and a restoring_beam)."
                if output_image_format == "fits"
                else "beam_fit_params_sky_restored was not written (it needs "
                "restore=True)."
            )
        )
        return
    # A target is in every plane, but a plane of a skipped task holds none.
    planes = np.asarray(restored_beam.values, dtype=np.float64).reshape(-1, 3)
    planes = planes[
        np.isfinite(planes).all(axis=1) & (planes[:, 0] > 0.0) & (planes[:, 1] > 0.0)
    ]
    if not len(planes):
        document.note(
            "No restoring beam: beam_fit_params_sky_restored holds no beam (no "
            "task wrote it, or no plane has a PSF fit)."
        )
        return
    if restoring_beam is None:
        document.note(
            "No restoring beam: every plane was restored with the PSF fit of its "
            "first Stokes plane, as beam_fit_params_sky_restored records."
        )
        return
    target = planes[0]
    arcsec = 180.0 / np.pi * 3600.0
    document.text(
        f'Every plane was restored to the beam {target[0] * arcsec:.4g}" x '
        f'{target[1] * arcsec:.4g}", position angle {np.degrees(target[2]):.1f} deg.'
    )
    psf_beam = _open_beam_fit_params(
        image_store,
        output_image_format,
        available,
        "beam_fit_params_point_spread_function",
        planes_without_fit,
    )
    if psf_beam is None:
        document.note(
            "The beam fit of the point spread function was not kept "
            "(beam_fit_params_point_spread_function)"
            + (
                ", or no FITS file carries it: FITS output holds it in the BEAMS "
                "tables of the point spread function, residual, model and "
                "deconvolved images, found with the list of the kept variables."
                if output_image_format == "fits"
                else "."
            )
        )
        return
    # The restore applies the beam of the first polarization to every plane.
    psf_beam = psf_beam.isel(time=0, polarization=0).transpose(
        "frequency", "beam_params_label"
    )
    beams = np.asarray(psf_beam.values, dtype=np.float64)
    frequency = psf_beam["frequency"].values
    _, _, state = correcting_covariance(beams, target)
    no_fit = state == "no fit"
    not_contained = state == "not contained"
    if len(frequency) > MAX_CHANNELS_IN_TABLES:  # else the table of the clean beams
        document.figure(
            plot_restoring_beam_axes(
                frequency,
                beams,
                target,
                not_contained,
                subtitle="Fits of the first Stokes plane, whose beam is used for all "
                "planes",
            ),
            "beams_of_the_channels",
        )
    if not no_fit.all():
        ratios = target[:2] / beams[~no_fit, :2]
        document.text(
            "The restoring beam's axes are "
            f"{ratios[:, 0].min():.4f} to {ratios[:, 0].max():.4f} times the "
            "major axes and "
            f"{ratios[:, 1].min():.4f} to {ratios[:, 1].max():.4f} times the "
            "minor axes of the PSF fits."
        )
    uncorrected = no_fit | not_contained
    if not uncorrected.any():
        document.text("The restoring beam contains the PSF beam of every channel.")
        return
    growth = np.full(len(beams), np.nan)
    growth[not_contained] = growth_factor(beams[not_contained], target)
    document.table(
        pd.DataFrame(
            {
                "frequency (GHz)": frequency[uncorrected] / 1e9,
                "PSF beam": np.where(no_fit[uncorrected], "no fit", "not contained"),
                "growth factor": growth[uncorrected],
            },
            index=pd.Index(np.flatnonzero(uncorrected), name="channel"),
        ),
        caption="The channels whose residual was left unconvolved and "
        "unscaled: without a PSF fit, or with a PSF beam the restoring beam "
        "does not contain; the restoring beam would have to grow by the growth "
        "factor to contain it.",
        float_format="{:.10g}",
    )


def _moment_input(image_store, output_image_format, key):
    """``(input_image_store, image_data_group_in_name, image_data_group_in_role)``
    of ``moments`` for the image variable ``key``."""
    if output_image_format == "fits":
        return os.path.join(image_store, key.upper() + ".fits"), "base", "sky"
    from astroviper.utils.io.image_store import imaging_data_variable_data_group_roles

    group, role = imaging_data_variable_data_group_roles[key]
    return image_store, group, role


def _add_moment_maximum(
    document, image_store, output_image_format, available, files_directory, thread_info
):
    import xarray as xr

    from astroviper.distributed_applications.image_analysis.moments import moments
    from astroviper.distributed_applications.reports.report_plots import (
        plot_stokes_images,
    )

    document.subsection("Maximum over frequency")
    variables = list(_MOMENT_MAXIMUM_VARIABLES)
    if "sky_restored_primary_beam_corrected" not in available and (
        "sky_restored" in available
    ):
        variables[-1] = ("sky_restored", "restored image")
    for key, description in variables:
        if key not in available:
            document.note(
                f"No {description}: {key} was not written"
                + (
                    " (it needs restore=True and restoration_output='primary_beam_corrected' or 'both')."
                    if key == "sky_restored_primary_beam_corrected"
                    else "."
                )
            )
            continue
        input_image_store, group, role = _moment_input(
            image_store, output_image_format, key
        )
        # A store name ending in .img.zarr is the store written.
        moments_image_store = os.path.join(
            files_directory, f"moment_maximum_{key}.img.zarr"
        )
        moments(
            input_image_store=input_image_store,
            moments_image_store=moments_image_store,
            moments=["maximum"],
            moment_axis="frequency",
            image_data_group_in_name=group,
            image_data_group_in_role=role,
            thread_info=thread_info,
            overwrite=True,
        )
        maximum = (
            xr.open_zarr(moments_image_store)["SKY_MOMENT_MAXIMUM"]
            .isel(time=0, frequency=0)
            .load()
        )
        document.figure(
            plot_stokes_images(
                maximum,
                f"{description[0].upper()}{description[1:]}: largest value over "
                "the channels",
                unit="Jy/pixel" if key == "sky_model" else "Jy/beam",
                quantity="Flux" if key == "sky_model" else "Brightness",
                stretch="asinh" if key == "sky_model" else "linear",
            ),
            f"maximum_of_the_{key.removeprefix('sky_')}",
            caption=f"The map is kept in {moments_image_store}.",
        )


def _add_known_sky(
    document,
    image_store,
    output_image_format,
    available,
    known_sky_image,
    fft_backend,
    processing_function_threads,
    planes_without_fit=None,
    with_beam_models=False,
):
    """The run's images against the known sky, the largest over the channels
    per Stokes plane of both: the known sky through the primary beam (as given
    without one) convolved with the restoring beam of the channel, the absolute
    difference of the restored image from it (the apparent restored image, or
    model * beam + residual when it was not kept), and ``|F|``, ``F = (model -
    known sky through the primary beam) * beam / peak`` with ``peak`` the
    largest ``|known sky through the primary beam * beam|`` of the channel.
    Channels without a restoring beam are left out. The convolutions run on
    ``fft_backend`` with ``processing_function_threads`` threads. A run
    ``with_beam_models`` convolves Q and U relative to the axis ``m`` of the
    image, so the known sky and the model are convolved in the same way."""
    import pandas as pd
    import xarray as xr

    from astroviper.distributed_applications.reports.report_plots import (
        plot_stokes_images,
    )
    from astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north import (
        turn_linear_polarization,
    )
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        clean_beam_grid,
        clean_beam_kernel_ft,
        convolve_with_clean_beam,
    )
    from astroviper.processing_functions.visibility_prediction.image_point_sources import (
        image_reference_direction,
    )

    missing = [key for key in ("sky_model", "sky_residual") if key not in available]
    if missing:
        document.note(
            f"No comparison with the known sky: {' and '.join(missing)} not written."
        )
        return
    known = xr.open_zarr(known_sky_image)["SKY"]
    model = _open_variable(image_store, output_image_format, "sky_model")["SKY_MODEL"]
    residual_xds = _open_variable(image_store, output_image_format, "sky_residual")
    residual = residual_xds["SKY_RESIDUAL"]
    restored = (
        _open_variable(image_store, output_image_format, "sky_restored")["SKY_RESTORED"]
        if "sky_restored" in available
        else None
    )
    primary_beam = (
        _open_variable(image_store, output_image_format, "primary_beam")["PRIMARY_BEAM"]
        if "primary_beam" in available
        else None
    )
    n_l, n_m = residual.sizes["l"], residual.sizes["m"]
    if (known.sizes["l"], known.sizes["m"]) != (n_l, n_m):
        document.note(
            f"No comparison with the known sky: {known_sky_image} has "
            f"{known.sizes['l']} x {known.sizes['m']} pixels, the image "
            f"{n_l} x {n_m}."
        )
        return
    image_labels = [str(label) for label in residual["polarization"].values]
    known_labels = [str(label) for label in known["polarization"].values]
    labels = [label for label in image_labels if label in known_labels]
    if not labels:
        document.note(
            f"No comparison with the known sky: it has the Stokes planes "
            f"{known_labels}, the image {image_labels}."
        )
        return
    frequencies = np.asarray(residual["frequency"].values, dtype=np.float64)
    known_frequencies = np.asarray(known["frequency"].values, dtype=np.float64)
    dtype = residual.dtype
    delta = abs(float(residual["l"].values[1] - residual["l"].values[0]))
    shape = (len(labels), n_l, n_m)
    known_max = np.full(shape, -np.inf, dtype)
    error_max = np.zeros(shape, dtype)
    f_max = np.zeros(shape, dtype)
    restored_peak = np.full(len(labels), -np.inf)
    without_beam = []
    turn_q_and_u = None
    if with_beam_models and {"Q", "U"} <= set(labels):
        turn_q_and_u = functools.partial(
            turn_linear_polarization,
            stokes=labels,
            l=residual["l"].values,
            m=residual["m"].values,
            reference_direction=image_reference_direction(residual_xds)[0],
            processing_function_threads=processing_function_threads,
        )
    for channel, frequency in enumerate(frequencies):
        beam = _beam_of_channel(
            image_store, output_image_format, available, channel, planes_without_fit
        )
        if beam is None:
            without_beam.append(channel)
            continue
        kernel_ft = clean_beam_kernel_ft(
            beam,
            *clean_beam_grid(beam, (n_l, n_m), delta),
            delta,
            dtype,
            processing_function_threads,
            fft_backend,
        )
        if known.sizes["frequency"] == len(frequencies):
            known_channel = channel
        else:
            known_channel = int(np.argmin(np.abs(known_frequencies - frequency)))
        through = np.ones((n_l, n_m), dtype)
        if primary_beam is not None:
            through = primary_beam.isel(
                time=0, frequency=channel, polarization=0
            ).values.astype(dtype)
        known_beam = (
            known.isel(time=0, frequency=known_channel)
            .sel(polarization=labels)
            .values.astype(dtype)
            * through
        )
        model_beam = (
            model.isel(time=0, frequency=channel)
            .sel(polarization=labels)
            .values.astype(dtype)
        )
        for sky in (known_beam, model_beam):
            if turn_q_and_u is not None:
                turn_q_and_u([sky], to_north=False)
            for index, plane in enumerate(sky):
                sky[index] = convolve_with_clean_beam(
                    plane, kernel_ft, processing_function_threads, fft_backend
                )
            if turn_q_and_u is not None:
                turn_q_and_u([sky])
        for index, label in enumerate(labels):
            plane = {
                "time": 0,
                "frequency": channel,
                "polarization": image_labels.index(label),
            }
            known_conv, model_conv = known_beam[index], model_beam[index]
            restored_plane = (
                restored.isel(plane).values.astype(dtype)
                if restored is not None
                else model_conv + residual.isel(plane).values.astype(dtype)
            )
            np.maximum(known_max[index], known_conv, out=known_max[index])
            np.maximum(
                error_max[index],
                np.abs(restored_plane - known_conv),
                out=error_max[index],
            )
            restored_peak[index] = max(
                restored_peak[index], float(restored_plane.max())
            )
        peak = float(np.abs(known_beam).max())
        if peak > 0:
            np.maximum(f_max, np.abs(model_beam - known_beam) / peak, out=f_max)
    if without_beam:
        document.note(
            f"Channels {without_beam} have no restoring beam: the comparison with "
            "the known sky leaves them out."
        )
    if len(without_beam) == len(frequencies):
        return
    coords = {
        "polarization": labels,
        "l": residual["l"].values,
        "m": residual["m"].values,
    }

    def planes(values):
        return xr.DataArray(values, dims=("polarization", "l", "m"), coords=coords)

    through_text = (
        "through the primary beam"
        if primary_beam is not None
        else "as given (no primary beam was written)"
    )
    restored_text = (
        "the restored image"
        if restored is not None
        else "the model convolved with the restoring beam plus the residual"
    )
    document.figure(
        plot_stokes_images(
            planes(known_max),
            "True sky with the restoring beam: largest value over the channels",
        ),
        "true_sky_with_the_beam",
        caption=f"The largest value over the channels of the known sky "
        f"({known_sky_image}) {through_text}, convolved with the restoring beam of "
        "each channel: the restored image of a perfect deconvolution.",
    )
    document.figure(
        plot_stokes_images(
            planes(error_max),
            "Largest difference from the true sky over the channels",
            quantity="Difference",
        ),
        "difference_from_the_true_sky",
        caption=f"The largest absolute difference over the channels of "
        f"{restored_text} from the known sky {through_text} convolved with the "
        "restoring beam.",
    )
    document.figure(
        plot_stokes_images(
            planes(f_max),
            "Error of the model: largest value over the channels",
            quantity="Part of the peak",
            unit="",
        ),
        "error_of_the_model",
        caption="The largest |F| over the channels, F = (model - known sky) * "
        "restoring beam / peak, with the known sky " + through_text + " and peak "
        "the largest |known sky * restoring beam| of the channel: the error of the "
        "model alone, as a fraction of the peak.",
    )
    document.table(
        pd.DataFrame(
            {
                "peak of known sky * beam (Jy/beam)": known_max.reshape(
                    len(labels), -1
                ).max(axis=1),
                "peak of restored (Jy/beam)": restored_peak,
                "largest |restored - known sky * beam| (Jy/beam)": error_max.reshape(
                    len(labels), -1
                ).max(axis=1),
                "largest |F|": f_max.reshape(len(labels), -1).max(axis=1),
            },
            index=pd.Index(labels, name="Stokes"),
        ),
        caption="The run's images against the known sky, over every channel with "
        "a restoring beam and every pixel.",
        float_format="{:.6g}",
    )


def _plane(image_store, output_image_format, key, channel, planes_without_fit=None):
    """The Stokes I plane ``[n_l, n_m]`` (lazy) of the image variable ``key``
    at ``channel``, or None without Stokes I."""
    data = _open_variable(image_store, output_image_format, key, planes_without_fit)[
        key.upper()
    ]
    if "I" not in [str(label) for label in data["polarization"].values]:
        return None
    return (
        data.isel(time=0, frequency=channel).sel(polarization="I").transpose("l", "m")
    )


def _beam_of_channel(
    image_store, output_image_format, available, channel, planes_without_fit=None
):
    """``(major, minor, position angle)`` in radians of the restoring beam of
    ``channel`` (the PSF fit without one), or None."""
    for key in (
        "beam_fit_params_sky_restored",
        "beam_fit_params_point_spread_function",
    ):
        beams = _open_beam_fit_params(
            image_store, output_image_format, available, key, planes_without_fit
        )
        if beams is None:
            continue
        beam = np.asarray(
            beams.isel(time=0, frequency=channel, polarization=0).values,
            dtype=np.float64,
        ).ravel()
        if beam.size == 3 and np.all(np.isfinite(beam)) and np.all(beam[:2] > 0):
            return beam
    return None


def _add_sources(
    document, image_store, output_image_format, available, planes_without_fit=None
):
    """The brightest local maxima of the restored image of the centre channel
    (Stokes I; the model without a restored image), with their values in the
    restored images, the model and the residual, and zooms on them."""
    import pandas as pd
    from scipy.ndimage import maximum_filter

    from astroviper.distributed_applications.reports.figure_style import place_text
    from astroviper.distributed_applications.reports.report_plots import plot_sources

    document.subsection("Sources")
    candidates = (
        ("sky_restored", "restored"),
        ("sky_restored_primary_beam_corrected", "primary beam corrected"),
        ("sky_model", "model"),
    )
    found = [entry for entry in candidates if entry[0] in available]
    if not found:
        document.note("No restored image or model was written to find sources in.")
        return
    key, description = found[0]
    data = _open_variable(image_store, output_image_format, key, planes_without_fit)[
        key.upper()
    ]
    channel = data.sizes["frequency"] // 2
    plane = _plane(image_store, output_image_format, key, channel, planes_without_fit)
    if plane is None:
        document.note(f"The {description} image has no Stokes I plane.")
        return
    l_axis = np.asarray(plane["l"].values, dtype=np.float64)
    m_axis = np.asarray(plane["m"].values, dtype=np.float64)
    cell = abs(float(l_axis[1] - l_axis[0])) if l_axis.size > 1 else 1.0
    beam = _beam_of_channel(
        image_store, output_image_format, available, channel, planes_without_fit
    )
    beam_pixels = 2.0 if beam is None else max(2.0, beam[0] / cell)
    values = np.asarray(plane.values, dtype=np.float64)
    values = np.where(np.isfinite(values), values, -np.inf)
    peak = values.max()
    if not np.isfinite(peak) or peak <= 0:
        document.note(f"The {description} image has no positive pixel.")
        return
    radius = int(np.ceil(beam_pixels))
    is_peak = (
        values == maximum_filter(values, size=2 * radius + 1, mode="nearest")
    ) & (values >= SOURCE_FRACTION * peak)
    places = np.argwhere(is_peak)
    places = places[np.argsort(-values[tuple(places.T)], kind="stable")][:MAX_SOURCES]
    values = None
    half = max(ZOOM_MIN_HALF_PIXELS, int(np.ceil(ZOOM_HALF_WIDTH_BEAMS * beam_pixels)))
    window = 2 * radius  # the pixels on either side summed and searched
    columns = {
        variable: label
        for variable, label in (
            ("sky_restored", "restored (Jy/beam)"),
            ("sky_restored_primary_beam_corrected", "primary beam corrected (Jy/beam)"),
            ("sky_model", f"model flux within +-{window} pixels (Jy)"),
            (
                "sky_residual",
                f"residual max |value| within +-{window} pixels (Jy/beam)",
            ),
        )
        if variable in available
    }
    zoomed = [
        variable
        for variable in (
            "sky_restored_primary_beam_corrected"
            if "sky_restored_primary_beam_corrected" in available
            else "sky_restored",
            "sky_model",
            "sky_residual",
        )
        if variable in available
    ]
    table = [
        {
            "l offset (arcsec)": l_axis[i] * _ARCSEC,
            "m offset (arcsec)": m_axis[j] * _ARCSEC,
            "pixel (l, m)": f"({i}, {j})",
        }
        for i, j in places
    ]
    panels = [{} for _ in places]
    # One plane in memory at a time.
    for variable in dict.fromkeys([*columns, *zoomed]):
        plane = _plane(
            image_store, output_image_format, variable, channel, planes_without_fit
        )
        if plane is None:
            continue
        values = np.asarray(plane.values, dtype=np.float64)
        for number, (i, j) in enumerate(places):
            if variable in columns:
                near = values[
                    max(0, i - window) : i + window + 1,
                    max(0, j - window) : j + window + 1,
                ]
                table[number][columns[variable]] = (
                    float(np.nansum(near))
                    if variable == "sky_model"
                    else float(np.nanmax(np.abs(near)))
                    if variable == "sky_residual"
                    else float(values[i, j])
                )
            if variable in zoomed:
                cut_l = slice(max(0, i - half), i + half + 1)
                cut_m = slice(max(0, j - half), j + half + 1)
                panels[number][variable] = _zoom_panel(
                    variable, values[cut_l, cut_m].copy()
                )
        values = None
    sources = [
        {
            "title": f"Source {number}, {place_text(l_axis[i], m_axis[j])}",
            "l": l_axis[max(0, i - half) : i + half + 1],
            "m": m_axis[max(0, j - half) : j + half + 1],
            "centre": (l_axis[i], m_axis[j]),
            "panels": [row[variable] for variable in zoomed if variable in row],
        }
        for number, ((i, j), row) in enumerate(zip(places, panels, strict=True), 1)
    ]
    frame = pd.DataFrame(table, index=pd.RangeIndex(1, len(table) + 1, name="source"))
    frequency = float(data["frequency"].values[channel])
    document.table(
        frame,
        caption=f"The brightest local maxima (at most {MAX_SOURCES}) of the "
        f"{description} image (Stokes I, channel {channel}, "
        f"{frequency / 1e9:.6g} GHz) of at least "
        f"{SOURCE_FRACTION:.0%} of its peak, at least a beam apart; offsets from "
        "the phase centre (direction cosines), and the values of the other "
        "images at the source or near it.",
        float_format="{:.6g}",
    )
    for start in range(0, len(sources), SOURCES_PER_FIGURE):
        shown = sources[start : start + SOURCES_PER_FIGURE]
        document.figure(
            plot_sources(
                shown,
                "The brightest sources",
                f"Stokes I, channel {channel} ({frequency / 1e9:.6g} GHz)",
                beam=beam,
            ),
            f"sources_from_{start + 1}",
        )


def _zoom_panel(variable, plane, mask=None):
    """The panel of :func:`~astroviper.distributed_applications.reports.report_plots.plot_sources`
    with a cut-out of an image variable, and the edge of the clean mask on it."""
    title, quantity, unit, stretch, signed = _ZOOM_PANELS[variable]
    return {
        "plane": plane,
        "title": title,
        "quantity": quantity,
        "unit": unit,
        "stretch": stretch,
        "signed": signed,
        "contours": [] if mask is None else [(mask, (0.5,), "-")],
    }


def _clean_mask_plane(
    image_store, output_image_format, available, parameters, channel, shape
):
    """The clean mask of ``channel`` as a bool plane ``[n_l, n_m]``: the run's
    ``clean_mask`` file, else its kept ``MASK`` (first Stokes plane); with
    where it came from. ``(None, None)`` without one."""
    from astroviper.distributed_applications.imaging.driver_steps import (
        load_clean_mask,
    )

    clean_mask = (parameters or {}).get("clean_mask")
    if clean_mask is not None:
        return load_clean_mask(clean_mask, shape), f"clean_mask {clean_mask}"
    if "mask" in available:
        data = _open_variable(image_store, output_image_format, "mask")["MASK"]
        plane = data.isel(time=0, frequency=channel, polarization=0).transpose("l", "m")
        return np.asarray(plane.values) > 0.5, "the MASK the run kept"
    return None, None


def _add_mask(
    document,
    image_store,
    output_image_format,
    available,
    parameters,
    planes_without_fit=None,
):
    """The clean mask over the restored image of the centre channel (Stokes
    I), its pixel count, the final peak residual inside and outside it, and
    zooms on its regions."""
    from scipy.ndimage import find_objects, label

    from astroviper.distributed_applications.reports.figure_style import (
        count_text,
        place_text,
    )
    from astroviper.distributed_applications.reports.report_plots import (
        plot_mask,
        plot_sources,
    )

    document.subsection("Clean mask")
    shown = next(
        (
            key
            for key in (
                "sky_restored_primary_beam_corrected",
                "sky_restored",
                "sky_residual",
            )
            if key in available
        ),
        None,
    )
    if shown is None:
        document.note("No restored image or residual was written to draw the mask on.")
        return
    data = _open_variable(image_store, output_image_format, shown, planes_without_fit)[
        shown.upper()
    ]
    channel = data.sizes["frequency"] // 2
    plane = _plane(image_store, output_image_format, shown, channel, planes_without_fit)
    if plane is None:
        document.note(f"{shown} has no Stokes I plane.")
        return
    mask, source = _clean_mask_plane(
        image_store, output_image_format, available, parameters, channel, plane.shape
    )
    if mask is None:
        document.note(
            "No clean mask: the deconvolver searched, and the statistics' masked "
            "values are taken, where the primary beam is at or above primary_beam_limit."
        )
        return
    l_axis = np.asarray(plane["l"].values, dtype=np.float64)
    m_axis = np.asarray(plane["m"].values, dtype=np.float64)
    image = np.asarray(plane.values, dtype=np.float64)
    where = f"Stokes I, channel {channel} ({data['frequency'].values[channel] / 1e9:.6g} GHz)"
    regions, n_regions = label(mask)
    document.figure(
        plot_mask(
            image,
            mask,
            l_axis,
            m_axis,
            "The clean mask over the "
            + ("residual" if shown == "sky_residual" else "restored image"),
            f"{where}, {count_text(int(mask.sum()), 'pixels')} in "
            f"{count_text(n_regions, 'regions')}",
        ),
        "clean_mask",
        caption=f"The mask is {source}, the image is {shown}.",
    )
    residual = (
        _plane(
            image_store,
            output_image_format,
            "sky_residual",
            channel,
            planes_without_fit,
        )
        if "sky_residual" in available
        else None
    )
    if residual is not None:
        values = np.abs(np.asarray(residual.values, dtype=np.float64))
        inside = np.nanmax(np.where(mask, values, np.nan)) if mask.any() else np.nan
        outside = np.nanmax(np.where(mask, np.nan, values)) if (~mask).any() else np.nan
        document.text(
            f"The final residual (channel {channel}, Stokes I): |peak| {inside:.4g} "
            f"Jy/beam inside the mask, {outside:.4g} Jy/beam outside it."
        )
        values = None
    # Zooms on the largest regions of the mask.
    slices = find_objects(regions)
    sizes = np.bincount(regions.ravel())[1:]
    order = np.argsort(-sizes, kind="stable")[:MAX_SOURCES]
    zoomed = list(
        dict.fromkeys(
            key for key in (shown, "sky_model", "sky_residual") if key in available
        )
    )
    pad = ZOOM_MIN_HALF_PIXELS
    boxes = []
    for index in order:
        box_l, box_m = slices[index]
        boxes.append(
            (
                slice(max(0, box_l.start - pad), box_l.stop + pad),
                slice(max(0, box_m.start - pad), box_m.stop + pad),
            )
        )
    rows = [[] for _ in boxes]
    for key in zoomed:
        cut = (
            plane
            if key == shown
            else _plane(
                image_store, output_image_format, key, channel, planes_without_fit
            )
        )
        if cut is None:
            continue
        values = np.asarray(cut.values, dtype=np.float64)
        for number, (box_l, box_m) in enumerate(boxes):
            rows[number].append(
                _zoom_panel(key, values[box_l, box_m].copy(), mask[box_l, box_m])
            )
        values = None
    sources = []
    for number, ((box_l, box_m), panels) in enumerate(zip(boxes, rows, strict=True), 1):
        centre = (float(l_axis[box_l].mean()), float(m_axis[box_m].mean()))
        sources.append(
            {
                "title": f"Region {number}, {place_text(*centre)}",
                "l": l_axis[box_l],
                "m": m_axis[box_m],
                "centre": centre,
                "panels": panels,
            }
        )
    for start in range(0, len(sources), SOURCES_PER_FIGURE):
        document.figure(
            plot_sources(
                sources[start : start + SOURCES_PER_FIGURE],
                "The largest regions of the clean mask",
                where,
                "Line: edge of the mask.",
            ),
            f"mask_regions_from_{start + 1}",
        )


def _beam_areas(image_store, output_image_format, available, planes_without_fit=None):
    """``{image variable: [n_frequency] pixels per beam}`` of the images in
    Jy/beam: the restored images' restoring beam, the residual's PSF fit
    (of the first Stokes plane); a channel without a beam is NaN."""
    areas = {}
    for keys, beam_key in (
        (
            ("sky_restored", "sky_restored_primary_beam_corrected"),
            "beam_fit_params_sky_restored",
        ),
        (("sky_residual",), "beam_fit_params_point_spread_function"),
    ):
        beams = _open_beam_fit_params(
            image_store, output_image_format, available, beam_key, planes_without_fit
        )
        variable = next((key for key in keys if key in available), None)
        if beams is None or variable is None:
            continue
        plane = _open_variable(image_store, output_image_format, variable)[
            variable.upper()
        ]
        cell = abs(
            float(plane["l"].values[1] - plane["l"].values[0])
            * float(plane["m"].values[1] - plane["m"].values[0])
        )
        beams = np.asarray(
            beams.isel(time=0, polarization=0)
            .transpose("frequency", "beam_params_label")
            .values,
            dtype=np.float64,
        )
        area = np.pi / (4.0 * np.log(2.0)) * beams[:, 0] * beams[:, 1] / cell
        area[~(area > 0)] = np.nan
        for key in keys:
            areas[key] = area
    return areas


# The statistics of the figures. Those left out repeat them: the value farthest from 0 is
# the maximum or the minimum, the mean is the sum divided by the number of the pixels, and
# the standard deviation follows from the rms and the mean.
_DRAWN_STATISTICS = ("max", "min", "rms", "mad_sigma", "median", "sum")

# The image statistics drawn, in this order: (image variable key, description).
_IMAGE_STATISTICS_VARIABLES = (
    ("sky_residual", "residual"),
    ("sky_model", "model"),
    ("sky_restored", "restored image"),
    ("sky_restored_primary_beam_corrected", "primary beam corrected restored image"),
)


def _statistics_table(statistics, area=None, model=False):
    """Every statistic of every plane (columns: channel and Stokes plane), the
    sum also as a flux in Jy."""
    import pandas as pd

    planes = statistics.isel(time=0).transpose("frequency", "polarization")
    stokes = [str(label) for label in planes["polarization"].values]
    columns = [
        f"channel {channel}, {label}"
        for channel in range(planes.sizes["frequency"])
        for label in stokes
    ]
    rows = {}
    for name in planes.data_vars:
        values = np.asarray(planes[name].values, dtype=np.float64).ravel()
        rows[str(name)] = values
        if str(name) in ("sum", "sum_masked"):
            if model:
                rows[f"{name}: total cleaned flux (Jy)"] = values
            elif area is not None:
                flux = values / np.repeat(
                    np.asarray(area, dtype=np.float64), len(stokes)
                )
                rows[f"{name} / beam area: flux (Jy)"] = flux
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns).rename_axis(
        "statistic"
    )


def _add_image_statistics(document, return_dict, beam_areas=None):
    from astroviper.distributed_applications.reports.report_plots import (
        plot_image_statistics,
    )

    document.subsection("Image statistics")
    image_statistics = return_dict.get("image_statistics") or {}
    beam_areas = beam_areas or {}
    descriptions = dict(_IMAGE_STATISTICS_VARIABLES)
    keys = [key for key, _ in _IMAGE_STATISTICS_VARIABLES if key in image_statistics]
    keys += [key for key in image_statistics if key not in descriptions]
    if not keys:
        document.note(
            "No image statistics of the residual, the model or the restored images "
            "were recorded."
        )
    for key in keys:
        description = descriptions.get(key, key)
        statistics = image_statistics[key]
        model = key == "sky_model"
        area = beam_areas.get(key)
        mask_source = statistics.attrs.get("mask_source")
        n_planes = statistics.sizes.get("frequency", 1) * statistics.sizes.get(
            "polarization", 1
        )
        caption = (
            f"Every per-plane statistic of the {description} over (l, m), per "
            "channel and Stokes plane, over the image and inside the mask "
            f"(_masked; the mask: {mask_source}), from the image statistics of the "
            "run (time 0)"
            + (
                "; the sum of the model is the total cleaned flux (Jy)."
                if model
                else "; the flux is the sum over the pixels divided by the pixels a "
                "beam covers ("
                + ("the PSF fit" if key == "sky_residual" else "the restoring beam")
                + ")."
                if area is not None
                else "."
            )
        )
        if n_planes <= MAX_STATISTICS_TABLE_PLANES:
            document.table(
                _statistics_table(statistics, area, model),
                caption=caption,
                float_format="{:.6g}",
            )
            continue
        figure = plot_image_statistics(
            return_dict,
            image_variable=key,
            statistics=_DRAWN_STATISTICS,
            unit="Jy/pixel" if model else "Jy/beam",
            beam_area_pixels=area,
        )
        if figure is None:
            document.note(f"The statistics of {key} are all NaN.")
            continue
        document.figure(
            figure,
            f"statistics_of_the_{key.removeprefix('sky_')}",
            caption=f"The mask of the statistics: {mask_source}.",
        )


def _threshold(parameters, shape):
    """The run's threshold ``[n_frequency, n_stokes]`` from its
    ``cycle_control_params`` (a number, one per Stokes plane or one per
    plane), or None."""
    controls = (parameters or {}).get("cycle_control_params") or {}
    try:
        return np.broadcast_to(
            np.asarray(controls["threshold"], dtype=np.float64), shape
        ).copy()
    except (KeyError, TypeError, ValueError):
        return None


def _record(return_dict):
    """The deconvolution record of time 0, one row per plane, or None."""
    from astroviper.processing_functions.imaging.utils import imaging_dict_to_dataframe

    deconvolution = return_dict.get("deconvolution")
    if not deconvolution:
        return None
    record = imaging_dict_to_dataframe(deconvolution)
    record = record[record["time_index"] == 0]
    return None if record.empty else record.sort_values(["chan", "pol"])


def _list(value):
    """A per-cycle field of the record as a float array (empty for none)."""
    if not isinstance(value, (list, tuple, np.ndarray)):
        return np.array([], dtype=np.float64)
    return np.asarray(
        [np.nan if entry is None else entry for entry in value], dtype=np.float64
    )


def _spread(record, limit):
    """At most ``limit`` rows of ``record``, every Stokes plane of the
    channels taken evenly from first to last."""
    channels = np.unique(record["chan"])
    n_stokes = max(1, record["pol"].nunique())
    keep = max(1, limit // n_stokes)
    if len(channels) > keep:
        channels = channels[
            np.unique(np.linspace(0, len(channels) - 1, keep).round().astype(int))
        ]
    return record[record["chan"].isin(channels)]


def _plane_threshold(threshold, row, stokes):
    """The run's threshold of the plane of a record row, or None."""
    try:
        return float(threshold[int(row["chan"]), stokes.index(str(row["stokes"]))])
    except (TypeError, IndexError, ValueError):
        return None


# Of a run with beam models: the end of the captions of the record of the cycles.
_AXES_OF_THE_RECORD = (
    " Q and U of the record refer to the axis m of the image, those of the images "
    "and of the statistics to north at the pixel."
)


def _add_convergence(document, record, threshold, stokes, axes=""):
    """The peak residual, the thresholds, the iterations and the model flux of
    every imaging cycle of the deconvolved planes. ``axes`` ends the caption."""
    from astroviper.distributed_applications.reports.report_plots import (
        plot_cycle_convergence,
    )

    spread = len(_spread(record, MAX_CONVERGENCE_PLANES)) < len(record)
    record = _spread(record, MAX_CONVERGENCE_PLANES)
    planes, idle = [], []
    for _, row in record.iterrows():
        start = _list(row.get("start_peakres"))
        channel = f"channel {int(row['chan'])}"
        if not start.size or not row.get("iter_total"):
            idle.append(f"Stokes {row['stokes']}, {channel}")
            continue
        iterations = _list(row.get("iter_done"))[: start.size]
        planes.append(
            {
                "stokes": str(row["stokes"]),
                "channel": channel,
                "peak": np.append(np.abs(start), abs(float(row["peakres_final"]))),
                "cycle_threshold": _list(row.get("threshold_per_cycle"))[: start.size],
                "threshold": _plane_threshold(threshold, row, stokes),
                "iterations": iterations,
                "model_flux": _list(row.get("model_flux"))[: start.size],
            }
        )
    if planes:
        document.figure(
            plot_cycle_convergence(
                planes,
                "The imaging cycles",
                "Channels spread over the cube"
                if spread
                else planes[0]["channel"].capitalize()
                if len({plane["channel"] for plane in planes}) == 1
                else None,
            ),
            "imaging_cycles",
            caption=axes.strip() or None,
        )
    if idle:
        document.note(
            "Not deconvolved (no iteration): "
            + ", ".join(idle[:8])
            + (" and others" if len(idle) > 8 else "")
            + "."
        )


# The statistics of the first residual (the dirty image) and of the final one:
# (column, record field, index of its cycle: 0 the first, -1 the last).
_FIRST_RESIDUAL_COLUMNS = (
    ("dirty peak", "start_peakres", 0),
    ("dirty max in mask", "start_max_in_mask", 0),
    ("dirty min in mask", "start_min_in_mask", 0),
    ("dirty RMS in mask", "start_rms_in_mask", 0),
    ("dirty RMS outside mask", "start_rms_outside_mask", 0),
    ("final peak", "peakres", -1),
    ("final RMS in mask", "rms_in_mask", -1),
    ("final RMS outside mask", "rms_outside_mask", -1),
)


def _add_first_residual(document, record, axes=""):
    """The statistics of the first residual (the dirty image) next to those
    of the final residual, plane by plane. ``axes`` ends the caption."""
    import pandas as pd

    record = _spread(record, MAX_FIRST_RESIDUAL_PLANES)
    rows = {}
    for _, row in record.iterrows():
        values = {}
        for column, field, cycle in _FIRST_RESIDUAL_COLUMNS:
            series = _list(row.get(field))
            values[column] = series[cycle] if series.size else np.nan
        rows[(int(row["chan"]), str(row["stokes"]))] = values
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=["channel", "Stokes"])
    document.table(
        frame,
        caption="The first residual, which is the dirty image (the imager keeps no "
        "dirty image; a run with max_iter=0 writes it as its residual), against "
        "the final residual (Jy/beam; the mask is the clean mask, the primary "
        "beam mask without one)"
        + (
            f"; at most {MAX_FIRST_RESIDUAL_PLANES} planes, of channels spread over "
            "the cube"
            if record["chan"].nunique() > 1
            else ""
        )
        + "."
        + axes,
        float_format="{:.6g}",
    )


def _last(value):
    """The last entry of a per-cycle field of the record (NaN without one)."""
    values = _list(value)
    return float(values[-1]) if values.size else np.nan


def _last_abs(value):
    return abs(_last(value))


def _stop_text(description, code, descriptions):
    """The meaning of a stop code: the record's description, else the table's."""
    if isinstance(description, str) and description:
        return description
    try:
        return descriptions.get(int(code), "")
    except (TypeError, ValueError):
        return ""


def _add_record(document, return_dict, record, axes=""):
    """The deconvolution record (``return_dict["deconvolution"]``): a row per
    plane (at most :data:`MAX_RECORD_TABLE_PLANES`, else the worst and the
    median plane of every Stokes plane) and the planes as
    :func:`~astroviper.processing_functions.imaging.utils.print_imaging_dict`
    prints them (all of at most :data:`MAX_RECORD_PRINTED_PLANES`, else the
    worst and the median). ``axes`` ends the caption of the table."""
    import pandas as pd

    from astroviper.processing_functions.imaging.utils import format_imaging_dict
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_STOP_DESCRIPTIONS,
    )

    rows = []
    for _, row in record.iterrows():
        masksum = _list(row.get("masksum"))
        code = row.get("stop_code_imaging")
        rows.append(
            {
                "channel": int(row["chan"]),
                "Stokes": str(row["stokes"]),
                "pol": int(row["pol"]),
                "imaging cycles": row.get("n_cycles"),
                "iterations": row.get("iter_total"),
                "|peak| at the start, in the mask": abs(
                    float(row.get("peakres_start", np.nan))
                ),
                "|peak| final, in the mask": abs(
                    float(row.get("peakres_final", np.nan))
                ),
                "|peak| final, whole image": _last_abs(row.get("peakres_nomask")),
                "mask pixels": masksum[0] if masksum.size else np.nan,
                "model flux (Jy)": _last(row.get("model_flux")),
                "positive (Jy)": _last(row.get("model_flux_positive")),
                "negative (Jy)": _last(row.get("model_flux_negative")),
                "stop code": code,
                "why": _stop_text(
                    row.get("stop_description"), code, IMAGING_STOP_DESCRIPTIONS
                ),
            }
        )
    table = pd.DataFrame(rows)
    selected = table
    if len(table) > MAX_RECORD_PRINTED_PLANES:
        # The worst (largest final peak) and the median plane of every Stokes.
        picks = []
        for _, planes in table.groupby("Stokes", sort=False):
            ordered = planes.sort_values("|peak| final, in the mask", kind="stable")
            picks += [ordered.index[-1], ordered.index[len(ordered) // 2]]
        selected = table.loc[list(dict.fromkeys(picks))]
    shown = table if len(table) <= MAX_RECORD_TABLE_PLANES else selected
    document.table(
        shown.drop(columns="pol").set_index(["channel", "Stokes"]),
        caption="The deconvolution record (return_dict['deconvolution']), a row per "
        "plane"
        + (
            f": the worst (largest final peak) and the median of the {len(table)} "
            "planes of every Stokes plane"
            if shown is selected and len(table) > MAX_RECORD_PRINTED_PLANES
            else ""
        )
        + ": imaging cycles, iterations, the absolute peak residual inside the "
        "mask at the start of the first model update and at the end, and of the "
        "whole final residual (peakres_nomask: outside the mask too), the pixels "
        "of the mask, the final model flux with its positive and negative parts, "
        "and the stop code with its meaning." + axes,
        float_format="{:.6g}",
    )
    keys = set(zip(selected["pol"], selected["channel"], strict=True))
    data = return_dict["deconvolution"]
    planes = {
        key: fields
        for key, fields in data.items()
        if getattr(key, "time", 0) == 0
        and (int(getattr(key, "pol", -1)), int(getattr(key, "chan", -1))) in keys
    }
    document.preformatted(format_imaging_dict(planes))
    document._caption(
        "The record of "
        + (
            "every plane"
            if len(table) <= MAX_RECORD_PRINTED_PLANES
            else "the worst and the median plane of every Stokes plane"
        )
        + ", as print_imaging_dict prints it: the parameters and, per imaging "
        "cycle, the history."
    )


# The per-model-update fields of the record in the Asp table: (field, column).
_ASP_FIELDS = (
    ("n_point_components", "point"),
    ("n_scale_components", "scale"),
    ("n_residual_components", "residual-shaped"),
    ("n_significance_components", "significance"),
    ("n_hogbom_runs", "Hogbom runs"),
    ("n_switch_point_scales", "switches to points"),
    ("n_switch_fused", "fused switches"),
    ("n_switch_no_change", "no-change switches"),
    ("iter_done", "iterations"),
    ("model_flux", "model flux (Jy)"),
    ("model_flux_positive", "positive (Jy)"),
    ("model_flux_negative", "negative (Jy)"),
)


def _add_asp(document, parameters, record):
    """The Asp options of the run and, per model update of the deconvolved
    planes (all of at most :data:`MAX_RECORD_PRINTED_PLANES`, else the worst
    and the median of every Stokes plane), the components of every kind, the
    switches, the iterations and the model flux with its positive and
    negative parts."""
    import pandas as pd

    document.subsection("Asp")
    controls = (parameters or {}).get("cycle_control_params") or {}
    options = {key: value for key, value in controls.items() if key.startswith("asp_")}
    if options:
        from astroviper.distributed_applications.reports.report import parameter_text

        document.table(
            pd.DataFrame(
                {"value": [parameter_text(value) for value in options.values()]},
                index=pd.Index(list(options), name="Asp option"),
            ),
            caption="The Asp options the call set (cycle_control_params); the others "
            "take the deconvolver's defaults (asp_largest_scale -1: Asp's own "
            "largest scale).",
        )
    else:
        document.note("The call set no Asp option: every one takes its default.")
    if len(record) > MAX_RECORD_PRINTED_PLANES:
        picks = []
        for _, planes in record.groupby("stokes", sort=False):
            ordered = planes.assign(
                final=planes["peakres_final"].map(lambda value: abs(float(value)))
            ).sort_values("final", kind="stable")
            picks += [ordered.index[-1], ordered.index[len(ordered) // 2]]
        record = record.loc[list(dict.fromkeys(picks))]
    rows = {}
    for _, row in record.iterrows():
        n_updates = _list(row.get("start_peakres")).size
        if not n_updates:
            continue
        for update in range(n_updates):
            values = {}
            for field, column in _ASP_FIELDS:
                series = _list(row.get(field))
                values[column] = series[update] if update < series.size else np.nan
            rows[(int(row["chan"]), str(row["stokes"]), update + 1)] = values
    if not rows:
        document.note("No plane was deconvolved: no Asp components.")
        return
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index = pd.MultiIndex.from_tuples(
        frame.index, names=["channel", "Stokes", "model update"]
    )
    document.table(
        frame,
        caption="Per model update: the components Asp subtracted of every kind, its "
        "switches, the iterations and the model flux after it with its positive and "
        "negative parts. The record keeps the counts of the scales, not their sizes: "
        "the scale of every component is recorded with record_iteration_history.",
        float_format="{:.6g}",
    )
    scales = [
        np.asarray(entry, dtype=np.float64).ravel()
        for value in record.get("iteration_component_scale", [])
        if isinstance(value, list)
        for entry in value
        if entry is not None
    ]
    if scales:
        values, counts = np.unique(np.concatenate(scales), return_counts=True)
        document.text(
            "The scales of the components (pixels: count): "
            + ", ".join(
                f"{value:g}: {count}"
                for value, count in zip(values, counts, strict=True)
            )
            + "."
        )


def _deconvolution_table(per_channel):
    """What :func:`~astroviper.distributed_applications.reports.report_plots.plot_deconvolution_summary`
    draws, as a table with a row for each plane."""
    import pandas as pd

    from astroviper.distributed_applications.reports.figure_style import (
        brightness_unit,
    )

    stokes = list(per_channel["stokes"])
    shape = (len(per_channel["frequency"]), len(stokes))
    codes = np.asarray(per_channel["imaging_stop_code"], np.float64).ravel()
    cycles = np.repeat(np.asarray(per_channel["imaging_cycles"], np.float64), shape[1])
    columns = {
        "why it ended": [
            _IMAGING_STOP_TEXTS.get(code, "not recorded")
            for code in np.nan_to_num(codes, nan=-1).astype(int)
        ],
        "imaging cycles of the channel": pd.array(cycles, dtype="Int64"),
        "iterations": pd.array(
            np.asarray(per_channel["iterations"], np.float64).ravel(), dtype="Int64"
        ),
    }
    for name, key in (
        ("largest residual, first", "peakres_start"),
        ("largest residual, last", "peakres_final"),
        ("threshold", "threshold"),
        ("rms of the residual", "residual_rms"),
    ):
        values = np.asarray(per_channel[key], np.float64)
        values = np.abs(np.broadcast_to(values, shape)).ravel()
        if np.isfinite(values).any():
            factor, unit = brightness_unit(np.nanmax(values))
            columns[f"{name} ({unit})"] = values * factor
    planes = [(channel, label) for channel in range(shape[0]) for label in stokes]
    return pd.DataFrame(
        columns, index=pd.MultiIndex.from_tuples(planes, names=["channel", "Stokes"])
    )


def _add_deconvolution(document, return_dict, parameters=None):
    from astroviper.distributed_applications.reports.report_plots import (
        plot_deconvolution_summary,
    )
    from astroviper.processing_functions.imaging.utils import (
        deconvolution_per_channel,
    )

    document.subsection("Deconvolution")
    if (return_dict.get("image_statistics") or {}).get("sky_residual") is None:
        document.note("No image statistics of the residual were recorded.")
        return
    per_channel = deconvolution_per_channel(return_dict)
    if per_channel is None:
        document.note(
            "No deconvolution (max_iter=0 or max_cycles=0): no stop codes, "
            "iterations or imaging cycles; the RMS of the residual (the dirty "
            "image) is in the image statistics."
        )
        return
    stokes = list(per_channel["stokes"])
    threshold = _threshold(parameters, (len(per_channel["frequency"]), len(stokes)))
    if threshold is not None and not np.any(np.isfinite(per_channel["threshold"])):
        # The record holds the threshold of each model update only.
        per_channel = {**per_channel, "threshold": threshold}
    with_beam_models = return_dict.get("measurement_equation") is not None
    axes = _AXES_OF_THE_RECORD if with_beam_models and "Q" in stokes else ""
    if len(per_channel["frequency"]) <= MAX_CHANNELS_IN_TABLES:
        document.table(
            _deconvolution_table(per_channel),
            caption="The deconvolution of each plane. The largest residual is that inside "
            "of the mask, at the start of the first model update and at the end."
            + axes,
        )
    else:
        document.figure(
            plot_deconvolution_summary(
                **per_channel,
                imaging_stop_descriptions=_IMAGING_STOP_TEXTS,
                model_update_stop_descriptions=_MODEL_UPDATE_STOP_TEXTS,
            ),
            "deconvolution_of_the_channels",
            caption="A model update that did not run is not counted." + axes,
        )
    if not any(
        "model_update_stop_code" in fields
        for fields in return_dict["deconvolution"].values()
    ):
        document.note("The deconvolver recorded no model update stop codes.")
    if not np.any(np.isfinite(per_channel["entropy"])):
        document.note(
            "The final residual entropy is not a number for every plane: it is "
            "worked out only for a residual whose peak is at most entropy_max_snr "
            "times its RMS (and only for a run made with a report)."
        )
    record = _record(return_dict)
    if record is not None:
        _guarded(
            document,
            "The imaging cycles figure",
            _add_convergence,
            record,
            threshold,
            stokes,
            axes,
        )
        _guarded(
            document, "The first residual table", _add_first_residual, record, axes
        )
        _guarded(
            document,
            "The deconvolution record",
            _add_record,
            return_dict,
            record,
            axes,
        )
        if "n_residual_components" in record:
            _guarded(document, "The Asp section", _add_asp, parameters, record)
