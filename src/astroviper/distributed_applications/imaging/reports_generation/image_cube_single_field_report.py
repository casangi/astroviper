"""Report of an :func:`~astroviper.distributed_applications.imaging.image_cube_single_field.image_cube_single_field` run."""

from __future__ import annotations

import os

import numpy as np

# The maximum over frequency of these image variables is drawn, in this order:
# (image variable key, description). The apparent restored image takes the
# place of the primary beam corrected one when only it was kept.
_MOMENT_MAXIMUM_VARIABLES = (
    ("sky_residual", "residual"),
    ("sky_model", "model"),
    ("sky_primary_beam_corrected_restored", "primary beam corrected restored image"),
)

# The step labels of the node task timing that the direct Fourier transform
# (gridder="direct_fourier_transform") times under the gridder's keys:
# {timing key: label}.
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
MAX_RECORD_PRINTED_PLANES = 8
MAX_RECORD_TABLE_PLANES = 64

_ARCSEC = 180.0 / np.pi * 3600.0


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
):
    """Make the report of an ``image_cube_single_field`` run.

    The run section gives the parameters of the call
    (:func:`~astroviper.distributed_applications.reports.report.add_parameters_section`, with the image
    grid, the imaging transform, the w term and the uv grid worked out from
    them) and the kernels that ran
    (:func:`~astroviper.distributed_applications.reports.report.add_kernels_section`). The processing
    section is the one of every distributed application
    (:func:`~astroviper.distributed_applications.reports.report.add_processing_section`), its node task
    timing and phase times grouped by the phases of the imaging node task
    (``IMAGING_TIMING_PHASES``, its gridding steps named as the direct
    Fourier transform's for ``gridder="direct_fourier_transform"``). The
    results section holds the cross sections of the point spread function
    (Stokes I, centre channel) along the major axis, the minor axis and the
    diagonal between them with the fitted Gaussian, the pixels across its
    beam and the samples beyond the uv grid, which the gridders leave out;
    the restoring beam of a run with ``restoring_beam``, the axes of the PSF
    fit of every channel against it, the ratios of its axes to them and the
    channels without a compatible PSF fit; the maximum
    over frequency (the ``"maximum"`` moment of
    :func:`~astroviper.distributed_applications.image_analysis.moments.moments`)
    of the residual, the model and the primary beam corrected restored image
    (the apparent one when only it was kept) per Stokes plane, and with
    ``known_sky_image`` the known sky against the run's images; the sources
    ranked by peak SNR in the centre channel (Stokes I) with
    their values in the restored images, the model and the residual, and
    zooms on them; every per-plane statistic of the residual, the model and
    the restored images, their sums over the pixels as fluxes in Jy; per
    channel the cycle control stop codes, the occurrences of the model
    update stop codes, the iterations, the imaging cycles, the peak residual
    at the start of the first model update and at the end with the
    threshold, the final flat-noise residual entropy and RMS; the peak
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
        Jy/pixel on the image grid (one plane shared by all channels, or one
        per channel), such as the sky a simulation predicted its visibilities
        from. The maximum over frequency then also shows, for each common
        Stokes plane, the known sky convolved with each channel's restoring
        beam, the absolute difference of the flat-sky restored image from it,
        and ``|F|`` (see :func:`_add_known_sky`). These comparisons require
        the saved primary beam and use only pixels with PB > primary_beam_limit.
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
        "image_cube_single_field report",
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
        add_kernels_section(document, kernels, return_dict, kernel_selection)
        _guarded(document, "The input section", _add_input, parameters)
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
        cycle_control_params = (parameters or {}).get("cycle_control_params") or {}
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
                cycle_control_params,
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
            cycle_control_params,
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


def _add_input(document, parameters):
    """The input processing set: its summary, the data groups of its MSv4s,
    and the field and phase direction against the image's."""
    from astropy.coordinates import SkyCoord
    from xradio.measurement_set import open_processing_set

    from astroviper.distributed_applications.reports.report import add_tree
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
        phase_direction = (parameters.get("image_params") or {}).get("phase_direction")
        if phase_direction is not None:
            image = SkyCoord(
                *np.ravel(np.asarray(phase_direction, dtype=np.float64))[:2],
                unit="rad",
                frame=frame,
            )
            text += (
                f"; the image's phase direction (image_params) is "
                f"{image.to_string('hmsdms', precision=3)}, "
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
    parameters: ``{"dft": bool, "cell_size", "n_uv", "support"}`` (the last
    three for a gridded run with an image grid), or None without them."""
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
    grid = {"dft": kernel is None, "kernel": kernel}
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
    """The image grid, the imaging transform, the w term and the uv grid of
    the run, worked out from its parameters."""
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
        derived["imaging transform"] = (
            f"the {parameters.get('gridder')} gridder with the gridding kernel "
            + ", ".join(f"{key} {value}" for key, value in grid["kernel"].items())
        )
        derived["w term"] = "not corrected (the gridder takes no w term)"
        if "n_uv" in grid:
            u_limit, v_limit = uv_grid_limit(
                grid["cell_size"], grid["n_uv"], grid["support"]
            )
            derived["uv grid"] = (
                f"{grid['n_uv'][0]} x {grid['n_uv'][1]} cells (fft_padding "
                f"{image_params.get('fft_padding', 1.2)}); the samples within "
                f"|u| < {u_limit / 1e3:.6g} and |v| < {v_limit / 1e3:.6g} kilo "
                "wavelengths are gridded"
            )
    return derived


def _node_task_timing_phases(grid):
    """The phase layout of the node task timing: the imaging node task's,
    with the steps of the direct Fourier transform named as such."""
    from astroviper.processing_functions.imaging.utils import IMAGING_TIMING_PHASES

    if grid is None or not grid["dft"]:
        return IMAGING_TIMING_PHASES
    return [
        (
            title,
            total_key,
            [(_DFT_STEP_LABELS.get(key, label), key) for label, key in steps],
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
        plot_point_spread_function_cross_sections,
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
    arcsec = 180.0 / np.pi * 3600.0
    document.figure(
        plot_point_spread_function_cross_sections(
            psf.values,
            beam,
            cell_size,
            title=(
                f"Stokes I, channel {channel} ({frequency / 1e9:.6g} GHz): beam "
                f'{beam[0] * arcsec:.4g}" x {beam[1] * arcsec:.4g}", position '
                f"angle {np.degrees(beam[2]):.1f} deg"
            ),
        ),
        caption="The point spread function through its peak (solid) and the "
        "fitted Gaussian (dashed) along the major axis, the minor axis and the "
        "diagonal between them.",
    )
    cell = np.sqrt(abs(cell_size[0] * cell_size[1]))
    document.text(
        f"The beam spans {beam[0] / cell:.3g} x {beam[1] / cell:.3g} pixels (the "
        f'FWHM of its axes over the cell of {cell * arcsec:.4g}").'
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
        keep = min(
            (n // 2 - grid["support"] // 2 - 0.5) / (n * uv_max) for n in grid["n_uv"]
        )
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
        f'{target[1] * arcsec:.4g}", position angle {np.degrees(target[2]):.1f} deg,'
        " if it contained usable data."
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
    document.figure(
        plot_restoring_beam_axes(frequency, beams, target, not_contained),
        caption="The major and the minor axis of the PSF fit of every channel "
        "(of the first Stokes plane, whose beam the restore applies to all of "
        "them) and of the restoring beam (dashed); crosses mark the channels "
        "whose PSF beam the restoring beam does not contain.",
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
        caption="Channels with a missing or incompatible PSF fit. The growth "
        "factor gives the increase in restoring beam axes needed to contain "
        "the measured PSF beam.",
        float_format="{:.10g}",
    )


def _moment_input(image_store, output_image_format, key):
    """``(input_image_store, image_data_group_in_name, image_data_group_in_role)``
    of ``moments`` for the image variable ``key``."""
    if output_image_format == "fits":
        return os.path.join(image_store, key.upper() + ".fits"), "base", "sky"
    import zarr

    from astroviper.utils.io.image_store import (
        imaging_data_variables_and_dims_double_precision,
    )

    variable = imaging_data_variables_and_dims_double_precision[key]["name"]
    groups = zarr.open_group(image_store, mode="r").attrs.get("data_groups", {})
    for group, roles in groups.items():
        if roles.get("sky") == variable:
            return image_store, group, "sky"
    raise ValueError(f"No image data group registers {variable} as its sky")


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
    if "sky_primary_beam_corrected_restored" not in available and (
        "sky_restored" in available
    ):
        variables[-1] = ("sky_restored", "restored image")
    for key, description in variables:
        if key not in available:
            document.note(
                f"No {description}: {key} was not written"
                + (
                    " (it needs restore=True and restoration_output='primary_beam_corrected' or 'both')."
                    if key == "sky_primary_beam_corrected_restored"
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
            plot_stokes_images(maximum, title=f"Maximum over frequency: {description}"),
            caption=f"The largest value of the {description} over the channels "
            f"of every pixel ({moments_image_store}).",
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
    cycle_control_params=None,
):
    """Compare the reported flat-sky cube with the known sky.

    Convolve the known sky with the channel's restoring beam. Compare it with
    the corrected restored image, or with the convolved model plus the reported
    residual if the corrected restored image was not kept. Report the largest
    finite errors over channels, and the convolved model error normalized by
    the known sky's absolute convolved peak across common Stokes planes in
    that channel. Apply the primary-beam cutoff after convolution to both
    the errors and the peak. Channels without a restoring beam are left out.
    """
    import pandas as pd
    import xarray as xr

    from astroviper.distributed_applications.reports.report_plots import (
        plot_stokes_images,
    )
    from astroviper.processing_functions.image_analysis.make_mask import (
        DEFAULT_PRIMARY_BEAM_LIMIT,
        primary_beam_support,
    )
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        clean_beam_kernel_ft,
        convolve_with_clean_beam,
    )

    missing = [
        key
        for key in ("sky_model", "sky_residual", "primary_beam")
        if key not in available
    ]
    if missing:
        document.note(
            f"No comparison with the known sky: {' and '.join(missing)} not written."
        )
        return
    limit = (cycle_control_params or {}).get(
        "primary_beam_limit", DEFAULT_PRIMARY_BEAM_LIMIT
    )
    primary_beam = _open_variable(image_store, output_image_format, "primary_beam")[
        "PRIMARY_BEAM"
    ]
    known = xr.open_zarr(known_sky_image)["SKY"]
    model = _open_variable(image_store, output_image_format, "sky_model")["SKY_MODEL"]
    residual = _open_variable(image_store, output_image_format, "sky_residual")[
        "SKY_RESIDUAL"
    ]
    corrected_key = "sky_primary_beam_corrected_restored"
    restored = (
        _open_variable(image_store, output_image_format, corrected_key)[
            corrected_key.upper()
        ]
        if corrected_key in available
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
    known_max = np.full(shape, np.nan, dtype)
    error_max = np.full(shape, np.nan, dtype)
    f_max = np.full(shape, np.nan, dtype)
    restored_peak = np.full(len(labels), np.nan)
    without_beam = []
    for channel, frequency in enumerate(frequencies):
        beam = _beam_of_channel(
            image_store, output_image_format, available, channel, planes_without_fit
        )
        if beam is None:
            without_beam.append(channel)
            continue
        kernel_ft = clean_beam_kernel_ft(
            beam, n_l, n_m, delta, dtype, processing_function_threads, fft_backend
        )
        if known.sizes["frequency"] == len(frequencies):
            known_channel = channel
        else:
            known_channel = int(np.argmin(np.abs(known_frequencies - frequency)))
        peak = 0.0
        model_error = []
        for index, label in enumerate(labels):
            sky = (
                known.isel(time=0, frequency=known_channel)
                .sel(polarization=label)
                .values.astype(dtype)
            )
            plane = {
                "time": 0,
                "frequency": channel,
                "polarization": image_labels.index(label),
            }
            known_conv = convolve_with_clean_beam(
                sky, kernel_ft, processing_function_threads, fft_backend
            )
            model_conv = convolve_with_clean_beam(
                model.isel(plane).values.astype(dtype),
                kernel_ft,
                processing_function_threads,
                fft_backend,
            )
            restored_plane = (
                restored.isel(plane).values.astype(dtype)
                if restored is not None
                else model_conv + residual.isel(plane).values.astype(dtype)
            )
            support = primary_beam_support(primary_beam.isel(plane).values, limit)
            known_conv[~(support & np.isfinite(known_conv))] = np.nan
            np.fmax(known_max[index], known_conv, out=known_max[index])
            finite = support & np.isfinite(restored_plane)
            np.fmax(
                error_max[index],
                np.abs(restored_plane - known_conv),
                out=error_max[index],
                where=finite,
            )
            if finite.any():
                restored_peak[index] = np.fmax(
                    restored_peak[index], restored_plane[finite].max()
                )
            peak = max(peak, np.fmax.reduce(np.abs(known_conv), axis=None, initial=0.0))
            model_error.append(
                np.where(np.isfinite(model_conv), model_conv - known_conv, np.nan)
            )
        if peak > 0:
            for index, error in enumerate(model_error):
                np.fmax(f_max[index], np.abs(error) / peak, out=f_max[index])
    if without_beam:
        document.note(
            f"Channels {without_beam} have no restoring beam: the comparison with "
            "the known sky leaves them out."
        )
    if len(without_beam) == len(frequencies):
        return
    if not np.isfinite(known_max).any():
        document.note(f"No finite known-sky reference inside PB > {limit:g}.")
        return
    coords = {
        "polarization": labels,
        "l": residual["l"].values,
        "m": residual["m"].values,
    }

    def planes(values):
        return xr.DataArray(values, dims=("polarization", "l", "m"), coords=coords)

    restored_text = (
        "the flat-sky restored image"
        if restored is not None
        else "the model convolved with the restoring beam plus the residual"
    )
    document.figure(
        plot_stokes_images(
            planes(known_max),
            title="Maximum over frequency: known sky * restoring beam",
            colorbar_label="Jy/beam",
        ),
        caption=f"The largest value over the channels of the known sky "
        f"({known_sky_image}) in the flat-sky convention, convolved with the restoring beam of "
        "each channel: the restored image of a perfect deconvolution. "
        f"Only pixels inside PB > {limit:g} are shown.",
    )
    document.figure(
        plot_stokes_images(
            planes(error_max),
            title="Maximum over frequency: |restored - known sky * restoring beam|",
            colorbar_label="Jy/beam",
        ),
        caption=f"The largest absolute difference over the channels of "
        f"{restored_text} from the known sky convolved with the "
        f"restoring beam, inside PB > {limit:g}.",
    )
    document.figure(
        plot_stokes_images(
            planes(f_max), title="Maximum over frequency: |F|", colorbar_label="|F|"
        ),
        caption="The largest |F| over the channels, F = (model - known sky) * "
        "restoring beam / peak, with the flat-sky model and peak "
        "the largest |known sky * restoring beam| across common Stokes planes in that "
        f"channel. Both the error and the reference peak use PB > {limit:g}.",
    )
    document.table(
        pd.DataFrame(
            {
                "peak of known sky * beam (Jy/beam)": np.fmax.reduce(
                    known_max.reshape(len(labels), -1), axis=1
                ),
                "peak of restored (Jy/beam)": restored_peak,
                "largest |restored - known sky * beam| (Jy/beam)": np.fmax.reduce(
                    error_max.reshape(len(labels), -1), axis=1
                ),
                "largest |F|": np.fmax.reduce(f_max.reshape(len(labels), -1), axis=1),
            },
            index=pd.Index(labels, name="Stokes"),
        ),
        caption="The run's images against the known sky, over every channel with "
        f"a restoring beam, inside PB > {limit:g}.",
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


def _source_search_plane(
    image_store,
    output_image_format,
    available,
    key,
    channel,
    plane,
    cycle_control_params,
):
    """Return beam-masked apparent peaks and the matching Stokes I residual RMS."""
    from astroviper.processing_functions.image_analysis.flat_noise_image import (
        flat_noise_image,
    )
    from astroviper.processing_functions.image_analysis.make_mask import (
        DEFAULT_PRIMARY_BEAM_LIMIT,
        primary_beam_support,
    )

    pb = None
    if "primary_beam" in available:
        pb = _plane(image_store, output_image_format, "primary_beam", channel)
    if pb is None:
        values = np.asarray(plane.values)
        return (
            np.where(np.isfinite(values), values, -np.inf),
            np.nan,
            " (primary beam unavailable)",
        )
    pb = np.asarray(pb.values)
    limit = (cycle_control_params or {}).get(
        "primary_beam_limit", DEFAULT_PRIMARY_BEAM_LIMIT
    )
    support = primary_beam_support(pb, limit)
    # FITS images may lack sky_convention. The public product names identify
    # the apparent restored image and the PB-corrected restored image/model.
    convention = "flat_noise" if key == "sky_restored" else "flat_sky"
    signal = flat_noise_image(
        plane.values,
        pb,
        sky_attrs={"sky_convention": plane.attrs.get("sky_convention", convention)},
    )
    values = np.where(support & np.isfinite(signal), signal, -np.inf)
    del signal
    rms = np.nan
    if key != "sky_model" and "sky_residual" in available:
        residual = _plane(image_store, output_image_format, "sky_residual", channel)
        if residual is not None:
            # Untagged legacy Zarr residuals used the flat-noise convention.
            convention = "flat_sky" if output_image_format == "fits" else "flat_noise"
            noise = flat_noise_image(
                residual.values,
                pb,
                sky_attrs={
                    "sky_convention": residual.attrs.get("sky_convention", convention)
                },
            )
            samples = noise[support & np.isfinite(noise)]
            if samples.size:
                rms = np.sqrt(np.mean(np.square(samples, dtype=np.float64)))
    return values, rms, f" inside PB > {limit:g}"


def _add_sources(
    document,
    image_store,
    output_image_format,
    available,
    planes_without_fit=None,
    cycle_control_params=None,
):
    """The highest-SNR local maxima of the restored image of the centre channel
    (Stokes I; the model without a restored image), with their values in the
    restored images, the model and the residual, and zooms on them."""
    import pandas as pd
    from scipy.ndimage import maximum_filter

    from astroviper.distributed_applications.reports.report_plots import (
        plot_image_zooms,
    )

    document.subsection("Sources")
    candidates = (
        ("sky_restored", "apparent restored"),
        ("sky_primary_beam_corrected_restored", "primary beam corrected"),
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
    values, rms, region = _source_search_plane(
        image_store,
        output_image_format,
        available,
        key,
        channel,
        plane,
        cycle_control_params,
    )
    # The RMS is common to the flat-noise plane, so sorting its peaks is
    # exactly the SNR order. A model in Jy/pixel has no restored peak SNR.
    has_snr = np.isfinite(rms) and rms > 0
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
    snrs = values[tuple(places.T)] / rms if has_snr else None
    values = None
    half = max(ZOOM_MIN_HALF_PIXELS, int(np.ceil(ZOOM_HALF_WIDTH_BEAMS * beam_pixels)))
    window = 2 * radius  # the pixels on either side summed and searched
    columns = {
        variable: label
        for variable, label in (
            ("sky_restored", "restored (Jy/beam)"),
            ("sky_primary_beam_corrected_restored", "primary beam corrected (Jy/beam)"),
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
            "sky_primary_beam_corrected_restored"
            if "sky_primary_beam_corrected_restored" in available
            else "sky_restored",
            "sky_model",
            "sky_residual",
        )
        if variable in available
    ]
    names = {
        "sky_restored": "restored",
        "sky_primary_beam_corrected_restored": "restored, PB corrected",
        "sky_model": "model (asinh)",
        "sky_residual": "residual",
    }
    table = [
        {
            "l offset (arcsec)": l_axis[i] * _ARCSEC,
            "m offset (arcsec)": m_axis[j] * _ARCSEC,
            "pixel (l, m)": f"({i}, {j})",
        }
        for i, j in places
    ]
    if has_snr:
        for row, snr in zip(table, snrs, strict=True):
            row["peak SNR"] = float(snr)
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
                panels[number][variable] = {
                    "image": values[cut_l, cut_m].copy(),
                    "extent": [
                        l_axis[cut_l][0] * _ARCSEC,
                        l_axis[cut_l][-1] * _ARCSEC,
                        m_axis[cut_m][0] * _ARCSEC,
                        m_axis[cut_m][-1] * _ARCSEC,
                    ],
                    "title": f"{number + 1}: {names[variable]}",
                    "unit": "Jy/pixel" if variable == "sky_model" else "Jy/beam",
                    "beam": None
                    if beam is None or variable in ("sky_model", "sky_residual")
                    else (beam[0] * _ARCSEC, beam[1] * _ARCSEC, np.degrees(beam[2])),
                    "marker": (l_axis[i] * _ARCSEC, m_axis[j] * _ARCSEC),
                    "stretch": "asinh" if variable == "sky_model" else None,
                }
        values = None
    rows = [[row[variable] for variable in zoomed if variable in row] for row in panels]
    frame = pd.DataFrame(table, index=pd.RangeIndex(1, len(table) + 1, name="source"))
    frequency = float(data["frequency"].values[channel])
    ranking = (
        f"ranked by peak SNR using a flat-noise residual RMS of {rms:.6g} Jy/beam"
        if has_snr
        else "ranked by peak brightness (peak SNR unavailable)"
    )
    document.table(
        frame,
        caption=f"The {len(table)} local maxima{region}, {ranking} "
        f"(Stokes I, channel {channel}, {frequency / 1e9:.6g} GHz) of at least "
        f"{SOURCE_FRACTION:.0%} of its peak, at least a beam apart; offsets from "
        "the phase centre (direction cosines), and the values of the other "
        "images at the source or near it.",
        float_format="{:.6g}",
    )
    document.figure(
        plot_image_zooms(rows, title=f"The sources, channel {channel}, Stokes I"),
        caption="Zooms on the sources of the table (cross: the pixel of the "
        "maximum; ellipse: the restoring beam), "
        f"{2 * half + 1} pixels across.",
    )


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

    from astroviper.distributed_applications.reports.report_plots import (
        plot_image_zooms,
        plot_mask,
    )

    document.subsection("Clean mask")
    shown = next(
        (
            key
            for key in (
                "sky_primary_beam_corrected_restored",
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
            "values are taken, inside the primary beam above primary_beam_limit."
        )
        return
    l_axis = np.asarray(plane["l"].values, dtype=np.float64) * _ARCSEC
    m_axis = np.asarray(plane["m"].values, dtype=np.float64) * _ARCSEC
    extent = [l_axis[0], l_axis[-1], m_axis[0], m_axis[-1]]
    image = np.asarray(plane.values, dtype=np.float64)
    regions, n_regions = label(mask)
    document.figure(
        plot_mask(
            image,
            mask,
            extent,
            title=f"The clean mask ({int(mask.sum())} pixels, {n_regions} regions) on "
            f"{shown}, channel {channel}, Stokes I",
            colorbar_label="Jy/beam",
        ),
        caption=f"The clean mask ({source}): {int(mask.sum())} pixels in {n_regions} "
        f"regions (orange: its edge), over {shown}.",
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
                {
                    "image": values[box_l, box_m].copy(),
                    "extent": [
                        l_axis[box_l][0],
                        l_axis[box_l][-1],
                        m_axis[box_m][0],
                        m_axis[box_m][-1],
                    ],
                    "title": f"{number + 1}: "
                    + {
                        "sky_restored": "restored",
                        "sky_primary_beam_corrected_restored": "restored, PB corrected",
                        "sky_model": "model (asinh)",
                        "sky_residual": "residual",
                    }[key],
                    "unit": "Jy/pixel" if key == "sky_model" else "Jy/beam",
                    "contour": mask[box_l, box_m],
                    "stretch": "asinh" if key == "sky_model" else None,
                }
            )
        values = None
    document.figure(
        plot_image_zooms(
            rows, title=f"The regions of the clean mask, channel {channel}"
        ),
        caption=f"Zooms on the {len(boxes)} largest regions of the clean mask (orange: "
        f"its edge), {pad} pixels beyond each.",
    )


def _beam_areas(image_store, output_image_format, available, planes_without_fit=None):
    """Pixels per beam for each channel of the restored and residual products."""
    areas = {}
    residual_beam = (
        "beam_fit_params_sky_residual"
        if "beam_fit_params_sky_residual" in available
        else "beam_fit_params_point_spread_function"
    )
    for keys, beam_key in (
        (
            ("sky_restored", "sky_primary_beam_corrected_restored"),
            "beam_fit_params_sky_restored",
        ),
        (("sky_residual",), residual_beam),
    ):
        variable = next((key for key in keys if key in available), None)
        if variable is None:
            continue
        dataset = _open_variable(
            image_store, output_image_format, variable, planes_without_fit
        )
        if output_image_format == "fits":
            # Both header and per-channel beams belong to the FITS image itself.
            beams = dataset.get("BEAM_FIT_PARAMS_" + variable.upper())
        else:
            beams = dataset.get(beam_key.upper())
        if beams is None:
            continue
        plane = dataset[variable.upper()]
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


# The image statistics drawn, in this order: (image variable key, description).
_IMAGE_STATISTICS_VARIABLES = (
    ("sky_residual", "residual"),
    ("sky_model", "model"),
    ("sky_restored", "restored image"),
    ("sky_primary_beam_corrected_restored", "primary beam corrected restored image"),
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
        convention = statistics.attrs.get("sky_convention")
        if convention:
            description += f" ({convention.replace('_', '-')})"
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
            title=f"Image statistics of the {description}",
            unit="Jy/pixel" if model else "Jy/beam",
            beam_area_pixels=area,
        )
        if figure is None:
            document.note(f"The statistics of {key} are all NaN.")
            continue
        document.figure(
            figure,
            caption=caption.replace(
                "inside the mask (_masked;",
                "inside the mask (dashed, open markers;",
            ),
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


def _add_convergence(document, record, threshold, stokes):
    """The peak residual, the thresholds, the iterations and the model flux of
    every imaging cycle of the deconvolved planes."""
    from astroviper.distributed_applications.reports.report_plots import (
        plot_cycle_convergence,
    )

    spread = len(_spread(record, MAX_CONVERGENCE_PLANES)) < len(record)
    record = _spread(record, MAX_CONVERGENCE_PLANES)
    planes, idle = [], []
    for _, row in record.iterrows():
        start = _list(row.get("start_peakres"))
        label = f"Stokes {row['stokes']}, channel {int(row['chan'])}"
        if not start.size or not row.get("iter_total"):
            idle.append(label)
            continue
        iterations = _list(row.get("iter_done"))[: start.size]
        planes.append(
            {
                "label": label,
                "stokes": str(row["stokes"]),
                "peak": np.append(np.abs(start), abs(float(row["peakres_final"]))),
                "cycle_threshold": _list(row.get("threshold_per_cycle"))[: start.size],
                "threshold": _plane_threshold(threshold, row, stokes),
                "iterations": iterations,
                "model_flux": _list(row.get("model_flux"))[: start.size],
            }
        )
    if planes:
        document.figure(
            plot_cycle_convergence(planes, title="Imaging cycles"),
            caption="Every imaging cycle of the deconvolved planes"
            + (
                f" (at most {MAX_CONVERGENCE_PLANES}, of channels spread over the cube)"
                if spread
                else ""
            )
            + ": the absolute peak residual inside the mask at the start of each "
            "model update (cycle 0: the dirty image) and of the final residual, "
            "the threshold of each model update (dashed steps) and the run's "
            "threshold (dotted); the iterations of each model update and the model "
            "flux after it.",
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


def _add_first_residual(document, record):
    """The statistics of the first residual (the dirty image) next to those
    of the final residual, plane by plane."""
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
        + ".",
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


def _add_record(document, return_dict, record):
    """The deconvolution record (``return_dict["deconvolution"]``): a row per
    plane (at most :data:`MAX_RECORD_TABLE_PLANES`, else the worst and the
    median plane of every Stokes plane) and the planes as
    :func:`~astroviper.processing_functions.imaging.utils.print_imaging_dict`
    prints them (all of at most :data:`MAX_RECORD_PRINTED_PLANES`, else the
    worst and the median)."""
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
        "and the stop code with its meaning.",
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


def _add_deconvolution(document, return_dict, parameters=None):
    from astroviper.distributed_applications.reports.report_plots import (
        plot_deconvolution_summary,
    )
    from astroviper.processing_functions.imaging.utils import (
        deconvolution_per_channel,
    )
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_STOP_DESCRIPTIONS,
        MODEL_UPDATE_STOP_DESCRIPTIONS,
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
    document.figure(
        plot_deconvolution_summary(
            **per_channel,
            imaging_stop_descriptions=IMAGING_STOP_DESCRIPTIONS,
            model_update_stop_descriptions=MODEL_UPDATE_STOP_DESCRIPTIONS,
        ),
        caption="Per channel: the cycle control stop code of every Stokes plane, "
        "the number of model updates (over the Stokes planes) that ended with "
        "each model update stop code (a model update that did not run is not "
        "counted), the total iterations, the imaging cycles, the absolute peak "
        "residual inside the clean mask at the start of the first model update "
        "and of the final residual with the run's threshold (dashed; a peak of 0 "
        "is marked on the axis floor), and the entropy and RMS of the final "
        "flat-noise residual. Shaded: channels never deconvolved.",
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
        )
        _guarded(document, "The first residual table", _add_first_residual, record)
        _guarded(document, "The deconvolution record", _add_record, return_dict, record)
        if "n_residual_components" in record:
            _guarded(document, "The Asp section", _add_asp, parameters, record)
