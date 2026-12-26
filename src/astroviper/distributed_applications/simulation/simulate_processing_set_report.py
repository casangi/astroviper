"""Report of a :func:`~astroviper.distributed_applications.simulation.simulate_processing_set.simulate_processing_set` run."""

from __future__ import annotations

import os

import numpy as np
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.distributed_applications.reports.report import file_name

# The node task timing columns of the task stream.
SIMULATION_TASK_STREAM_COLUMNS = {
    "task": "T_simulate_task",
    "load": (),
    "write": "T_write",
}

# Pixels across the synthesized beam (wavelength over the longest baseline at
# the highest frequency) and pixels of the image of the point spread function,
# when the simulation has no sky_image_params.
PIXELS_PER_BEAM = 5.0
POINT_SPREAD_FUNCTION_IMAGE_SIZE = 256
# Largest side of the image of the sky components.
MAX_MODEL_IMAGE_SIZE = 2048
# Pixels of the images made for the sensitivity of every channel (natural
# weighting: the sensitivity does not depend on the grid).
SENSITIVITY_IMAGE_SIZE = 128
# At most this many uv samples (times x baselines) are read for the summary
# and the uv coverage; longer observations are read every k-th time.
MAX_UV_SAMPLES = 2_000_000
# The elevation and hour angle of the phase centre are worked out at most at
# this many times, spread over the observation.
MAX_GEOMETRY_TIMES = 1000
# The sky components table lists at most this many components.
MAX_COMPONENT_ROWS = 50
# A point source fills one pixel, which is hard to see in an image with at least
# this many pixels along its longer side: at most this many get a circle.
SMALL_IMAGE = 100
MAX_CIRCLES = 50
# The region with the sources has a figure of its own if it is a smaller part of the image
# than this. A pixel belongs to it from this part of the brightest pixel on.
MAX_PART_OF_REGION = 0.25
_FAINTEST_PIXEL = 1e-6

_ARCSEC = 180.0 / np.pi * 3600.0

_PARALLACTIC_ANGLE_TEXTS = {
    "antenna": "of each antenna, from the vertical there",
    "array": "one for all antennas, from the vertical at the reference position of the array",
}


def simulate_processing_set_report(
    return_dict,
    ps_store,
    report="html",
    sky_components=None,
    noise_params=None,
    sky_image_params=None,
    processing_function_threads=1,
    compute_backend="dask",
    mpi_cluster_setup=None,
    thread_info=None,
    fft_backend="scipy",
    *,
    kernels: str | dict | None = None,
    parameters=None,
    uvw_params=None,
    parameter_defaults=None,
    kernel_selection=None,
    figure_formats=("png",),
):
    """Make the report of a ``simulate_processing_set`` run.

    The run section gives the parameters of the call
    (:func:`~astroviper.distributed_applications.reports.report.add_parameters_section`, with the w
    term, the beam models, the direction frame, the array and the time and
    frequency setup worked out from them) and the kernels that ran
    (:func:`~astroviper.distributed_applications.reports.report.add_kernels_section`). The processing
    section is the one of every distributed application
    (:func:`~astroviper.distributed_applications.reports.report.add_processing_section`). The results
    section, worked out from the MSv4 written (``return_dict["ms_name"]``)
    and the sky components:

    - a summary of the array and the observation, with the shortest and
      longest baseline, the elevation and hour angle range of the phase
      centre, the w coordinates (largest and RMS, in metres and in
      wavelengths) and the shortest projected baseline against the dish
      diameter (shorter ones are shadowed on a real array; the simulator
      flags none);
    - the natural weighting point source sensitivity per channel and Stokes
      plane (``SENSITIVITY_NATURAL`` of
      :func:`~astroviper.distributed_applications.imaging.point_spread_function_cube_single_field.point_spread_function_cube_single_field`);
    - the antenna positions (east and north, and the height of every antenna);
    - the uv coverage at the centre frequency;
    - cross sections of the point spread function (natural weighting, Stokes
      I, centre channel) along the major axis, the minor axis and the diagonal
      between them, with the fitted Gaussian, the pixels across its beam and
      the samples beyond its uv grid (which the gridder leaves out, so that
      the beam is broader than the data's);
    - a table of the sky components (Stokes I flux at the centre channel,
      position and offset from the phase centre), the image of their sum at
      the centre channel, with one of the region that holds them if this is a
      small part of the image, and their total flux per channel, per Stokes
      plane (no imaging), all at the ``time_index`` of ``sky_image_params``.

    It ends with the time the report took.

    The point spread function is made on the grid of ``sky_image_params`` or,
    without them, on a grid of :data:`POINT_SPREAD_FUNCTION_IMAGE_SIZE` pixels
    with :data:`PIXELS_PER_BEAM` pixels across the synthesized beam of the
    longest baseline at the highest frequency.

    Parameters
    ----------
    return_dict : dict
        The return dict of ``simulate_processing_set``.
    ps_store : str
        The processing set it wrote into.
    report : str, optional
        ``"html"`` (default), ``"pdf"`` or ``"notebook"``.
    sky_components : list of dict, optional
        The sky components simulated (normalised or not); ``None`` leaves out
        the image and the spectrum of the components.
    noise_params : dict, optional
        The noise parameters of the simulation; ``None`` (no noise) leaves out
        the sensitivity, which is not a noise level for unit weights.
    sky_image_params : dict, optional
        The ``sky_image_params`` of the simulation: their ``image_size``,
        ``cell_size`` and ``phase_direction`` give the grid of the point spread
        function and of the image of the components, and their ``time_index`` the
        time of the components (default: the first).
    processing_function_threads : int, optional
        Passed to ``point_spread_function_cube_single_field``.
    compute_backend : str, optional
        Passed to ``point_spread_function_cube_single_field``.
    mpi_cluster_setup : dict, optional
        Passed to ``point_spread_function_cube_single_field``.
    thread_info : dict, optional
        Passed to ``point_spread_function_cube_single_field``.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        Passed to ``point_spread_function_cube_single_field``.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    parameters : dict, optional
        The arguments of the ``simulate_processing_set`` call; ``None``
        (default) leaves them out with a note.
    uvw_params : dict, optional
        The run's ``uvw_params`` with their defaults filled in; ``None``
        (default) takes those of ``parameters``.
    parameter_defaults : dict, optional
        ``{name: default}`` of ``simulate_processing_set``'s signature: the
        parameters at their defaults are listed apart.
    kernel_selection : dict, optional
        ``{kernel: implementation}`` that ``kernels`` selects
        (``astroviper._kernels.parse_kernels``); ``None`` leaves the selection
        table out.
    figure_formats : sequence of {"png", "pdf"}, optional
        The files that ``"html"`` and ``"pdf"`` write of each figure
        (:class:`~astroviper.distributed_applications.reports.report.Report`). Default
        ``("png",)``.

    Returns
    -------
    str or None
        The path of the report written (``<name>_report.html`` or ``.pdf``
        next to ``ps_store``); ``None`` for ``"notebook"``. The point spread
        function of the centre channel is kept in ``<name>_report_files``
        next to ``ps_store``.
    """
    import datetime

    from xradio.measurement_set import open_processing_set

    from astroviper.distributed_applications.reports.report import (
        Report,
        add_kernels_section,
        add_parameters_section,
        add_processing_section,
        add_report_time,
        report_files_directory,
        report_path,
    )
    from astroviper.distributed_applications.simulation.simulate_processing_set import (
        DISTRIBUTED_APPLICATION_TIMING_PHASES,
    )
    from astroviper.processing_functions.simulation.sky_components import (
        stokes_of_correlations,
    )
    from astroviper.utils.data_tree import release_data_tree

    path = report_path(ps_store, report)
    files_directory = report_files_directory(ps_store)
    ps_xdt = open_processing_set(ps_store)
    try:
        observation = _observation(ps_xdt, return_dict["ms_name"])
    finally:
        release_data_tree(ps_xdt)
    if uvw_params is None and parameters is not None:
        uvw_params = {
            "auto_correlations": False,
            "w_term": True,
            **(parameters.get("uvw_params") or {}),
        }
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    frequency = [f"{x(observation['frequency']) / 1e9:.6g}" for x in (np.min, np.max)]
    with Report(
        f"Simulated observation with {observation['telescope_name']}, "
        f"{' to '.join(dict.fromkeys(frequency))} GHz",
        report,
        path,
        subtitle=f"simulate_processing_set. Processing set {file_name(ps_store)}, report "
        f"made {stamp}.",
        figure_formats=figure_formats,
    ) as document:
        document.section("Run")
        add_parameters_section(
            document,
            parameters,
            defaults=parameter_defaults,
            derived=_derived_parameters(parameters, observation, uvw_params),
        )
        add_kernels_section(document, kernels, return_dict, kernel_selection)
        add_processing_section(
            document,
            return_dict,
            DISTRIBUTED_APPLICATION_TIMING_PHASES,
            task_columns=SIMULATION_TASK_STREAM_COLUMNS,
            task_name="(time, frequency) chunk",
        )
        document.section("Results")
        grid = _grid(observation, sky_image_params)
        # None without Stokes I
        stokes = stokes_of_correlations(observation["polarization"])
        _add_summary(document, observation, noise_params, uvw_params)
        _add_antenna_positions(document, observation)
        _add_uv_coverage(document, observation)
        if stokes is None:
            document.note(
                "The simulated correlations "
                f"{list(observation['polarization'])} cannot form Stokes I: no "
                "point spread function or sensitivity."
            )
        else:
            _add_point_spread_function(
                document,
                ps_store,
                observation,
                grid,
                stokes,
                noise_params,
                files_directory,
                processing_function_threads,
                compute_backend,
                mpi_cluster_setup,
                thread_info,
                fft_backend,
                kernels=kernels,
            )
        _add_sky_components(
            document,
            observation,
            grid,
            stokes or ["I"],
            sky_components,
            return_dict.get("sky_image_store"),
            (sky_image_params or {}).get("time_index", 0),
        )
        sky_model_image = (parameters or {}).get("sky_model_image")
        if sky_model_image is not None:
            try:
                _add_sky_model_image(
                    document,
                    sky_model_image,
                    observation,
                )
            except Exception as error:  # the rest of the report stands
                document.note(f"The sky model image could not be shown: {error!r}")
        try:
            _add_output(document, return_dict, ps_store)
        except Exception as error:  # the rest of the report stands
            document.note(f"The output section could not be made: {error!r}")
        add_report_time(document, return_dict)
    return path


def _derived_parameters(parameters, observation, uvw_params):
    """The w term, the beam models, the direction frame, the parallactic angles,
    the array and the time and frequency setup of the run."""
    if parameters is None:
        return None
    frequency = observation["frequency"]
    time = observation["time"]
    derived = {
        "w term": "in the simulated phases (uvw_params w_term True)"
        if (uvw_params or {}).get("w_term", True)
        else "left out of the simulated phases (uvw_params w_term False)",
        "array": f"{observation['telescope_name']}, "
        f"{len(observation['antenna_name'])} antennas, "
        f"{observation['n_baseline']} baselines",
        "direction frame": f"{parameters.get('direction_frame')} (the field's "
        f"phase centre in the MSv4: {observation['direction_frame']})",
        "parallactic angles": _parallactic_angle_text(
            parameters.get("parallactic_angle_site"), observation
        ),
        "times": f"{len(time)} of {observation['integration_time']:.6g} s, "
        f"{(time[-1] - time[0] + observation['integration_time']) / 3600:.4g} h",
        "channels": _channels_text(frequency, observation["channel_width"]),
    }
    beam_models = parameters.get("beam_models")
    if beam_models is not None:
        derived["beam models"] = "; ".join(map(_beam_model_text, beam_models))
    return derived


def _parallactic_angle_text(parallactic_angle_site, observation):
    """The direction from which the parallactic angles of the antennas are counted."""
    from astroviper.processing_functions.coordinates.observatories import (
        default_parallactic_angle_site,
    )

    equatorial = observation["mount"] == "EQUATORIAL"
    if equatorial.all():
        return "from the pole of date (equatorial mounts)"
    text = _PARALLACTIC_ANGLE_TEXTS[
        parallactic_angle_site
        or default_parallactic_angle_site(observation["telescope_name"])
    ]
    if equatorial.any():
        text += "; of the equatorial mounts, from the pole of date"
    return text


def _beam_model_text(model):
    """The path or the values of a beam model, or the kind and the telescope of a dataset."""
    from astroviper.processing_functions.antenna_beams.beam_models import (
        beam_model_kind,
    )

    if isinstance(model, (str, dict)):
        return str(model)
    telescope = model.attrs.get("telescope_name", "an unknown telescope")
    return f"{beam_model_kind(model)} model of {telescope}"


def _channels_text(frequency, channel_width):
    """``"1 of 50 MHz at 8 GHz"`` or ``"4 of 50 MHz, 8 to 8.15 GHz"``."""
    frequency = np.asarray(frequency, dtype=np.float64) / 1e9
    text = f"{len(frequency)} of {channel_width / 1e6:.4g} MHz"
    if len(frequency) == 1:
        return f"{text} at {frequency[0]:.6g} GHz"
    return f"{text}, {frequency.min():.6g} to {frequency.max():.6g} GHz"


def _observation(ps_xdt, ms_name):
    """What the report needs of the measurement set ``ms_name`` of ``ps_xdt``."""
    from astroviper.processing_functions.coordinates.observatories import (
        observatory_position,
    )

    ms_xdt = ps_xdt[ms_name]
    ms_xds = ms_xdt.dataset
    antenna_xds = ms_xdt["antenna_xds"].dataset
    combined = ps_xdt.xr_ps.query(
        name=ms_name
    ).xr_ps.get_combined_field_and_source_xds()
    phase_direction = combined.FIELD_PHASE_CENTER_DIRECTION.sel(
        field_name=combined.attrs["center_field_name"]
    ).values
    direction_frame = str(
        combined.FIELD_PHASE_CENTER_DIRECTION.attrs.get("frame", "icrs")
    ).lower()
    dish_diameter = (
        np.asarray(antenna_xds["ANTENNA_DISH_DIAMETER"].values, dtype=float)
        if "ANTENNA_DISH_DIAMETER" in antenna_xds
        else None
    )
    frequency = ms_xds["frequency"].values
    centre = len(frequency) // 2
    antenna_position = np.asarray(antenna_xds["ANTENNA_POSITION"].values, dtype=float)
    telescope_name = str(antenna_xds.attrs.get("overall_telescope_name", "unknown"))
    time = ms_xds["time"].values
    time_stride = max(
        1, int(np.ceil(len(time) * ms_xds.sizes["baseline_id"] / MAX_UV_SAMPLES))
    )
    samples = ms_xds.isel(time=slice(None, None, time_stride), frequency=centre)
    flagged = samples["FLAG"].values.any(axis=-1)
    uvw = samples["UVW"].values
    return {
        "ms_name": ms_name,
        "telescope_name": telescope_name,
        "antenna_name": [str(name) for name in antenna_xds["antenna_name"].values],
        "antenna_position": antenna_position,
        "mount": antenna_xds["mount"].values.astype(str),
        "site_position": observatory_position(telescope_name, antenna_position),
        "frequency": frequency,
        "channel_width": float(
            np.asarray(ms_xds["frequency"].attrs["channel_width"]["data"]).ravel()[0]
        ),
        "polarization": [str(label) for label in ms_xds["polarization"].values],
        "time": time,
        "integration_time": float(
            np.asarray(ms_xds["time"].attrs["integration_time"]["data"]).ravel()[0]
        ),
        "n_baseline": ms_xds.sizes["baseline_id"],
        "phase_direction": np.asarray(phase_direction, dtype=float).reshape(2),
        "direction_frame": direction_frame,
        "dish_diameter": dish_diameter,
        # The unflagged cross correlations at the centre frequency (metres),
        # of every time_stride-th time.
        "time_stride": time_stride,
        "uvw": uvw[~flagged & np.any(uvw != 0.0, axis=-1)],
        "weight": samples["WEIGHT"].values[~flagged],
    }


def _baselines(observation):
    """Shortest and longest baseline, metres, with their antenna pairs."""
    position = observation["antenna_position"]
    first, second = np.triu_indices(len(position), k=1)
    length = np.linalg.norm(position[first] - position[second], axis=-1)
    shortest, longest = int(np.argmin(length)), int(np.argmax(length))
    names = observation["antenna_name"]
    return (
        (length[shortest], names[first[shortest]], names[second[shortest]]),
        (length[longest], names[first[longest]], names[second[longest]]),
    )


def _grid(observation, sky_image_params):
    """``(image_size, cell_size, phase_direction)`` of the point spread function."""
    if sky_image_params is not None:
        phase_direction = sky_image_params.get("phase_direction")
        return (
            [int(n) for n in np.ravel(sky_image_params["image_size"])],
            np.asarray(sky_image_params["cell_size"], dtype=float).ravel(),
            observation["phase_direction"]
            if phase_direction is None
            else np.asarray(phase_direction, dtype=float).reshape(2),
        )
    longest = _baselines(observation)[1][0]
    wavelength = SPEED_OF_LIGHT / float(np.max(observation["frequency"]))
    cell = wavelength / longest / PIXELS_PER_BEAM
    size = POINT_SPREAD_FUNCTION_IMAGE_SIZE
    return [size, size], np.array([-cell, cell]), observation["phase_direction"]


def _geometry(observation):
    """The elevation (degrees) and hour angle (hours) of the phase centre seen
    from the array reference position at up to :data:`MAX_GEOMETRY_TIMES`
    times spread over the observation (astropy's AltAz frame)."""
    import astropy.units as u
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord
    from astropy.time import Time

    time = observation["time"]
    times = time[
        np.unique(
            np.linspace(0, len(time) - 1, min(len(time), MAX_GEOMETRY_TIMES))
            .round()
            .astype(int)
        )
    ]
    location = EarthLocation.from_geocentric(*observation["site_position"], unit=u.m)
    altaz = SkyCoord(
        *observation["phase_direction"],
        unit="rad",
        frame=observation["direction_frame"],
    ).transform_to(
        AltAz(location=location, obstime=Time(times, format="unix", scale="utc"))
    )
    elevation, azimuth = altaz.alt.rad, altaz.az.rad
    latitude = location.lat.rad
    hour_angle = np.arctan2(
        -np.sin(azimuth) * np.cos(elevation),
        np.sin(elevation) * np.cos(latitude)
        - np.cos(elevation) * np.cos(azimuth) * np.sin(latitude),
    )
    return np.degrees(elevation), np.degrees(hour_angle) / 15.0


def _add_summary(document, observation, noise_params, uvw_params=None):
    import pandas as pd
    from astropy.coordinates import SkyCoord
    from astropy.time import Time

    from astroviper.distributed_applications.reports.report_plots import ordinal

    (short, short_1, short_2), (long, long_1, long_2) = _baselines(observation)
    centre_frequency = float(
        observation["frequency"][len(observation["frequency"]) // 2]
    )
    projected = np.hypot(observation["uvw"][:, 0], observation["uvw"][:, 1])
    uv_distance = projected * centre_frequency / SPEED_OF_LIGHT
    w = np.abs(observation["uvw"][:, 2])
    time = Time(observation["time"], format="unix", scale="utc")
    try:
        direction = SkyCoord(
            *observation["phase_direction"],
            unit="rad",
            frame=observation["direction_frame"],
        )
    except ValueError:  # a frame astropy does not know: the angles only
        direction = SkyCoord(*observation["phase_direction"], unit="rad")
    subsample = (
        f" (every {ordinal(observation['time_stride'])} time)"
        if observation["time_stride"] > 1
        else ""
    )
    rows = [
        ("measurement set", observation["ms_name"]),
        ("telescope", observation["telescope_name"]),
        ("antennas", len(observation["antenna_name"])),
        ("baselines", observation["n_baseline"]),
        ("shortest baseline", f"{short:.4g} m ({short_1}-{short_2})"),
        ("longest baseline", f"{long:.4g} m ({long_1}-{long_2})"),
        (
            "uv distance, centre frequency",
            (
                f"{uv_distance.min() / 1e3:.4g} to {uv_distance.max() / 1e3:.4g} "
                "thousand wavelengths"
                if uv_distance.size
                else "no unflagged cross correlation"
            )
            + subsample,
        ),
        (
            "w, centre frequency",
            (
                f"largest |w| {w.max():.6g} m = "
                f"{w.max() * centre_frequency / SPEED_OF_LIGHT:.6g} wavelengths, RMS "
                f"{np.sqrt(np.mean(w**2)):.6g} m = "
                f"{np.sqrt(np.mean(w**2)) * centre_frequency / SPEED_OF_LIGHT:.6g} "
                "wavelengths"
                if w.size
                else "no unflagged cross correlation"
            )
            + subsample
            + (
                "; the w term is left out of the simulated phases"
                if uvw_params is not None and not uvw_params.get("w_term", True)
                else ""
            ),
        ),
        (
            "times",
            f"{len(time)} of {observation['integration_time']:.4g} s, "
            f"{time[0].isot} to {time[-1].isot} UTC",
        ),
        (
            "channels",
            _channels_text(observation["frequency"], observation["channel_width"]),
        ),
        ("polarizations", ", ".join(observation["polarization"])),
        (
            "phase centre",
            f"{direction.to_string('hmsdms', precision=2)} "
            f"({observation['direction_frame']})",
        ),
    ]
    try:
        elevation, hour_angle = _geometry(observation)
        rows += [
            (
                "elevation of the phase centre",
                f"{elevation.min():.4g} to {elevation.max():.4g} deg (first "
                f"{elevation[0]:.4g}, last {elevation[-1]:.4g} deg)",
            ),
            (
                "hour angle of the phase centre",
                f"{hour_angle[0]:+.4g} to {hour_angle[-1]:+.4g} h",
            ),
        ]
    except Exception as error:  # astropy's frames or its Earth orientation data
        rows.append(("elevation of the phase centre", f"not worked out ({error!r})"))
    shadowed = None
    if projected.size:
        diameter = observation["dish_diameter"]
        diameter = None if diameter is None else float(np.nanmin(diameter))
        rows.append(
            (
                "shortest projected baseline",
                f"{projected.min():.4g} m"
                + (f" (dish diameter {diameter:.4g} m)" if diameter else "")
                + subsample,
            )
        )
        if diameter and projected.min() < diameter:
            shadowed = (int(np.sum(projected < diameter)), projected.size, diameter)
    if noise_params is None:
        rows.append(("noise", "none, and all weights are 1"))
    else:
        weight = observation["weight"]
        weight = weight[np.isfinite(weight) & (weight > 0)]
        rows.append(
            (
                "noise of one visibility, centre frequency",
                f"{np.median(1.0 / np.sqrt(weight)):.4g} Jy (median over the "
                "baselines, real or imaginary part)"
                if weight.size
                else "no unflagged weight",
            )
        )
    document.subsection("Observation")
    document.table(
        pd.DataFrame(rows, columns=["", "value"]).set_index("").rename_axis(None)
    )
    if shadowed is not None:
        n_short, n_samples, diameter = shadowed
        document.note(
            f"{n_short} of {n_samples} samples ({n_short / n_samples:.3%}) have a "
            f"projected baseline shorter than the dish diameter ({diameter:.4g} m): "
            "on a real array one antenna of the pair shadows the other there. "
            "The simulator flags no shadowing; these samples are kept."
        )


def _add_antenna_positions(document, observation):
    from astroviper.distributed_applications.reports.report_plots import (
        plot_antenna_positions,
    )
    from astroviper.processing_functions.simulation.telescope_layout import (
        itrf_to_local_tangent_plane,
    )

    local = itrf_to_local_tangent_plane(
        observation["antenna_position"], observation["site_position"]
    )
    document.subsection("Antennas")
    document.figure(
        plot_antenna_positions(
            observation["antenna_name"],
            local[:, 0],
            local[:, 1],
            local[:, 2],
            subtitle=f"{observation['telescope_name']}: "
            f"{len(observation['antenna_name'])} antennas, offsets from the reference "
            "position of the array in its local tangent plane",
        ),
        "antennas",
    )


def _add_uv_coverage(document, observation):
    from astroviper.distributed_applications.reports.report_plots import (
        plot_uv_coverage,
    )

    document.subsection("uv coverage")
    frequency = observation["frequency"]
    centre_frequency = float(frequency[len(frequency) // 2])
    uv = observation["uvw"][:, :2] * centre_frequency / SPEED_OF_LIGHT
    document.figure(
        plot_uv_coverage(
            uv[:, 0],
            uv[:, 1],
            subtitle=f"{centre_frequency / 1e9:.6g} GHz, unflagged cross correlations "
            "and their conjugates",
        ),
        "uv_coverage",
    )


def _add_point_spread_function(
    document,
    ps_store,
    observation,
    grid,
    stokes,
    noise_params,
    files_directory,
    processing_function_threads,
    compute_backend,
    mpi_cluster_setup,
    thread_info,
    fft_backend,
    *,
    kernels: str | dict | None = None,
):
    import xarray as xr

    from astroviper.distributed_applications.imaging.point_spread_function_cube_single_field import (
        point_spread_function_cube_single_field,
    )
    from astroviper.distributed_applications.reports.report_plots import (
        plot_point_spread_function,
        plot_spectra,
    )
    from astroviper.processing_functions.simulation.sky_components import (
        polarization_basis_of,
    )

    image_size, cell_size, phase_direction = grid
    basis = polarization_basis_of(observation["polarization"])
    frequency = observation["frequency"]
    centre = len(frequency) // 2

    def point_spread_function(frequency_coords, image_size, image_store=None):
        return point_spread_function_cube_single_field(
            ps_store=ps_store,
            image_params={
                "image_size": image_size,
                "cell_size": cell_size,
                "phase_direction": phase_direction,
                "frequency_coords": np.asarray(frequency_coords, dtype=float),
                "polarization_coords": stokes,
                "time_coords": [0],
                "fft_padding": 1.2,
            },
            imaging_weights_params={"weighting": "natural"},
            # Any beam: this report shows no quantity that depends on it. Without
            # one, the application looks it up from the antennas, which is not
            # possible for all arrays (dishes of several diameters).
            primary_beam_params={
                "effective_dish_diameter": 1.0,
                "blockage_diameter": 0.0,
            },
            image_store=image_store,
            instrument_polarization_basis=basis,
            scan_intents=None,
            processing_set_data_group_name="base",
            thread_info=thread_info,
            processing_function_threads=processing_function_threads,
            overwrite=True,
            compute_backend=compute_backend,
            mpi_cluster_setup=mpi_cluster_setup,
            fft_backend=fft_backend,
            kernels=kernels,
        )

    document.subsection("Noise")
    if noise_params is None:
        document.note(
            "No noise was simulated (noise_params=None): the weights are 1, so "
            "there is no noise level against frequency."
        )
    else:
        # Every channel, small images and no image store: only the sensitivity.
        properties = point_spread_function(
            frequency, [SENSITIVITY_IMAGE_SIZE, SENSITIVITY_IMAGE_SIZE]
        )
        document.figure(
            plot_spectra(
                properties["frequency"].values,
                properties["SENSITIVITY_NATURAL"]
                .transpose("frequency", "polarization")
                .values,
                stokes,
                title="Noise of an image, calculated from the weights",
                quantity="Noise",
                unit="Jy/beam",
                subtitle="Each channel and Stokes parameter, natural weights",
                explanation="The noise of the brightness of a point source in an image "
                "of one channel.",
            ),
            "noise_of_the_channels",
        )

    document.subsection("Point spread function")
    image_store = os.path.join(files_directory, "point_spread_function.img.zarr")
    properties = point_spread_function(
        [frequency[centre]], image_size, image_store=image_store
    )
    beam = np.asarray(
        properties["BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"]
        .isel(frequency=0)
        .sel(polarization="I")
        .values,
        dtype=float,
    )
    if not np.all(np.isfinite(beam)) or np.any(beam[:2] <= 0):
        document.note(f"The beam fit of the centre channel failed ({beam}).")
        return
    psf = (
        xr.open_zarr(image_store)["POINT_SPREAD_FUNCTION"]
        .isel(time=0, frequency=0)
        .sel(polarization="I")
        .transpose("l", "m")
    )
    document.figure(
        plot_point_spread_function(
            psf.values,
            psf["l"].values,
            psf["m"].values,
            beam,
            subtitle=f"Stokes I, natural weights, {frequency[centre] / 1e9:.6g} GHz",
        ),
        "point_spread_function",
        caption=f"The image is kept in {file_name(image_store)}.",
    )
    cell = np.sqrt(abs(cell_size[0] * cell_size[1]))
    document.text(
        f"The beam spans {beam[0] / cell:.3g} x {beam[1] / cell:.3g} pixels (the "
        f"FWHM of its axes over the cell of {cell * _ARCSEC:.4g} arcsec). The point spread "
        "function is gridded with the default gridding kernel and fft_padding 1.2."
    )
    if beam[1] / cell < 4.0:
        document.note(
            "Fewer than 4 pixels across the minor axis: the Gaussian is fitted to "
            "few pixels of the main lobe, and the fit changes with the cell."
        )
    try:
        _add_psf_uv_grid_coverage(document, observation, image_size, cell_size)
    except Exception as error:  # the note only
        document.note(f"The samples beyond the uv grid were not counted: {error!r}")


def _add_psf_uv_grid_coverage(document, observation, image_size, cell_size):
    """The samples (of those read) beyond the uv grid of the point spread
    function at the centre frequency, which the gridder leaves out."""
    from astroviper.distributed_applications.reports.figure_style import limit_text
    from astroviper.distributed_applications.reports.report_plots import ordinal
    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        resolve_gridding_kernel_params,
    )
    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )
    from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
        largest_cell,
        uv_grid_coverage,
        uv_grid_limit,
    )

    uvw = observation["uvw"]
    if not len(uvw):
        return
    frequency = observation["frequency"][len(observation["frequency"]) // 2]
    n_uv = padded_grid_size(image_size, 1.2)
    support = resolve_gridding_kernel_params(None)["support"]
    counts = uv_grid_coverage(
        uvw[:, None, :],
        [frequency],
        np.ones((len(uvw), 1, 1, 1)),
        cell_size,
        n_uv,
        support,
        totals=True,
    )
    if not counts["n_outside"]:
        return
    u_limit, v_limit = uv_grid_limit(cell_size, n_uv, support)
    farthest = np.max(np.abs(uvw[:, :2])) * frequency / SPEED_OF_LIGHT
    cell = limit_text(largest_cell(farthest, n_uv, support) * _ARCSEC)
    document.note(
        f"This point spread function is truncated: {counts['n_outside']} of "
        f"{counts['n_samples']} samples ({counts['n_outside'] / counts['n_samples']:.3%}"
        + (
            f", of every {ordinal(observation['time_stride'])} time"
            if observation["time_stride"] > 1
            else ""
        )
        + f") lie beyond its uv grid (|u| < {u_limit / 1e3:.6g}, |v| < "
        f"{v_limit / 1e3:.6g} thousand wavelengths at this cell) and are left out, so "
        "its beam is broader than the data's. The samples reach "
        f'{farthest / 1e3:.6g} thousand wavelengths: a cell of at most {cell}" keeps them all.'
    )


def _model_grid(observation, grid, components):
    """The grid of the image of the components: the grid of the point spread
    function, widened (with the same cell, at most
    :data:`MAX_MODEL_IMAGE_SIZE` pixels, then coarser) to hold every
    component position."""
    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        sin_project,
    )

    image_size, cell_size, phase_direction = grid
    offsets = [0.0]
    for component in components:
        for ra_dec in np.asarray(component["ra_dec"], dtype=float).reshape(-1, 2):
            offsets.extend(np.abs(sin_project(phase_direction, ra_dec)))
    half_width = 1.25 * max(offsets)
    cell = np.abs(np.asarray(cell_size, dtype=float))
    size = [
        max(int(n), int(np.ceil(2.0 * half_width / c)) + 1)
        for n, c in zip(image_size, cell, strict=True)
    ]
    scale = max(1.0, max(size) / MAX_MODEL_IMAGE_SIZE)
    if scale > 1.0:
        size = [int(np.ceil(n / scale)) for n in size]
        cell_size = np.asarray(cell_size, dtype=float) * scale
    return size, cell_size, phase_direction


def _add_sky_components(
    document, observation, grid, stokes, sky_components, sky_image_store, time_index
):
    """The table, the image and the total flux of the sky components at one time."""
    import pandas as pd
    import xarray as xr
    from astropy.time import Time
    from xradio.image import make_empty_sky_image

    from astroviper.distributed_applications.reports.report_plots import plot_spectra
    from astroviper.processing_functions.simulation.sky_components import (
        component_flux,
        normalize_sky_components,
        polarization_basis_of,
        slice_sky_components,
        stokes_sky_model_images,
        total_stokes_flux,
    )

    document.subsection("Sky components")
    if not sky_components:
        document.note("No sky components were simulated (or given to the report).")
        return
    basis = polarization_basis_of(observation["polarization"])
    components = normalize_sky_components(sky_components, polarization_basis=basis)
    at_time = ""
    if any(len(c["flux"]) > 1 or len(c["ra_dec"]) > 1 for c in components):
        time = Time(observation["time"][time_index], format="unix", scale="utc")
        at_time = f" at {time.isot} UTC"
    components = slice_sky_components(
        components, slice(time_index, time_index + 1), slice(None)
    )
    frequency = observation["frequency"]
    centre = len(frequency) // 2
    if sky_image_store is not None:
        image = xr.open_zarr(sky_image_store)
        sky = image["SKY"].isel(time=0, frequency=centre)
        system = image.attrs["coordinate_system_info"]
        image_centre = np.asarray(system["reference_direction"]["data"])
        source = f"the sky image of the simulation ({file_name(sky_image_store)})"
    else:
        image_size, cell_size, image_centre = _model_grid(observation, grid, components)
        img_xds = make_empty_sky_image(
            phase_center=image_centre,
            image_size=image_size,
            cell_size=cell_size,
            frequency_coords=[float(frequency[centre])],
            pol_coords=stokes,
            time_coords=[0.0],
            do_sky_coords=False,
        )
        sky = xr.DataArray(
            stokes_sky_model_images(
                components,
                img_xds["l"].values,
                img_xds["m"].values,
                image_centre,
                basis,
                stokes,
                frequency_index=centre,
            ),
            dims=("polarization", "l", "m"),
            coords={
                "polarization": stokes,
                "l": img_xds["l"].values,
                "m": img_xds["m"].values,
            },
        )
        source = "the components rasterised on the grid of the point spread function"
    try:
        _add_component_table(
            document, components, observation, centre, sky, image_centre, at_time
        )
    except Exception as error:  # the figures below are still drawn
        document.note(f"The table of the sky components could not be made: {error!r}")
    _add_images_of_the_components(
        document,
        sky,
        components,
        image_centre,
        f"Sum of the sky components without the primary beam, "
        f"{frequency[centre] / 1e9:.6g} GHz{at_time}",
        f"Shown is {source}.",
    )
    total = total_stokes_flux(components, basis, stokes, len(frequency))
    if "I" in sky["polarization"].values:
        inside = float(sky.sel(polarization="I").sum())
        whole = total[centre, stokes.index("I")]
        if abs(inside - whole) > 1e-3 * sum(
            abs(component_flux(component, 0, centre)) for component in components
        ):
            document.note(
                f"The image holds {inside:.6g} Jy of the {whole:.6g} Jy of the components "
                "(Stokes I): the rest is outside of it."
            )
    if len(frequency) == 1:
        document.table(
            pd.DataFrame(
                {"total flux (Jy)": np.asarray(total, dtype=np.float64).ravel()},
                index=pd.Index([f"Stokes {label}" for label in stokes], name=""),
            ),
            caption=f"The sum of the component fluxes{at_time} per Stokes parameter at "
            f"{frequency[0] / 1e9:.6g} GHz, without the primary beam.",
        )
        return
    document.figure(
        plot_spectra(
            frequency,
            total,
            stokes,
            title="Total flux of the sky components",
            quantity="Flux",
            unit="Jy",
            subtitle=f"Sum of all components without the primary beam{at_time}",
        ),
        "flux_of_the_sky_components",
    )


def _add_images_of_the_components(
    document, sky, components, image_centre, subtitle, caption
):
    """The image of the components, and the region that holds them if it is small beside
    the image."""
    from astroviper.distributed_applications.reports.report_plots import (
        plot_stokes_images,
    )
    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        sin_project,
    )
    from astroviper.processing_functions.image_analysis.known_sky_comparison import (
        region_of_emission,
    )

    points = [
        sin_project(image_centre, component["ra_dec"][0])
        for component in components
        if component["kind"] == "point"
    ]
    title = "The sky that was simulated"
    pictures = [("sky_components", title, sky)]
    region = region_of_emission(
        sky.transpose("polarization", "l", "m").values,
        beam_width=1.0,
        level=_FAINTEST_PIXEL,
        whole_above=MAX_PART_OF_REGION,
    )
    part = sky.isel(l=region[0], m=region[1])
    if part.size < sky.size:
        name = "sky_components_region"
        pictures.append((name, f"{title}: the region with the sources", part))
    for name, title, planes in pictures:
        is_small = max(planes.sizes["l"], planes.sizes["m"]) < SMALL_IMAGE
        circles = [] if is_small or len(points) > MAX_CIRCLES else points
        explanation = None
        if points:
            explanation = "A point source fills one pixel."
        if circles:
            explanation = "Circles: point sources, each of which fills one pixel."
        document.figure(
            plot_stokes_images(
                planes,
                title,
                subtitle,
                explanation,
                quantity="Flux",
                unit="Jy/pixel",
                stretch="asinh",
                circles=circles,
            ),
            name,
            caption=caption,
        )


def _add_component_table(
    document, components, observation, channel, sky, image_centre, at_time
):
    """One row per sky component of one time: its name and kind, its Stokes I
    flux at ``channel``, its position, its offset from the phase centre and the
    nearest pixel of the image ``sky`` about ``image_centre``."""
    import pandas as pd
    from astropy.coordinates import SkyCoord

    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        sin_project,
    )
    from astroviper.processing_functions.simulation.sky_components import (
        component_flux,
    )

    rows = []
    l_axis = np.asarray(sky["l"].values, dtype=np.float64)
    m_axis = np.asarray(sky["m"].values, dtype=np.float64)
    for number, component in enumerate(components[:MAX_COMPONENT_ROWS]):
        ra_dec = component["ra_dec"][0]
        offset = sin_project(observation["phase_direction"], ra_dec)
        on_image = sin_project(image_centre, ra_dec)
        rows.append(
            {
                "name": component.get("name") or str(number),
                "kind": component["kind"],
                "Stokes I (Jy)": float(component_flux(component, 0, channel)),
                "position": SkyCoord(*ra_dec, unit="rad").to_string(
                    "hmsdms", precision=3
                ),
                "to the east (arcsec)": offset[0] * _ARCSEC,
                "to the north (arcsec)": offset[1] * _ARCSEC,
                "pixel (l, m)": f"({np.argmin(np.abs(l_axis - on_image[0]))}, {np.argmin(np.abs(m_axis - on_image[1]))})",
            }
        )
    document.table(
        pd.DataFrame(rows).set_index("name"),
        caption=f"The sky components at channel {channel}{at_time}"
        + (
            f" (the first {MAX_COMPONENT_ROWS} of {len(components)})"
            if len(components) > MAX_COMPONENT_ROWS
            else ""
        )
        + ": the Stokes I flux without the primary beam, the position (in the "
        "frame of the simulation), the offset from the phase centre (direction "
        "cosines) and the nearest pixel of the image below.",
        float_format="{:.6g}",
    )


# The keys of the return dict shown as they are (the others have their own
# sections: the timing, the compute resources).
_RETURN_DICT_PATHS = ("ps_store", "ms_name", "sky_image_store", "report")


def _add_output(document, return_dict, ps_store):
    """What the run returned and wrote: the paths of its return dict, the
    processing set summary, the MSv4 written as XRADIO shows it (observation
    info, field and source, spectral window, polarization, antennas, data
    groups, dimensions, coordinates and data variables, schema version) with
    the check of its schema, and the sky image of ``sky_image_params``."""
    import pandas as pd
    from xradio.measurement_set import open_processing_set
    from xradio.schema.check import check_datatree

    from astroviper.distributed_applications.reports.figure_style import count_text
    from astroviper.distributed_applications.reports.report import (
        add_dataset_tables,
        add_schema_check,
        add_tree,
    )
    from astroviper.utils.data_tree import release_data_tree

    document.section("Output")
    with document.fold("The full paths of what the run wrote"):
        document.table(
            pd.DataFrame(
                {"value": [str(return_dict.get(key)) for key in _RETURN_DICT_PATHS]},
                index=pd.Index(_RETURN_DICT_PATHS, name="return dict key"),
            ),
            caption="The return dict without the timing and the compute resources, which "
            "the section on the processing has. The path of the report is None until it "
            "is written.",
        )
    ms_name = return_dict["ms_name"]
    ps_xdt = open_processing_set(ps_store)
    try:
        document.subsection("Processing set")
        summary = ps_xdt.xr_ps.summary()
        ms_xdt = ps_xdt[ms_name]
        document.text(
            f"The processing set {file_name(ps_store)} has "
            f"{count_text(len(summary), 'Measurement Sets')}; this run wrote {ms_name}."
        )
        add_schema_check(document, check_datatree(ms_xdt), "The Measurement Set")
        with document.fold("The Measurement Sets of the processing set"):
            document.table(summary.set_index("name"), caption="ps_xdt.xr_ps.summary()")
        with document.fold("The attributes of the Measurement Set"):
            _add_attributes(document, ms_xdt)
        add_dataset_tables(document, ms_xdt.dataset, "the Measurement Set")
        antenna_xds = ms_xdt["antenna_xds"].dataset
        add_dataset_tables(document, antenna_xds, "the table of the antennas")
    finally:
        release_data_tree(ps_xdt)
    sky_image_store = return_dict.get("sky_image_store")
    if sky_image_store is not None:
        import xradio.image

        document.subsection("Sky image")
        img_xds = xradio.image.open_image(sky_image_store)
        document.text(f"The sky image is in the store {file_name(sky_image_store)}.")
        add_schema_check(document, xradio.image.check_image(img_xds), "The sky image")
        add_dataset_tables(document, img_xds, "the sky image")
        with document.fold("The attributes of the sky image"):
            add_tree(
                document,
                {
                    key: value
                    for key, value in img_xds.attrs.items()
                    if key != "data_groups"
                },
            )


def _add_attributes(document, ms_xdt):
    """The observation, the fields and sources, the spectral window, the correlations, the
    data groups and the schema version of a Measurement Set."""
    import pandas as pd
    from astropy.coordinates import SkyCoord

    from astroviper.distributed_applications.reports.report import add_tree

    ms_xds = ms_xdt.dataset
    add_tree(
        document,
        dict(ms_xds.attrs.get("observation_info", {})),
        caption="observation_info: the telescope, the observer and the project.",
    )
    field_and_source = ms_xdt.xr_ms.get_field_and_source_xds()
    direction = field_and_source["FIELD_PHASE_CENTER_DIRECTION"]
    frame = str(direction.attrs.get("frame", "icrs")).lower()
    values = np.asarray(direction.values, dtype=np.float64).reshape(-1, 2)
    fields = np.atleast_1d(field_and_source["field_name"].values)
    sources = np.atleast_1d(
        field_and_source["source_name"].values
        if "source_name" in field_and_source.coords
        else [""] * len(fields)
    )
    document.table(
        pd.DataFrame(
            {
                "source": [str(source) for source in sources[: len(values)]],
                "phase centre": [
                    SkyCoord(*value, unit="rad").to_string("hmsdms", precision=3)
                    for value in values
                ],
                "frame": frame,
            },
            index=pd.Index(
                [str(field) for field in fields[: len(values)]], name="field"
            ),
        ),
        caption="The fields and sources of the MSv4 and their phase centres.",
    )
    add_tree(
        document,
        {
            "frequency": dict(ms_xds["frequency"].attrs),
            "polarization": [str(label) for label in ms_xds["polarization"].values],
            "data_groups": dict(ms_xds.attrs.get("data_groups", {})),
            "schema_version": ms_xds.attrs.get("schema_version"),
            "type": ms_xds.attrs.get("type"),
        },
        caption="The spectral window (the frequency coordinate's attributes: its "
        "name, frame, reference frequency and channel width), the correlations, "
        "the data groups (role -> data variable) and the schema version.",
    )


# The sky model image: at most this many of its regions are zoomed on (its
# nonzero pixels joined within ZOOM_JOIN_PIXELS), each with this margin.
MAX_SKY_REGIONS = 4
ZOOM_JOIN_PIXELS = 8


def _add_sky_model_image(document, sky_model_image, observation):
    """The sky model image the visibilities were predicted from: where it
    came from, its grid, its nonzero pixels and total flux (Stokes I, the
    centre channel or its only one), the image drawn whole and zooms on its
    emission."""
    import xarray as xr
    import xradio.image
    from scipy.ndimage import binary_dilation, find_objects, label

    from astroviper.distributed_applications.reports.figure_style import (
        count_text,
        place_text,
        sky_frame,
    )
    from astroviper.distributed_applications.reports.report_plots import (
        plot_sources,
        plot_stokes_images,
    )

    document.subsection("Sky model image")
    if isinstance(sky_model_image, xr.Dataset):
        img_xds, source = sky_model_image, "a dataset given to the call"
    else:
        img_xds = xradio.image.open_image(sky_model_image)
        source = file_name(sky_model_image)
    name = (img_xds.attrs.get("data_groups", {}).get("base", {}) or {}).get("sky")
    if name not in img_xds:
        name = next(key for key in img_xds.data_vars if str(key).startswith("SKY"))
    data = img_xds[name]
    channel = min(
        len(observation["frequency"]) // 2, data.sizes.get("frequency", 1) - 1
    )
    labels = [str(label) for label in data["polarization"].values]
    stokes = "I" if "I" in labels else labels[0]
    plane = (
        data.isel(time=0, frequency=channel)
        .sel(polarization=[stokes])
        .transpose("polarization", "l", "m")
        .load()
    )
    subtitle = f"Stokes {stokes}, {observation['frequency'][channel] / 1e9:.6g} GHz"
    if data.sizes.get("frequency", 1) == 1:
        subtitle = f"Stokes {stokes}, one plane for all channels"
    values = np.asarray(plane.values[0], dtype=np.float64)
    nonzero = np.isfinite(values) & (values != 0)
    cell = (
        np.abs(np.diff(plane["l"].values[:2])) * _ARCSEC
        if plane.sizes["l"] > 1
        else [0]
    )
    units = data.attrs.get("units", "")
    # A sum of Jy/pixel is a flux in Jy.
    flux_unit = str(units).replace("/pixel", "") if "/pixel" in str(units) else None
    unit_text = flux_unit or (
        f"({units}, summed)" if units else "(the image has no units attribute)"
    )
    document.text(
        f"The visibilities were predicted from {source}: {plane.sizes['l']} x "
        f"{plane.sizes['m']} pixels of {float(cell[0]):.4g} arcsec, "
        f"{count_text(int(nonzero.sum()), 'nonzero pixels')}; "
        f"Stokes {stokes} at channel {channel} totals {np.nansum(values):.6g} "
        + f"{unit_text}."
    )
    document.figure(
        plot_stokes_images(
            plane,
            "The sky model image",
            f"{subtitle}, without the primary beam",
            quantity="Flux",
            unit=str(units),
            stretch="asinh",
        ),
        "sky_model_image",
    )
    if not nonzero.any():
        return
    regions, _ = label(binary_dilation(nonzero, iterations=ZOOM_JOIN_PIXELS))
    sizes = np.bincount(regions[nonzero])
    order = np.argsort(-sizes[1:], kind="stable")[:MAX_SKY_REGIONS] + 1
    slices = find_objects(regions)
    l_axis, m_axis = (
        np.asarray(plane[axis].values, dtype=np.float64) for axis in ("l", "m")
    )
    frame = sky_frame(l_axis, m_axis)
    sources = []
    for number, index in enumerate(order, start=1):
        box_l, box_m = slices[index - 1]
        cut = values[box_l, box_m]
        centre = (float(l_axis[box_l].mean()), float(m_axis[box_m].mean()))
        total = f"{np.nansum(cut):.4g}"
        total = f"{total} {flux_unit}" if flux_unit else f"sum of the pixels {total}"
        sources.append(
            {
                "title": f"Region {number}, {total}, {place_text(*centre, frame)}",
                "l": l_axis[box_l],
                "m": m_axis[box_m],
                "centre": centre,
                "panels": [
                    {
                        "plane": cut,
                        "title": f"Stokes {stokes}",
                        "quantity": "Flux",
                        "unit": str(units),
                        "stretch": "asinh",
                    }
                ],
            }
        )
    document.figure(
        plot_sources(
            sources,
            "The emission of the sky model image",
            subtitle,
            "The largest regions of pixels that are not 0. Pixels within "
            f"{ZOOM_JOIN_PIXELS} pixels of each other belong to one region.",
        ),
        "sky_model_regions",
    )
