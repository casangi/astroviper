"""Simulate one in-memory chunk of visibilities (uvw → beams → DFT → noise)."""

from __future__ import annotations

import time as _time
from functools import partial

import numpy as np
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.jones_beams import (
    check_beam_model_map,
    pack_beam_models,
    resolve_beam_params,
)
from astroviper.processing_functions.antenna_beams.symmetric_beams import (
    pack_symmetric_beam_model,
    symmetric_beam_response,
)
from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    calculate_parallactic_angles,
    calculate_zenith_directions,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    direction_offset,
)
from astroviper.processing_functions.coordinates.observation_geometry import (
    apparent_uvw_scale,
    array_motion,
)
from astroviper.processing_functions.simulation.calculate_noise import (
    calculate_noise,
    resolve_noise_params,
)
from astroviper.processing_functions.simulation.calculate_uvw import calculate_uvw
from astroviper.processing_functions.simulation.calculate_visibilities import (
    calculate_visibilities,
)
from astroviper.processing_functions.simulation.measured_visibilities import (
    make_samples,
    sum_of_samples,
)
from astroviper.processing_functions.simulation.sky_image_visibilities import (
    part_point_sources,
    resolve_sky_image_prediction,
    sky_image_point_sources,
    sky_image_visibilities,
)
from astroviper.utils.param_docs import shares_param_docs
from astroviper.utils.polarization_labels import (
    normalize_polarization,
    polarization_index,
)


def _sky_image_visibilities(
    sky_image,
    prediction,
    point_source_visibilities,
    uvw,
    frequency,
    polarization,
    beam_model,
    phase_center_ra_dec,
    direction_frame,
    processing_function_threads,
    fft_backend,
    *,
    kernels: str | dict | None = None,
):
    """Visibilities of a sky image through the beams of the antennas.

    Parameters
    ----------
    prediction : dict
        From :func:`~astroviper.processing_functions.simulation.sky_image_visibilities.resolve_sky_image_prediction`.
    point_source_visibilities : callable
        :func:`~astroviper.processing_functions.simulation.calculate_visibilities.calculate_visibilities`,
        or with effects of measured data
        :func:`~astroviper.processing_functions.simulation.measured_visibilities.sum_of_samples`,
        for the ``point_source_flux`` and ``point_source_ra_dec`` given to it.
    beam_model : dict or xarray.Dataset
        The symmetric beam model of all antennas, for the functions that need one.
    phase_center_ra_dec : np.ndarray, [n_time | 1, 2], radians
        Those that ``point_source_visibilities`` has.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    phase_center = np.asarray(phase_center_ra_dec, dtype=np.float64).reshape(-1, 2)
    if prediction["function"] == "point_sources":
        visibility = np.zeros(
            (*uvw.shape[:2], frequency.size, len(polarization)), dtype=np.complex128
        )
        for flux, ra_dec in sky_image_point_sources(
            sky_image,
            prediction["reference_direction"],
            prediction["frame"],
            direction_frame,
            frequency,
            polarization,
            len(phase_center),
        ):
            visibility += point_source_visibilities(
                point_source_flux=flux, point_source_ra_dec=ra_dec
            )
        return visibility
    l, m = np.meshgrid(sky_image.l.values, sky_image.m.values, indexing="ij")  # noqa: E741

    def power_beam(channels):
        return symmetric_beam_response(
            pack_symmetric_beam_model(beam_model, channels),
            l[None],
            m[None],
            channels[:, None, None],
            ipower=2,
        )

    visibility = sky_image_visibilities(
        sky_image,
        uvw,
        frequency,
        polarization,
        prediction["reference_direction"],
        primary_beam=power_beam,
        predict=prediction["function"],
        gridding_kernel_params=prediction["gridding_kernel_params"],
        fft_padding=prediction["fft_padding"],
        channels_at_once=prediction["channels_at_once"],
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        kernels=kernels,
    )
    # The phase of the small offset of the image from the phase centre.
    offset = direction_offset(phase_center, prediction["reference_direction"])
    if np.any(offset):
        turns = np.sum(uvw * offset[:, None], axis=-1, keepdims=True)
        turns = turns * frequency / SPEED_OF_LIGHT
        visibility *= np.exp(2j * np.pi * turns)[..., None]
    return visibility


@shares_param_docs
def simulate_processing_set(
    time: np.ndarray,
    frequency: np.ndarray,
    polarization: list,
    antenna_position: np.ndarray,
    site_position: np.ndarray,
    point_source_flux: np.ndarray,
    point_source_ra_dec: np.ndarray,
    phase_center_ra_dec: np.ndarray,
    beam_models: list,
    beam_model_map: np.ndarray,
    beam_params: dict | None = None,
    pointing_ra_dec: np.ndarray | None = None,
    antenna_receptor_angle: np.ndarray | None = None,
    azimuth_axis_position: np.ndarray | None = None,
    uvw_params: dict | None = None,
    noise_params: dict | None = None,
    channel_width: float | None = None,
    integration_time: float | None = None,
    antenna_dish_diameter: np.ndarray | None = None,
    direction_frame: str = "icrs",
    processing_function_threads: int = 1,
    implementation: str = "cpp",
    random_seed: int | None = None,
    time_index_offset: int = 0,
    frequency_index_offset: int = 0,
    gaussian_source_flux: np.ndarray | None = None,
    gaussian_source_ra_dec: np.ndarray | None = None,
    gaussian_source_shape: np.ndarray | None = None,
    disk_source_flux: np.ndarray | None = None,
    disk_source_ra_dec: np.ndarray | None = None,
    disk_source_shape: np.ndarray | None = None,
    disk_source_limb_darkening: np.ndarray | None = None,
    gaussian_ring_source_flux: np.ndarray | None = None,
    gaussian_ring_source_ra_dec: np.ndarray | None = None,
    gaussian_ring_source_shape: np.ndarray | None = None,
    sky_components: list | None = None,
    sky_model_image: xr.Dataset | None = None,
    sky_model_image_predict: dict | None = None,
    fft_backend: str = "scipy",
    *,
    data_effects_params: dict | None = None,
    kernels: str | dict | None = None,
) -> tuple[xr.Dataset, dict]:
    """Simulate the visibilities of a sky of analytic components for a block of times and channels.

    This is the science function behind the ``simulate_processing_set`` node task and
    distributed application: it computes the baseline ``uvw`` coordinates, prepares
    the antenna beam models and the direction to the zenith of every antenna, runs
    the direct Fourier transform visibility kernel and optionally adds thermal
    noise.  It does no I/O.

    The visibilities are corrected for the parallactic angle and the angle of the
    receptors at the phase centre: a source there, seen by antennas that point at
    it, has the visibility of its flux in receptors at position angle 0. See
    :mod:`~astroviper.processing_functions.simulation.calculate_visibilities`.

    Parameters
    ----------
    time : np.ndarray, [n_time]
        UTC times of the chunk as unix seconds (MSv4 ``time`` coordinate) or ISO strings;
        only unix seconds with ``data_effects_params``.
    frequency : np.ndarray, [n_frequency], Hz
        Channel frequencies of the chunk.
    polarization : list of str
        MSv4 polarization labels to simulate, a subset of one instrumental basis
        (``["RR", "RL", "LR", "LL"]`` or ``["XX", "XY", "YX", "YY"]``).
    antenna_position : np.ndarray, [n_antenna, 3], metres
        ITRF geocentric antenna positions (``antenna_xds.ANTENNA_POSITION``).
    site_position : np.ndarray, [3], metres
        ITRF geocentric array reference position used for uvw.
    point_source_flux : np.ndarray, [n_source, n_time | 1, n_frequency | 1, 4], Jy, or None
        Flux density of every point source in the four instrumental correlations
        (``RR, RL, LR, LL`` or ``XX, XY, YX, YY``) of receptors at position angle 0;
        singleton time/frequency axes broadcast.  Real, or complex with conjugate
        cross hands (``XY = U + iV``, ``YX = U - iV``; ``RL = Q + iU``,
        ``LR = Q - iU``).  Q and U refer to north at the source (IAU).
    point_source_ra_dec : np.ndarray, [n_time | 1, n_source, 2], radians, or None
        Right ascension and declination of the point sources (per time or fixed).
    gaussian_source_flux : np.ndarray, [n_gaussian, n_time | 1, n_frequency | 1, 4], Jy, optional
        Integrated flux of each Gaussian source in the four instrumental
        correlations; singleton time/frequency axes broadcast.  ``None``
        (default) simulates no Gaussian sources.
    gaussian_source_ra_dec : np.ndarray, [n_time | 1, n_gaussian, 2], radians, optional
        Right ascension and declination of the Gaussian sources (per time or fixed).
    gaussian_source_shape : np.ndarray, [n_gaussian, 3], radians, optional
        ``[major, minor, position angle]`` FWHM shape of each Gaussian source, in
        the imaging clean-beam convention
        (:func:`astroviper.processing_functions.imaging.imaging_conclude.restore.elliptical_gaussian_uv_taper`).
    disk_source_flux : np.ndarray, [n_disk, n_time | 1, n_frequency | 1, 4], Jy, optional
        Integrated flux of each limb-darkened disk source in the four
        instrumental correlations; singleton time/frequency axes broadcast.
        ``None`` (default) simulates no disk sources.
    disk_source_ra_dec : np.ndarray, [n_time | 1, n_disk, 2], radians, optional
        Right ascension and declination of the disk sources (per time or fixed).
    disk_source_shape : np.ndarray, [n_disk, 3], radians, optional
        ``[major, minor, position angle]`` outer diameters and orientation of
        each (inclined) disk, in the Gaussian-source / clean-beam position-angle
        convention
        (:func:`astroviper.processing_functions.simulation.limb_darkened_disk.limb_darkened_disk_uv_response`).
    disk_source_limb_darkening : np.ndarray, [n_disk] float, optional
        Power-law limb-darkening exponent ``alpha`` of each disk
        (``I ~ mu**alpha``, Hestroffer 1997): ``0`` uniform disk (the default
        when ``None``), ``> 0`` darker towards the limb, ``-2 < alpha < 0`` limb
        brightened, ``-2`` an infinitely thin ring.
    gaussian_ring_source_flux : np.ndarray, [n_ring, n_time | 1, n_frequency | 1, 4], Jy, optional
        Integrated flux of each Gaussian-broadened ring source (a thin ring
        convolved with a circular Gaussian; ``radius = 0`` is a Gaussian, nested
        rings model a protoplanetary disk) in the four instrumental
        correlations; singleton time/frequency axes broadcast.  ``None``
        (default) simulates no ring sources.
    gaussian_ring_source_ra_dec : np.ndarray, [n_time | 1, n_ring, 2], radians, optional
        Right ascension and declination of the ring sources (per time or fixed).
    gaussian_ring_source_shape : np.ndarray, [n_ring, 4], radians, optional
        ``[radius, fwhm, inclination, position angle]`` of each ring: ring radius
        and FWHM of the broadening Gaussian (radians), inclination (radians,
        ``0`` face-on) and the position angle of the major axis in the
        Gaussian-source / clean-beam convention
        (:func:`astroviper.processing_functions.simulation.gaussian_ring.gaussian_ring_uv_response`).
    sky_components : list of dict, optional
        Sky components of any kind (point, gaussian, disk, gaussian_ring,
        m_ring, crescent, annulus, exponential_disk, tapered_power_law,
        shapelet): ``{"kind", "flux", "ra_dec", <shape parameters>}`` as
        described in :mod:`~astroviper.processing_functions.simulation.sky_components`.
        ``stokes``, the ``[I, Q, U, V]`` of a source, can take the place of ``flux``.
    phase_center_ra_dec : np.ndarray, [n_time | 1, 2], radians
        Phase centre of the array per time (time-varying for mosaics) or fixed.
    beam_models : list
        Antenna beam models
        (:mod:`~astroviper.processing_functions.antenna_beams.beam_models`):
        analytic dicts, beam polynomial datasets and aperture (Zernike) models,
        which have a full Jones matrix.  The distributed application and the node
        task also take an aperture model as its path: ``<name>.arm.zarr`` for the
        default model of a store, or ``<name>.arm.zarr/<model>``.  A model may
        describe only one type of antenna (its attribute ``antenna_type``): give
        every antenna its own with ``beam_model_map``.  A model is evaluated at the
        channel frequencies as they are; outside its frequencies
        or elevations an aperture model is taken at the nearest end, and the
        distributed application warns of it.  The beam of an extended component is
        that at its centre.
    beam_model_map : np.ndarray, [n_antenna] int
        Index into ``beam_models`` for each antenna.
    beam_params : dict, optional
        Beam evaluation parameters: ``mueller_selection``, the row-major indices of
        the elements of the 4x4 Mueller matrix of a baseline to apply, the others
        being zero (default all 16); ``frequency_interpolation``, how an aperture
        model is taken between its frequencies: ``"linear"`` (default) or
        ``"nearest"``; and ``beyond_valid_radius``, the beam of an aperture model
        beyond its valid radius: ``"zero"`` (default) or ``"extrapolate"``, the far
        field of the fitted aperture field, with sidelobes at the right places, but
        not measured there.  Analytic models and beam polynomials always end at their
        own radius.
    pointing_ra_dec : np.ndarray, [n_time | 1, n_antenna | 1, 2], radians, optional
        Direction of the beam centre of every antenna (per time or fixed);
        ``None`` points every antenna at the phase centre.
    antenna_receptor_angle : np.ndarray, [n_antenna], radians, optional
        Angle of receptor X, or of the reference direction of the receptors R and
        L, on every antenna: from the direction of increasing elevation towards
        decreasing azimuth, the sense in which the position angle increases.
        ``None``: 0.  An aperture model belongs to receptors at one angle (see its
        ``provenance``), which must be given here.
    azimuth_axis_position : np.ndarray, [n_antenna, 3], metres, optional
        ITRF geocentric position whose vertical is the azimuth axis of each
        antenna, for its parallactic angle and elevation (see
        :func:`~astroviper.processing_functions.coordinates.calculate_parallactic_angles.azimuth_axis_positions`).
        ``None``: the position of the antenna, which stands on its own horizon.
    uvw_params : dict, optional
        ``auto_correlations`` (bool, default False) and ``w_term`` (bool,
        default True; ``False`` zeroes the ``w`` coordinate before the
        visibilities are computed, the two dimensional approximation without
        the ``w (n - 1)`` phase, so that an imager without w projection can be
        tested against an exactly consistent sky).  The uvw follow the
        archival / VLBI convention adopted by MSv4:
        ``uvw = P(antenna1) - P(antenna2)`` (see
        :func:`~astroviper.processing_functions.simulation.calculate_uvw.calculate_uvw`).
    noise_params : dict, optional
        Thermal-noise system parameters (``casatools.simulator.setnoise`` tsys-manual
        model): ``t_receiver``, ``t_atmos``, ``tau``, ``ant_efficiency``,
        ``spill_efficiency``, ``corr_efficiency``, ``quantization_efficiency``,
        ``t_cmb`` and ``random_seed`` (the noise of a visibility depends only on
        the seed and the indices of its time and channel, not on the chunking);
        ``None`` disables noise (unit weights).
    channel_width : float, Hz, optional
        Channel width used for the noise level, where it defaults to the channel spacing,
        and for ``data_effects_params``.
    integration_time : float, s, optional
        Integration time used for the noise level, where it defaults to the time spacing,
        and for ``data_effects_params``.
    antenna_dish_diameter : np.ndarray, [n_antenna], metres, optional
        Diameter of the main reflector of each antenna
        (``antenna_xds.ANTENNA_DISH_DIAMETER``); it sets the effective area of the
        noise model, ``ant_efficiency * pi * D1 * D2 / 4``.  Required when
        ``noise_params`` is given; the beam models keep their own (effective)
        ``dish_diameter``.
    direction_frame : str
        Astropy frame of all right ascension / declination inputs (``"icrs"`` or ``"fk5"``).
    processing_function_threads : int
        Number of threads handed to the per-processing-function (C++ / FFT)
        kernels. A distributed application resolves ``0`` (auto) once, before
        its checks, to the CPUs per Dask worker thread of the host with the
        fewest, at least 1 (1 where these are not known, as under MPI), and
        warns when a host's worker threads times the count exceed its CPUs
        (see
        :func:`~astroviper.utils.data_partitioning.resolve_processing_function_threads`).
        Node tasks and processing functions do not resolve ``0``; those that
        check the count refuse it. Given a count below 1, a C++ kernel and the
        PSF fit run one thread, and the Python FFTs pass the count to scipy.fft
        and pyfftw, whose scipy interfaces refuse ``0`` and read a negative
        ``n`` (down to ``-os.cpu_count()``) as ``os.cpu_count() + 1 + n``.
        numpy.fft takes no count: under ``"numpy"`` the Python FFTs run one
        thread.
    implementation : {"numpy", "cpp"}
        Visibility kernel implementation: ``"cpp"`` (multithreaded C++, default) or
        ``"numpy"`` (vectorised NumPy reference).  ``vis`` in ``kernels`` applies to
        ``"cpp"`` only.
    random_seed : int, optional
        Overrides ``noise_params["random_seed"]``.
    time_index_offset, frequency_index_offset : int
        Indices of ``time[0]`` and ``frequency[0]`` in the full time and
        frequency axes of the simulation (default 0).  They key the noise of
        each time and channel (see
        :func:`~astroviper.processing_functions.simulation.calculate_noise.calculate_noise`),
        so a block simulated on its own gets the noise it has in the whole.
    sky_model_image : xarray.Dataset, optional
        A sky image added to the components and seen through the same beams: an
        XRADIO image (the path of a FITS, CASA or Zarr image for the distributed
        application and the node task, the opened dataset for the processing
        function) with ``SKY``, the flux density of each pixel in Jy/pixel, in
        one time plane and in Stokes planes; a Stokes plane that it does not have
        is zero. Q and U refer to north at each pixel. ``l, m`` are SIN projected
        about the reference direction of the image, in the frame that the image
        names, or about the phase centre if the image has no reference direction.
        Every channel takes the image channel in which it lies, and an image
        of one channel holds for all. The point sources that an image written with
        ``sky_image_params`` lists are at their exact places, not in its pixels.
        The image is not part of the sky image written with ``sky_image_params``.
    sky_model_image_predict : dict, optional
        How ``sky_model_image`` is predicted: ``{"predict": "dft"}`` (default),
        the exact direct Fourier transform over the non-zero pixels, the w term
        included unless ``uvw_params["w_term"]`` is False; or
        ``{"predict": "gridded", "gridding_kernel_params": ...,
        "fft_padding": 1.2}``, FFT and degridding with an anti-aliasing kernel,
        which has no w term and so needs ``uvw_params["w_term"]`` False. It also
        needs one symmetric beam model for all antennas, pointing at the centre of
        the image, the phase centre; every Mueller element that is not zero; and an
        image in the frame of the simulation with equal steps, ``l = m = 0`` at
        pixel ``n // 2``, more pixels than the gridding kernel has cells, and cells
        that are small enough for the longest baseline. ``fft_padding`` must be at
        least 1.05.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    data_effects_params : dict, optional
        ``data_effects``, as
        :func:`~astroviper.processing_functions.simulation.measured_visibilities.resolve_data_effects_params`
        gives them for the whole observation: the same for every chunk, apart from
        ``pointing_motion``, which has the times of the chunk. ``None`` (default): none.
    kernels : str, dict or None, optional
        Implementations of the compute kernels: the DFT prediction (``dft``),
        the DFT imaging (``dft_image``), the Hogbom and Asp model updates
        (``hogbom``, ``asp``), the uv <-> lm FFTs, and in the model update of
        a mosaic the subtraction of many components by FFTs (``fft``), the
        gridder (``grid``), the gridder with the beams of the antennas (``aw``), the
        gridders with w layers as a whole (``aw_image``, ``w_image``), the
        imaging-weight gridder (``weights``) and the visibilities
        of point sources with the beam of each antenna (``vis``). It does not
        choose the gridding convolution kernel (the table that ``grid``
        convolves with). ``None`` (default) calls the reference kernels, as
        without this parameter. A string selects implementations: an optional
        leading ``<impl>`` for every kernel that has it, then ``<kernel>=<impl>``
        tokens, such as ``"fast"`` or ``"fast,hogbom=gpu"``; kernels not named
        stay ``"ref"``. ``fast`` and ``gpu`` give the reference's results
        bit for bit except ``dft=fast``, ``dft=gpu``, ``fft=gpu``, ``aw=fast``,
        ``aw_image=gpu``, ``w_image=gpu``,
        ``dft_image=fast``, ``dft_image=gpu``, ``vis=fast`` and ``vis=gpu``,
        which agree to rounding, and ``grid=fast`` and ``grid=gpu``, which give
        ``grid=ref1``'s bits on the calls they take; a call they decline (a
        float32 ``weight`` or a strided ``vis_data``, for example: see
        :mod:`astroviper._kernels.fast.grid`) runs the reference as given, on
        ``processing_function_threads`` threads. ``vis=gpu`` calculates in single
        precision only: where double precision is needed, as in the simulator, it
        runs ``vis=fast``.
        ``grid=ref1`` is the reference gridder at one thread, whose grids do
        not change from run to run. A dict holds the string under ``"selection"``
        with the options ``"gpu_min_size"`` (a dict ``{kernel: size}``: for each
        kernel, the size, in its unit, below which a ``gpu`` call of it runs on
        the CPU), ``"gpu_memory_limit"`` (bytes, or a percentage such as
        ``"50%"``, of the device memory; a ``gpu`` call that does not fit in it or
        in the free device memory runs on the CPU) and ``"trace"`` (a directory
        for one JSON line per kernel call); see :mod:`astroviper._kernels`.

    Returns
    -------
    xds : xr.Dataset
        In-memory MSv4-like chunk with ``VISIBILITY[time, baseline_id, frequency,
        polarization]`` (complex128), ``UVW[time, baseline_id, uvw_label]`` (m),
        ``WEIGHT`` and ``FLAG`` (all False), coordinates ``time``, ``frequency``,
        ``polarization``, ``baseline_id``, ``baseline_antenna1_id``/``2_id``,
        ``antenna_id`` and ``parallactic_angle[time, antenna_id]`` (radians, in
        the direction in which each antenna points).
    timing : dict
        ``T_uvw``, ``T_beams``, ``T_visibilities``, ``T_sky_image`` (with a sky
        model image), ``T_noise`` in seconds.
    """
    time = np.asarray(time)
    frequency = np.asarray(frequency, dtype=np.float64)
    polarization = normalize_polarization(polarization)
    antenna_position = np.asarray(antenna_position, dtype=np.float64)
    site_position = np.asarray(site_position, dtype=np.float64)
    beam_model_map = check_beam_model_map(
        beam_model_map, len(beam_models), len(antenna_position)
    )
    params = resolve_beam_params(beam_params)
    uvw_params = {
        "auto_correlations": False,
        "w_term": True,
        **(uvw_params or {}),
    }
    noise = resolve_noise_params(noise_params)
    timing = {}

    start = _time.time()
    velocity = None
    if data_effects_params and "aberration" in data_effects_params["data_effects"]:
        velocity, frequency_factor = array_motion(
            time,
            site_position,
            np.reshape(phase_center_ra_dec, (-1, 2)),
            data_effects_params["frequency_observer"],
        )
    uvw_at = partial(
        calculate_uvw,
        antenna_position,
        site_position,
        phase_center_ra_dec=phase_center_ra_dec,
        auto_correlations=uvw_params["auto_correlations"],
        direction_frame=direction_frame,
        velocity=velocity,
    )
    uvw, antenna1, antenna2 = uvw_at(time)
    if not uvw_params["w_term"]:
        uvw[..., 2] = 0.0
    timing["T_uvw"] = _time.time() - start

    start = _time.time()
    beams_at = partial(
        pack_beam_models,
        beam_models,
        frequency_interpolation=params["frequency_interpolation"],
        beyond_valid_radius=params["beyond_valid_radius"],
    )
    zenith_at = partial(
        calculate_zenith_directions,
        antenna_position=antenna_position
        if azimuth_axis_position is None
        else azimuth_axis_position,
        direction_frame=direction_frame,
    )
    packed_models = beams_at(frequency)
    zenith_direction = zenith_at(time)
    timing["T_beams"] = _time.time() - start

    start = _time.time()
    arguments = {
        "antenna1": antenna1,
        "antenna2": antenna2,
        "polarization": polarization,
        "phase_center_ra_dec": phase_center_ra_dec,
        "beam_model_map": beam_model_map,
        "mueller_selection": params["mueller_selection"],
        "antenna_receptor_angle": antenna_receptor_angle,
        "processing_function_threads": processing_function_threads,
        "implementation": implementation,
        "kernels": kernels,
    }
    if data_effects_params is None:
        visibilities_of = partial(
            calculate_visibilities,
            uvw=uvw,
            frequency=frequency,
            pointing_ra_dec=pointing_ra_dec,
            packed_beam_models=packed_models,
            zenith_direction=zenith_direction,
            **arguments,
        )
    else:
        scale = 1.0
        if velocity is not None:
            phase_centers = np.reshape(phase_center_ra_dec, (-1, 2))
            scale = apparent_uvw_scale(velocity, phase_centers, frequency_factor)
            scale = scale[:, None]
            arguments["measurement_effects"] = {
                "array_velocity": velocity,
                "frequency_factor": frequency_factor,
            }
        samples = make_samples(
            time,
            frequency,
            pointing_ra_dec,
            channel_width,
            integration_time,
            data_effects_params,
            uvw_at=lambda time: scale * uvw_at(time)[0],
            zenith_at=zenith_at,
            beams_at=beams_at,
        )
        # The data are corrected for the angles in the middle of the integrations.
        angle = calculate_parallactic_angles(
            zenith_direction, np.reshape(phase_center_ra_dec, (-1, 1, 2)), velocity
        )
        if antenna_receptor_angle is not None:
            angle = angle + antenna_receptor_angle
        visibilities_of = partial(
            sum_of_samples, samples, corrected_angle=angle, **arguments
        )
    visibility = visibilities_of(
        point_source_flux=point_source_flux,
        point_source_ra_dec=point_source_ra_dec,
        gaussian_source_flux=gaussian_source_flux,
        gaussian_source_ra_dec=gaussian_source_ra_dec,
        gaussian_source_shape=gaussian_source_shape,
        disk_source_flux=disk_source_flux,
        disk_source_ra_dec=disk_source_ra_dec,
        disk_source_shape=disk_source_shape,
        disk_source_limb_darkening=disk_source_limb_darkening,
        gaussian_ring_source_flux=gaussian_ring_source_flux,
        gaussian_ring_source_ra_dec=gaussian_ring_source_ra_dec,
        gaussian_ring_source_shape=gaussian_ring_source_shape,
        sky_components=sky_components,
    )
    timing["T_visibilities"] = _time.time() - start

    if sky_model_image is not None:
        start = _time.time()
        sky_model_image, listed_sources = part_point_sources(
            sky_model_image, frequency, polarization, direction_frame
        )
        if listed_sources:
            visibility += visibilities_of(**listed_sources)
        prediction = resolve_sky_image_prediction(
            sky_model_image,
            sky_model_image_predict,
            frequency,
            polarization,
            phase_center_ra_dec,
            pointing_ra_dec,
            packed_models,
            beam_model_map,
            params["mueller_selection"],
            direction_frame,
            uvw_params["w_term"],
            data_effects_params and data_effects_params["data_effects"],
        )
        visibility += _sky_image_visibilities(
            sky_model_image,
            prediction,
            visibilities_of,
            uvw,
            frequency,
            polarization,
            beam_models[beam_model_map[0]],
            phase_center_ra_dec,
            direction_frame,
            processing_function_threads,
            fft_backend,
            kernels=kernels,
        )
        timing["T_sky_image"] = _time.time() - start

    start = _time.time()
    if noise is not None:
        if channel_width is None:
            channel_width = (
                float(np.abs(frequency[1] - frequency[0]))
                if frequency.size > 1
                else None
            )
        if integration_time is None:
            t_numeric = (
                time.astype(np.float64)
                if np.issubdtype(time.dtype, np.number)
                else None
            )
            integration_time = (
                float(t_numeric[1] - t_numeric[0])
                if t_numeric is not None and t_numeric.size > 1
                else None
            )
        if channel_width is None or integration_time is None:
            raise ValueError(
                "channel_width and integration_time are required for the noise model."
            )
        if antenna_dish_diameter is None:
            raise ValueError("antenna_dish_diameter is required for the noise model.")
        seed = random_seed if random_seed is not None else noise.get("random_seed")
        noise_values, weight, _ = calculate_noise(
            visibility.shape,
            antenna_dish_diameter,
            antenna1,
            antenna2,
            channel_width,
            integration_time,
            noise,
            auto_correlations=uvw_params["auto_correlations"],
            random_seed=seed,
            time_index_offset=time_index_offset,
            frequency_index_offset=frequency_index_offset,
            polarization_index=polarization_index(polarization),
        )
        visibility = visibility + noise_values
    else:
        weight = np.ones(visibility.shape, dtype=np.float64)
    timing["T_noise"] = _time.time() - start

    pointing = (
        np.reshape(phase_center_ra_dec, (-1, 1, 2))
        if pointing_ra_dec is None
        else pointing_ra_dec
    )
    parallactic_angle = calculate_parallactic_angles(zenith_direction, pointing)
    xds = xr.Dataset(
        {
            "VISIBILITY": (
                ("time", "baseline_id", "frequency", "polarization"),
                visibility,
            ),
            "UVW": (("time", "baseline_id", "uvw_label"), uvw),
            "WEIGHT": (("time", "baseline_id", "frequency", "polarization"), weight),
            "FLAG": (
                ("time", "baseline_id", "frequency", "polarization"),
                np.zeros(visibility.shape, dtype=bool),
            ),
        },
        coords={
            "time": time,
            "baseline_id": np.arange(len(antenna1)),
            "baseline_antenna1_id": ("baseline_id", antenna1),
            "baseline_antenna2_id": ("baseline_id", antenna2),
            "frequency": frequency,
            "polarization": np.array(polarization, dtype=str),
            "uvw_label": ["u", "v", "w"],
            "antenna_id": np.arange(antenna_position.shape[0]),
            "parallactic_angle": (("time", "antenna_id"), parallactic_angle),
        },
    )
    xds["VISIBILITY"].attrs.update({"type": "quantity", "units": "Jy"})
    xds["UVW"].attrs.update({"type": "uvw", "units": "m", "frame": direction_frame})
    return xds, timing
