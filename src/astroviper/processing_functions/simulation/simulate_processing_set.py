"""Simulate one in-memory chunk of visibilities (uvw → beams → DFT → noise)."""

from __future__ import annotations

import time as _time

import numpy as np
import xarray as xr

from astroviper.processing_functions.antenna_beams.jones_beams import (
    evaluate_beam_models,
    pack_beam_models,
    resolve_beam_params,
)
from astroviper.processing_functions.simulation.calculate_noise import (
    calculate_noise,
    resolve_noise_params,
)
from astroviper.processing_functions.simulation.calculate_uvw import calculate_uvw
from astroviper.processing_functions.simulation.calculate_visibilities import (
    calculate_visibilities,
)
from astroviper.utils.param_docs import shares_param_docs
from astroviper.utils.polarization_labels import (
    normalize_polarization,
    polarization_index,
)


def _sky_image_visibilities(
    sky_image,
    sky_image_predict,
    uvw,
    frequency,
    polarization,
    packed_models,
    beam_model_map,
    pointing_ra_dec,
    w_term,
    processing_function_threads,
    fft_backend,
    *,
    kernels: str | dict | None = None,
):
    """Visibilities of ``sky_image`` through the one beam of every antenna.

    Parameters
    ----------
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    from astroviper.processing_functions.antenna_beams.symmetric_beams import (
        symmetric_beam_response,
    )
    from astroviper.processing_functions.simulation.sky_image_visibilities import (
        sky_image_visibilities,
    )

    predict = {"predict": "dft", **(sky_image_predict or {})}
    if predict["predict"] == "gridded" and w_term:
        raise ValueError(
            'sky_model_image_predict "gridded" has no w term: simulate with '
            'uvw_params={"w_term": False} or use "dft".'
        )
    models = np.unique(beam_model_map)
    if models.size != 1 or pointing_ra_dec is not None:
        raise NotImplementedError(
            "a sky image is simulated through one beam model shared by every "
            "antenna, pointing at the phase centre."
        )
    l, m = np.meshgrid(sky_image.l.values, sky_image.m.values, indexing="ij")
    primary_beam = symmetric_beam_response(
        packed_models[int(models[0])],
        l[None],
        m[None],
        frequency[:, None, None],
        ipower=2,
    )
    return sky_image_visibilities(
        sky_image,
        uvw,
        frequency,
        polarization,
        primary_beam=primary_beam,
        predict=predict["predict"],
        gridding_kernel_params=predict.get("gridding_kernel_params"),
        fft_padding=predict.get("fft_padding", 1.2),
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        kernels=kernels,
    )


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
    fft_backend: str = "pyfftw",
    *,
    kernels: str | dict | None = None,
) -> tuple[xr.Dataset, dict]:
    """Simulate the visibilities of a sky of analytic components for a block of times and channels.

    This is the science function behind the ``simulate_processing_set`` node task and
    distributed application: it computes the baseline ``uvw`` coordinates,
    evaluates the antenna beam models (parallactic angles, Zernike → Jones
    images), runs the direct-Fourier-transform visibility kernel and optionally
    adds thermal noise.  It does no I/O.

    Parameters
    ----------
    time : np.ndarray, [n_time]
        UTC times of the chunk as unix seconds (MSv4 ``time`` coordinate) or ISO strings.
    frequency : np.ndarray, [n_frequency], Hz
        Channel frequencies of the chunk.
    polarization : list of str
        MSv4 polarization labels to simulate, a subset of one instrumental basis
        (``["RR", "RL", "LR", "LL"]`` or ``["XX", "XY", "YX", "YY"]``).
    antenna_position : np.ndarray, [n_antenna, 3], metres
        ITRF geocentric antenna positions (``antenna_xds.ANTENNA_POSITION``).
    site_position : np.ndarray, [3], metres
        ITRF geocentric array reference position used for uvw and parallactic angles.
    point_source_flux : np.ndarray, [n_source, n_time | 1, n_frequency | 1, 4], Jy, or None
        Flux of every point source in the four instrumental correlations
        (``RR, RL, LR, LL`` or ``XX, XY, YX, YY``); singleton time/frequency axes
        broadcast.  Real, or complex with conjugate cross hands (``XY = U + iV``,
        ``YX = U - iV``; ``RL = Q + iU``, ``LR = Q - iU``).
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
    phase_center_ra_dec : np.ndarray, [n_time | 1, 2], radians
        Phase centre of the array per time (time-varying for mosaics) or fixed.
    beam_models : list
        Antenna beam models: analytic dicts, aperture (Zernike) coefficient
        datasets, beam polynomial datasets or Jones image datasets
        (see ``astroviper.processing_functions.antenna_beams.beam_models``).
    beam_model_map : np.ndarray, [n_antenna] int
        Index into ``beam_models`` for each antenna.
    beam_params : dict, optional
        Beam evaluation parameters: ``mueller_selection`` (row-major indices of the
        4x4 Mueller elements to apply, default ``[0, 5, 10, 15]``), ``pa_radius``
        (rad; parallactic-angle spacing of the Zernike beam images, default 0.2),
        ``image_size`` (Zernike beam image size, default ``[1000, 1000]``),
        ``fov_scaling`` (beam image extent in units of the beam cut radius,
        default 4) and ``zernike_freq_interp`` (default ``"nearest"``).
    pointing_ra_dec : np.ndarray, [n_time | 1, n_antenna | 1, 2], radians, optional
        Antenna pointing directions; ``None`` points every antenna at the phase centre.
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
        Channel width used for the noise level; defaults to the channel spacing.
    integration_time : float, s, optional
        Integration time used for the noise level; defaults to the time spacing.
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
        ``"numpy"`` (vectorised NumPy reference).
    random_seed : int, optional
        Overrides ``noise_params["random_seed"]``.
    time_index_offset, frequency_index_offset : int
        Indices of ``time[0]`` and ``frequency[0]`` in the full time and
        frequency axes of the simulation (default 0).  They key the noise of
        each time and channel (see
        :func:`~astroviper.processing_functions.simulation.calculate_noise.calculate_noise`),
        so a block simulated on its own gets the noise it has in the whole.
    sky_model_image : xarray.Dataset, optional
        A sky image added to the components: an XRADIO image (the path of a
        FITS, CASA or Zarr image for the distributed application and the node
        task, the opened dataset for the processing function) with ``SKY`` in Jy
        per pixel, Stokes ``I`` (or the two Stokes planes of the parallel hands,
        or ``I, Q, U, V``) and ``l, m`` about the phase centre. Every channel
        takes the image channel nearest in frequency. It is seen through the
        power beam of the one beam model of every antenna, which must point at
        the phase centre (``pointing_ra_dec`` None). It is not part of the sky
        image written with ``sky_image_params``.
    sky_model_image_predict : dict, optional
        How ``sky_model_image`` is predicted: ``{"predict": "dft"}`` (default),
        the exact direct Fourier transform over the non-zero pixels, the w term
        included unless ``uvw_params["w_term"]`` is False; or
        ``{"predict": "gridded", "gridding_kernel_params": ...,
        "fft_padding": 1.2}``, FFT and degridding with an anti-aliasing kernel,
        which has no w term and so needs ``uvw_params["w_term"]`` False.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "pyfftw"
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    kernels : str, dict or None, optional
        Implementations of the compute kernels: the DFT prediction (``dft``),
        the DFT imaging (``dft_image``), the Hogbom and Asp model updates
        (``hogbom``, ``asp``), the uv <-> lm FFTs (``fft``), the gridder
        (``grid``) and the imaging-weight gridder (``weights``). It does not
        choose the gridding convolution kernel (the table that ``grid``
        convolves with). ``None`` (default) calls the reference kernels, as
        without this parameter. A string selects implementations: an optional
        leading ``<impl>`` for every kernel that has it, then ``<kernel>=<impl>``
        tokens, such as ``"fast"`` or ``"fast,hogbom=gpu"``; kernels not named
        stay ``"ref"``. ``fast`` and ``gpu`` give the reference's results
        bit for bit except ``dft=fast``, ``dft=gpu``, ``fft=gpu``,
        ``dft_image=fast`` and ``dft_image=gpu``, which agree to rounding, and
        ``grid=fast`` and ``grid=gpu``, which give ``grid=ref1``'s bits on the
        calls they take; a call they decline (a float32 ``weight`` or a strided
        ``vis_data``, for example: see :mod:`astroviper._kernels.fast.grid`) runs
        the reference as given, on ``processing_function_threads`` threads.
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
        ``polarization``, ``baseline_id``, ``baseline_antenna1_id``/``2_id`` and
        ``parallactic_angle``.
    timing : dict
        ``T_uvw``, ``T_beams``, ``T_visibilities``, ``T_sky_image`` (with a sky
        model image), ``T_noise`` in seconds.
    """
    time = np.asarray(time)
    frequency = np.asarray(frequency, dtype=np.float64)
    polarization = normalize_polarization(polarization)
    pol_index = polarization_index(polarization)
    antenna_position = np.asarray(antenna_position, dtype=np.float64)
    site_position = np.asarray(site_position, dtype=np.float64)
    beam_model_map = np.asarray(beam_model_map, dtype=np.int64)
    params = resolve_beam_params(beam_params)
    uvw_params = {
        "auto_correlations": False,
        "w_term": True,
        **(uvw_params or {}),
    }
    noise = resolve_noise_params(noise_params)
    timing = {}

    start = _time.time()
    uvw, antenna1, antenna2 = calculate_uvw(
        antenna_position,
        site_position,
        time,
        phase_center_ra_dec,
        auto_correlations=uvw_params["auto_correlations"],
        direction_frame=direction_frame,
    )
    if not uvw_params["w_term"]:
        uvw[..., 2] = 0.0
    timing["T_uvw"] = _time.time() - start

    start = _time.time()
    evaluated_models, parallactic_angle = evaluate_beam_models(
        beam_models,
        time,
        frequency,
        phase_center_ra_dec,
        site_position,
        params,
        direction_frame,
        fft_backend=fft_backend,
    )
    packed_models = pack_beam_models(evaluated_models)
    timing["T_beams"] = _time.time() - start

    start = _time.time()
    visibility = calculate_visibilities(
        uvw,
        antenna1,
        antenna2,
        frequency,
        pol_index,
        point_source_flux,
        point_source_ra_dec,
        phase_center_ra_dec,
        pointing_ra_dec,
        beam_model_map,
        packed_models,
        parallactic_angle,
        params["mueller_selection"],
        processing_function_threads=processing_function_threads,
        implementation=implementation,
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
        visibility = visibility + _sky_image_visibilities(
            sky_model_image,
            sky_model_image_predict,
            uvw,
            frequency,
            polarization,
            packed_models,
            beam_model_map,
            pointing_ra_dec,
            uvw_params["w_term"],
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
        )
        visibility = visibility + noise_values
    else:
        weight = np.ones(visibility.shape, dtype=np.float64)
    timing["T_noise"] = _time.time() - start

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
            "parallactic_angle": ("time", parallactic_angle),
        },
    )
    xds["VISIBILITY"].attrs.update({"type": "quantity", "units": "Jy"})
    xds["UVW"].attrs.update({"type": "uvw", "units": "m", "frame": direction_frame})
    return xds, timing
