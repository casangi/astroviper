"""Node task: simulate one ``(time, frequency)`` chunk and write it into an MSv4 store."""

from __future__ import annotations

import time as _time

import numpy as np
import toolviper.utils.logger as logger

from astroviper.utils.param_docs import shares_param_docs
from astroviper.utils.task_records import execution_identity


def _slice_time_axis(array, axis: int, time_slice: slice):
    """Slice ``axis`` of ``array`` with ``time_slice`` unless that axis is a singleton."""
    if array is None:
        return None
    array = np.asarray(array)
    if array.shape[axis] == 1:
        return array
    index = [slice(None)] * array.ndim
    index[axis] = time_slice
    return array[tuple(index)]


@shares_param_docs
def simulate_processing_set(
    ms_path: str,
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
    task_coords: dict | None = None,
    data_selection: dict | None = None,
    task_id: int = 0,
    graph_mode: bool = True,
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
    sky_model_image: str | None = None,
    sky_model_image_predict: dict | None = None,
    io_engine: str = "chunk",
    fft_backend: str = "scipy",
    *,
    kernels: str | dict | None = None,
):
    """Simulate the visibilities of one time/frequency chunk and write them to disk.

    The chunk is defined by ``task_coords`` (GraphVIPER): ``task_coords["time"]``
    and ``task_coords["frequency"]`` carry the coordinate values and the slices
    into the full axes, which are used to cut the time/frequency dependent
    inputs (the source fluxes and positions, ``phase_center_ra_dec``,
    ``pointing_ra_dec``).  The simulated ``VISIBILITY``,
    ``UVW``, ``WEIGHT`` and ``FLAG`` are region-written into the MSv4 created by the
    distributed application.

    Parameters
    ----------
    ms_path : str
        Path of the (pre-created, empty) MSv4 group ``<ps_store>/<ms_name>``.
    polarization : list of str
        MSv4 polarization labels to simulate, a subset of one instrumental basis
        (``["RR", "RL", "LR", "LL"]`` or ``["XX", "XY", "YX", "YY"]``).
    antenna_position : np.ndarray, [n_antenna, 3], metres
        ITRF geocentric antenna positions.
    site_position : np.ndarray, [3], metres
        ITRF geocentric array reference position.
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
    sky_model_image : str, optional
        A sky image added to the components and seen through the same beams: an
        XRADIO image (the path of a FITS, CASA or Zarr image for the distributed
        application and the node task, the opened dataset for the processing
        function) with ``SKY``, the flux density of each pixel in Jy/pixel, in
        one time plane and in Stokes planes; a Stokes plane that it does not have
        is zero. Q and U refer to north at each pixel. ``l, m`` are SIN projected
        about the reference direction of the image, in the frame that the image
        names, or about the phase centre if the image has no reference direction.
        Every channel takes the image channel in which it lies, and an image
        of one channel holds for all. The image is not part of the sky image
        written with ``sky_image_params``.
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
    io_engine : {"chunk", "xradio"}, optional
        I/O engine of the node tasks. ``"chunk"`` reads and writes Zarr chunk
        blobs (and FITS data blocks) directly by byte offset
        (:mod:`astroviper.utils.io.chunk_io`); ``"xradio"`` reads with XRADIO's
        loaders and xarray and writes with zarr-python. A Measurement Set v2
        and CASA or FITS images are read through XRADIO by both. Default
        ``"chunk"``.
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
        being zero (default all 16), and ``frequency_interpolation``, how an
        aperture model is taken between its frequencies: ``"linear"`` (default) or
        ``"nearest"``.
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
        Channel width used for the noise level.
    integration_time : float, s, optional
        Integration time used for the noise level.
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
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    task_coords : dict
        Per-chunk coordinate mapping; ``task_coords[<parallel dim>]`` supplies
        this chunk's parallel coordinate values (``"data"``) and its
        ``"slice"`` into the full output array (for cube imaging the
        parallel dim is ``frequency``).
    data_selection : dict
        GraphVIPER data selection (unused: the simulator has no input data).
    task_id : int
        Identifier of the parallel chunk being processed.
    graph_mode : bool
        If ``False`` the simulated chunk dataset is returned instead of being
        written to ``ms_path`` (testing / interactive use).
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
    dict or xr.Dataset
        In graph mode ``{"timing_node_tasks": pandas.DataFrame}``, one timing
        row (``task_id``, ``T_uvw``, ``T_beams``, ``T_visibilities``,
        ``T_noise``, ``T_write``, ``T_simulate_task``, the wall clock anchor
        ``start_unixtime`` and the execution identity ``hostname``,
        ``process_pid``, ``thread_native_id``, ``worker_name``, as the imaging
        node task records them); a dict, so that graphviper's resource monitor
        can attach its series. The chunk dataset when ``graph_mode=False``.
    """

    import pandas as pd

    from astroviper.processing_functions.simulation.simulate_processing_set import (
        simulate_processing_set as simulate_processing_set_pf,
    )
    from astroviper.utils.io.antenna_response_model import (
        load_antenna_response_model,
    )
    from astroviper.utils.io.measurement_set_v4 import (
        write_visibility_chunk_to_disk,
    )

    task_start = _time.time()
    time_chunk = np.asarray(task_coords["time"]["data"])
    frequency_chunk = np.asarray(task_coords["frequency"]["data"], dtype=np.float64)
    time_slice = task_coords["time"]["slice"]
    frequency_slice = task_coords["frequency"]["slice"]

    flux_chunk = _slice_time_axis(point_source_flux, 1, time_slice)
    flux_chunk = _slice_time_axis(flux_chunk, 2, frequency_slice)
    source_chunk = _slice_time_axis(point_source_ra_dec, 0, time_slice)
    gaussian_flux_chunk = _slice_time_axis(gaussian_source_flux, 1, time_slice)
    gaussian_flux_chunk = _slice_time_axis(gaussian_flux_chunk, 2, frequency_slice)
    gaussian_source_chunk = _slice_time_axis(gaussian_source_ra_dec, 0, time_slice)
    disk_flux_chunk = _slice_time_axis(disk_source_flux, 1, time_slice)
    disk_flux_chunk = _slice_time_axis(disk_flux_chunk, 2, frequency_slice)
    disk_source_chunk = _slice_time_axis(disk_source_ra_dec, 0, time_slice)
    ring_flux_chunk = _slice_time_axis(gaussian_ring_source_flux, 1, time_slice)
    ring_flux_chunk = _slice_time_axis(ring_flux_chunk, 2, frequency_slice)
    ring_source_chunk = _slice_time_axis(gaussian_ring_source_ra_dec, 0, time_slice)
    components_chunk = None
    if sky_components:
        from astroviper.processing_functions.simulation.sky_components import (
            normalize_sky_components,
            slice_sky_components,
        )

        components_chunk = slice_sky_components(
            normalize_sky_components(sky_components), time_slice, frequency_slice
        )
    model_image = None
    if sky_model_image is not None:
        from astroviper.node_tasks.load_data import load_image

        model_image = load_image(io_engine, sky_model_image).load()
    beam_models = [
        load_antenna_response_model(model) if isinstance(model, str) else model
        for model in beam_models
    ]
    phase_center_chunk = _slice_time_axis(phase_center_ra_dec, 0, time_slice)
    pointing_chunk = _slice_time_axis(pointing_ra_dec, 0, time_slice)

    logger.debug(
        f"simulate_processing_set task {task_id}: {len(time_chunk)} times x "
        f"{len(frequency_chunk)} channels"
    )
    xds, timing = simulate_processing_set_pf(
        time_chunk,
        frequency_chunk,
        polarization,
        antenna_position,
        site_position,
        flux_chunk,
        source_chunk,
        phase_center_chunk,
        beam_models,
        beam_model_map,
        beam_params=beam_params,
        pointing_ra_dec=pointing_chunk,
        antenna_receptor_angle=antenna_receptor_angle,
        azimuth_axis_position=azimuth_axis_position,
        uvw_params=uvw_params,
        noise_params=noise_params,
        channel_width=channel_width,
        integration_time=integration_time,
        antenna_dish_diameter=antenna_dish_diameter,
        direction_frame=direction_frame,
        processing_function_threads=processing_function_threads,
        implementation=implementation,
        time_index_offset=time_slice.start or 0,
        frequency_index_offset=frequency_slice.start or 0,
        gaussian_source_flux=gaussian_flux_chunk,
        gaussian_source_ra_dec=gaussian_source_chunk,
        gaussian_source_shape=gaussian_source_shape,
        disk_source_flux=disk_flux_chunk,
        disk_source_ra_dec=disk_source_chunk,
        disk_source_shape=disk_source_shape,
        disk_source_limb_darkening=disk_source_limb_darkening,
        gaussian_ring_source_flux=ring_flux_chunk,
        gaussian_ring_source_ra_dec=ring_source_chunk,
        gaussian_ring_source_shape=gaussian_ring_source_shape,
        sky_components=components_chunk,
        sky_model_image=model_image,
        sky_model_image_predict=sky_model_image_predict,
        fft_backend=fft_backend,
        kernels=kernels,
    )
    if not graph_mode:
        return xds

    start = _time.time()
    # UVW does not depend on frequency: only the first frequency chunk writes it.
    variables = ["VISIBILITY", "WEIGHT", "FLAG"]
    if (frequency_slice.start or 0) == 0:
        variables.append("UVW")
    if io_engine == "chunk":
        from astroviper.utils.io import chunk_io

        chunk_io.write_zarr(
            ms_path,
            [name.lower() for name in variables],
            task_coords,
            xds[variables],
            processing_function_threads=processing_function_threads,
        )
    else:
        write_visibility_chunk_to_disk(ms_path, task_coords, xds[variables])
    timing["T_write"] = _time.time() - start
    timing["T_simulate_task"] = _time.time() - task_start

    row = {
        "task_id": task_id,
        "n_time": len(time_chunk),
        "n_frequency": len(frequency_chunk),
        **timing,
        "start_unixtime": task_start,
        **execution_identity(),
    }
    return {"timing_node_tasks": pd.DataFrame([row])}
