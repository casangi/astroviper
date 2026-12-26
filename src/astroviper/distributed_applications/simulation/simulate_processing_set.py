"""Distributed application: simulate an interferometric observation into an MSv4 processing set."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import toolviper.utils.parameter
import xarray as xr
from numcodecs import Blosc

from astroviper.utils.param_docs import shares_param_docs
from astroviper.utils.task_records import gather_timing

# The toolviper parameter-check schema lives next to this module.
_PARAM_CONFIG_DIR = os.path.dirname(__file__)

# Memory of the Jones matrices that the C++ visibility kernel holds at a time
# (kBlockBytes in visibility_kernel.hpp).
_KERNEL_BLOCK_BYTES = 16 << 20
# Pairs of a time and two antennas whose uvw the driver holds at a time.
_UVW_BLOCK_ROWS = 1 << 21

DISTRIBUTED_APPLICATION_TIMING_PHASES = [
    (
        "DISTRIBUTED APPLICATION (driver)",
        None,
        [
            ("build coordinates + MSv4 metadata", "T_make_coordinates"),
            (
                "determine chunks + parallel coords",
                "T_determine_chunks_and_parallel_coords",
            ),
            ("write sky image", "T_write_sky_image"),
            ("create empty MSv4 on disk", "T_create_empty_measurement_set"),
            ("interpolate data coords", "T_interpolate_data_coords"),
            ("create map/reduce graph", "T_create_map_reduce_graph"),
            ("get compute resources", "T_get_compute_resources"),
            ("generate dask graph", "T_generate_dask_graph"),
            ("compute dask graph", "T_compute_dask_graph"),
            ("consolidate metadata + schema check", "T_consolidate_metadata"),
            ("write MSv2 (arcae)", "T_write_ms_v2"),
        ],
    ),
]


def combine_timing_data_frames(input_data, input_params):
    """GraphVIPER reducer: the timing rows of all tasks.

    Parameters
    ----------
    input_data : list of dict
        Results of node tasks or of this function.
    input_params : dict
        Unused; present for the GraphVIPER reduce signature.

    Returns
    -------
    dict
        ``timing_node_tasks``, one row per task with the series of the resource
        monitor, if any, as columns.
    """
    return {"timing_node_tasks": gather_timing(input_data)[0]}


@shares_param_docs
@toolviper.utils.parameter.validate(
    config_dir=_PARAM_CONFIG_DIR, add_data_type=xr.Dataset
)
def simulate_processing_set(
    ps_store: str,
    antenna_xds: xr.Dataset,
    time_params: dict,
    frequency_params: dict,
    polarization: list,
    phase_center_ra_dec: np.ndarray | list,
    beam_models: list,
    beam_model_map: np.ndarray | list,
    sky_components: list | None = None,
    sky_model_image: str | None = None,
    sky_model_image_predict: dict | None = None,
    io_engine: str = "chunk",
    point_source_flux: np.ndarray | list | None = None,
    point_source_ra_dec: np.ndarray | list | None = None,
    beam_params: dict | None = None,
    field_name: list | str | None = None,
    pointing_ra_dec: np.ndarray | list | None = None,
    parallactic_angle_site: str | None = None,
    uvw_params: dict | None = None,
    noise_params: dict | None = None,
    gaussian_source_flux: np.ndarray | list | None = None,
    gaussian_source_ra_dec: np.ndarray | list | None = None,
    gaussian_source_shape: np.ndarray | list | None = None,
    disk_source_flux: np.ndarray | list | None = None,
    disk_source_ra_dec: np.ndarray | list | None = None,
    disk_source_shape: np.ndarray | list | None = None,
    disk_source_limb_darkening: np.ndarray | list | None = None,
    gaussian_ring_source_flux: np.ndarray | list | None = None,
    gaussian_ring_source_ra_dec: np.ndarray | list | None = None,
    gaussian_ring_source_shape: np.ndarray | list | None = None,
    ms_v2_path: str | None = None,
    sky_image_params: dict | None = None,
    direction_frame: str = "icrs",
    ms_name: str | None = None,
    n_time_chunks: int | None = None,
    n_frequency_chunks: int | None = None,
    processing_function_threads: int = 1,
    implementation: str = "cpp",
    compressor: Any = None,
    overwrite: bool = False,
    compute_backend: str = "dask",
    mpi_cluster_setup: dict | None = None,
    thread_info: dict | None = None,
    check_schema: bool = True,
    monitor_resources_seconds: float | None = None,
    report: str | None = None,
    fft_backend: str = "scipy",
    *,
    data_effects: list[str] | None = None,
    kernels: str | dict | None = None,
) -> dict:
    """Simulate the visibilities of a sky of analytic components and write them as an MSv4 processing set.

    Builds the time/frequency axes and all MSv4 metadata, creates the empty
    MSv4 (one spectral window, one polarization setup, one or more fields) in
    a new or existing processing set on disk, maps the
    ``simulate_processing_set`` node task over ``(time, frequency)`` chunks with
    GraphVIPER (each task computes uvw, beams, the visibility DFT and noise for
    its chunk and region-writes ``VISIBILITY``, ``UVW``, ``WEIGHT``, ``FLAG``),
    computes the graph and validates the result against the MSv4 schema.

    The visibilities are corrected for the parallactic angle and the angle of the
    receptors at the phase centre: a source there, seen by antennas that point at
    it, has the visibility of its flux in receptors at position angle 0
    (:mod:`~astroviper.processing_functions.simulation.calculate_visibilities`).
    Without ``data_effects`` they are those of the middle of each integration and
    channel, without time and bandwidth smearing.

    Parameters
    ----------
    ps_store : str
        Output processing-set directory (conventionally ``<name>.ps.zarr``).
        The MSv4 is added to an existing processing set, so calls with
        different ``ms_name`` (by default, different spectral windows) write
        into one processing set.
    antenna_xds : xr.Dataset
        MSv4 antenna dataset describing the array, e.g. from
        :func:`astroviper.processing_functions.simulation.telescope_layout.read_telescope_layout`.  Its
        ``overall_telescope_name`` selects the array reference position of the
        uvw via
        :func:`astroviper.processing_functions.coordinates.observatories.observatory_position`.  Its
        ``polarization_type`` must hold the receptors of ``polarization``, and
        ``ANTENNA_RECEPTOR_ANGLE`` sets their angle on the antennas.  With
        ``noise_params`` its ``ANTENNA_DISH_DIAMETER`` is required and sets the
        collecting area.  Its ``mount`` sets how an antenna turns on the sky:
        an aperture model needs ``"ALT-AZ"``, and ``pointing_ra_dec`` needs
        ``"ALT-AZ"`` or ``"EQUATORIAL"``.
    time_params : dict
        ``time_start`` (``"YYYY-MM-DDTHH:MM:SS.SSS"`` UTC), ``time_delta`` (s,
        integration time) and ``n_samples``.
    frequency_params : dict
        ``freq_start`` (Hz), ``freq_delta`` (Hz), ``n_channels`` and optionally
        ``channel_width`` (Hz), ``spectral_window_name``, ``observer``,
        ``spectral_window_intents``.
    polarization : list of str
        MSv4 polarization labels to simulate, a subset of one instrumental basis
        (``["RR", "RL", "LR", "LL"]`` or ``["XX", "XY", "YX", "YY"]``).
    sky_components : list of dict, optional
        Sky components of any kind (point, gaussian, disk, gaussian_ring,
        m_ring, crescent, annulus, exponential_disk, tapered_power_law,
        shapelet): ``{"kind", "flux", "ra_dec", <shape parameters>}`` as
        described in :mod:`~astroviper.processing_functions.simulation.sky_components`.
        ``stokes``, the ``[I, Q, U, V]`` of a source, can take the place of ``flux``.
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
    io_engine : {"chunk", "xradio"}, optional
        I/O engine of the node tasks. ``"chunk"`` reads and writes Zarr chunk
        blobs (and FITS data blocks) directly by byte offset
        (:mod:`astroviper.utils.io.chunk_io`); ``"xradio"`` reads with XRADIO's
        loaders and xarray and writes with zarr-python. A Measurement Set v2
        and CASA or FITS images are read through XRADIO by both. Default
        ``"chunk"``.
    point_source_flux : np.ndarray, [n_source, n_time | 1, n_frequency | 1, 4], Jy, optional
        Flux density of every point source in the four instrumental correlations
        (``RR, RL, LR, LL`` or ``XX, XY, YX, YY``) of receptors at position angle 0;
        singleton time/frequency axes broadcast.  Real, or complex with conjugate
        cross hands (``XY = U + iV``, ``YX = U - iV``; ``RL = Q + iU``,
        ``LR = Q - iU``).  Q and U refer to north at the source (IAU).
    point_source_ra_dec : np.ndarray, [n_time | 1, n_source, 2], radians, optional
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
    ms_v2_path : str, optional
        Additionally write the simulated MSv4 as a CASA Measurement Set v2 at
        this path via the optional `arcae <https://github.com/ska-sa/arcae>`_
        backend (``utils.io.measurement_set_v2.write_measurement_set_v2``).
        Default ``None`` (no MSv2 output).
    sky_image_params : dict, optional
        Also write the simulated sky itself (every component, no primary
        beam) as an XRADIO image (Zarr) with the data variable ``SKY`` in
        Jy/pixel on the imager's grid, so that imaging results can be
        compared with the truth pixel by pixel: ``{"image_store": path (not
        inside ps_store), "image_size": [n_l, n_m], "cell_size": [dl, dm] (radians, the
        ``image_params`` convention of ``image_cube_single_field``),
        "phase_direction": [ra, dec] radians (default: the phase centre),
        "polarization_coords": Stokes labels (default those that the
        simulated correlations hold: all four for four correlations, I and V
        for RR and LL, I and Q for XX and YY, I for one), "time_index": which
        time sample of time-dependent fluxes and positions to draw
        (default 0)}``.  Point sources are added to the pixel they fall in,
        and their exact places are kept beside the pixels
        (``POINT_SOURCE_FLUX`` and ``POINT_SOURCE_RA_DEC``;
        :mod:`~astroviper.processing_functions.visibility_prediction.point_source_list`):
        the comparison of an image with this sky needs them.
        For an extended component the value of a pixel is the integral of the
        brightness over it; the transform of the image is thus the visibility
        for ``w = 0`` times ``sinc(u dl) sinc(v dm)``: simulate from the
        components, not from this image.  The attribute ``pixels_hold_integrals``
        of ``SKY`` tells this to the comparison of an image with the true sky:
        delete it for images of data that are simulated from this image.
        Stokes V (linear feeds) or U (circular feeds) needs complex cross-hand
        fluxes and is zero otherwise.  Q and U refer to north at each pixel;
        those of an image made from the visibilities refer to north at the
        phase centre, carried to the pixel along a great circle
        (:func:`~astroviper.processing_functions.coordinates.coordinate_transforms.meridian_convergence`).
        XRADIO versions that give image Zarr
        stores the ``.img.zarr`` extension give it to a path without it
        (``sky.zarr`` gives ``sky.img.zarr``); the store written is returned
        as ``"sky_image_store"``.  Default ``None`` (no image).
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
    field_name : list of str [n_time | 1] or str, optional
        Field name per time (mosaics) or a single name; ``None`` names distinct
        phase centres ``field_0``, ``field_1``, ...  Written as the MSv4
        ``field_name`` coordinate and ``field_and_source_base_xds``.
    pointing_ra_dec : np.ndarray, [n_time | 1, n_antenna | 1, 2], radians, optional
        Direction of the beam centre of every antenna (per time or fixed);
        ``None`` points every antenna at the phase centre.
    parallactic_angle_site : {"antenna", "array"}, optional
        Place whose vertical is the azimuth axis of the antennas, for their
        parallactic angles and elevations: ``"antenna"``, each antenna stands on
        its own horizon, or ``"array"``, all mounts are parallel to the vertical at
        the reference position of the array, so that all antennas have one
        parallactic angle.  ``None`` (default) is ``"array"`` for the VLA and the
        ATCA, which are built so, and ``"antenna"`` for all other telescopes.  The
        axis of an equatorial mount is that of the Earth.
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
    direction_frame : str
        Astropy frame of all right ascension / declination inputs (``"icrs"`` or ``"fk5"``).
    ms_name : str, optional
        Name of the MSv4 inside the processing set; default
        ``"<telescope>_<spectral_window_name>"``.
    n_time_chunks, n_frequency_chunks : int, optional
        Number of GraphVIPER chunks along time / frequency (the map has
        ``n_time_chunks * n_frequency_chunks`` tasks).  ``None`` lets
        :func:`astroviper.utils.data_partitioning.calculate_data_chunking`
        choose from the per-chunk memory estimate and ``thread_info``.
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
    compressor : numcodecs compressor or None
        Compressor for the output Zarr arrays; ``None`` selects
        ``Blosc(cname="lz4", clevel=5)``.
    overwrite : bool
        Replace an MSv4 of the same name in ``ps_store`` (its other MSv4s are
        kept), or a ``ps_store`` that is not a processing set, and the outputs at
        ``ms_v2_path`` and ``sky_image_params["image_store"]``.  Without it, a call
        with an MSv4 of the same name or one of these two outputs is refused before
        anything is written.
    compute_backend : {"dask", "mpi"}
        Execute the GraphVIPER graph with Dask (default) or with
        :func:`graphviper.graph_tools.processes_with_mpi`.
    mpi_cluster_setup : dict, optional
        Options forwarded to ``processes_with_mpi`` when ``compute_backend="mpi"``.
    thread_info : dict, optional
        ``{"n_threads", "memory_per_thread"}`` used for automatic chunking;
        default from :func:`astroviper.utils.data_partitioning.get_thread_info`.
    check_schema : bool
        Validate the written processing set with ``xradio.schema.check.check_datatree``.
    monitor_resources_seconds : float, optional
        If set, sample each node task's worker-process CPU / memory / I/O usage
        every this many seconds (graphviper's
        :func:`~graphviper.graph_tools.map.monitor_node_task`) and carry the
        series into ``"timing_node_tasks"`` as list-valued columns
        (``time_seconds``, ``cpu_percent``, ``memory_rss_bytes`` and, on Linux,
        ``read_bytes``/``write_bytes``/``read_chars``/``write_chars``) plus the
        scalar ``sample_interval_seconds``. Per-task attribution is exact only
        with one concurrent task per worker process. Requires ``psutil``.
        ``None`` (default) disables monitoring.
    report : str, optional
        Make a report of the run: ``"html"`` (one self contained file) or
        ``"pdf"``, written next to the output store as
        ``<name>_report.html`` or ``<name>_report.pdf``, ``<name>`` being the
        output store without ``.zarr`` (``cube.img.zarr`` gives
        ``cube.img_report.html``), or ``"notebook"``, displayed in the
        calling Jupyter notebook. The report has a processing section common
        to all distributed applications (performance measures, timing, task
        stream, task times and, with ``monitor_resources_seconds``, the CPU,
        memory and I/O of the cluster, of every worker slot and of the tasks)
        and a results section of the application's own; the products it
        makes with other distributed applications are kept in
        ``<name>_report_files`` next to the output store. Each figure of an
        ``html`` or ``pdf`` report is also a PNG file in
        ``<name>_report_files/figures``. The report is made after
        the output is written: a failure while making it is logged and leaves
        the results intact. It takes from about ten seconds to a minute, the
        longest for images of thousands of pixels and for hundreds of
        channels. The reports of ``image_cube_single_field``,
        ``image_cube_mosaic``, ``image_continuum_single_field`` and
        ``simulate_processing_set`` tell the parameters of the call and the
        kernels that ran: for them a ``kernels`` selection without a
        ``"trace"`` is traced into ``<name>_report_files/kernels_trace`` (the
        results do not change).
        ``None`` (default): no report.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    data_effects : list of str, optional
        Effects of measured data that the visibilities have. ``None`` (default): none, and
        each visibility is that of the middle of its integration and channel, for an array
        at rest. With them it is a weighted sum of exact visibilities
        (:mod:`~astroviper.processing_functions.simulation.measured_visibilities`) at places in
        the channel and at moments of the integration, 3 to 6 of each in most observations, so
        a run takes up to 36 times as long. The imagers correct these effects with their
        parameter ``data_effects``. A list of these names:

        - ``"aberration"``: the array moves with the Earth and sees the sources in other
          directions, for the phases as for the beams. As in the data of the VLA and of ALMA
          ``UVW`` has no scale for this. The array measures the channels as they are for the
          ``observer`` ``"TOPO"`` of ``frequency_params``. For ``"BARY"``, ``"lsrk"`` (the
          default) and ``"lsrd"`` it measures the frequencies that become these channels
          when they are converted, up to 1.7e-4 higher or lower. Another observer is refused.
        - ``"channel_width"``: the mean over the ``channel_width`` of ``frequency_params``, as
          in channels that were averaged. The flux of a source is that of the middle of the
          channel.
        - ``"hanning_smoothing"``: 1/4, 1/2 and 1/4 of the visibilities at three frequencies,
          that of the channel and those one ``channel_width`` before and after it, as in data of
          the VLA after its pipeline. As the correlator measures no longer ones, a source has no
          visibility where its delay is longer than half of the inverse of the width. The flux
          is that of the middle of the channel, and the noise is not smoothed. It cannot come
          with ``"channel_width"``.
        - ``"integration_time"``: the mean over the ``time_delta`` of ``time_params``, in
          which the Earth turns the baselines and the antennas, while the fringes are stopped
          at the phase centre.
        - ``"beam_motion"``: the mean over the way of the antennas in an integration, the
          median of the steps of all antennas to the neighbouring integrations in
          ``pointing_ra_dec``. Where there is no neighbour without a gap they do not move.

        Each of them needs the ``"w_term"`` of ``uvw_params``.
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
    dict
        ``{"timing_node_tasks": pandas.DataFrame (one row per task),
        "timing_distributed_application": dict, "ps_store": str, "ms_name": str,
        "sky_image_store": str or None, "compute_resources": dict,
        "report": str or None}``;
        ``"sky_image_store"`` is the path of the Zarr store the sky image was
        written to (``None`` without ``sky_image_params``),
        ``"compute_resources"`` what the graphs ran on (see
        :func:`astroviper.utils.data_partitioning.get_compute_resources`) and
        ``"report"`` the path of the report file written (``None`` without
        one, for ``report="notebook"`` and when the report failed).

    Notes
    -----
    The report (see
    :func:`~astroviper.distributed_applications.simulation.simulate_processing_set_report.simulate_processing_set_report`)
    starts with the parameters of the call and the kernels that ran; its
    results section: a summary of the array and the observation (shortest
    and longest baseline, elevation and hour angle, w, the shortest projected
    baseline against the dish diameter), the natural weighting point source sensitivity per channel and
    Stokes plane, the antenna positions, the uv coverage at the centre
    frequency, cross sections of the point spread function (made with
    :func:`~astroviper.distributed_applications.imaging.point_spread_function_cube_single_field.point_spread_function_cube_single_field`)
    with its fitted Gaussian, and the table, the image and the spectrum of
    the sky components themselves, per Stokes plane.

    See Also
    --------
    astroviper.node_tasks.simulation.simulate_processing_set
    astroviper.processing_functions.simulation.simulate_processing_set
    """
    # The call as made, for the report.
    call_parameters = dict(locals())
    from astroviper.utils.data_partitioning import resolve_processing_function_threads

    processing_function_threads = resolve_processing_function_threads(
        processing_function_threads, compute_backend
    )

    import time as _time

    import dask
    import toolviper.utils.logger as logger
    import zarr
    from graphviper.graph_tools import generate_dask_workflow, map, reduce
    from graphviper.graph_tools.coordinate_utils import (
        interpolate_data_coords_onto_parallel_coords,
        make_parallel_coord,
    )

    import astroviper.node_tasks as node_tasks
    from astroviper.processing_functions.antenna_beams.beam_checks import (
        check_beam_models,
        check_elevations,
        check_mounts,
    )
    from astroviper.processing_functions.antenna_beams.jones_beams import (
        check_beam_model_map,
        resolve_beam_params,
    )
    from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
        antenna_receptor_angles,
        azimuth_axis_positions,
    )
    from astroviper.processing_functions.coordinates.observatories import (
        default_parallactic_angle_site,
        observatory_position,
    )
    from astroviper.processing_functions.imaging.config_check.common import (
        check_kernels,
    )
    from astroviper.processing_functions.simulation.calculate_noise import (
        calculate_noise_sigma,
    )
    from astroviper.processing_functions.simulation.calculate_visibilities import (
        UNMEASURED_BLOCK_BYTES,
    )
    from astroviper.processing_functions.simulation.measured_visibilities import (
        resolve_data_effects_params,
    )
    from astroviper.processing_functions.simulation.measurement_set_layout import (
        make_empty_visibility_xds,
        make_field_and_source_xds,
        make_frequency_coordinate,
        make_pointing_xds,
        make_time_coordinate,
        number_of_baselines,
        resolve_fields,
    )
    from astroviper.processing_functions.simulation.sky_components import (
        describe_sky_components,
        normalize_sky_components,
        polarization_basis_of,
        sky_components_from_arrays,
        slice_axis,
        slice_sky_components,
    )
    from astroviper.processing_functions.visibility_prediction.component_flux import (
        as_correlation_flux,
    )
    from astroviper.utils.data_partitioning import (
        calculate_data_chunking,
        get_compute_resources,
        get_thread_info,
    )
    from astroviper.utils.io.antenna_response_model import load_beam_models
    from astroviper.utils.io.measurement_set_v4 import (
        create_empty_measurement_set_v4_on_disk,
    )
    from astroviper.utils.polarization_labels import (
        normalize_polarization,
    )
    from astroviper.utils.timing import format_timing_summary, node_task_timing_table

    application_start = _time.time()
    timing_distributed_application = {}

    # --- coordinates and MSv4 metadata ---------------------------------------
    start = _time.time()
    polarization = normalize_polarization(polarization)
    if (point_source_flux is None) != (point_source_ra_dec is None):
        raise ValueError(
            "point_source_flux and point_source_ra_dec must be given together (or both omitted)."
        )
    if point_source_flux is not None:
        point_source_flux = as_correlation_flux(point_source_flux, "point_source_flux")
        point_source_ra_dec = np.asarray(point_source_ra_dec, dtype=np.float64)
    if gaussian_source_flux is not None:
        gaussian_source_flux = as_correlation_flux(
            gaussian_source_flux, "gaussian_source_flux"
        )
        gaussian_source_ra_dec = np.asarray(gaussian_source_ra_dec, dtype=np.float64)
        gaussian_source_shape = np.asarray(gaussian_source_shape, dtype=np.float64)
    if disk_source_flux is not None:
        disk_source_flux = as_correlation_flux(disk_source_flux, "disk_source_flux")
    if disk_source_ra_dec is not None:
        disk_source_ra_dec = np.asarray(disk_source_ra_dec, dtype=np.float64)
    if disk_source_shape is not None:
        disk_source_shape = np.asarray(disk_source_shape, dtype=np.float64)
        if disk_source_limb_darkening is None and disk_source_shape.ndim == 2:
            disk_source_limb_darkening = np.zeros(disk_source_shape.shape[0])
    if disk_source_limb_darkening is not None:
        disk_source_limb_darkening = np.asarray(
            disk_source_limb_darkening, dtype=np.float64
        )
    if gaussian_ring_source_flux is not None:
        gaussian_ring_source_flux = as_correlation_flux(
            gaussian_ring_source_flux, "gaussian_ring_source_flux"
        )
    if gaussian_ring_source_ra_dec is not None:
        gaussian_ring_source_ra_dec = np.asarray(
            gaussian_ring_source_ra_dec, dtype=np.float64
        )
    if gaussian_ring_source_shape is not None:
        gaussian_ring_source_shape = np.asarray(
            gaussian_ring_source_shape, dtype=np.float64
        )
    phase_center_ra_dec = np.asarray(phase_center_ra_dec, dtype=np.float64)
    if pointing_ra_dec is not None:
        pointing_ra_dec = np.asarray(pointing_ra_dec, dtype=np.float64)
    uvw_params = {
        "auto_correlations": False,
        "w_term": True,
        **(uvw_params or {}),
    }
    unknown = sorted(set(uvw_params) - {"auto_correlations", "w_term"})
    if unknown:
        raise ValueError(f"uvw_params: unknown keys {unknown}.")
    for name, value in uvw_params.items():
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"uvw_params[{name!r}] must be a bool, got {value!r}.")
    beam_params = resolve_beam_params(beam_params)
    if compressor is None:
        compressor = Blosc(cname="lz4", clevel=5)

    time_coord = make_time_coordinate(time_params)
    frequency_coord = make_frequency_coordinate(frequency_params)
    n_time = len(time_coord["data"])
    n_frequency = len(frequency_coord["data"])
    n_antenna = antenna_xds.sizes["antenna_name"]
    n_baseline = number_of_baselines(n_antenna, uvw_params["auto_correlations"])
    if n_baseline == 0:
        raise ValueError(
            "One antenna has no baseline: use uvw_params={'auto_correlations': True}."
        )
    n_polarization = len(polarization)
    _check_input_shapes(
        point_source_flux, point_source_ra_dec, phase_center_ra_dec, pointing_ra_dec,
        n_time, n_frequency, n_antenna,
    )  # fmt: skip
    beam_model_map = check_beam_model_map(beam_model_map, len(beam_models), n_antenna)
    sky_components = normalize_sky_components(
        sky_components,
        n_time,
        n_frequency,
        direction_frame,
        polarization_basis_of(polarization),
    )
    _check_extended_source_shapes(
        "gaussian", gaussian_source_flux, gaussian_source_ra_dec,
        gaussian_source_shape, n_time, n_frequency,
    )  # fmt: skip
    _check_extended_source_shapes(
        "disk", disk_source_flux, disk_source_ra_dec, disk_source_shape,
        n_time, n_frequency, limb_darkening=disk_source_limb_darkening,
    )  # fmt: skip
    _check_extended_source_shapes(
        "gaussian_ring", gaussian_ring_source_flux, gaussian_ring_source_ra_dec,
        gaussian_ring_source_shape, n_time, n_frequency,
    )  # fmt: skip

    antenna_position = np.asarray(antenna_xds.ANTENNA_POSITION.values, dtype=np.float64)
    if not np.isfinite(antenna_position).all():
        raise ValueError("antenna_xds.ANTENNA_POSITION has values that are not finite.")
    telescope_name = str(antenna_xds.attrs.get("overall_telescope_name", "unknown"))
    site_position = observatory_position(telescope_name, antenna_position)
    if parallactic_angle_site is None:
        parallactic_angle_site = default_parallactic_angle_site(telescope_name)
    mount = np.asarray(antenna_xds["mount"].values, dtype=str)
    antenna_receptor_angle = antenna_receptor_angles(antenna_xds, polarization)
    packed_beam_models = check_beam_models(
        load_beam_models(beam_models),
        beam_model_map,
        beam_params,
        frequency_coord["data"],
        polarization,
        antenna_xds.antenna_name.values.astype(str),
    )
    check_mounts(mount, pointing_ra_dec, packed_beam_models, beam_model_map)
    check_elevations(
        time_coord["data"],
        azimuth_axis_positions(antenna_position, site_position, parallactic_angle_site),
        phase_center_ra_dec[:, None] if pointing_ra_dec is None else pointing_ra_dec,
        direction_frame,
        packed_beam_models,
        beam_model_map,
    )
    azimuth_axis_position = azimuth_axis_positions(
        antenna_position, site_position, parallactic_angle_site, mount
    )
    channel_width = float(frequency_coord["attrs"]["channel_width"]["data"])
    integration_time = float(time_params["time_delta"])
    antenna_dish_diameter = None
    if noise_params is not None:
        if "ANTENNA_DISH_DIAMETER" not in antenna_xds:
            raise ValueError(
                "noise_params needs antenna_xds.ANTENNA_DISH_DIAMETER (dish diameters, m)."
            )
        antenna_dish_diameter = np.asarray(
            antenna_xds.ANTENNA_DISH_DIAMETER.values, dtype=np.float64
        )
        # Only for its checks: the tasks calculate the noise.
        calculate_noise_sigma(
            antenna_dish_diameter, 0, 0, channel_width, integration_time, noise_params
        )

    all_components = []
    if point_source_flux is not None:
        all_components += sky_components_from_arrays(
            "point", point_source_flux, point_source_ra_dec
        )
    for kind, flux, ra_dec, shape, extra in [
        ("gaussian", gaussian_source_flux, gaussian_source_ra_dec, gaussian_source_shape, None),
        ("disk", disk_source_flux, disk_source_ra_dec, disk_source_shape, disk_source_limb_darkening),
        ("gaussian_ring", gaussian_ring_source_flux, gaussian_ring_source_ra_dec, gaussian_ring_source_shape, None),
    ]:  # fmt: skip
        if flux is not None:
            all_components += sky_components_from_arrays(
                kind, flux, ra_dec, shape, extra
            )
    all_components += sky_components
    if not all_components and sky_model_image is None:
        raise ValueError(
            "no sources: give sky_components, sky_model_image and/or "
            "point_source_flux / point_source_ra_dec."
        )
    model_image, sky_image_memory = None, 0
    if sky_model_image is not None:
        from xradio.image import open_image

        model_image = open_image(sky_model_image)
        sky_image_memory = _check_sky_model_image(
            model_image,
            antenna_position,
            site_position,
            np.asarray(time_coord["data"]),
            sky_model_image_predict,
            frequency_coord["data"],
            polarization,
            phase_center_ra_dec,
            pointing_ra_dec,
            packed_beam_models,
            beam_model_map,
            beam_params["mueller_selection"],
            direction_frame,
            uvw_params,
            data_effects,
        )
    check_kernels(kernels)
    normalized_components = normalize_sky_components(
        all_components, n_time, n_frequency, direction_frame
    )
    data_effects_params = resolve_data_effects_params(
        data_effects,
        time_coord["data"],
        frequency_coord["data"],
        channel_width,
        integration_time,
        frequency_coord["attrs"]["observer"],
        antenna_position,
        azimuth_axis_position,
        packed_beam_models,
        phase_center_ra_dec,
        pointing_ra_dec,
        direction_frame,
        normalized_components,
        model_image,
        uvw_params["w_term"],
    )
    described = ", ".join(
        filter(
            None,
            [
                describe_sky_components(normalized_components),
                sky_model_image and "a sky image",
            ],
        )
    )
    n_in_channel = n_in_integration = 0
    if data_effects_params:
        n_in_channel, n_in_integration = data_effects_params["n_point"]
        effects = ", ".join(data_effects_params["data_effects"])
        described += f" (as measured: {effects})"
        logger.info(
            f"simulate_processing_set: with {effects} each visibility is a sum over "
            f"{n_in_channel} frequencies and {n_in_integration} moments of its integration."
        )
    sky_image = _resolve_sky_image_params(
        sky_image_params, phase_center_ra_dec, polarization, n_time
    )
    if sky_image:
        _check_image_store(sky_image["image_store"], ps_store, sky_model_image)
    if ms_v2_path is not None:
        others = [ps_store]
        if sky_image:
            others.append(os.path.expanduser(sky_image["image_store"]))
        if os.path.realpath(ms_v2_path) in [os.path.realpath(p) for p in others]:
            raise ValueError(f"ms_v2_path {ms_v2_path} is the path of another output.")

    field_name_per_time, unique_field_names, unique_phase_centers = resolve_fields(
        phase_center_ra_dec, field_name, n_time
    )
    field_and_source_xds = make_field_and_source_xds(
        unique_field_names, unique_phase_centers, frame=direction_frame
    )
    ms_xds = make_empty_visibility_xds(
        time_coord,
        frequency_coord,
        polarization,
        antenna_xds,
        field_name_per_time,
        auto_correlations=uvw_params["auto_correlations"],
        description=(
            "Simulated visibilities of " + described + " with "
            "astroviper.distributed_applications.simulation.simulate_processing_set, "
            "corrected for the position angle of the receptors at the phase centre."
        ),
    )
    pointing_xds = None
    if pointing_ra_dec is not None:
        pointing_xds = make_pointing_xds(
            pointing_ra_dec,
            time_coord,
            antenna_xds.antenna_name.values,
            direction_frame,
        )
    if ms_name is None:
        ms_name = f"{telescope_name}_{frequency_coord['attrs']['spectral_window_name']}".replace(
            " ", "_"
        )
    if not overwrite:
        for path in (os.path.join(ps_store, ms_name), ms_v2_path):
            if path is not None and os.path.exists(path):
                raise FileExistsError(
                    f"{path} exists; pass overwrite=True to replace it."
                )
    timing_distributed_application["T_make_coordinates"] = _time.time() - start

    # --- chunking ---------------------------------------------------------------
    start = _time.time()
    if n_time_chunks is None or n_frequency_chunks is None:
        if thread_info is None:
            thread_info = get_thread_info()
        # memory of a (1 time, 1 channel) chunk: vis + weight + flag + uvw plus the
        # NumPy kernel temporaries (Mueller-scaled flux, fringes), the matrices of
        # the antennas for one source, the coefficients of the aperture models and
        # the fluxes of the sources (complex in the kernel); with data_effects also the
        # baselines, the directions and the coefficients of all samples, and the
        # visibilities of one
        bytes_singleton = n_baseline * n_polarization * (16 + 8 + 1) + n_baseline * 24
        bytes_singleton += (
            6 * n_baseline * 16 * 4
        )  # kernel temporaries [n_baseline, 4] complex
        bytes_singleton += n_antenna * (4 + 2 * n_polarization) * 16
        bytes_singleton += (1 + n_in_channel) * sum(
            model["coefficients"].nbytes / 2  # packed at two channels
            for model in packed_beam_models
            if model["kind"] == "aperture"
        )
        if data_effects_params:
            bytes_singleton += n_in_integration * (n_baseline * 24 + n_antenna * 40)
            bytes_singleton += 2 * n_baseline * n_polarization * 16
        bytes_singleton += sum(16 * c["flux"].size for c in normalized_components) / (
            n_time * n_frequency
        )
        memory_singleton_chunk = bytes_singleton * 1.5 / 1024**3
        constant_bytes = _KERNEL_BLOCK_BYTES + sky_image_memory
        if "hanning_smoothing" in (data_effects or []):
            constant_bytes += UNMEASURED_BLOCK_BYTES
        suggested = calculate_data_chunking(
            memory_singleton_chunk,
            {"time": n_time, "frequency": n_frequency},
            thread_info,
            constant_memory=constant_bytes / 1024**3,
            tasks_per_thread=2,
        )
        if n_time_chunks is None:
            n_time_chunks = int(suggested.get("time", 1))
        if n_frequency_chunks is None:
            n_frequency_chunks = int(suggested.get("frequency", 1))
    n_time_chunks = int(min(max(n_time_chunks, 1), n_time))
    n_frequency_chunks = int(min(max(n_frequency_chunks, 1), n_frequency))
    parallel_coords = {
        "time": make_parallel_coord(coord=time_coord, n_chunks=n_time_chunks),
        "frequency": make_parallel_coord(
            coord=frequency_coord, n_chunks=n_frequency_chunks
        ),
    }
    logger.info(
        f"simulate_processing_set: {n_time} times x {n_baseline} baselines x {n_frequency} "
        f"channels x {n_polarization} polarizations in {n_time_chunks} x {n_frequency_chunks} chunks."
    )
    timing_distributed_application["T_determine_chunks_and_parallel_coords"] = (
        _time.time() - start
    )

    # --- optional image of the simulated sky ----------------------------------
    sky_image_store = None
    if sky_image is not None:
        start = _time.time()
        sky_image_store = _write_sky_image(
            sky_image,
            normalized_components,
            time_coord,
            frequency_coord,
            direction_frame,
            overwrite,
        )
        timing_distributed_application["T_write_sky_image"] = _time.time() - start

    # --- empty MSv4 on disk ---------------------------------------------------
    start = _time.time()
    ms_path = create_empty_measurement_set_v4_on_disk(
        ps_store,
        ms_name,
        ms_xds,
        antenna_xds,
        field_and_source_xds,
        parallel_coords,
        compressor=compressor,
        double_precision=True,
        overwrite=overwrite,
        pointing_xds=pointing_xds,
    )
    timing_distributed_application["T_create_empty_measurement_set"] = (
        _time.time() - start
    )

    # --- graph -----------------------------------------------------------------
    start = _time.time()
    node_task_data_mapping = interpolate_data_coords_onto_parallel_coords(
        parallel_coords, {}
    )
    timing_distributed_application["T_interpolate_data_coords"] = _time.time() - start

    input_params = {
        "ms_path": ms_path,
        "polarization": polarization,
        "antenna_position": antenna_position,
        "site_position": site_position,
        "point_source_flux": point_source_flux,
        "point_source_ra_dec": point_source_ra_dec,
        "gaussian_source_flux": gaussian_source_flux,
        "gaussian_source_ra_dec": gaussian_source_ra_dec,
        "gaussian_source_shape": gaussian_source_shape,
        "disk_source_flux": disk_source_flux,
        "disk_source_ra_dec": disk_source_ra_dec,
        "disk_source_shape": disk_source_shape,
        "disk_source_limb_darkening": disk_source_limb_darkening,
        "gaussian_ring_source_flux": gaussian_ring_source_flux,
        "gaussian_ring_source_ra_dec": gaussian_ring_source_ra_dec,
        "gaussian_ring_source_shape": gaussian_ring_source_shape,
        "sky_components": sky_components,
        "sky_model_image": sky_model_image,
        "sky_model_image_predict": sky_model_image_predict,
        "io_engine": io_engine,
        "phase_center_ra_dec": phase_center_ra_dec,
        "beam_models": list(beam_models),
        "beam_model_map": beam_model_map,
        "beam_params": beam_params,
        "pointing_ra_dec": pointing_ra_dec,
        "antenna_receptor_angle": antenna_receptor_angle,
        "azimuth_axis_position": azimuth_axis_position,
        "uvw_params": uvw_params,
        "noise_params": noise_params,
        "channel_width": channel_width,
        "integration_time": integration_time,
        "antenna_dish_diameter": antenna_dish_diameter,
        "direction_frame": direction_frame,
        "processing_function_threads": processing_function_threads,
        "implementation": implementation,
        "fft_backend": fft_backend,
        "data_effects_params": data_effects_params,
        "kernels": kernels,
    }
    # The graph copies its parameters for every task: each gets only its own times and
    # channels of the inputs that depend on them.
    for task in node_task_data_mapping.values():
        times, channels = (
            task["task_coords"][dim]["slice"] for dim in ("time", "frequency")
        )
        task["sky_components"] = slice_sky_components(sky_components, times, channels)
        for kind in ("point", "gaussian", "disk", "gaussian_ring"):
            flux, ra_dec = f"{kind}_source_flux", f"{kind}_source_ra_dec"
            flux_of_times = slice_axis(input_params[flux], 1, times)
            task[flux] = slice_axis(flux_of_times, 2, channels)
            task[ra_dec] = slice_axis(input_params[ra_dec], 0, times)
        for name in ("phase_center_ra_dec", "pointing_ra_dec"):
            task[name] = slice_axis(input_params[name], 0, times)
        if data_effects_params:
            motion = slice_axis(data_effects_params["pointing_motion"], 0, times)
            task["data_effects_params"] = {
                **data_effects_params,
                "pointing_motion": motion,
            }
    if report is not None:
        from astroviper.distributed_applications.reports.report import report_kernels

        # The report says which implementation ran each kernel call: a
        # selection is traced (see report_kernels; results unchanged).
        kernels = report_kernels(kernels, ps_store)
        input_params["kernels"] = kernels

    start = _time.time()
    viper_graph = map(
        input_data={},
        node_task_data_mapping=node_task_data_mapping,
        node_task=node_tasks.simulation.simulate_processing_set,
        input_params=input_params,
        in_memory_compute=False,
        monitor_resources_seconds=monitor_resources_seconds,
    )
    viper_graph = reduce(viper_graph, combine_timing_data_frames, {}, mode="tree")
    timing_distributed_application["T_create_map_reduce_graph"] = _time.time() - start

    start = _time.time()
    compute_resources = get_compute_resources(
        compute_backend, processing_function_threads
    )
    timing_distributed_application["T_get_compute_resources"] = _time.time() - start
    if compute_backend == "mpi":
        from graphviper.graph_tools import processes_with_mpi

        timing_distributed_application["T_generate_dask_graph"] = 0.0
        start = _time.time()
        result = processes_with_mpi(viper_graph, mpi_cluster_setup)
        end = _time.time()
    elif compute_backend == "dask":
        start = _time.time()
        dask_graph = generate_dask_workflow(viper_graph)
        timing_distributed_application["T_generate_dask_graph"] = _time.time() - start
        start = _time.time()
        result = dask.compute(dask_graph)[0]
        end = _time.time()
    else:
        raise ValueError(
            f"Unknown compute_backend {compute_backend!r}; expected 'dask' or 'mpi'."
        )
    timing_distributed_application["T_compute_dask_graph"] = end - start
    # Absolute anchors of the compute call, which place the compute window on
    # the wall clock of the tasks' start_unixtime (the task stream).
    timing_distributed_application["compute_start_unixtime"] = start
    timing_distributed_application["compute_end_unixtime"] = end
    # A graph of one map task has no reduce node: its result is the node
    # task's own dict.
    timing_node_tasks = gather_timing([result])[0]

    # --- finalize ----------------------------------------------------------------
    start = _time.time()
    zarr.consolidate_metadata(ps_store)
    if check_schema:
        from xradio.measurement_set import open_processing_set
        from xradio.schema.check import check_datatree

        issues = check_datatree(open_processing_set(ps_store))
        if str(issues) != "No schema issues found":
            logger.warning(f"MSv4 schema check of {ps_store}: {issues}")
    timing_distributed_application["T_consolidate_metadata"] = _time.time() - start

    if ms_v2_path is not None:
        from astroviper.utils.io.measurement_set_v2 import write_measurement_set_v2

        start = _time.time()
        write_measurement_set_v2(
            ps_store, ms_v2_path, ms_name=ms_name, overwrite=overwrite
        )
        timing_distributed_application["T_write_ms_v2"] = _time.time() - start

    application_end = _time.time()
    timing_distributed_application["T_total"] = application_end - application_start
    # Absolute anchors of the whole call, which place the driver's own steps on
    # the wall clock of the task stream.
    timing_distributed_application["application_start_unixtime"] = application_start
    timing_distributed_application["application_end_unixtime"] = application_end
    logger.info(
        format_timing_summary(
            timing_distributed_application,
            DISTRIBUTED_APPLICATION_TIMING_PHASES,
            total_key="T_total",
            title="simulate_processing_set timing",
        )
    )
    if hasattr(timing_node_tasks, "sort_values") and "task_id" in timing_node_tasks:
        timing_node_tasks = timing_node_tasks.sort_values("task_id", ignore_index=True)
    if len(timing_node_tasks):
        logger.info(
            "simulate_processing_set node-task timing over the "
            f"{len(timing_node_tasks)} (time, frequency) chunks (seconds)\n"
            + node_task_timing_table(timing_node_tasks).to_string(
                float_format="{:.3f}".format
            )
        )
    result = {
        "timing_node_tasks": timing_node_tasks,
        "timing_distributed_application": timing_distributed_application,
        "ps_store": ps_store,
        "ms_name": ms_name,
        "sky_image_store": sky_image_store,
        "compute_resources": compute_resources,
        "report": None,
    }
    if report is not None:
        from inspect import signature

        from astroviper.distributed_applications.reports.report import make_report
        from astroviper.distributed_applications.simulation.simulate_processing_set_report import (
            simulate_processing_set_report,
        )
        from astroviper.utils.data_partitioning import (
            processing_function_threads_resolved,
        )

        # The defaults of the call and the selection, which the report shows.
        parameter_defaults = {
            name: parameter.default
            for name, parameter in signature(simulate_processing_set).parameters.items()
        }
        kernel_selection = None
        if kernels is not None:
            from astroviper._kernels import parse_kernels

            kernel_selection = dict(parse_kernels(kernels).selection)
        # The applications the report calls take the count resolved above.
        with processing_function_threads_resolved(processing_function_threads):
            result["report"] = make_report(
                simulate_processing_set_report,
                result,
                ps_store=ps_store,
                report=report,
                sky_components=normalized_components,
                noise_params=noise_params,
                sky_image_params=sky_image,
                processing_function_threads=processing_function_threads,
                compute_backend=compute_backend,
                mpi_cluster_setup=mpi_cluster_setup,
                thread_info=thread_info,
                fft_backend=fft_backend,
                kernels=kernels,
                parameters=call_parameters,
                parameter_defaults=parameter_defaults,
                kernel_selection=kernel_selection,
                uvw_params=uvw_params,
            )
    return result


_EXTENDED_SOURCE_SHAPE_COLUMNS = {"gaussian": 3, "disk": 3, "gaussian_ring": 4}


def _check_extended_source_shapes(
    kind, flux, source_ra_dec, shape, n_time, n_frequency, limb_darkening=None
):
    """Validate the ``<kind>_source_*`` arrays of Gaussian, disk or Gaussian-ring sources."""
    if flux is None and source_ra_dec is None and shape is None:
        return
    if flux is None or source_ra_dec is None or shape is None:
        raise ValueError(
            f"{kind}_source_flux, {kind}_source_ra_dec and {kind}_source_shape "
            "must be given together (or all omitted)."
        )
    if flux.ndim != 4 or flux.shape[3] != 4:
        raise ValueError(
            f"{kind}_source_flux must have shape [n_{kind}, n_time|1, n_frequency|1, 4]; got {flux.shape}."
        )
    if source_ra_dec.ndim != 3 or source_ra_dec.shape[2] != 2:
        raise ValueError(
            f"{kind}_source_ra_dec must have shape [n_time|1, n_{kind}, 2]; got {source_ra_dec.shape}."
        )
    if flux.shape[0] != source_ra_dec.shape[1]:
        raise ValueError(
            f"n_{kind} of {kind}_source_flux and {kind}_source_ra_dec differ."
        )
    if flux.shape[1] not in (1, n_time) or flux.shape[2] not in (1, n_frequency):
        raise ValueError(
            f"{kind}_source_flux time/frequency axes must be 1 or match the simulated axes."
        )
    if source_ra_dec.shape[0] not in (1, n_time):
        raise ValueError(f"{kind}_source_ra_dec time axis must be 1 or n_time.")
    n_columns = _EXTENDED_SOURCE_SHAPE_COLUMNS[kind]
    if shape.shape != (flux.shape[0], n_columns):
        raise ValueError(
            f"{kind}_source_shape must have shape [n_{kind}, {n_columns}]; got {shape.shape}."
        )
    if kind == "gaussian_ring":
        if np.any(shape[:, :2] < 0):
            raise ValueError(
                "gaussian_ring_source_shape radius and fwhm must be non-negative."
            )
        if np.any(shape[:, 2] < 0) or np.any(shape[:, 2] >= np.pi / 2):
            raise ValueError(
                "gaussian_ring_source_shape inclination must be in [0, pi/2) radians."
            )
    if kind == "disk":
        if limb_darkening is None or limb_darkening.shape != (flux.shape[0],):
            raise ValueError(
                "disk_source_limb_darkening must have shape [n_disk]; got "
                f"{None if limb_darkening is None else limb_darkening.shape}."
            )
        if np.any(limb_darkening < -2) or not np.all(np.isfinite(limb_darkening)):
            raise ValueError(
                "disk_source_limb_darkening exponents must be finite and >= -2 "
                "(-2 is the thin-ring limit)."
            )
        if np.any(shape[:, :2] < 0):
            raise ValueError("disk_source_shape diameters must be non-negative.")


def _check_image_store(image_store, ps_store, sky_model_image):
    """Refuse an image store inside the processing set or in place of the sky model image."""
    path = os.path.expanduser(image_store).rstrip("/")
    if Path(os.path.realpath(path)).is_relative_to(os.path.realpath(ps_store)):
        raise ValueError(
            f"sky_image_params['image_store'] {image_store} is inside the processing "
            f"set {ps_store}."
        )
    if sky_model_image is None:
        return
    names = [path]
    if not path.lower().endswith(".img.zarr"):
        # XRADIO versions that give a store this extension put it in place of .zarr.
        stem = path[: -len(".zarr")] if path.lower().endswith(".zarr") else path
        names.append(stem + ".img.zarr")
    for name in names:
        if os.path.exists(name) and os.path.samefile(
            name, os.path.expanduser(sky_model_image)
        ):
            raise ValueError(
                "sky_image_params['image_store'] would replace the sky_model_image "
                f"{sky_model_image}."
            )


def _check_sky_model_image(
    image,
    antenna_position,
    site_position,
    time,
    sky_model_image_predict,
    frequency,
    polarization,
    phase_center_ra_dec,
    pointing_ra_dec,
    packed_beam_models,
    beam_model_map,
    mueller_selection,
    direction_frame,
    uvw_params,
    data_effects,
):
    """Refuse a sky model image the node tasks cannot simulate, before anything is written.

    Reports why the imager's prediction functions cannot be used, which are
    faster than a point source for each pixel. Returns the memory in bytes that
    every node task needs for the image and its prediction.
    """
    import toolviper.utils.logger as logger

    from astroviper.processing_functions.simulation.calculate_uvw import calculate_uvw
    from astroviper.processing_functions.simulation.sky_image_visibilities import (
        check_sky_pixels,
        check_uv_grid,
        resolve_sky_image_prediction,
    )
    from astroviper.processing_functions.visibility_prediction.point_source_list import (
        data_group_of_point_sources,
    )

    prediction = resolve_sky_image_prediction(
        image,
        sky_model_image_predict,
        frequency,
        polarization,
        phase_center_ra_dec,
        pointing_ra_dec,
        packed_beam_models,
        beam_model_map,
        mueller_selection,
        direction_frame,
        uvw_params["w_term"],
        data_effects,
    )
    check_sky_pixels(image)
    if prediction["function"] == "gridded":
        phase_center = np.broadcast_to(phase_center_ra_dec, (len(time), 2))
        step = max(1, _UVW_BLOCK_ROWS // len(antenna_position) ** 2)
        for start in range(0, len(time), step):
            block = slice(start, start + step)
            uvw, _, _ = calculate_uvw(
                antenna_position,
                site_position,
                time[block],
                phase_center[block],
                auto_correlations=uvw_params["auto_correlations"],
                direction_frame=direction_frame,
            )
            check_uv_grid(
                image,
                uvw,
                frequency,
                prediction["gridding_kernel_params"],
                prediction["fft_padding"],
            )
    if prediction["reasons"]:
        logger.info(
            "simulate_processing_set: every non-zero pixel of the sky image is a point "
            f"source, because {' and '.join(prediction['reasons'])}."
        )
    # Listed point sources are taken out of a copy of the pixels.
    has_list = data_group_of_point_sources(image) is not None
    return image.nbytes + prediction["memory"] + has_list * image.SKY.nbytes


def _check_input_shapes(
    flux,
    source_ra_dec,
    phase_center,
    pointing,
    n_time,
    n_frequency,
    n_antenna,
):
    if flux is None:
        flux = np.zeros((0, 1, 1, 4))
        source_ra_dec = np.zeros((1, 0, 2))
    if flux.ndim != 4 or flux.shape[3] != 4:
        raise ValueError(
            f"point_source_flux must have shape [n_source, n_time|1, n_frequency|1, 4]; got {flux.shape}."
        )
    if source_ra_dec.ndim != 3 or source_ra_dec.shape[2] != 2:
        raise ValueError(
            f"point_source_ra_dec must have shape [n_time|1, n_source, 2]; got {source_ra_dec.shape}."
        )
    if flux.shape[0] != source_ra_dec.shape[1]:
        raise ValueError(
            "n_source of point_source_flux and point_source_ra_dec differ."
        )
    if flux.shape[1] not in (1, n_time) or flux.shape[2] not in (1, n_frequency):
        raise ValueError(
            "point_source_flux time/frequency axes must be 1 or match the simulated axes."
        )
    if source_ra_dec.shape[0] not in (1, n_time):
        raise ValueError("point_source_ra_dec time axis must be 1 or n_time.")
    if (
        phase_center.ndim != 2
        or phase_center.shape[1] != 2
        or phase_center.shape[0] not in (1, n_time)
    ):
        raise ValueError(
            f"phase_center_ra_dec must have shape [n_time|1, 2]; got {phase_center.shape}."
        )
    if pointing is not None and (
        pointing.ndim != 3
        or pointing.shape[2] != 2
        or pointing.shape[0] not in (1, n_time)
        or pointing.shape[1] not in (1, n_antenna)
    ):
        raise ValueError("pointing_ra_dec must have shape [n_time|1, n_antenna|1, 2].")
    for name, direction in [
        ("phase_center_ra_dec", phase_center),
        ("pointing_ra_dec", pointing),
        ("point_source_ra_dec", source_ra_dec),
    ]:
        if direction is None:
            continue
        if not np.isfinite(direction).all():
            raise ValueError(f"{name} has values that are not finite.")
        if np.any(np.abs(direction[..., 1]) > np.pi / 2):
            raise ValueError(f"{name} has declinations beyond +-pi/2 rad.")


_STOKES_LABELS = ("I", "Q", "U", "V")
_SKY_IMAGE_KEYS = {
    "image_store",
    "image_size",
    "cell_size",
    "phase_direction",
    "polarization_coords",
    "time_index",
}


def _resolve_sky_image_params(
    sky_image_params, phase_center_ra_dec, polarization, n_time
):
    """Validate ``sky_image_params`` and fill in its defaults; ``None`` stays ``None``."""
    if sky_image_params is None:
        return None
    from astroviper.processing_functions.simulation.sky_components import (
        polarization_basis_of,
        stokes_of_correlations,
    )

    params = dict(sky_image_params)
    unknown = sorted(set(params) - _SKY_IMAGE_KEYS)
    if unknown:
        raise ValueError(f"sky_image_params: unknown keys {unknown}.")
    for key in ("image_store", "image_size", "cell_size"):
        if key not in params:
            raise ValueError(f"sky_image_params needs '{key}'.")
    image_size = [int(n) for n in np.asarray(params["image_size"]).ravel()]
    cell_size = [
        float(c) for c in np.asarray(params["cell_size"], dtype=np.float64).ravel()
    ]
    if (
        len(image_size) != 2
        or min(image_size) < 1
        or len(cell_size) != 2
        or 0.0 in cell_size
    ):
        raise ValueError(
            "sky_image_params: image_size must be two positive integers and "
            "cell_size two non-zero angles in radians."
        )
    time_index = int(params.get("time_index", 0))
    if not 0 <= time_index < n_time:
        raise ValueError(
            f"sky_image_params: time_index {time_index} is outside the {n_time} simulated times."
        )
    phase_direction = params.get("phase_direction")
    if phase_direction is None:
        phase_direction = phase_center_ra_dec[
            time_index if phase_center_ra_dec.shape[0] > 1 else 0
        ]
    phase_direction = np.asarray(phase_direction, dtype=np.float64).reshape(2)
    stokes = params.get("polarization_coords")
    if stokes is None:
        stokes = stokes_of_correlations(polarization) or ["I"]
    stokes = [str(label).upper() for label in stokes]
    bad = [label for label in stokes if label not in _STOKES_LABELS]
    if bad:
        raise ValueError(
            f"sky_image_params: polarization_coords must be Stokes labels (I, Q, U, V); got {bad}."
        )
    return {
        "image_store": str(params["image_store"]),
        "image_size": image_size,
        "cell_size": cell_size,
        "phase_direction": phase_direction,
        "polarization_coords": stokes,
        "time_index": time_index,
        "polarization_basis": polarization_basis_of(polarization),
    }


def _write_sky_image(
    sky_image, components, time_coord, frequency_coord, direction_frame, overwrite
):
    """Rasterise ``components`` on the imager's grid, write the XRADIO image
    (``SKY``, Jy/pixel, and the list of the point sources) and return the path of the Zarr
    store written."""
    import xarray as xr
    from xradio.image import make_empty_sky_image

    from astroviper.processing_functions.simulation.sky_components import (
        drawn_point_sources,
        stokes_sky_model_cube,
    )
    from astroviper.processing_functions.visibility_prediction.point_source_list import (
        add_simulated_point_sources,
    )
    from astroviper.utils.data_group_tools import modify_data_groups_xds
    from astroviper.utils.io.image_store import write_zarr_image_store

    time_index = sky_image["time_index"]
    unix_seconds = float(np.asarray(time_coord["data"], dtype=np.float64)[time_index])
    img_xds = make_empty_sky_image(
        phase_center=sky_image["phase_direction"],
        image_size=sky_image["image_size"],
        cell_size=sky_image["cell_size"],
        frequency_coords=np.asarray(frequency_coord["data"], dtype=np.float64),
        pol_coords=sky_image["polarization_coords"],
        time_coords=[
            unix_seconds / 86400.0 + 40587.0
        ],  # unix seconds (UTC) -> MJD days
        direction_reference=direction_frame,
        do_sky_coords=False,
    )
    drawing = {
        "components": components,
        "l_axis": img_xds.l.values,
        "m_axis": img_xds.m.values,
        "phase_center_ra_dec": sky_image["phase_direction"],
        "polarization_basis": sky_image["polarization_basis"],
        "stokes": sky_image["polarization_coords"],
        "n_frequency": img_xds.sizes["frequency"],
        "time_index": time_index,
    }
    img_xds["SKY"] = xr.DataArray(
        stokes_sky_model_cube(**drawing)[None],
        dims=("time", "frequency", "polarization", "l", "m"),
        attrs={"units": "Jy/pixel", "pixels_hold_integrals": True},
    )
    img_xds.attrs.get("data_groups", {}).pop("base", None)
    modify_data_groups_xds(
        img_xds,
        data_group_out_name="base",
        data_group_out={"sky": "SKY"},
        description=(
            "Simulated sky model in Jy/pixel (all components, no primary beam), "
            "written by astroviper.distributed_applications.simulation.simulate_processing_set."
        ),
    )
    flux, ra_dec = drawn_point_sources(**drawing)
    if len(ra_dec):
        add_simulated_point_sources(img_xds, flux, ra_dec)
    return write_zarr_image_store(
        img_xds, sky_image["image_store"], overwrite=overwrite
    )
