"""Single source of truth for shared simulation-parameter descriptions.

Parameters that appear in more than one layer of the simulation stack (the
distributed application, the node task and the processing function) are
described **here**; ``python -m astroviper.utils.param_docs sync`` propagates the
descriptions into every function decorated with
:func:`~astroviper.utils.param_docs.shares_param_docs` (see
``processing_functions/imaging/_param_docs.py`` for the pattern).
"""

SIMULATION_PARAM_DOCS = {
    "polarization": (
        "MSv4 polarization labels to simulate, a subset of one instrumental basis\n"
        '(``["RR", "RL", "LR", "LL"]`` or ``["XX", "XY", "YX", "YY"]``).'
    ),
    "sky_components": (
        "Sky components of any kind (point, gaussian, disk, gaussian_ring,\n"
        "m_ring, crescent, annulus, exponential_disk, tapered_power_law,\n"
        'shapelet): ``{"kind", "flux", "ra_dec", <shape parameters>}`` as\n'
        "described in :mod:`~astroviper.processing_functions.simulation.sky_components`.\n"
        "``stokes``, the ``[I, Q, U, V]`` of a source, can take the place of ``flux``."
    ),
    "sky_model_image": (
        "A sky image added to the components and seen through the same beams: an\n"
        "XRADIO image (the path of a FITS, CASA or Zarr image for the distributed\n"
        "application and the node task, the opened dataset for the processing\n"
        "function) with ``SKY``, the flux density of each pixel in Jy/pixel, in\n"
        "one time plane and in Stokes planes; a Stokes plane that it does not have\n"
        "is zero. Q and U refer to north at each pixel. ``l, m`` are SIN projected\n"
        "about the reference direction of the image, in the frame that the image\n"
        "names, or about the phase centre if the image has no reference direction.\n"
        "Every channel takes the image channel in which it lies, and an image\n"
        "of one channel holds for all. The point sources that an image written with\n"
        "``sky_image_params`` lists are at their exact places, not in its pixels.\n"
        "The image is not part of the sky image written with ``sky_image_params``."
    ),
    "sky_model_image_predict": (
        'How ``sky_model_image`` is predicted: ``{"predict": "dft"}`` (default),\n'
        "the exact direct Fourier transform over the non-zero pixels, the w term\n"
        'included unless ``uvw_params["w_term"]`` is False; or\n'
        '``{"predict": "gridded", "gridding_kernel_params": ...,\n'
        '"fft_padding": 1.2}``, FFT and degridding with an anti-aliasing kernel,\n'
        'which has no w term and so needs ``uvw_params["w_term"]`` False. It also\n'
        "needs one symmetric beam model for all antennas, pointing at the centre of\n"
        "the image, the phase centre; every Mueller element that is not zero; and an\n"
        "image in the frame of the simulation with equal steps, ``l = m = 0`` at\n"
        "pixel ``n // 2``, more pixels than the gridding kernel has cells, and cells\n"
        "that are small enough for the longest baseline. ``fft_padding`` must be at\n"
        "least 1.05."
    ),
    "point_source_flux": (
        "Flux density of every point source in the four instrumental correlations\n"
        "(``RR, RL, LR, LL`` or ``XX, XY, YX, YY``) of receptors at position angle 0;\n"
        "singleton time/frequency axes broadcast.  Real, or complex with conjugate\n"
        "cross hands (``XY = U + iV``, ``YX = U - iV``; ``RL = Q + iU``,\n"
        "``LR = Q - iU``).  Q and U refer to north at the source (IAU)."
    ),
    "point_source_ra_dec": (
        "Right ascension and declination of the point sources (per time or fixed)."
    ),
    "gaussian_source_flux": (
        "Integrated flux of each Gaussian source in the four instrumental\n"
        "correlations; singleton time/frequency axes broadcast.  ``None``\n"
        "(default) simulates no Gaussian sources."
    ),
    "gaussian_source_ra_dec": (
        "Right ascension and declination of the Gaussian sources (per time or fixed)."
    ),
    "gaussian_source_shape": (
        "``[major, minor, position angle]`` FWHM shape of each Gaussian source, in\n"
        "the imaging clean-beam convention\n"
        "(:func:`astroviper.processing_functions.imaging.imaging_conclude.restore.elliptical_gaussian_uv_taper`)."
    ),
    "disk_source_flux": (
        "Integrated flux of each limb-darkened disk source in the four\n"
        "instrumental correlations; singleton time/frequency axes broadcast.\n"
        "``None`` (default) simulates no disk sources."
    ),
    "disk_source_ra_dec": (
        "Right ascension and declination of the disk sources (per time or fixed)."
    ),
    "disk_source_shape": (
        "``[major, minor, position angle]`` outer diameters and orientation of\n"
        "each (inclined) disk, in the Gaussian-source / clean-beam position-angle\n"
        "convention\n"
        "(:func:`astroviper.processing_functions.simulation.limb_darkened_disk.limb_darkened_disk_uv_response`)."
    ),
    "disk_source_limb_darkening": (
        "Power-law limb-darkening exponent ``alpha`` of each disk\n"
        "(``I ~ mu**alpha``, Hestroffer 1997): ``0`` uniform disk (the default\n"
        "when ``None``), ``> 0`` darker towards the limb, ``-2 < alpha < 0`` limb\n"
        "brightened, ``-2`` an infinitely thin ring."
    ),
    "gaussian_ring_source_flux": (
        "Integrated flux of each Gaussian-broadened ring source (a thin ring\n"
        "convolved with a circular Gaussian; ``radius = 0`` is a Gaussian, nested\n"
        "rings model a protoplanetary disk) in the four instrumental\n"
        "correlations; singleton time/frequency axes broadcast.  ``None``\n"
        "(default) simulates no ring sources."
    ),
    "gaussian_ring_source_ra_dec": (
        "Right ascension and declination of the ring sources (per time or fixed)."
    ),
    "gaussian_ring_source_shape": (
        "``[radius, fwhm, inclination, position angle]`` of each ring: ring radius\n"
        "and FWHM of the broadening Gaussian (radians), inclination (radians,\n"
        "``0`` face-on) and the position angle of the major axis in the\n"
        "Gaussian-source / clean-beam convention\n"
        "(:func:`astroviper.processing_functions.simulation.gaussian_ring.gaussian_ring_uv_response`)."
    ),
    "ms_v2_path": (
        "Additionally write the simulated MSv4 as a CASA Measurement Set v2 at\n"
        "this path via the optional `arcae <https://github.com/ska-sa/arcae>`_\n"
        "backend (``utils.io.measurement_set_v2.write_measurement_set_v2``).\n"
        "Default ``None`` (no MSv2 output)."
    ),
    "phase_center_ra_dec": (
        "Phase centre of the array per time (time-varying for mosaics) or fixed."
    ),
    "beam_models": (
        "Antenna beam models\n"
        "(:mod:`~astroviper.processing_functions.antenna_beams.beam_models`):\n"
        "analytic dicts, beam polynomial datasets and aperture (Zernike) models,\n"
        "which have a full Jones matrix.  The distributed application and the node\n"
        "task also take an aperture model as its path: ``<name>.arm.zarr`` for the\n"
        "default model of a store, or ``<name>.arm.zarr/<model>``.  A model may\n"
        "describe only one type of antenna (its attribute ``antenna_type``): give\n"
        "every antenna its own with ``beam_model_map``.  A model is evaluated at the\n"
        "channel frequencies as they are; outside its frequencies\n"
        "or elevations an aperture model is taken at the nearest end, and the\n"
        "distributed application warns of it.  The beam of an extended component is\n"
        "that at its centre."
    ),
    "beam_model_map": "Index into ``beam_models`` for each antenna.",
    "beam_params": (
        "Beam evaluation parameters: ``mueller_selection``, the row-major indices of\n"
        "the elements of the 4x4 Mueller matrix of a baseline to apply, the others\n"
        "being zero (default all 16); ``frequency_interpolation``, how an aperture\n"
        'model is taken between its frequencies: ``"linear"`` (default) or\n'
        '``"nearest"``; and ``beyond_valid_radius``, the beam of an aperture model\n'
        'beyond its valid radius: ``"zero"`` (default) or ``"extrapolate"``, the far\n'
        "field of the fitted aperture field, with sidelobes at the right places, but\n"
        "not measured there.  Analytic models and beam polynomials always end at their\n"
        "own radius."
    ),
    "pointing_ra_dec": (
        "Direction of the beam centre of every antenna (per time or fixed);\n"
        "``None`` points every antenna at the phase centre."
    ),
    "antenna_receptor_angle": (
        "Angle of receptor X, or of the reference direction of the receptors R and\n"
        "L, on every antenna: from the direction of increasing elevation towards\n"
        "decreasing azimuth, the sense in which the position angle increases.\n"
        "``None``: 0.  An aperture model belongs to receptors at one angle (see its\n"
        "``provenance``), which must be given here."
    ),
    "azimuth_axis_position": (
        "ITRF geocentric position whose vertical is the azimuth axis of each\n"
        "antenna, for its parallactic angle and elevation (see\n"
        ":func:`~astroviper.processing_functions.coordinates.calculate_parallactic_angles.azimuth_axis_positions`).\n"
        "``None``: the position of the antenna, which stands on its own horizon."
    ),
    "uvw_params": (
        "``auto_correlations`` (bool, default False) and ``w_term`` (bool,\n"
        "default True; ``False`` zeroes the ``w`` coordinate before the\n"
        "visibilities are computed, the two dimensional approximation without\n"
        "the ``w (n - 1)`` phase, so that an imager without w projection can be\n"
        "tested against an exactly consistent sky).  The uvw follow the\n"
        "archival / VLBI convention adopted by MSv4:\n"
        "``uvw = P(antenna1) - P(antenna2)`` (see\n"
        ":func:`~astroviper.processing_functions.simulation.calculate_uvw.calculate_uvw`)."
    ),
    "noise_params": (
        "Thermal-noise system parameters (``casatools.simulator.setnoise`` tsys-manual\n"
        "model): ``t_receiver``, ``t_atmos``, ``tau``, ``ant_efficiency``,\n"
        "``spill_efficiency``, ``corr_efficiency``, ``quantization_efficiency``,\n"
        "``t_cmb`` and ``random_seed`` (the noise of a visibility depends only on\n"
        "the seed and the indices of its time and channel, not on the chunking);\n"
        "``None`` disables noise (unit weights)."
    ),
    "antenna_dish_diameter": (
        "Diameter of the main reflector of each antenna\n"
        "(``antenna_xds.ANTENNA_DISH_DIAMETER``); it sets the effective area of the\n"
        "noise model, ``ant_efficiency * pi * D1 * D2 / 4``.  Required when\n"
        "``noise_params`` is given; the beam models keep their own (effective)\n"
        "``dish_diameter``."
    ),
    "parallactic_angle_site": (
        "Place whose vertical is the azimuth axis of the antennas, for their\n"
        'parallactic angles and elevations: ``"antenna"``, each antenna stands on\n'
        'its own horizon, or ``"array"``, all mounts are parallel to the vertical at\n'
        "the reference position of the array, so that all antennas have one\n"
        'parallactic angle.  ``None`` (default) is ``"array"`` for the VLA and the\n'
        'ATCA, which are built so, and ``"antenna"`` for all other telescopes.  The\n'
        "axis of an equatorial mount is that of the Earth."
    ),
    "direction_frame": (
        'Astropy frame of all right ascension / declination inputs (``"icrs"`` or ``"fk5"``).'
    ),
    "calculate_observation_geometry.direction_frame": (
        "Frame of the directions that are returned, that of the image. Directions\n"
        "in the other frame are converted."
    ),
    "simulate_processing_set.data_effects": (
        "Effects of measured data that the visibilities have. ``None`` (default): none, and\n"
        "each visibility is that of the middle of its integration and channel, for an array\n"
        "at rest. With them it is a weighted sum of exact visibilities\n"
        "(:mod:`~astroviper.processing_functions.simulation.measured_visibilities`) at places in\n"
        "the channel and at moments of the integration, 3 to 6 of each in most observations, so\n"
        "a run takes up to 36 times as long. The imagers correct these effects with their\n"
        "parameter ``data_effects``. A list of these names:\n"
        "\n"
        '- ``"aberration"``: the array moves with the Earth and sees the sources in other\n'
        "  directions, for the phases as for the beams. As in the data of the VLA and of ALMA\n"
        "  ``UVW`` has no scale for this. The array measures the channels as they are for the\n"
        '  ``observer`` ``"TOPO"`` of ``frequency_params``. For ``"BARY"``, ``"lsrk"`` (the\n'
        '  default) and ``"lsrd"`` it measures the frequencies that become these channels\n'
        "  when they are converted, up to 1.7e-4 higher or lower. Another observer is refused.\n"
        '- ``"channel_width"``: the mean over the ``channel_width`` of ``frequency_params``, as\n'
        "  in channels that were averaged. The flux of a source is that of the middle of the\n"
        "  channel.\n"
        '- ``"hanning_smoothing"``: 1/4, 1/2 and 1/4 of the visibilities at three frequencies,\n'
        "  that of the channel and those one ``channel_width`` before and after it, as in data of\n"
        "  the VLA after its pipeline. As the correlator measures no longer ones, a source has no\n"
        "  visibility where its delay is longer than half of the inverse of the width. The flux\n"
        "  is that of the middle of the channel, and the noise is not smoothed. It cannot come\n"
        '  with ``"channel_width"``.\n'
        '- ``"integration_time"``: the mean over the ``time_delta`` of ``time_params``, in\n'
        "  which the Earth turns the baselines and the antennas, while the fringes are stopped\n"
        "  at the phase centre.\n"
        '- ``"beam_motion"``: the mean over the way of the antennas in an integration, the\n'
        "  median of the steps of all antennas to the neighbouring integrations in\n"
        "  ``pointing_ra_dec``. Where there is no neighbour without a gap they do not move.\n"
        "\n"
        'Each of them needs the ``"w_term"`` of ``uvw_params``.'
    ),
    "simulate_processing_set.data_effects_params": (
        "``data_effects``, as\n"
        ":func:`~astroviper.processing_functions.simulation.measured_visibilities.resolve_data_effects_params`\n"
        "gives them for the whole observation: the same for every chunk, apart from\n"
        "``pointing_motion``, which has the times of the chunk. ``None`` (default): none."
    ),
    "implementation": (
        'Visibility kernel implementation: ``"cpp"`` (multithreaded C++, default) or\n'
        '``"numpy"`` (vectorised NumPy reference).  ``vis`` in ``kernels`` applies to\n'
        '``"cpp"`` only.'
    ),
}
