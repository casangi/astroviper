"""Single source of truth for shared imaging-parameter descriptions.

Every parameter below is spelled out in more than one layer of the imaging
stack (the distributed-graph driver, the node task and the science processing
functions).  Edit the canonical description **here** and run
``python -m astroviper.utils.param_docs sync`` to propagate it into every
function decorated with
:func:`~astroviper.utils.param_docs.shares_param_docs` (CI verifies it with
``... param_docs check``).

Each value is the NumPy-style *description* body only (no ``name : type`` line):
the per-function ``name : type`` line -- which encodes the type and whether the
parameter is optional -- is preserved by the codegen, so the same description
can be shared by functions that give the parameter different defaults.

A key ``"<function name>.<parameter name>"`` gives the decorated functions of
that name their own description of the parameter, in place of the shared one.
"""

_IMAGE_COORDINATES_DOC = (
    "Image geometry and output coordinates: ``image_size`` (pixels), ``cell_size``\n"
    "and ``phase_direction`` (rad), ``frequency_coords``, the centres of the image\n"
    "channels (Hz), ``time_coords``, ``polarization_coords`` and the\n"
    "``fft_padding`` gridding/FFT padding factor. ``polarization_coords`` is\n"
    '``["I", "Q"]`` (linear feeds) or ``["I", "V"]`` (circular feeds) to image\n'
    'the two parallel hands, or ``["I", "Q", "U", "V"]`` to image all four\n'
    "correlations (see ``instrument_polarization_basis``). The labels must be a\n"
    "nonempty one-dimensional vector. An xarray DataArray must have exactly\n"
    "the dimension ``polarization``; other dimension names are rejected.\n"
    "``time_coords`` accepts XRADIO image-factory time formats: numeric MJD\n"
    "(UTC) days, numeric strings, ISO time strings, datetime64 values, Python\n"
    "datetime objects, or Astropy Time, as scalars or one-dimensional sequences.\n"
    "Times must be finite and nonempty; validation preserves the supplied values.\n"
)
_IMAGE_PARAMS_DOC = (
    _IMAGE_COORDINATES_DOC
    + "``direction_reference``, the frame of ``phase_direction`` and of the image, is\n"
    '``"fk5"`` (default) or ``"icrs"``. With ``beam_models`` the applications\n'
    "``image_cube_single_field`` and ``image_continuum_single_field`` take that of the\n"
    "phase centre of the data by default, and their node tasks need it.\n"
    "Distributed single-field imagers require exactly one image time plane and\n"
    "an explicit ``fft_padding``. Designed kernels, including the default,\n"
    "require padding at least 1.05; CASA's fixed kernel permits 1.0."
)
_MOSAIC_IMAGE_PARAMS_DOC = (
    _IMAGE_COORDINATES_DOC
    + "``phase_direction`` is the centre of the image. It is the tangent point of all\n"
    "pointings, too, and can be any place among them. ``direction_reference``, its frame\n"
    'and that of the image, is ``"fk5"`` or ``"icrs"``. The application takes that of the\n'
    "phase centres of the data by default, its node task needs it, and the processing\n"
    'functions take ``"fk5"`` without it. The image has one time plane. ``fft_padding``,\n'
    "at least 1.05, is required. It pads the grid of the point spread function; the\n"
    "gridder chooses the size of its own grid from the beams. ``cell_size`` is in radians.\n"
    "A restored image and an automatic mask need square pixels."
)

_CONTINUUM_IMAGE_PARAMS_DOC = (
    _IMAGE_PARAMS_DOC + "\nContinuum imaging also requires\n"
    "``n_taylor_terms`` (CASA ``nterms``) and ``reference_frequency`` in Hz.\n"
    "``spectral_reference``\n"
    'sets the spectral frame (default ``"lsrk"``). ``taylor_variable`` is the\n'
    'variable ``x`` of the Taylor terms: ``"frequency"`` (default), ``nu /\n'
    "reference_frequency - 1``, or, only for the imager with beam models of the\n"
    'antennas, ``"log_frequency"``, ``ln(nu / reference_frequency)``. That imager\n'
    "refuses the keys that follow, of a round beam. ``primary_beam_model``\n"
    "selects ``airy`` (default) or ``casa_airy``; ``list_dish_diameters`` and\n"
    "``list_blockage_diameters`` are arrays in metres,\n"
    "``primary_beam_max_radius_1ghz`` is a radius in radians at 1 GHz, and\n"
    "``primary_beam_ipower`` is the exponent applied to the voltage pattern\n"
    "(default 2, the power beam). A diameter that is left out is that of the\n"
    "antennas of the data\n"
    "(:func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_diameters`)."
)

# With beam models, for the user of the application.
_CONTINUUM_VARIABLES_KEEP_DOC = (
    'Logical image-variable keys to retain on disk (e.g. ``"sky_residual"``,\n'
    '``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``).\n'
    "Restoration automatically retains its selected restored Taylor\n"
    'products, the derived ``"alpha"``, ``"alpha_error"``, and, when\n'
    'available, ``"beta"``, and ``"beam_fit_params_sky_restored"``, the beam\n'
    "the restore applied; with a ``restoring_beam`` also\n"
    '``"beam_fit_params_point_spread_function"``.\n'
    "Restored and spectral products require ``restore=True``. Alpha products\n"
    "require at least two Taylor terms; beta requires at least three.\n"
)
_SPECTRA_OF_TAYLOR_TERMS_DOC = (
    "They describe spectra that are smooth\n"
    "over the band. The residual reaches 1e-6 of the brightest source only if the sky is\n"
    "such a polynomial. A power law with a spectral index of -0.7 over 2 to 4 GHz differs\n"
    "from two terms by 2 per cent of the flux, from three terms by 0.3 per cent and from\n"
    'four by 0.06 per cent (with ``taylor_variable="log_frequency"`` by 0.9, 0.04 and\n'
    "0.001 per cent). In the residual image about 5e-4 of the brightest source remain\n"
    "with two terms and 1e-4 with three; for an index of -2.5 it is 4e-3 to 8e-3 and\n"
    "1e-3 to 2e-3. Set ``threshold`` above this value: cleaned deeper, false components\n"
    "grow. Then about 1e-3 of the brightest source is wrong in the restored term 0 with\n"
    'three terms and indices from -1 to 1; four terms or ``"log_frequency"`` leave less.\n'
    "Spectral indices need three terms or more. They are right to 0.01 for sources above\n"
    "a third of the brightest one well inside the beam, and to some 0.01 for faint\n"
    "sources near a bright one or far from the pointing centre. An index is written only\n"
    "where Stokes I is above five times its own noise. Q and U turn with the wavelength:\n"
    "over 2 to 4 GHz three terms are right to 1 per cent of the polarized flux up to a\n"
    "rotation measure of 16 rad/m**2, four terms up to 39 rad/m**2; over one spectral\n"
    "window of 128 MHz at 3 GHz two terms are enough up to 295 rad/m**2. What the terms\n"
    "cannot describe stays in the residual image, with its sidelobes. It changes Stokes I\n"
    "only through the instrumental polarization, by about 1e-5 of the brightest source\n"
    "for 5 per cent of polarization and a rotation measure of 100 rad/m**2. The terms of\n"
    "Q and U do not measure the rotation measure: for stronger rotation image a part of\n"
    "the band, or a cube with wide channels, and use rotation measure synthesis. More\n"
    "terms need more signal: the third term has about 30 times the noise of the image."
)
_TAYLOR_TERMS_DOC = (
    "With ``beam_models``, ``frequency_coords`` gives only the band: each channel of the\n"
    "data that is nearest to one of these frequencies is used, and the application makes\n"
    "the image channels itself. ``direction_reference`` is by default that of the phase\n"
    "centre of the data. ``n_taylor_terms`` is 1 to 4 then, and the terms are\n"
    "those of the sky without the primary beam. " + _SPECTRA_OF_TAYLOR_TERMS_DOC
)
_CONTINUUM_MOSAIC_IMAGE_PARAMS_DOC = (
    _MOSAIC_IMAGE_PARAMS_DOC + "\n"
    "A continuum image also needs ``n_taylor_terms`` (CASA ``nterms``), 1 to 4, and\n"
    "``reference_frequency`` in Hz. ``frequency_coords`` gives only the band: each channel\n"
    "of the data that is nearest to one of these frequencies is used, and the application\n"
    "makes the image channels itself. ``spectral_reference`` is the spectral frame\n"
    '(default ``"lsrk"``). ``taylor_variable`` is the variable ``x`` of the Taylor terms:\n'
    '``"frequency"`` (default), ``nu / reference_frequency - 1``, or ``"log_frequency"``,\n'
    "``ln(nu / reference_frequency)``. The keys of a round primary beam are refused.\n"
    "The terms are those of the sky without the primary beam.\n"
    + _SPECTRA_OF_TAYLOR_TERMS_DOC
)

_CONTINUUM_PRIMARY_BEAM_IMAGE_PARAMS_DOC = (
    'The beam: ``primary_beam_model``, ``"airy"`` (default) or ``"casa_airy"``;\n'
    "``list_dish_diameters`` and ``list_blockage_diameters`` in metres, of which\n"
    "the first is used;\n"
    "``primary_beam_ipower``, the exponent of the voltage pattern (default 2, the\n"
    'power beam); and, for ``"casa_airy"``, ``primary_beam_max_radius_1ghz``, the\n'
    "support radius in radians at 1 GHz, which scales inversely with frequency.\n"
    "The driver adds the values that are left out from the antennas\n"
    "(:func:`~astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam.resolve_continuum_primary_beam`)."
)

_CONTINUUM_PRIMARY_BEAM_RESOLUTION_PARAMS_DOC = (
    'Primary-beam configuration. ``primary_beam_model`` is ``"airy"`` (default),\n'
    'the obscured Airy disk, or ``"casa_airy"``, the beam of ``tclean``.\n'
    "``list_dish_diameters`` and ``list_blockage_diameters`` contain metres;\n"
    "``primary_beam_max_radius_1ghz`` is a radius in radians at 1 GHz; and\n"
    "``primary_beam_ipower`` is the voltage-pattern exponent (default 2, the\n"
    "power beam). A diameter that is left out is that of the antennas."
)


_PRIMARY_BEAM_TELESCOPE_DOC = (
    "``telescope`` selects a beam by name and not from the antennas:\n"
    '``"alma"``, ``"aca"``, ``"ngvla"`` or ``"vla_nvss"``, the Airy disk of\n'
    ":func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_model`,\n"
    "of which the diameters and the cut can be replaced;\n"
    'or ``"vla"``, the EVLA beam polynomial of CASA\'s ``PBMath1DEVLA``,\n'
    "with the coefficients CASA picks for each channel (of its two 10052 MHz\n"
    "rows, the first), at the exact radius and zero beyond 58 arcmin at\n"
    "1 GHz, past the 5 percent power level its polynomials were fitted to; it\n"
    "refuses the diameters.\n"
    "``beam_model``, alone, is an analytic dict\n"
    "or a beam-polynomial dataset as ``simulate_processing_set`` takes it in\n"
    '``beam_models`` (``"vla"`` is\n'
    '``read_beam_polynomial_coefficients("EVLA_")``). The beam is the square\n'
    "of the voltage pattern the simulator applies for the model, computed by\n"
    "the same function\n"
    "(:func:`~astroviper.processing_functions.antenna_beams.symmetric_beams.symmetric_beam_response`);\n"
    'an Airy disk (``func="airy"``) the imager interpolates from a radial\n'
    "table, within 1e-9 of it.\n"
    "The CASA variants, to compare with the ``.pb`` of ``tclean``, are such\n"
    'models: ``airy_disk_model(telescope, func="casa_airy")`` and\n'
    '``read_beam_polynomial_coefficients("EVLA_", n_sample=10000)``.\n'
    "Aperture (Zernike) models are not supported: they are not azimuthally\n"
    "symmetric and turn on the sky with the parallactic angle. Cube imaging\n"
    "takes them as ``beam_models``."
)

_PRIMARY_BEAM_WITHOUT_ANTENNAS_DOC = (
    "The primary beam of the imager. There are no antennas here to look it up\n"
    "from: give ``effective_dish_diameter`` and ``blockage_diameter`` (metres),\n"
    "``telescope`` or ``beam_model``. ``max_rad_1GHz`` (radians at 1 GHz, scaled\n"
    "as 1 / frequency) is a cut, beyond which the beam is zero.\n"
    + _PRIMARY_BEAM_TELESCOPE_DOC
)

_PRIMARY_BEAM_IMAGE_DATASET_DOC = (
    "Image dataset with ``time``, ``frequency``, ``polarization``, ``l`` and\n"
    "``m`` coordinates. Changed in place: ``PRIMARY_BEAM`` is added, unless\n"
    "it already exists."
)

_PRIMARY_BEAM_DATA_GROUP_IN_DOC = (
    "Image data group whose existing entries are carried into the output\n"
    'group. Default ``"residual"``.'
)

_PRIMARY_BEAM_DATA_GROUP_OUT_DOC = (
    "Name of the data group under which ``PRIMARY_BEAM`` is registered.\n"
    'Default ``"residual"``.'
)

_PRIMARY_BEAM_IPOWER_DOC = (
    "Voltage-pattern exponent: ``1`` returns voltage and ``2`` returns the\n"
    "power primary beam. Defaults to ``2``."
)

_PRIMARY_BEAM_FLOAT_DTYPE_DOC = (
    "Floating-point precision for the primary beam. Defaults to\n``numpy.float64``."
)

_AUTO_MASK_DATA_GROUP_IN_DOC = 'Data group of the residual. Default ``"residual"``.'
_AUTO_MASK_DATA_GROUP_OUT_DOC = 'Data group that gets the mask. Default ``"residual"``.'

_RESTORE_ARRAYS_TARGET_BEAM_DOC = (
    "Target beam ``[major, minor, pa]`` in radians; ``None`` restores each\n"
    "plane with its own beam."
)

_COMMON_BEAM_TARGET_BEAM_DOC = "The target ``[major, minor, pa]`` in radians."

_RESTORING_BEAM_DOC = (
    "``None`` restores each plane with its own PSF fit [CASA ``tclean``\n"
    "``restoringbeam=''``]. ``[major, minor, pa]`` (FWHM and position angle\n"
    "in radians, as ``BEAM_FIT_PARAMS``; ``major >= minor > 0``,\n"
    "``|pa| <= pi``) restores every plane to that beam as ``tclean`` does\n"
    "since CASA 5.6 (CAS-12148): the model is convolved with the unit-peak\n"
    "target beam, and the residual with the Gaussian that takes the plane's\n"
    "PSF beam to the target, times the ratio of the beam areas, so it is in\n"
    "Jy per target beam. ``SKY_RESIDUAL`` is unchanged. A plane whose PSF\n"
    "beam the target does not contain, or that has no PSF fit, keeps its\n"
    "residual unconvolved and unscaled, as ``tclean`` does, and is named in a\n"
    "warning. The continuum imager refuses a target that does not contain its\n"
    "PSF beam, and any target when its PSF fit failed, right after that fit\n"
    "in its first imaging cycle: the residual update has run, but no model\n"
    "update. With primary-beam correction a restore cutoff below 1e-3 is\n"
    "refused (``primary_beam_limit``; in cube imaging that of\n"
    "``cycle_control_params``, where 0 restores at 0.2): in the transform to\n"
    "the target, the float32 rounding of the residual divided by the primary\n"
    "beam, large near its nulls, would spread over the corrected image. The\n"
    "beam is recorded as ``BEAM_FIT_PARAMS_SKY_RESTORED``. For\n"
    "``tclean``'s ``restoringbeam='common'``, see\n"
    ":func:`~astroviper.processing_functions.image_analysis.common_beam.common_beam`."
)
# What a larger clean beam does to the flux that is still in the residual.
_TAYLOR_SKY_LARGER_BEAM_DOC = (
    "The convolution of the residual lowers a source in the high image channels,\n"
    "whose PSFs are small, more than in the low ones. The Taylor terms of the\n"
    "residual allow for it, so a point source has its spectral index there too.\n"
    "Extended emission does not: in the residual it has the resolution of each\n"
    "channel, also without a ``restoring_beam``, and its index is too steep. The\n"
    "beam should be small against the primary beam: at half power the index of a\n"
    "point source in the residual was wrong by 0.01 for a fifteenth of the\n"
    "primary beam, and by 0.1 for a fifth."
)
_TAYLOR_SKY_TARGET_BEAM_DOC = (
    "``None`` (default): the clean beam is the fit to the PSF. ``[major, minor,\n"
    "pa]`` (FWHM and position angle in radians, as ``BEAM_FIT_PARAMS``;\n"
    "``major >= minor > 0``, ``|pa| <= pi``): the model is convolved with this\n"
    "beam, and the residual with the Gaussian that takes the PSF beam to it,\n"
    "times the ratio of the beam areas.\n"
    + _TAYLOR_SKY_LARGER_BEAM_DOC
    + "\nA beam that does not contain the PSF beam, or a PSF without a fit, leaves\n"
    "the residual as it is, with a warning. With\n"
    "primary-beam correction a ``primary_beam_limit`` below 1e-3 is refused:\n"
    "the rounding errors of the residual, large where they are divided by a\n"
    "small primary beam, would spread over the image. The beam is recorded as\n"
    "``BEAM_FIT_PARAMS_SKY_RESTORED``."
)

_CONTINUUM_DECONVOLVER_DOC = (
    'Deconvolution algorithm for the model update. ``"hogbom"`` (C++,\n'
    'threaded across planes) requires one Taylor term. Use ``"mtmfs"``\n'
    'for two to four terms. ``"asp"``\n'
    "(C++, adaptive scale pixel) cleans Taylor term zero only and needs\n"
    '``image_params["n_taylor_terms"] = 1``. In MVC its significance test\n'
    "(``asp_scale_significance``) needs a ``clean_mask`` or an automatic mask\n"
    "that leaves more pixels of the primary-beam support outside it than the\n"
    "image has outside that support: Asp takes the noise from the median\n"
    "absolute deviation of the pixels outside its mask, and MVC sets the\n"
    "residual to 0 outside the support. Without either that noise is 0, or\n"
    "after the residual-shaped components that of their sidelobes there (a\n"
    'warning is logged). ``"mtmfs"`` (C++, multi-term multi-frequency\n'
    "synthesis) cleans the Taylor terms together and needs\n"
    '``image_params["n_taylor_terms"]`` from 2 to 4. Other values are\n'
    "refused before anything is written, without substituting another algorithm\n"
    "or Taylor order."
)

_WIDE_FIELD_CONTINUUM_DECONVOLVER_DOC = (
    'Deconvolution algorithm for the model update. ``"mtmfs"`` (C++, multi-term\n'
    "multi-frequency synthesis) cleans two to four Taylor terms together.\n"
    '``"hogbom"`` (C++, threaded across planes) and ``"asp"`` (C++, adaptive scale\n'
    "pixel) clean an image of one term. Another combination is refused."
)

_CONTINUUM_MODE_DOC = (
    "Top-level workflow selection; do not place it inside ``image_params``.\n"
    'The default is ``"mvc"``.\n'
    '``"mfs"`` grids Taylor-weighted\n'
    "visibilities directly. Its ``SKY_MODEL`` Taylor coefficients describe\n"
    "the apparent sky, ``A_nu * I_nu``; consequently ``tt1 / tt0`` contains\n"
    "both the intrinsic source spectral index and the primary-beam spectral\n"
    "index. Wideband primary-beam correction fits the beam in the same Taylor\n"
    "basis and divides the apparent-sky polynomial by the beam polynomial\n"
    "before restoration, removing that contribution from corrected spectral\n"
    "products.\n"
    '``"mvc"`` forms\n'
    "channel images and common-beam Taylor equations, and predicts\n"
    "``M_nu * A_nu / Abar``. Its ``SKY_MODEL`` coefficients therefore describe\n"
    "the intrinsic spectrum under the common-beam convention, so\n"
    "``tt1 / tt0`` excludes the primary-beam spectral index. These conventions\n"
    "match CASA's standard-gridder MT-MFS and MVC behavior. MVC images the two\n"
    'parallel hands only; ``["I", "Q", "U", "V"]`` is refused. With ``beam_models``\n'
    'the mode must be ``"mvc"``, which then images all four Stokes planes, too.'
)

_IMAGING_WEIGHTS_PARAMS_DOC = (
    'Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,\n'
    '``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an\n'
    "explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.\n"
    '``weighting_scope`` is ``"local"`` (default) for a density per\n'
    'frequency channel or ``"global"`` for one density across all selected\n'
    "channels in distributed continuum imaging. Natural weighting is\n"
    "independent of this scope."
)

_FIELD_NAME_DOC = (
    "Reserved field-selection argument, retained for future support. It does\n"
    "not currently filter fields; prepare a single-field input Processing Set."
)

_UNDECONVOLVED_IMAGE_GRIDDER_DOC = (
    "Registry name of the gridder (a key of\n"
    ":data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):\n"
    '``"anti_alias"`` (the default), ``"w_projection"`` or\n'
    '``"direct_fourier_transform"``, which uses neither ``gcf_xds`` nor\n'
    '``image_params["fft_padding"]``.'
)

_MODEL_STEP_DOC = (
    "A model update can change the sky model too much, most of all where the\n"
    "emission is extended. Of such a change only the best part stays\n"
    "(:func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_model_step`).\n"
    "If the residual visibilities of a channel grow all the same, in two model\n"
    "updates one after the other, the channel gets the sky model back that fits the\n"
    "data best. It goes on with one level of the cleaning if it had two\n"
    "(``refinement_fraction``), else it stops. A channel that ends without reaching\n"
    "its ``threshold``, for example by ``max_cycles``, has the best one, too\n"
    "(:func:`~astroviper.processing_functions.imaging.residual_update.chi_squared.return_to_best_model`).\n"
)
_IMAGER_BEAM_MODELS_DOC = (
    "Beams of the antennas, as ``simulate_processing_set`` takes them\n"
    "(:mod:`~astroviper.processing_functions.antenna_beams.beam_models`): analytic\n"
    "dicts, beam polynomial datasets and aperture (Zernike) models, which have a\n"
    "full Jones matrix. The distributed application and the node task also take an\n"
    "aperture model as its path: ``<name>.arm.zarr`` for the default model of a\n"
    "store, or ``<name>.arm.zarr/<model>``. Give paths where you can: a dataset goes\n"
    "to every task through the graph, and a path is opened there. ``None`` (default):\n"
    "no beam enters the prediction of the visibilities, and the primary beam is that\n"
    "of ``primary_beam_params``.\n"
    "With beam models every pixel of the sky model is a point source, and its\n"
    "visibilities are the exact sum: through the Jones matrices of the two\n"
    "antennas, each with its own pointing and parallactic angle, with the ``w``\n"
    "term. If there are many pixels, a degridder predicts the faint ones\n"
    "(``visibility_prediction_params``). The gridder makes only the images. So the\n"
    "residual is zero where the sky model is right, also with beams that are\n"
    "different, turn on the sky or mix the polarizations.\n"
    + _MODEL_STEP_DOC
    + "``PRIMARY_BEAM`` is then the effective primary beam\n"
    "(:mod:`~astroviper.processing_functions.imaging.normalization.weight_matrix`),\n"
    "the same in all Stokes planes. It is 0 where the beams of the antennas have\n"
    "ended: nothing is cleaned there. The residual, the sky model and the apparent\n"
    "restored image are the sky times this beam and have flat noise in Stokes I;\n"
    "the primary beam corrected image is the sky. In Q, U and V the noise is about\n"
    "the same where ``PRIMARY_BEAM`` is above 0.01. Near the first null of the beams\n"
    "a gridder without a beam, such as ``w_projection``, makes it many times larger,\n"
    "because the beams of the two receptors cancel there: do not use these planes\n"
    "there. Q and U of the images refer to north at each pixel. During the imaging\n"
    "cycles they refer to the axis ``m`` of the image, which is north at its centre:\n"
    "so do the thresholds, the automatic masks and the record of the cycles in these\n"
    "two planes. An image of I and Q has no U for the turn to north, which makes Q\n"
    "too small far from the centre, most near a pole\n"
    "(:func:`~astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north.turn_linear_polarization`).\n"
    "The time of the sum is proportional to the visibilities times the pixels of the\n"
    "sky model that are not zero. ``kernels`` chooses its implementation (``vis``),\n"
    "and ``single_precision_image`` sets the precision of its result. One thread of the\n"
    "reference does about 2e7 visibilities times pixels in a second. A model that holds\n"
    "noise, or the wide components of Asp, fills the image and makes every prediction\n"
    "slow: give a ``threshold`` of some times the noise, or a mask.\n"
    "The visibilities must be corrected for the parallactic angle of each antenna\n"
    "at the phase centre, which must be one, at the centre of the image. The\n"
    "processing functions need them with their geometry, from\n"
    ":func:`~astroviper.processing_functions.coordinates.observation_geometry.add_observation_geometry`,\n"
    "which the node task calls. A sample counts as flagged if in one correlation its\n"
    "weight is not positive or its visibility not finite, if its ``uvw`` is not finite,\n"
    "or if it is beyond the uv grid because the cells of the image are too large. A\n"
    "channel without a sample on the grid is refused.\n"
    "``primary_beam_params`` must be ``None``. All gridders, weightings,\n"
    "deconvolvers and masks and the other options work as without beam models, also\n"
    "``report`` and ``find_continuum_first_round`` of the application.\n"
    "A warning tells of channels without a valid sample, and of a strong source where\n"
    "``PRIMARY_BEAM`` is below ``primary_beam_limit``: it is not cleaned, and its\n"
    "sidelobes stay in the whole image.\n"
    "The imager refuses a gridder without the ``w`` term if ``|w| (1 - n)`` is above\n"
    "0.16 turns at the farthest pixel that the sky model can use, given by\n"
    "``primary_beam_limit`` or ``clean_mask``; above 0.07 turns the cycles are slow\n"
    "and the sky model can keep false components. The attribute\n"
    "``measurement_equation`` of the image tells this phase, the radius up to which\n"
    "the beams were used, and what was assumed\n"
    "(:func:`~astroviper.processing_functions.imaging.config_check.wide_field.check_wide_field_data`).\n"
    'The gridders ``"aw_projection"`` and ``"a_projection"`` (``gridder``) give the\n'
    "data the beams, too, to image many pointings together."
)
_IMAGER_BEAM_PARAMS_DOC = (
    "Evaluation of ``beam_models``: ``mueller_selection``, the row-major indices\n"
    "of the elements of the 4x4 Mueller matrix of a baseline to apply, the others\n"
    "being zero (default all 16; it needs 0, 5, 10 and 15, or 0 and 15 for an\n"
    "image from two correlations); ``frequency_interpolation``, how an aperture\n"
    'model is taken between its frequencies: ``"linear"`` (default) or\n'
    '``"nearest"``; and ``beyond_valid_radius``, the beam of an aperture model\n'
    'beyond its valid radius: ``"extrapolate"`` (default), the far field of the\n'
    "fitted aperture field, with sidelobes at the right places, but not measured\n"
    "there (the attribute ``measurement_equation`` of the image tells how far it\n"
    'was used), or ``"zero"``, the default of ``simulate_processing_set``. Analytic\n'
    "models and beam polynomials always end at their own radius."
)
_IMAGER_BEAM_MODEL_MAP_DOC = (
    "Number in ``beam_models`` of the beam model of each antenna:\n"
    "``{antenna name: number}``, or a list in the order of the antennas of the data.\n"
    "The names are those of ``antenna_xds``; XRADIO calls the antennas of a\n"
    "Measurement Set v2 ``<antenna>_<station>``. A dict serves Measurement Sets with\n"
    "different antennas, and may have more antennas than the data; a list needs the\n"
    "same antennas in all of them.\n"
    "``None`` (default): all antennas have the one model of ``beam_models``."
)
_IMAGER_POINTING_DOC = (
    'Where the antennas point, with ``beam_models``. ``"pointing_table"`` (default):\n'
    "each antenna points where the pointing table of the data (``pointing_xds``)\n"
    "tells, interpolated to the times of the visibilities; data without a pointing\n"
    "table are refused. Where the samples of an antenna are missing for more than an\n"
    "integration, its direction is not known, and its data get no weight: a warning\n"
    "names the antennas and the part of the weight, and more than half of it is an\n"
    'error. ``"phase_center"``: every antenna points at the phase centre.'
)
_IMAGER_DATA_EFFECTS_DOC = (
    "Effects of measured data that the prediction of the visibilities has with\n"
    "``beam_models``. ``None`` (default): none, which is right for the data of\n"
    "``simulate_processing_set`` without its ``data_effects``. Measured data need\n"
    '``"aberration"`` and ``"integration_time"``, those of antennas that move while they\n'
    'observe also ``"beam_motion"``, averaged channels ``"channel_width"``, and data of the\n'
    'VLA after its pipeline, those of VLASS too, ``"hanning_smoothing"``. A list of these\n'
    "names:\n"
    "\n"
    '- ``"aberration"``: the array moves with the Earth and sees the sources in other\n'
    "  directions. This changes their distances from the phase centre, and from the axis\n"
    "  of a beam, by up to 1e-4, with another factor at each time and in each direction.\n"
    "  Without it a source 18 arcmin from the phase centre is up to 0.1 arcsec from its\n"
    "  place, and an image of two epochs with a beam of 2.5 arcsec keeps 4e-3 of a source\n"
    "  at the half power point of the antennas in its residual. The ``uvw`` in data of\n"
    "  the VLA and of ALMA do not have this scale. They get it in memory, for each\n"
    "  integration, before anything else uses them; the stored data stay as they are.\n"
    "  Data whose baselines have this scale already are refused if it differs from 1 by\n"
    "  more than 1e-5: these are then longer or shorter than the distances between the\n"
    "  antennas. The observer of the frequencies must be known: those that the array has\n"
    "  measured (``TOPO``), or converted ones (``BARY``, ``lsrk``, ``lsrd``), which have a\n"
    "  part of the effect already. Other observers are refused. The gridder has the first\n"
    "  order only, which leaves 0.28 mas at 18 arcmin in the images of the cycles, and\n"
    "  nothing in the sky model.\n"
    '- ``"channel_width"``: a visibility is the mean over its channel. Only for channels\n'
    "  that are means over their width, for example averaged ones. Channels of the VLA and\n"
    "  of ALMA that nobody averaged, also not the correlator, have no such loss, or that of\n"
    '  ``"hanning_smoothing"``. On long baselines the mean makes a source weaker, the more\n'
    "  the farther it is from the phase centre: a mean over 2 MHz at 3 GHz takes 3e-3 of a\n"
    "  source at the half power point in the B configuration of the VLA, and 1.3e-2 at 14\n"
    "  arcmin. An average of ``n`` channels without a taper loses ``1 - 1 / n^2`` of this.\n"
    "  Smoothed channels that were averaged afterwards need this name, too (``mstransform``\n"
    "  with ``chanbin`` after the pipeline). Of their loss about 55 % is left with 2\n"
    "  channels, a quarter with 4 and 7 % with 8, because the smoothing before the mean is\n"
    "  left out. It needs the attribute ``channel_width`` of ``frequency``.\n"
    '- ``"hanning_smoothing"``: a visibility has 1/4, 1/2 and 1/4 of those of three\n'
    "  neighbouring channels. The pipeline of the VLA smooths continuum windows in this\n"
    "  way, and line windows with a possible maser line, but none at all if the correlator\n"
    "  averaged the channels of one science window. Raw data of the VLA do not need it. The\n"
    "  correlator of ALMA smooths, too: its wide windows (TDM) are not averaged after this,\n"
    "  the others mostly are, by two or more channels. A source loses six times as much as\n"
    "  in a mean over the same width: with 2 MHz at 3 GHz 1.8e-2 at the half power point in\n"
    "  the B configuration, and 7e-2 at 14 arcmin. Nothing is left of it on baselines where\n"
    "  its delay is longer than half of the inverse of the width: the correlator does not\n"
    "  measure this. CASA flags the first and the last channel of a window, and both\n"
    "  neighbours of a flagged channel, so every channel that is left has this response. It\n"
    "  needs the attribute ``channel_width`` of ``frequency``, which the smoothing leaves as\n"
    '  it is, and cannot come with ``"channel_width"``. The noise of such channels is\n'
    "  correlated by 2/3 with that of the next one. ``hanningsmooth`` multiplies the weights\n"
    "  by 2.7, and ``statwt`` finds the same factor afterwards. This is right for one\n"
    "  channel, but 2.7 times too large for an image of many channels, and the noise that a\n"
    "  report takes from them is 1.6 times too small.\n"
    '- ``"integration_time"``: a visibility is the mean over its integration, in which\n'
    "  the Earth turns the baselines. In 0.45 s a source at 14 arcmin loses 1.3e-5 in the\n"
    "  same data, and 4e-4 on their longest baseline; the loss grows with the square of\n"
    "  the time. It needs the attribute ``integration_time`` of ``time``. If the data have\n"
    "  ``EFFECTIVE_INTEGRATION_TIME``, the length of each integration is the median of this\n"
    '  over its samples without a flag, also for ``"beam_motion"``.\n'
    '- ``"beam_motion"``: the antennas move over the sky while they observe, as in the\n'
    "  scans of VLASS: 1.5 arcmin in an integration change a source at the half power\n"
    "  point by 1.5e-3. The motion comes from the pointing table, at the neighbouring\n"
    "  integrations of the same Measurement Set. It is not for antennas that go from one\n"
    "  pointing to the next between two integrations: with a gap in the times they do not\n"
    "  move, and without one the motion would be wrong.\n"
    "\n"
    "The noise tells whether channels were smoothed, whoever did it: it is correlated by 2/3\n"
    "with that of the next channel and by 1/6 with that of the one after it, in raw channels\n"
    "not at all. In ``SPECTRAL_WINDOW`` of a Measurement Set ``OFFLINE_HANNING_SMOOTH`` is\n"
    "True if the pipeline smoothed (without this column see ``hanningsmooth`` in ``HISTORY``),\n"
    "``SDM_NUM_BIN`` is above 1 if the correlator averaged, and ``SDM_WINDOW_FUNCTION`` is\n"
    "``HANNING`` if it smoothed. A processing set has none of these.\n"
    "\n"
    "The names hold for all Measurement Sets of the processing set: image windows that were\n"
    "smoothed and windows that were not apart from each other.\n"
    "\n"
    "The width of the channels is one number for each Measurement Set: different ones\n"
    "(``EFFECTIVE_CHANNEL_WIDTH``) are not covered. The change of the beams within a\n"
    "channel and an integration is that of a mean antenna for each beam model, or for each\n"
    "size of the dishes with more than four models. In a scan of 1.5 arcmin in an\n"
    "integration, pointing errors of 20 arcsec then leave 1e-5 of a source in the residual.\n"
    "The PSF of a field and the primary beam do not have these means, because the cycles\n"
    "correct it.\n"
    "\n"
    "Such errors of the prediction, about 1e-5 of the brightest source, are a limit for\n"
    "``threshold``: below it the model updates clean them, which takes several times as\n"
    "long and puts false sources into the sky model. ``sky_components`` leave the same\n"
    "errors.\n"
    "\n"
    "Not corrected are:\n"
    "\n"
    "- a delay that is longer than half of the inverse of the width of a channel, if this\n"
    "  is one of the correlator (2 MHz and 11 km: from 23 arcmin on). The data have nothing\n"
    "  of the source on this baseline; the prediction has it, except with\n"
    '  ``"hanning_smoothing"``;\n'
    "- the axes of the baselines in the data. They were turned against those of the\n"
    "  prediction by up to 3 arcsec in data of ALMA, and by less than 1 arcsec in data of\n"
    "  the VLA: this moves a source by up to 1.3e-5 of its distance from the phase centre;\n"
    "- a phase centre that was moved after the observation: the means are those about the\n"
    "  old one, and baselines without the scale leave 1e-4 of the move;\n"
    "- with converted frequencies the coefficients of an aperture model, which are those at\n"
    "  the converted frequency, not at the measured one: up to 3e-5 of the power beam for\n"
    "  the models of the VLA, and 1.7e-4 for that of MeerKAT at 1.4 GHz;\n"
    "- the change of these coefficients within a channel. Where a channel of 2 MHz holds a\n"
    "  frequency of the model, it leaves up to 8e-5 of a source for the VLA in the S band\n"
    "  and 2e-4 for the VLA and MeerKAT in the L band, elsewhere less than 1e-6;\n"
    "- the turn of the antennas about their axes: in a scan 8e-6 of a source for 1.5 arcmin\n"
    "  in an integration and a beam with asymmetric terms of 5 %, and 4e-5 at 1 degree from\n"
    "  the zenith. In a field that they follow it grows with the square of the time: for\n"
    "  the VLA at 3 GHz with 3 s and 11 km 7e-7 at 23 degrees from the zenith and 2e-5 at\n"
    "  1 degree; with 100 s, 370 m and very asymmetric beams 1e-4 and 5e-3;\n"
    "- the bending of the light by the Sun, up to 2.5e-7 of a distance farther than 23\n"
    "  degrees from the Sun and 1.3e-6 at 10 degrees, and refraction.\n"
    "\n"
    "The node task calls\n"
    ":func:`~astroviper.processing_functions.visibility_prediction.data_effects.add_data_effects`\n"
    "for this; a processing function needs data after this call. The attribute\n"
    "``measurement_equation`` of the image names the effects."
)
_IMAGER_PARALLACTIC_ANGLE_SITE_DOC = (
    "Place whose vertical is the azimuth axis of the antennas, for their\n"
    'parallactic angles and elevations: ``"antenna"``, each antenna stands on\n'
    'its own horizon, or ``"array"``, all mounts are parallel to the vertical at\n'
    "the reference position of the array, so that all antennas have one\n"
    'parallactic angle.  ``None`` (default) is ``"array"`` for the VLA and the\n'
    'ATCA, which are built so, and ``"antenna"`` for all other telescopes.  The\n'
    "axis of an equatorial mount is that of the Earth."
)
_IMAGER_SKY_COMPONENTS_DOC = (
    "Known sources that are subtracted from the data once, before the imaging; the\n"
    "images do not hold them. It is for strong sources outside of the image: the sky\n"
    "model has only the pixels of the image, and the sidelobes of such a source would\n"
    "stop the cycles. Needs ``beam_models``, through which the sources are seen as in\n"
    "the prediction. The components are those of ``simulate_processing_set``\n"
    "(:mod:`~astroviper.processing_functions.simulation.sky_components`), in the frame\n"
    "of the image. ``flux`` is the true flux density in Jy, not that behind the\n"
    "primary beam: a scalar for a source without polarization, or the four\n"
    "correlations of the data, ``[I + V, Q + iU, Q - iU, I - V]`` for circular feeds and\n"
    "``[I + Q, U + iV, U - iV, I - Q]`` for linear ones. ``stokes`` takes its place\n"
    "with the Stokes parameters, ``[I, Q, U, V]``. Their axis of the frequency is that\n"
    "of the image channels, for a continuum image that of the ``frequency_coords`` given\n"
    "to the application, or has length 1; an axis of the time must have length 1.\n"
    ":func:`~astroviper.processing_functions.simulation.sky_components.sky_components_from_point_source_list`\n"
    "makes them of the listed point sources of an image with the same channels.\n"
    "``None`` (default): nothing is subtracted."
)
_CONTINUUM_BEAM_MODELS_DOC = (
    "Beams of the antennas\n"
    "(:mod:`~astroviper.processing_functions.antenna_beams.beam_models`): analytic\n"
    "dicts, and beam polynomials and aperture (Zernike) models as open datasets. As in\n"
    "a cube, each antenna has its own beam with its own pointing and parallactic angle,\n"
    "every pixel of the sky model is a point source, and its visibilities are the exact\n"
    "sum, here with the beams and the flux of each channel of the data. If there are many\n"
    "pixels, a degridder predicts the faint ones (``visibility_prediction_params``).\n"
    "``PRIMARY_BEAM`` is the effective primary beam of the whole band, one for all\n"
    "Stokes planes and Taylor terms\n"
    "(:mod:`~astroviper.processing_functions.imaging.normalization.taylor_normalization`).\n"
    "In a mosaic it is that of all pointings, and each time of the data has its own phase\n"
    "centre\n"
    "(:class:`~astroviper.processing_functions.imaging.imager_continuum_mvc_mosaic.ImagerContinuumMvcMosaic`)."
)
_FORMS_OF_BEAM_MODELS_DOC = (
    "Beams of the antennas, as ``simulate_processing_set`` takes them\n"
    "(:mod:`~astroviper.processing_functions.antenna_beams.beam_models`): analytic\n"
    "dicts, beam polynomial datasets and aperture (Zernike) models, which have a full\n"
    "Jones matrix. An aperture model can be given as its path, too: ``<name>.arm.zarr``\n"
    "for the default model of a store, or ``<name>.arm.zarr/<model>``. Give paths where\n"
    "you can: a dataset goes to every task through the graph, and a path is opened there.\n"
)
_TAYLOR_SKY_WITH_BEAM_MODELS_DOC = (
    "With beam models every pixel of the sky model is a point source. Its visibilities\n"
    "are the exact sum, in each channel of the data with its own beams and with the flux\n"
    "that the Taylor terms have there: through the Jones matrices of the two antennas,\n"
    "each with its own pointing and parallactic angle, with the ``w`` term. If there are\n"
    "many pixels, a degridder predicts the faint ones (``visibility_prediction_params``).\n"
    "The gridder makes only the images. So the residual is zero where the sky model is\n"
    "right, also with beams that change with the frequency, are different, turn on the\n"
    "sky or mix the polarizations, and the Taylor terms are those of the sky, without the\n"
    "beams.\n"
    "The channels of the data are put together to image channels: at least four for each\n"
    "Taylor term, and none wider than 6.5 per cent of its frequency\n"
    "(:func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.make_frequency_groups`).\n"
    "A model update can change the sky model too much, most of all where the emission is\n"
    "extended. Of such a change only the best part stays\n"
    "(:func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_taylor_model_step`).\n"
    "If the residual visibilities grow all the same, in two model updates one after the\n"
    "other, the image gets the sky model back that fits the data best. It goes on with\n"
    "one level of the cleaning if it had two (``refinement_fraction``), else it stops. A\n"
    "run that ends without reaching its ``threshold``, for example by ``max_cycles``, has\n"
    "the best one, too\n"
    "(:func:`~astroviper.processing_functions.imaging.residual_update.chi_squared.return_to_best_taylor_sky`).\n"
    "``PRIMARY_BEAM`` is the effective primary beam of the whole band and, in a mosaic,\n"
    "of all pointings, one for all Stokes planes and Taylor terms\n"
    "(:mod:`~astroviper.processing_functions.imaging.normalization.taylor_normalization`).\n"
    "The sky model and the apparent restored terms are the terms of the sky times this\n"
    "beam, and the primary beam corrected ones are those of the sky.\n"
    "``N_TAYLOR_TERMS``, which is always written, has the number of terms that the data\n"
    "measure at each pixel; a term above it is NaN in the restored images. Q and U refer\n"
    "to north at each pixel. During the imaging cycles they refer to the axis ``m`` of\n"
    "the image, which is north at its centre: so do the thresholds, the automatic masks\n"
    "and the record of the cycles in these two planes. An image of I and V alone, or of I\n"
    "and Q, takes the other two as zero: what the beams leak from them stays in it, for\n"
    "sources with 12 % linear polarization 1.6e-3 of the brightest one. The attributes\n"
    "``measurement_equation`` and ``taylor_terms`` of the image tell what the images are,\n"
    "how far the beams were used, and what was assumed.\n"
)
_SAMPLES_WITH_BEAM_MODELS_DOC = (
    "A sample counts as flagged if in one correlation its weight is not positive or its\n"
    "visibility not finite, if its ``uvw`` is not finite, or if it is beyond the uv grid\n"
    "because the cells of the image are too large. A gridder without the ``w`` term is\n"
    "refused if ``|w| (1 - n)`` is above 0.16 turns at the farthest pixel that the sky\n"
    "model can use.\n"
    "The time of the sum is proportional to the visibilities times the pixels that it\n"
    "takes, about 2e7 of these products in a second for one thread of the reference\n"
    "kernel and 6e8 for one of the fast one (``vis`` of ``kernels``): give a\n"
    "``threshold`` of some times the noise, or a mask.\n"
)
_CACHES_WITH_BEAM_MODELS_DOC = (
    "What the nodes keep between two graphs lies in ``image_store`` and is removed at the\n"
    "end, also after an error. With the Jones matrices in the gridder\n"
    "(``mueller_selection``) this has their tables, too, for each image channel."
)
_CONTINUUM_APPLICATION_BEAM_MODELS_DOC = (
    _FORMS_OF_BEAM_MODELS_DOC
    + "``None`` (default): no beam enters the prediction of the visibilities, and the\n"
    "primary beam is that of ``image_params``.\n"
    + _TAYLOR_SKY_WITH_BEAM_MODELS_DOC
    + "The visibilities must be corrected for the parallactic angle of each antenna at the\n"
    "phase centre, which must be one, at the centre of the image.\n"
    + _SAMPLES_WITH_BEAM_MODELS_DOC
    + "``mvc_model_update_approximation``, ``weight_memory_mode``,\n"
    "``visibility_memory_mode``, ``wideband_primary_beam_memory_mode``,\n"
    "``cache_directory``, ``clear_cache`` and ``cycle_acceleration`` must have their\n"
    "default values, and ``image_params`` no key of a round primary beam: these belong to\n"
    "the imagers without beam models.\n" + _CACHES_WITH_BEAM_MODELS_DOC
)
_CONTINUUM_MOSAIC_BEAM_MODELS_DOC = (
    _FORMS_OF_BEAM_MODELS_DOC
    + _TAYLOR_SKY_WITH_BEAM_MODELS_DOC
    + "The visibilities must be corrected for the parallactic angle of each antenna at the\n"
    "phase centre of the time.\n"
    + _SAMPLES_WITH_BEAM_MODELS_DOC
    + _CACHES_WITH_BEAM_MODELS_DOC
)
_CONTINUUM_NODE_BEAM_MODELS_DOC = (
    "Beams of the antennas, as the application takes them: analytic dicts, beam\n"
    "polynomial datasets and aperture (Zernike) models, or paths of the latter, which the\n"
    "task opens."
)
_CONTINUUM_BEAM_PARAMS_DOC = (
    _IMAGER_BEAM_PARAMS_DOC + "\n"
    "Where a beam model ends inside the image above about 2 per cent of its power,\n"
    "the spectrum of a source is not reliable."
)
_VISIBILITY_PREDICTION_PARAMS_DOC = (
    "How the visibilities of the sky model are predicted with ``beam_models``;\n"
    "``None`` without them. ``None`` or a dict with some of these keys:\n"
    "\n"
    '- ``predict``: ``"dft"``, the exact sum over all pixels of the sky model that\n'
    '  are not zero, or ``"gridded"``, this sum over the ``n_dft_pixels`` pixels\n'
    "  with the largest absolute value in any Stokes parameter or channel, and a\n"
    "  degridder for the others. The degridder is that of\n"
    '  ``gridder="aw_projection"`` with the Jones matrices of the beam models, for\n'
    '  every ``gridder``. ``None`` (default): ``"gridded"`` where there can be a\n'
    '  table of the beams, else ``"dft"``. There is none for a beam model that\n'
    "  depends on the elevation, for a ``mueller_selection`` without all 16\n"
    "  elements for linear receptors, or with an element ``(ab, cd)`` but not\n"
    "  ``(ba, dc)``, and if the tables at one frequency need more than 2 GiB: for\n"
    "  many beam models, or for a beam that ends with an edge, as beam polynomials\n"
    "  do, with a small tolerance.\n"
    "- ``n_dft_pixels``: with fewer pixels the degridder is not used. ``None``\n"
    "  (default): 1000000, or fewer if these pixels times the visibilities of a\n"
    "  channel of the data are more than 3.1e11. For one channel of the VLASS\n"
    "  (303000 visibilities, an image of 7200 x 7200 pixels, 4 threads) the sum with\n"
    "  its fast kernel takes about as long for 1000000 pixels as the degridder. With\n"
    "  the reference kernel this is so for 60000 pixels, and in a smaller image for\n"
    "  fewer, too. 0: no sum. The attribute ``measurement_equation`` of the image\n"
    "  has the number.\n"
    "- ``convolution_function_tolerance`` (default 1e-4, 3e-5 to 1e-2): the error\n"
    "  of the degridder, rms, in units of the visibilities of its pixels. It sets\n"
    "  the steps, the support and the radius of the tables of the beams, and their\n"
    "  number: with the default nearly each channel of the data has its own.\n"
    "\n"
    "One table for one beam model takes 0.44 GiB at a tolerance of 1e-4 and 0.02\n"
    "GiB at 1e-3 for the VLASS. Each prediction makes them again, for one channel\n"
    "of the image after the other, and has at most 2 GiB of them in the memory at a\n"
    "time, unless one alone has more.\n"
    "\n"
    "Of the ``data_effects`` the degridder has the aberration only. The pixels that go\n"
    "through it do not get the mean over a channel or its smoothing, nor the mean over an\n"
    "integration. A larger ``n_dft_pixels`` keeps these effects. In a continuum image with\n"
    "these effects the sum gets the pixels for which the degridder would make the largest\n"
    "error, and far from the phase centres these can be faint.\n"
    "\n"
    "The degridder takes the mean of the pointings and of the parallactic angles of\n"
    "two antennas. If they differ, its error is larger than the tolerance: for the\n"
    "VLASS 7e-4 (2e-3 in RL and LR) with 20 arcsec between the pointings (rms), and\n"
    "more for antennas with different beams. Each prediction measures the error\n"
    "with a part of the data. There is a warning if it is more than 10 times the\n"
    "tolerance in units of the visibilities of all pixels. The record of the\n"
    "deconvolution has the error in units of the visibilities of the faint pixels\n"
    "as ``gridded_prediction_error`` (NaN: not measured), and as\n"
    "``gridded_model_flux`` the flux that went through the degridder."
)
_TAYLOR_PREDICTION_DOC = (
    "In a continuum image each channel of the data has the flux densities that the\n"
    "Taylor terms give there. The pixels with the exact sum are those with the largest\n"
    "value of the sky model times ``PRIMARY_BEAM`` in the band, and the same ones for all\n"
    "channels. There are tables at some frequencies only, and a channel between two of\n"
    "them takes both, with the weights of a linear interpolation. The tables are as near\n"
    "to each other as the ``convolution_function_tolerance`` needs, for the VLA in the\n"
    "band S about 50 MHz. The two of a channel have at most 2 GiB together. If this is\n"
    "not possible at the frequency of one image channel, all pixels have the exact sum in\n"
    "the whole run, and there is one warning before it."
)
# For the functions that image one field or a mosaic.
_IMAGER_OF_BOTH_BEAM_MODELS_DOC = (
    _IMAGER_BEAM_MODELS_DOC
    + "\nA mosaic needs beam models and a gridder that applies a beam\n"
    "(:class:`~astroviper.processing_functions.imaging.imager_cube_mosaic.ImagerCubeMosaic`).\n"
    "Each time of the data has its own phase centre there."
)
_MOSAIC_BEAM_MODELS_DOC = (
    "Beams of the antennas, as ``simulate_processing_set`` takes them\n"
    "(:mod:`~astroviper.processing_functions.antenna_beams.beam_models`): analytic\n"
    "dicts, beam polynomial datasets and aperture (Zernike) models, which have a\n"
    "full Jones matrix. Every pixel of the sky model is a point source, and its\n"
    "visibilities are the exact sum: through the Jones matrices of the two\n"
    "antennas, each with its own pointing and parallactic angle, with the ``w``\n"
    "term about the phase centre of the time. If there are many pixels, a degridder\n"
    "predicts the faint ones (``visibility_prediction_params``). The time of the sum\n"
    "is proportional to the visibilities times the pixels that it takes.\n"
    + _MODEL_STEP_DOC
    + "``PRIMARY_BEAM`` is the effective primary beam of all pointings\n"
    "(:mod:`~astroviper.processing_functions.imaging.normalization.weight_matrix`),\n"
    "the same in all Stokes planes. Q and U of the images refer to north at each\n"
    "pixel. During the imaging cycles they refer to the axis ``m`` of the image,\n"
    "which is north at its centre: so do the thresholds, the automatic masks and the\n"
    "record of the cycles in these two planes.\n"
    "The visibilities must be corrected for the parallactic angle of each antenna\n"
    "at the phase centre of the time. A sample counts as flagged if its weight is not\n"
    "positive in one correlation, or if it is beyond the uv grid because the cells of\n"
    "the image are too large. A channel without a sample on the grid is refused.\n"
    "The attribute ``measurement_equation`` of the image tells what was assumed, how\n"
    "far the beams were used, how many integrations do not reach the image\n"
    "(:func:`~astroviper.processing_functions.imaging.config_check.wide_field.check_wide_field_data`),\n"
    "and the size (``psf_region_size``, rad) and the number (``n_psf_region``) of the\n"
    "regions that have a PSF.\n"
    "The distributed application and the node task also take an aperture model as its\n"
    "path: ``<name>.arm.zarr`` for the default model of a store, or\n"
    "``<name>.arm.zarr/<model>``. Give paths where you can: a dataset goes to every task\n"
    "through the graph, and a path is opened there."
)
_MOSAIC_GRIDDER_DOC = (
    "Registry name of the gridder (a key of\n"
    ":data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`),\n"
    "one that applies the beam of each pointing (its constant ``applies_beam``):\n"
    '``"aw_projection"`` (the default), which also has the ``w`` term, or\n'
    '``"a_projection"`` without it, for data in which that term is small. The imager\n'
    "refuses it if the phase that it leaves out is above 0.16 turns, and warns above\n"
    "0.07 turns."
)
_MOSAIC_GRIDDING_KERNEL_PARAMS_DOC = (
    "Parameters of the gridder; ``None`` is all defaults. ``mueller_selection`` is the\n"
    "beam that it gives to the data: ``None`` (default) for one round beam of all antennas\n"
    "and correlations, or the numbers 0 to 15 of the elements of the Mueller matrix, for\n"
    "the Jones matrices of ``beam_models``. Both give the right fluxes, as this beam is\n"
    "only a weight. With the Jones matrices the noise is the lowest that is possible, also\n"
    "where the beams are not round or have leakage, but an image of the VLASS takes 5 to 7\n"
    "times as long, their table needs up to 0.07 GB for each channel and ordered pair of\n"
    "beam models, and the gridder holds up to four uv grids in place of one. Dishes of two\n"
    "sizes need them if a ``primary_beam_limit`` below 0.05 lets in sources near the first\n"
    "null of the large dishes: with the round beam the cycles stop there, with a few 1e-3\n"
    "of the brightest source left. All 16 elements always work. A part of them needs\n"
    "circular receptors, the elements 0, 5, 10 and 15, and with an element ``(ab, cd)``\n"
    'also ``(ba, dc)``. ``n_w_layers``, only for ``"aw_projection"``, is the number of w\n'
    "layers: it changes the time and the memory, not the images. ``None`` (default)\n"
    "chooses it from the data. ``type``, ``support``, ``oversampling`` and\n"
    "``interpolation`` belong to the kernel that grids the point spread function, as in\n"
    ":func:`~astroviper.processing_functions.imaging.image_cube_single_field.image_cube_single_field`."
)
_IMAGERS_WITH_BEAM_MODELS = {
    "image_cube_single_field": _IMAGER_BEAM_MODELS_DOC,
    "image_cube_mosaic": _MOSAIC_BEAM_MODELS_DOC,
    "imaging_cycle": _IMAGER_OF_BOTH_BEAM_MODELS_DOC,
    "imaging_setup_single_field": _IMAGER_OF_BOTH_BEAM_MODELS_DOC,
}

# The two stages of a map task of continuum imaging with beam models.
_WIDE_FIELD_CONTINUUM = (
    "continuum_wide_field_setup",
    "residual_update_continuum_wide_field",
)
# The map tasks that call them.
_WIDE_FIELD_CONTINUUM_NODES = (
    "continuum_wide_field_setup_node",
    "residual_update_continuum_wide_field_node",
)
_TAYLOR_SETUP_PRODUCTS_DOC = (
    "For an imager with beam models: what stays the same in all imaging cycles.\n"
    '``"antenna_responses"``, which only the residual update reads, has the beams of\n'
    "the antennas for the data of the call. It is in the second return value of the\n"
    "setup of the same data, or, for a part of their channels, from\n"
    ":func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_antenna_responses`.\n"
    '``"gcf_xds"``, also for the residual update, has the tables of a gridder with a beam. It is\n'
    "in the second return value of the setup of all data of the image channel. A part of these\n"
    "data needs the same tables, and its Measurement Sets need\n"
    ":func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_tangent_plane_geometry`.\n"
    "In a mosaic they need, before it,\n"
    ":func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_mosaic_data_group`\n"
    "for the integrations that ``LARGEST_POINTING_DISTANCE`` of the tables tells\n"
    "(:func:`~astroviper.processing_functions.imaging.config_check.mosaic.find_times_that_reach_image`).\n"
    '``"taylor_normalization_xds"`` is for the whole band. It is from\n'
    ":func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`,\n"
    "which makes it of the sums of all setups.\n"
    '``"regions_xds"`` and ``"read_region"``, which only the model update reads, are for an\n'
    "image with regions (``psf_region_size``): the regions, from\n"
    ":func:`~astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions.make_regions`,\n"
    "and a function ``read_region(region)`` that returns what\n"
    ":func:`~astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions.make_taylor_region_functions`\n"
    "makes for a region. The model update asks for one region after the other, for some of\n"
    "them more than once. Without these two entries the whole image has the point spread\n"
    "functions of its centre."
)

# The parameters of find_continuum.
_FIND_CONTINUUM_PARAM_DOCS = {
    "input_image_store": "xradio image store of the dirty cube (Stokes I is used).",
    "atmospheric_transmission": (
        "Atmospheric transmission at every channel of ``channel_range`` (0 to\n"
        "1), as CASA's atmosphere model gives it for the observation."
    ),
    "atmospheric_sky_temperature": (
        "Sky brightness temperature at every channel of ``channel_range`` (K)."
    ),
    "work_directory": (
        "Directory for findContinuum's plots, spectra and intermediate images.\n"
        "It must not hold the products of an earlier run on a cube of the same\n"
        "name: findContinuum would reuse them, as in the pipeline."
    ),
    "image_data_group_in_name": (
        "Image data group with the roles ``sky``, ``primary_beam`` and\n"
        "``beam_fit_params_point_spread_function`` (findContinuum reads the\n"
        "point spread function through its beams only)."
    ),
    "telescope_name": "Telescope, as findContinuum reads it from a CASA image header.",
    "single_continuum": (
        "The spectral window is a single-continuum setup [findContinuum\n"
        "``singleContinuum``]."
    ),
    "n_bin": "Channels to average in the mean spectrum [findContinuum ``nbin``].",
    "spectral_dynamic_range_bandwidth": (
        "The requested spectral dynamic range bandwidth (Hz) [findContinuum\n"
        "``spectralDynamicRangeBandWidth``]."
    ),
    "primary_beam_limit": (
        "Pixels where the primary beam is below this level are masked in the\n"
        "dirty cube and the primary beam, as in the cube ``hif_findcont`` makes\n"
        "with ``tclean(pblimit=0.2)``; ``None`` reads the cubes as they are."
    ),
    "n_mapping_parallelism": (
        '``{"frequency": n}``, the number of frequency chunks of every\n'
        "map-reduce; one chunk if not given."
    ),
    "channel_range": (
        "``[start, stop)``, the channels of the cube that findContinuum sees as\n"
        "its cube: one spectral window, on which the frequencies are linear (a\n"
        "run of\n"
        ":func:`~astroviper.processing_functions.imaging.utils.spectral_windows.linear_channel_ranges`);\n"
        "in a cube of several windows its middle channel is the rest frequency\n"
        "(:func:`~astroviper.processing_functions.imaging.utils.spectral_windows.window_rest_frequency`).\n"
        "``None`` (default): every channel, refused for a cube of several\n"
        "spectral windows."
    ),
    "monitor_resources_seconds": (
        "If set, sample each node task's worker-process CPU, memory and I/O\n"
        "every this many seconds (graphviper's resource monitor) and carry the\n"
        "series into ``timing_node_tasks`` as list-valued columns, as\n"
        "``image_cube_single_field`` does; the driver is sampled while\n"
        "findContinuum runs. Requires ``psutil``."
    ),
    "report": (
        'Make a report of the run: ``"html"`` or ``"pdf"``, written in\n'
        "``work_directory`` as ``<name>_report.html`` or ``.pdf``, or\n"
        '``"notebook"``, displayed in the calling notebook. It has the\n'
        "processing section of every distributed application (timing, task\n"
        "stream and, with ``monitor_resources_seconds``, CPU, memory and I/O)\n"
        "and the results of findContinuum. A failure while making it is logged\n"
        "and leaves the results intact. ``None`` (default): no report."
    ),
    "input_checked": (
        "Skip the configuration checks already done by the calling layer. The\n"
        "checks of the opened image and of the work directory always run."
    ),
}

# The parameters of find_continuum_ultra and of the functions of its stack
# that share them.
_FIND_CONTINUUM_ULTRA_TASKS = (
    "find_continuum_first_round_task",
    "find_continuum_spectrum_task",
    "find_continuum_selection_moments_task",
)
_FIND_CONTINUUM_ULTRA_PASSES = (
    "run_first_round_pass",
    "run_spectrum_pass",
    "run_selection_moments_pass",
)
_FIND_CONTINUUM_SETTINGS_PARAM_DOCS = {
    "n_bin": (
        "Channels to average in the mean spectrum, as the caller resolved\n"
        "them [findContinuum ``nbin``]."
    ),
    "spectral_dynamic_range_bandwidth": (
        "The requested spectral dynamic range bandwidth (Hz) [findContinuum\n"
        "``spectralDynamicRangeBandWidth``]; ``None``: none."
    ),
    "atmospheric_transmission": (
        "Atmospheric transmission (0 to 1) at every channel of the spectral\nwindow."
    ),
    "atmospheric_sky_temperature": (
        "Sky brightness temperature (K) at every channel of the spectral\nwindow."
    ),
    "single_continuum": (
        "The spectral window is a single-continuum setup [findContinuum\n"
        "``singleContinuum``]."
    ),
}
_FIND_CONTINUUM_ULTRA_PARAM_DOCS = {
    **{
        f"find_continuum_ultra.{name}": description
        for name, description in {
            "input_image_store": (
                "Path of the xradio image store (Zarr) of the dirty cube, its primary\n"
                "beam and the beam fits of its point spread function; Stokes I is\n"
                "used."
            ),
            "atmospheric_transmission": (
                "Atmospheric transmission (0 to 1) at every channel of the spectral\n"
                "window, as an atmosphere model gives it for the observation."
            ),
            "atmospheric_sky_temperature": (
                "Sky brightness temperature (K) at every channel of the spectral\n"
                "window."
            ),
            "work_directory": (
                "Directory in which the run makes its directory\n"
                "``<cube>.find_continuum_ultra_<start>_<stop>``, ``<cube>`` the name of\n"
                "the image store without ``.img.zarr`` or ``.zarr`` (refused if it\n"
                "exists: the products of an earlier run), with the stores of the\n"
                "passes while they run, the first-round store when none is given and\n"
                "the joint-mask store; the report is written next to it."
            ),
            "image_data_group_in_name": (
                "Image data group with the roles ``sky``, ``primary_beam`` and\n"
                "``beam_fit_params_point_spread_function``."
            ),
            "channel_range": (
                "``[start, stop)``, the channels of the cube in the spectral window: a\n"
                "run of linear frequencies\n"
                "(:func:`~astroviper.processing_functions.imaging.utils.spectral_windows.linear_channel_ranges`),\n"
                "increasing, of at least 8 channels; in a cube of several windows its\n"
                "middle channel is the rest frequency of moment 0\n"
                "(:func:`~astroviper.processing_functions.imaging.utils.spectral_windows.window_rest_frequency`).\n"
                "``None`` (default): every channel, refused for a cube of several\n"
                "spectral windows."
            ),
            "telescope_name": (
                '``"ALMA"`` or ``"VLA"``, whose time-division-mode rule sets the number\n'
                "of rounds; every other step takes ALMA's rule, as findContinuum does."
            ),
            "single_continuum": _FIND_CONTINUUM_SETTINGS_PARAM_DOCS["single_continuum"],
            "n_bin": (
                "Channels to average in the mean spectrum, as the caller resolved them\n"
                "[findContinuum ``nbin``]."
            ),
            "spectral_dynamic_range_bandwidth": (
                "The requested spectral dynamic range bandwidth (Hz), which sets\n"
                "``n_bin`` when given [findContinuum ``spectralDynamicRangeBandWidth``];\n"
                "``None``: none."
            ),
            "primary_beam_limit": (
                "Primary-beam level in (0, 1) below which a voxel of the dirty cube and\n"
                "of the primary beam is invalid, as in the cube ``hif_findcont`` makes\n"
                "[tclean ``pblimit``]."
            ),
            "first_round_store": (
                "Path of the imager's first-round store of the cube\n"
                "(:func:`~astroviper.distributed_applications.imaging.image_cube_single_field.image_cube_single_field`\n"
                "with ``find_continuum_first_round``), made with the same primary-beam\n"
                "limit and data variables. Its masks and per-channel rows, and its\n"
                "moments when they are complete for the spectral window, replace the\n"
                "first pass; a store that does not fit the window is refused\n"
                "(:func:`~astroviper.distributed_applications.imaging.find_continuum_first_round.validate_find_continuum_first_round`).\n"
                "``None`` (default): the first pass makes the first round, in a store\n"
                "of the run's directory."
            ),
            "n_mapping_parallelism": (
                '``{"frequency": n}``, the frequency chunks of every pass; ``None``\n'
                "(default): ``ceil(n_channels / k)`` chunks of the window, ``k`` the\n"
                "channels of a whole number of shards that gives about\n"
                "``FREQUENCY_TASKS_PER_THREAD`` chunks per thread. GraphVIPER makes the\n"
                "chunks of equal length, so they are whole shards only when the window\n"
                "starts on a shard and ``k`` divides its channels."
            ),
            "thread_info": (
                "``n_threads`` and ``memory_per_thread`` (GiB) of the cluster, which\n"
                "set the frequency chunks and the memory budget of a task. ``None``\n"
                "(default): those of\n"
                ":func:`~astroviper.utils.data_partitioning.get_thread_info`, refused\n"
                "when the cluster reports no thread or no memory limit."
            ),
            "memory_budget_gb": (
                "Memory budget of a frequency task (GiB). The default, and the largest\n"
                "value used, is 0.8 of ``memory_per_thread`` less the task baseline\n"
                "(``min(1.5, 0.2 x memory_per_thread)``). A pass whose tasks would\n"
                "exceed it reads fewer planes at a time; a task over it at one plane\n"
                "per batch runs so with a warning, and a pass whose task needs more\n"
                "than ``memory_per_thread`` is refused."
            ),
            "monitor_resources_seconds": (
                "If set, sample the CPU, memory and I/O of each node task's worker\n"
                "process every this many seconds (GraphVIPER's resource monitor) into\n"
                "``timing_node_tasks``, and the driver's process while it works into\n"
                "``driver_resource_usage``. Requires ``psutil``."
            ),
            "report": (
                'Make a report of the run: ``"html"`` or ``"pdf"``, written next to the\n'
                "run's directory as ``<run directory>_report.html`` or ``.pdf``, or\n"
                '``"notebook"``, displayed in the calling notebook. It has the\n'
                "processing section of every distributed application and the results:\n"
                "the ranges, flags, the spectrum of the last computed round with its\n"
                "selection, the rounds and the passes. A failure while making it is\n"
                "logged and leaves the results intact. The report of a finished run can\n"
                "also be made later, from the dict it returns, with\n"
                ":func:`~astroviper.distributed_applications.imaging.find_continuum_ultra.make_report`.\n"
                "``None`` (default): no report."
            ),
            "input_checked": (
                "Skip the configuration checks already done by the calling layer. The\n"
                "checks of the opened window, of the first-round store and of the\n"
                "run's directory, and the runtime checks, always run."
            ),
        }.items()
    },
    # The node tasks.
    **{
        f"{task}.{name}": description
        for task in _FIND_CONTINUUM_ULTRA_TASKS
        for name, description in {
            "input_image_store": (
                "Path of the xradio image store (Zarr) of the residual and its primary\n"
                "beam."
            ),
            "variables": (
                '``{"sky": ..., "primary_beam": ...}``, the data variables of the\n'
                "residual and of its primary beam."
            ),
            "polarization_index": "Index of Stokes I along ``polarization``.",
            "channel_range": (
                "``[start, stop)``, the channels of the cube in the spectral window."
            ),
            "planes_per_batch": "Planes a read spans at most.",
            "data_selection": (
                '``{"img": {"frequency": slice}}``, the chunk of this task in channels\n'
                "of the cube; the whole window if not given."
            ),
        }.items()
    },
    "find_continuum_first_round_task.first_round_store": (
        "Path of the first-round store whose primary-beam masks are read, or\n"
        "written with ``compute_masks``."
    ),
    **{
        f"{task}.first_round_store": (
            "Path of the first-round store whose primary-beam masks are read."
        )
        for task in _FIND_CONTINUUM_ULTRA_TASKS[1:]
    },
    "find_continuum_first_round_task.chunk_indices": (
        "Graph chunk index; ``chunk_indices[0]`` is the slot of the moment\n"
        "partials (needed with them)."
    ),
    "find_continuum_spectrum_task.chunk_indices": (
        "Graph chunk index (recorded as the task's slot)."
    ),
    "find_continuum_selection_moments_task.chunk_indices": (
        "Graph chunk index; ``chunk_indices[0]`` is the slot of the moment\n"
        "partials (needed)."
    ),
    **{
        f"{task}.moment_channel_weights": (
            "float64 moment-0 weight (km/s) of every channel of the window, the\n"
            "weight of cube channel ``c`` at ``c - start``."
        )
        for task in _FIND_CONTINUUM_ULTRA_TASKS[::2]
    },
    "find_continuum_first_round_task.partials_store": (
        "Path of the pass's partials store (needed with ``compute_moments``)."
    ),
    **{
        f"{task}.partials_store": "Path of the pass's partials store."
        for task in (
            "find_continuum_selection_moments_task",
            "merge_find_continuum_moment_partials",
        )
    },
    "merge_find_continuum_moment_partials.data_selection": (
        '``{"img": {"l": slice, "m": slice}}``, the tile of this task; the\n'
        "whole map if not given."
    ),
    "find_continuum_spectrum_task.regions_store": (
        "Path of the pass's regions store (:func:`~astroviper.node_tasks.imaging.find_continuum_ultra.write_region_masks`) with\n"
        "``MEAN_REGION`` and, with ``scaled_mad``, ``SCALED_MAD_REGION``."
    ),
    "find_continuum_selection_moments_task.regions_store": (
        "Path of the pass's regions store (:func:`~astroviper.node_tasks.imaging.find_continuum_ultra.write_region_masks`) with\n"
        "``NOISE_REGION`` (needed with ``noise``)."
    ),
    # The passes.
    **{
        f"{function}.{name}": description
        for function in _FIND_CONTINUUM_ULTRA_PASSES
        for name, description in {
            "window_xds": "The spectral window, opened lazily.",
            "layout": (
                "Layout of the window (:func:`~astroviper.distributed_applications.imaging.find_continuum_ultra_passes.plan_find_continuum_ultra_layout`)."
            ),
            "pass_directory": (
                "New directory of the pass's stores, removed when the pass ends or\n"
                "fails."
            ),
            "round_index": "Round of findContinuum the pass belongs to, recorded.",
            "monitor_resources_seconds": (
                "Sampling interval (s) of GraphVIPER's resource monitor in the tasks;\n"
                "``None``: no monitor."
            ),
            "pass_index": "Index of the pass in the run, recorded.",
        }.items()
    },
    "run_first_round_pass.first_round_store": (
        "Path of the window's first-round store, whose attributes give the\n"
        "primary-beam limit: with ``compute_masks`` an empty one of the window\n"
        "and of the tile shapes of ``layout``\n"
        "(:func:`~astroviper.distributed_applications.imaging.find_continuum_first_round.create_find_continuum_first_round_store`),\n"
        "otherwise a complete one."
    ),
    "run_spectrum_pass.first_round_store": (
        "Path of the window's complete first-round store, whose primary-beam\n"
        "masks the tasks read."
    ),
    "run_selection_moments_pass.first_round_store": (
        "Path of the window's complete first-round store, whose limit masks\n"
        "the tasks read."
    ),
    **{
        f"{function}.settings": (
            "Settings of the window; its ``moment_channel_weights`` are read."
        )
        for function in _FIND_CONTINUUM_ULTRA_PASSES[::2]
    },
    **{
        f"{function}.round_kind": "Kind of that round, recorded."
        for function in _FIND_CONTINUUM_ULTRA_PASSES[1:]
    },
    # The settings of findContinuum.
    "is_time_division_mode.telescope_name": (
        "Telescope whose rule applies: the VLA's for a name containing\n"
        '``"VLA"``, ALMA\'s otherwise.'
    ),
    "find_continuum_settings.telescope_name": (
        'Telescope, ``"ALMA"`` or ``"VLA"``, whose time-division-mode rule sets\n'
        "the number of rounds; every other step takes ALMA's rule, as\n"
        "findContinuum does."
    ),
    **{
        f"{function}.{name}": _FIND_CONTINUUM_SETTINGS_PARAM_DOCS[name]
        for function, names in (
            ("continuum_n_bin", ("n_bin", "spectral_dynamic_range_bandwidth")),
            (
                "atmosphere_variation",
                ("atmospheric_transmission", "atmospheric_sky_temperature"),
            ),
            ("initial_moment_difference_level", ("single_continuum",)),
            ("find_continuum_settings", tuple(_FIND_CONTINUUM_SETTINGS_PARAM_DOCS)),
        )
        for name in names
    },
    "primary_beam_masks.primary_beam_limit": (
        "Primary-beam level below which a voxel of the residual and of the\n"
        "primary beam is invalid [tclean ``pblimit``]."
    ),
}

# The report parameter of the distributed applications, without its last
# sentence ("``None`` (default): no report."), which each text ends with.
_REPORT_DOC = (
    'Make a report of the run: ``"html"`` (one self contained file) or\n'
    '``"pdf"``, written next to the output store as\n'
    "``<name>_report.html`` or ``<name>_report.pdf``, ``<name>`` being the\n"
    "output store without ``.zarr`` (``cube.img.zarr`` gives\n"
    '``cube.img_report.html``), or ``"notebook"``, displayed in the\n'
    "calling Jupyter notebook. The report has a processing section common\n"
    "to all distributed applications (performance measures, timing, task\n"
    "stream, task times and, with ``monitor_resources_seconds``, the CPU,\n"
    "memory and I/O of the cluster, of every worker slot and of the tasks)\n"
    "and a results section of the application's own; the products it\n"
    "makes with other distributed applications are kept in\n"
    "``<name>_report_files`` next to the output store. Each figure of an\n"
    "``html`` or ``pdf`` report is also a PNG file in\n"
    "``<name>_report_files/figures``. The report is made after\n"
    "the output is written: a failure while making it is logged and leaves\n"
    "the results intact. It takes from about ten seconds to a minute, the\n"
    "longest for images of thousands of pixels and for hundreds of\n"
    "channels. The reports of ``image_cube_single_field``,\n"
    "``image_cube_mosaic``, ``image_continuum_single_field`` and\n"
    "``simulate_processing_set`` tell the parameters of the call and the\n"
    "kernels that ran: for them a ``kernels`` selection without a\n"
    '``"trace"`` is traced into ``<name>_report_files/kernels_trace`` (the\n'
    "results do not change)."
)
_KNOWN_SKY_IMAGE_DOC = (
    "For the report (made with ``report``, or later by :func:`make_report`, which\n"
    "takes another one, too): an image of the known sky in Jy/pixel, as\n"
    ":func:`~astroviper.distributed_applications.simulation.simulate_processing_set.simulate_processing_set`\n"
    "takes it (``sky_model_image``) or writes it (``sky_image_params``). The report\n"
    "then compares the restored image with this sky, convolved with the restoring\n"
    "beam. Its cells must have the size and the places of those of the image, their\n"
    "number may differ; a run checks this before the imaging. A channel of the image\n"
    "takes the mean of the planes of the sky inside of it, or the nearest plane. The\n"
    "point sources that ``sky_image_params`` lists beside the pixels are compared at\n"
    "their exact places. The other pixels are point sources at their centres, or, if\n"
    "the attribute ``pixels_hold_integrals`` of ``SKY`` is true, as in the image that\n"
    "``sky_image_params`` writes, the integrals of the brightness over the pixels."
)

IMAGING_PARAM_DOCS = {
    "observation_frequency_boundaries": (
        "Single-channel image boundaries keyed by observation name, computed\n"
        "from each observation's full frequency axis before selection."
    ),
    "frequency_boundaries": (
        "Precomputed image-channel acceptance intervals (Hz), keyed by channel\n"
        "centre. Each pair gives the lowest and highest accepted float64\n"
        "frequency, both inclusive. Only task-local channel records are needed.\n"
        "When omitted, use the supplied image axis to infer channel widths."
    ),
    "load_sub_datasets": (
        "If true, each MSv4 also gets the sub-datasets that describe its\n"
        "observation: ``antenna_xds``, the field and source dataset of the data\n"
        "group and, if the data have one, ``pointing_xds`` with its\n"
        "``POINTING_BEAM``; and the coordinate ``field_name`` on ``time``. The\n"
        "selection of the main dataset does not cut the sub-datasets: one on the\n"
        "axis ``time`` gets an axis of its own (``time_pointing``,\n"
        "``time_field_and_source``) if the task selects times. Default ``False``."
    ),
    "load_pointing_table": (
        "If false, ``load_sub_datasets`` leaves out ``pointing_xds``, which only\n"
        '``pointing="pointing_table"`` needs. Default ``True``.'
    ),
    "load_integration_times": (
        "If true, each MSv4 also gets the variable ``EFFECTIVE_INTEGRATION_TIME`` (s),\n"
        "if the data have it. Default ``False``."
    ),
    "add_lazy_input_data.load_integration_times": (
        "If true, the datasets also have the variable ``EFFECTIVE_INTEGRATION_TIME``\n"
        "(s), if the MSv4 has it. Default ``False``."
    ),
    "add_lazy_input_data.load_sub_datasets": (
        "If true, a task can load the sub-datasets\n"
        "(:func:`load_processing_set_msv2`): ``antenna_xds``, the field and source\n"
        "dataset of the data group and, if the processing set was opened with\n"
        "``with_pointing=True`` and has one, ``pointing_xds``. Default ``False``."
    ),
    "make_primary_beam_taylor": (
        "Collect the first-cycle inputs needed for primary-beam Taylor products.\n"
        "Distributed MFS and MVC form additive Taylor-fit inputs in map tasks,\n"
        "fit the globally reduced beam in the first append node, and keep the\n"
        "fitted diagnostic outside the iterative image and static cache."
    ),
    "hessian_cache": (
        "Workflow-owned mutable cache for content-verified PSF/Hessian diagnostics.\n"
        "Reuse requires matching PSF contents, coordinates, precision, Taylor basis,\n"
        "geometry, scales, scale bias, cell sampling and FFT library (fft_backend).\n"
        "Changing-product checks always run. None disables reuse; input_checked does\n"
        "not control this cache."
    ),
    "image_cube_single_field.field_name": _FIELD_NAME_DOC,
    "image_cube_mosaic.field_name": (
        "Must be ``None``: all fields of the input go into one image. To image some of\n"
        "them, write a processing set that has only these first.\n"
        "``ps_xdt.xr_ps.query(field_name=...)`` selects the Measurement Sets that have a\n"
        "field."
    ),
    "image_continuum_single_field.field_name": _FIELD_NAME_DOC,
    "point_spread_function_cube_single_field.field_name": _FIELD_NAME_DOC,
    "image_cube_single_field.task_time_kill_switch_seconds": (
        "Watchdog: if a node task's total wall time exceeds this many seconds, it\n"
        "writes an error log with that task's full timing breakdown and then raises,\n"
        "aborting the whole distributed computation. Use to fail fast (and capture\n"
        "the offending task) when a node hits a pathological I/O / compute stall\n"
        "instead of hanging the run. ``None`` (default) disables the watchdog."
    ),
    "feather.selection": """``xarray`` ``isel`` selection applied to both input images (e.g. a
frequency channel range or an ``l``/``m`` sub-window). Chunking is determined
from the selected images.""",
    "feather.fft_backend": """FFT backend used by the feather combination (``"numpy"``, ``"scipy"`` or ``"pyfftw"``).""",
    "require_complete": """Require all coordinates and cycle controls needed by a distributed driver.
Lower-level entry points check only the configuration they receive.""",
    "input_checked": """Skip configuration checks already performed by the calling layer.
Runtime checks on newly created data always remain active. For graph nodes
using an input_params dictionary, its input_checked entry also carries this
flag. Set it only for an unchanged configuration in the same imaging mode.""",
    "image_params": _IMAGE_PARAMS_DOC,
    "image_cube_mosaic.image_params": _MOSAIC_IMAGE_PARAMS_DOC,
    "make_continuum_primary_beam_single_field.image_params": (
        _CONTINUUM_PRIMARY_BEAM_IMAGE_PARAMS_DOC
    ),
    "resolve_continuum_primary_beam.image_params": (
        _CONTINUUM_PRIMARY_BEAM_RESOLUTION_PARAMS_DOC
    ),
    "make_auto_mask.auto_mask_params": (
        "Keys of :data:`~astroviper.processing_functions.image_analysis.make_auto_mask.AUTO_MASK_DEFAULTS`; those left out take these defaults."
    ),
    "make_auto_mask_continuum.auto_mask_params": "The automatic mask parameters.",
    "make_auto_mask_taylor_terms.auto_mask_params": (
        "The automatic mask parameters. Those left out take the defaults with beam\n"
        "models (:data:`~astroviper.processing_functions.image_analysis.make_auto_mask.WIDE_FIELD_AUTO_MASK`)."
    ),
    "make_auto_mask.image_data_group_in_name": _AUTO_MASK_DATA_GROUP_IN_DOC,
    "make_auto_mask_continuum.image_data_group_in_name": _AUTO_MASK_DATA_GROUP_IN_DOC,
    "make_auto_mask_taylor_terms.image_data_group_in_name": _AUTO_MASK_DATA_GROUP_IN_DOC,
    "make_auto_mask.image_data_group_out_name": _AUTO_MASK_DATA_GROUP_OUT_DOC,
    "make_auto_mask_continuum.image_data_group_out_name": _AUTO_MASK_DATA_GROUP_OUT_DOC,
    "make_auto_mask_taylor_terms.image_data_group_out_name": _AUTO_MASK_DATA_GROUP_OUT_DOC,
    "continuum_clean_support.image_data_group_in_name": (
        "Residual data group whose ``mask`` or ``primary_beam`` role gives the\n"
        "support, broadcast to Taylor term zero of its ``sky``."
    ),
    "model_update_native_mtmfs.image_data_group_in_name": (
        "Residual data group whose ``mask`` or ``primary_beam`` role gives the\n"
        "clean support (:func:`~astroviper.processing_functions.imaging.model_update.continuum_clean_mask.continuum_clean_support`); without either, the\n"
        "support is every non-NaN pixel of Taylor term zero."
    ),
    "make_primary_beam_single_field.img_xds": _PRIMARY_BEAM_IMAGE_DATASET_DOC,
    "make_continuum_primary_beam_single_field.img_xds": (
        _PRIMARY_BEAM_IMAGE_DATASET_DOC
    ),
    "make_primary_beam_single_field.image_data_group_in_name": (
        _PRIMARY_BEAM_DATA_GROUP_IN_DOC
    ),
    "make_continuum_primary_beam_single_field.image_data_group_in_name": (
        _PRIMARY_BEAM_DATA_GROUP_IN_DOC
    ),
    "make_primary_beam_single_field.image_data_group_out_name": (
        _PRIMARY_BEAM_DATA_GROUP_OUT_DOC
    ),
    "make_continuum_primary_beam_single_field.image_data_group_out_name": (
        _PRIMARY_BEAM_DATA_GROUP_OUT_DOC
    ),
    "make_primary_beam_single_field.ipower": _PRIMARY_BEAM_IPOWER_DOC,
    "make_primary_beam_single_field.float_dtype": _PRIMARY_BEAM_FLOAT_DTYPE_DOC,
    "make_continuum_primary_beam_single_field.float_dtype": (
        _PRIMARY_BEAM_FLOAT_DTYPE_DOC
    ),
    "image_continuum_single_field.image_params": (
        _CONTINUUM_IMAGE_PARAMS_DOC + "\n" + _TAYLOR_TERMS_DOC
    ),
    "image_continuum_mosaic.image_params": _CONTINUUM_MOSAIC_IMAGE_PARAMS_DOC,
    "residual_update_continuum_single_field.image_params": (
        _CONTINUUM_IMAGE_PARAMS_DOC
    ),
    **{
        f"{function}.image_params": _CONTINUUM_IMAGE_PARAMS_DOC
        + "\n``frequency_coords`` are all image channels of the continuum image, not only\n"
        "that of ``img_xds``: the groups of data channels of\n"
        ":func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.make_frequency_groups`."
        for function in (*_WIDE_FIELD_CONTINUUM, *_WIDE_FIELD_CONTINUUM_NODES)
    },
    "grid_imaging_weight_density_continuum_node.image_params": (
        _CONTINUUM_IMAGE_PARAMS_DOC
    ),
    "degrid_imaging_weights_continuum_node.image_params": (_CONTINUUM_IMAGE_PARAMS_DOC),
    "prepare_model_uv_continuum_single_field.image_params": (
        _CONTINUUM_IMAGE_PARAMS_DOC
    ),
    "prepare_model_uv_mvc_single_field.image_params": _CONTINUUM_IMAGE_PARAMS_DOC,
    "ImagerContinuum.imaging_setup.image_params": (_CONTINUUM_IMAGE_PARAMS_DOC),
    "make_point_spread_function_continuum_single_field.image_params": (
        _CONTINUUM_IMAGE_PARAMS_DOC
    ),
    "make_undeconvolved_image_continuum_single_field.image_params": (
        _CONTINUUM_IMAGE_PARAMS_DOC
    ),
    "ImagerContinuum.residual_update.image_params": (_CONTINUUM_IMAGE_PARAMS_DOC),
    "imaging_weights_params": _IMAGING_WEIGHTS_PARAMS_DOC,
    "image_continuum_single_field.imaging_weights_params": (
        _IMAGING_WEIGHTS_PARAMS_DOC
        + " With ``beam_models`` the frequency channel of a\n"
        "density is an image channel, a group of channels of the data (``beam_models``)."
    ),
    **{
        f"{application}.imaging_weights_params": (
            'Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,\n'
            '``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an\n'
            "explicit finite real ``robust`` in ``[-2, 2]``. All but natural weights need\n"
            "the density of the weights in the uv plane, which each channel of the image has\n"
            "for itself. ``per_field_weighting`` tells how the pointings share it:\n"
            "\n"
            "- ``False`` (default): one density for all pointings. Take it for a survey with\n"
            "  a short look at each of many pointings.\n"
            "- ``True``: one for each phase centre, in all Measurement Sets together. Take it\n"
            "  for some pointings with a long track each, or with different uv coverages.\n"
            "\n"
            "The cells of the density are the inverse of the field of one pointing, the part\n"
            "of the sky where its power beam is above 0.2, or of the image if this is\n"
            "smaller. So a ``robust`` means the same for a mosaic of any size as for an image\n"
            'of one pointing out to this limit. ``weighting_scope`` must be ``"local"``, the\n'
            "default."
        )
        for application in ("image_cube_mosaic", "image_continuum_mosaic")
    },
    "continuum_mode": _CONTINUUM_MODE_DOC,
    "imager": (
        "Registry name of the continuum imager (a key of\n"
        ":data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`)\n"
        'whose methods run the stages: ``"continuum_mvc_single_field"`` (MVC, the\n'
        'default) or ``"continuum_single_field"`` (MFS). The application\n'
        "resolves it once from its ``continuum_mode``."
    ),
    **{
        f"{function}.imager": (
            "Registry name of an imager with beam models (a key of\n"
            ":data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`)\n"
            'whose methods run the stage: ``"continuum_mvc_wide_field"`` (default), or\n'
            '``"continuum_mvc_mosaic"`` for several pointings in one image, which needs a\n'
            "gridder that applies a beam."
        )
        for function in (
            *_WIDE_FIELD_CONTINUUM,
            *_WIDE_FIELD_CONTINUUM_NODES,
            "model_update_continuum_wide_field",
            "imaging_conclude_continuum_wide_field",
        )
    },
    **{
        f"{function}.setup_products": _TAYLOR_SETUP_PRODUCTS_DOC
        for function in (
            "ImagerContinuum.residual_update",
            "residual_update_continuum_wide_field",
            "model_update_continuum_wide_field",
            "imaging_conclude_continuum_wide_field",
        )
    },
    "sky_xds": (
        "For an imager with beam models: the sky model, as its model update returns it.\n"
        "It is a list of the pixels with a component: ``SKY`` ``(pixel, taylor_term,\n"
        "polarization)`` has the Taylor terms of the sky without the primary beam, in\n"
        "Jy, with Q and U relative to the axis ``m`` of the image, and ``L_INDEX`` and\n"
        "``M_INDEX`` ``(pixel)`` have the numbers of the pixel. ``None``: there is no\n"
        "model yet. The other imagers have their model in an image."
    ),
    "taylor_setup_sums_xds": (
        "For an imager with beam models: the sums of the setup over other image channels\n"
        "of the same task, as the setup returns them\n"
        "(:mod:`~astroviper.processing_functions.imaging.imaging_setup.taylor_setup_sums`).\n"
        "Changed in place: the image channel of the call is added. ``None`` (default):\n"
        "new sums are made."
    ),
    "taylor_sums_xds": (
        "For an imager with beam models: the sums of a residual update over image\n"
        "channels, from\n"
        ":func:`~astroviper.processing_functions.imaging.residual_update.taylor_sky_sums.make_taylor_sums`.\n"
        "Changed in place: the image channels of the call are added."
    ),
    "continuum_wide_field_setup.beam_models": _CONTINUUM_BEAM_MODELS_DOC,
    "image_continuum_single_field.beam_models": _CONTINUUM_APPLICATION_BEAM_MODELS_DOC,
    "image_continuum_mosaic.beam_models": _CONTINUUM_MOSAIC_BEAM_MODELS_DOC,
    **{
        f"{function}.beam_models": _CONTINUUM_NODE_BEAM_MODELS_DOC
        for function in _WIDE_FIELD_CONTINUUM_NODES
    },
    "ImagerContinuum.imaging_setup.beam_models": _CONTINUUM_BEAM_MODELS_DOC
    + "\n``None`` (default) for an imager without beam models, which refuses them.",
    **{
        f"{function}.beam_params": _CONTINUUM_BEAM_PARAMS_DOC
        for function in (
            "continuum_wide_field_setup",
            "ImagerContinuum.imaging_setup",
            "image_continuum_single_field",
            *_WIDE_FIELD_CONTINUUM_NODES,
        )
    },
    "continuum_wide_field_setup.cycle_control_params": (
        "``primary_beam_limit`` and ``polarization_threshold_fraction``, for the checks\n"
        "and the record. Missing keys get the defaults of images with beam models."
    ),
    "continuum_wide_field_setup_node.cycle_control_params": (
        "Of these the setup reads ``primary_beam_limit`` and ``psf_region_size``. All\n"
        "values are resolved, as the application does it."
    ),
    "residual_update_continuum_wide_field_node.setup_products": (
        '``"taylor_normalization_xds"``, from\n'
        ":func:`~astroviper.node_tasks.imaging.image_continuum_wide_field.continuum_wide_field_setup_append_node`."
    ),
    "residual_update_continuum_wide_field_node.sky_xds": (
        "The sky model of\n"
        ":func:`~astroviper.node_tasks.imaging.image_continuum_wide_field.continuum_wide_field_append_node`:\n"
        "the dataset, or the name of its entry in the cache ``sky_model``. ``None``: there\n"
        "is no model yet."
    ),
    "image_channels": (
        "The image channels of this task. Each is a dict with ``image_channel``, its number\n"
        "in the image, ``task_coords``, the coordinate ``frequency`` of a task with this\n"
        "channel, and ``data_selection``, for each Measurement Set the slices of its axes\n"
        "that belong to the channel. ``n_data_blocks`` (default 1) is the number of parts\n"
        "in which a residual update takes the channels of the data."
    ),
    "caches_imaging_weights": (
        "Whether the imaging weights are in the cache ``imaging_weights`` of the image\n"
        "store, where the setup writes them. Without it each residual update makes them\n"
        "again, which only natural weights allow. Default ``False``."
    ),
    "sky_components_frequency": (
        "The frequencies (Hz) of the axis of the frequency of ``sky_components``: the\n"
        "``frequency_coords`` that the application was given."
    ),
    "continuum_wide_field_setup.clean_mask": (
        "The mask of the user, for the check of the ``w`` term: the farthest pixel that\n"
        "the sky model can use. ``None`` (default): there is none."
    ),
    "imaging_cycle.imager": (
        "Registry name of the imager (a key of\n"
        ":data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`)\n"
        'whose methods run the stages: ``"cube_single_field"`` or\n'
        '``"cube_mosaic"``, for several pointings in one image.'
    ),
    "prepare_continuum_setup.continuum_mode": (
        "The ``continuum_mode`` of the imager, which the metadata records."
    ),
    "fit_primary_beam_taylor.continuum_mode": (
        '``"mfs"`` or ``"mvc"``, the continuum mode of the contributions; it\n'
        "names the fit in the error messages and in the ``description`` and\n"
        "``continuum_mode`` attributes of the result."
    ),
    **{
        f"{function}.beam_models": text
        for function, text in _IMAGERS_WITH_BEAM_MODELS.items()
    },
    **{
        f"{function}.beam_params": _IMAGER_BEAM_PARAMS_DOC
        for function in _IMAGERS_WITH_BEAM_MODELS
    },
    **{
        f"{function}.{name}": text
        for name, text in {
            "beam_model_map": _IMAGER_BEAM_MODEL_MAP_DOC,
            "pointing": _IMAGER_POINTING_DOC,
            "parallactic_angle_site": _IMAGER_PARALLACTIC_ANGLE_SITE_DOC,
            "sky_components": _IMAGER_SKY_COMPONENTS_DOC,
            "data_effects": _IMAGER_DATA_EFFECTS_DOC,
        }.items()
        for function in (
            "image_cube_single_field",
            "image_continuum_single_field",
            *_WIDE_FIELD_CONTINUUM_NODES,
        )
    },
    **{
        f"{function}.data_effects": _IMAGER_DATA_EFFECTS_DOC
        for function in ("image_cube_mosaic", "imaging_cycle")
    },
    "visibility_prediction_params": _VISIBILITY_PREDICTION_PARAMS_DOC,
    **{
        f"{function}.visibility_prediction_params": (
            _VISIBILITY_PREDICTION_PARAMS_DOC + "\n\n" + _TAYLOR_PREDICTION_DOC
        )
        for function in (
            "image_continuum_single_field",
            "ImagerContinuum.residual_update",
            "predict_taylor_sky",
            "residual_update_continuum_wide_field",
            "residual_update_continuum_wide_field_node",
        )
    },
    "gridder": (
        "Registry name of the gridder (a key of\n"
        ":data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):\n"
        '``"anti_alias"`` (the default) only while ``|w| (1 - n)``, the phase\n'
        "error in turns, is small over the image (``w`` in wavelengths,\n"
        '``n = sqrt(1 - l**2 - m**2)``), ``"w_projection"`` otherwise, and\n'
        '``"direct_fourier_transform"`` as the exact reference for small images.\n'
        '``"anti_alias"`` is convolutional gridding with the anti-aliasing kernel\n'
        "of ``gridding_kernel_params`` (by default the ``least_misfit`` kernel of\n"
        "support 9, oversampling 300 and linear lookup), without a w term.\n"
        '``"w_projection"`` convolves with that kernel along ``w`` too, onto\n'
        'layers of constant ``w``, and agrees with ``"direct_fourier_transform"``\n'
        "to the error of the kernel: about 1e-5 of a source with the default\n"
        "kernel, 5e-7 with an ``exponential_semicircle`` of support 13 and\n"
        "oversampling 10000 (both at ``fft_padding`` 1.2), but 1e-2 with CASA's\n"
        "kernel, also at the phase centre. Every sample is gridded onto as many\n"
        "layers as the support of the kernel. There is one FFT of the padded image\n"
        "for each layer, image plane and measurement set, so a continuum image of\n"
        "16 spectral windows takes 16 times the FFTs of one. The layers are about\n"
        "``max(fft_padding, 1.2) (w_max - w_min) max(1 - n)`` plus the support of\n"
        'the kernel. ``"direct_fourier_transform"`` replaces the gridding and the FFTs\n'
        "by the exact direct Fourier transform over the unpadded image: with the\n"
        "phase ``2 pi (u l + v m + w (n - 1))``, the model visibilities are\n"
        "``sum M exp(+i phase) / n`` over the model pixels and the image is\n"
        "``n sum W V exp(-i phase) / sum W`` over the samples, so that a source of\n"
        "flux density ``S`` has the value ``n S``. It uses no kernel and no\n"
        "``fft_padding``. Its cost is proportional to the samples times the image\n"
        "pixels (30 to 40 s per residual update of 451,500 samples, four\n"
        "correlations and 160 x 160 pixels on one core), so give it several\n"
        "``processing_function_threads``; its results do not depend on their\n"
        "number. Its ``VISIBILITY_NORMALIZATION`` and ``UV_SAMPLING_NORMALIZATION``\n"
        "hold the sum of the imaging weights, those of the other gridders that sum\n"
        "times the kernel's stencil sums.\n"
        'Two more gridders need ``beam_models``. ``"aw_projection"`` gives each\n'
        "visibility the beam of its two antennas while it grids it, with the ``w``\n"
        'term, and ``"a_projection"`` does it without the ``w`` term, for short\n'
        "baselines. They image the data of many pointings together: the beam is the\n"
        "weight of a pointing in the image, and the weight matrix takes it out again.\n"
        "With their default, a round beam, the image ends at the first minimum of the\n"
        "beams. A strong source beyond it cannot be cleaned, and its pattern stays in\n"
        "the image: give it in ``sky_components``, or image a single field with\n"
        '``"w_projection"`` and a low ``primary_beam_limit``. Their normalization is\n'
        "the sum of the imaging weights."
    ),
    "make_undeconvolved_image_single_field.gridder": (
        f"{_UNDECONVOLVED_IMAGE_GRIDDER_DOC} With the products of\n"
        '``make_wide_field_products`` also ``"aw_projection"`` and\n'
        '``"a_projection"``.'
    ),
    "image_cube_mosaic.task_coords": (
        "Per-chunk coordinate mapping; ``task_coords[<parallel dim>]`` supplies\n"
        'this chunk\'s parallel coordinate values (``"data"``) and its\n'
        '``"slice"`` into the full output array (for cube imaging the\n'
        "parallel dim is ``frequency``). The application adds how far (rad) the beam\n"
        'of each channel reaches from its pointing, ``"beam_radius"``.'
    ),
    "image_cube_mosaic.data_selection": (
        "Per-chunk ``{ms_name: {dim: slice}}`` selection injected by graphviper;\n"
        "used to load this chunk's data and to remap chunk-local channel numbers\n"
        "to global ones. The application adds the integrations whose beams reach the\n"
        'image, ``"time"``, and the samples of the pointing table for them,\n'
        '``"pointing_xds"``\n'
        "(:func:`~astroviper.distributed_applications.imaging.driver_steps.select_integrations`)."
    ),
    **{
        f"{application}.{name}": description
        for application in ("image_cube_mosaic", "image_continuum_mosaic")
        for name, description in (
            ("gridder", _MOSAIC_GRIDDER_DOC),
            ("gridding_kernel_params", _MOSAIC_GRIDDING_KERNEL_PARAMS_DOC),
        )
    },
    "make_undeconvolved_image_continuum_single_field.gridder": (
        _UNDECONVOLVED_IMAGE_GRIDDER_DOC
    ),
    "to_stokes": (
        "Whether the image gets Stokes planes, each correlation divided by its sum of\n"
        "weights. Only for a gridder with layers in w, all four correlations, and\n"
        "Measurement Sets with the same ones. The labels of ``img_xds`` do not change, and\n"
        "``uv_to_image`` of the gridder must not follow. Default: ``False``."
    ),
    "add_grid_single_field.gridder": (
        "Registry name of the gridder (a key of\n"
        ":data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):\n"
        '``"anti_alias"``, convolutional gridding with the kernel of ``gcf_xds``,\n'
        '``"w_projection"``, which includes the w term,\n'
        '``"direct_fourier_transform"``, which uses neither ``gcf_xds`` nor\n'
        '``fft_padding``, or ``"aw_projection"`` or ``"a_projection"``, which give\n'
        "each visibility the beams of its antennas and need the products of\n"
        ":func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_wide_field_products`."
    ),
    "gridding_kernel_params": (
        "The gridding convolution kernel the gridder and degridder use:\n"
        '``type`` (``"prolate_spheroidal_casa"``, Schwab\'s rational\n'
        "approximation of the ``m = 6``, ``alpha = 1`` function with its\n"
        'analytic correction, the kernel CASA uses; ``"prolate_spheroidal"``,\n'
        "the generalised prolate spheroidal function of Schwab 1984 with its\n"
        "bandwidth and weight exponent chosen for the image region the\n"
        '``fft_padding`` keeps; ``"exponential_semicircle"``, the modified\n'
        "exponential of a semicircle of Barnett et al. 2019 and Arras et al.\n"
        "2021 shaped for that region; or\n"
        '``"least_misfit"``, the table that minimises the map error over that\n'
        "region for the lookup used, after Ye et al. 2020), ``support`` (the\n"
        "odd number of grid points the kernel spans along one axis; 7 for the\n"
        "``prolate_spheroidal_casa`` kernel, any odd number from 3 for the others),\n"
        "``oversampling`` (samples of the kernel table per uv cell) and\n"
        "``interpolation`` (how the gridders read the table at a stencil\n"
        'point: ``"nearest"`` takes the nearest sample, so the lookup error,\n'
        "and with it the floor the imaging cycle converges to, falls as 1 over\n"
        'the oversampling; ``"linear"`` interpolates the two neighbouring\n'
        "samples and the error falls as 1 over its square). Missing keys take\n"
        'the defaults ``{"type": "least_misfit", "support": 9,\n'
        '"oversampling": 300, "interpolation": "linear"}``, the kernel RADPS\n'
        "Memo 13a selects for kernel errors of at most 0.1 sigma at a dynamic\n"
        "range of 1e4 (its table for ``fft_padding`` 1.2 ships with the\n"
        "package, other paddings solve it at run time); ``None`` is all\n"
        'defaults. With the type ``"prolate_spheroidal_casa"`` missing keys\n'
        "take CASA's values instead, so that type alone is CASA's kernel and\n"
        'sampling, ``{"type": "prolate_spheroidal_casa", "support": 7,\n'
        '"oversampling": 100, "interpolation": "nearest"}``, with Schwab\'s\n'
        "analytic correction. A ``prolate_spheroidal``,\n"
        "``exponential_semicircle`` or ``least_misfit`` kernel whose image\n"
        "plane correction falls below 1e-6 of its centre value at the edge of\n"
        "the image kept (a support too large for the ``fft_padding``, e.g. 17\n"
        'at 1.05) is refused. ``"w_projection"`` divides by the corrections of\n'
        "three axes and refuses narrower kernels, e.g. a support of 13 at 1.05.\n"
        "The kernel of the\n"
        'former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,\n'
        'not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``\n'
        "uses no kernel: ``gridding_kernel_params`` must then be ``None``.\n"
        'For ``"aw_projection"`` and ``"a_projection"`` this is the kernel of the point\n'
        "spread function only. They have other keys for the images of the sky.\n"
        "``mueller_selection`` is the beam that they give to the data: ``None``\n"
        "(default) for one round beam for all antennas and correlations, or a list of\n"
        "elements of the Mueller matrix, 0 to 15, for the Jones matrices of the beam\n"
        "models. The round beam is the right choice for most images: the weight matrix\n"
        "and the prediction of the sky model have the Jones matrices in any case, so\n"
        "the sky is the same. With Jones matrices in the gridder an image of the VLASS\n"
        "takes 5 to 7 times as long, and their table needs up to 0.07 GB for each\n"
        "channel and pair of beam models. Where the image reaches the end of beams that\n"
        "turn on the sky, they need a ``min_psf_fraction`` of 0.33 or more (the default\n"
        "with beam models is 0.5). Dishes of two sizes need them if a\n"
        "``primary_beam_limit`` below 0.05 lets in sources near the first null of the\n"
        "large dishes: with the round beam the cycles stop there, with a few 1e-3 of the\n"
        "brightest source left. All 16 elements always work. A part of them needs\n"
        "circular receptors, the elements 0, 5, 10 and 15 (0 and 15 for two\n"
        "correlations), and with an element ``(ab, cd)`` also ``(ba, dc)``.\n"
        '``n_w_layers``, for ``"aw_projection"`` only, is the number of w layers. It\n'
        "changes the time and the memory, not the result, and ``None`` (default)\n"
        "chooses it from the data."
    ),
    "gcf_xds": (
        "The ``gcf_xds`` of the gridding kernel, from\n"
        ":func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`,\n"
        "or from\n"
        ":func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.as_gridding_kernel`\n"
        "for a bare table of CASA's prolate spheroidal kernel of support 7."
    ),
    "Gridder.grid.gcf_xds": (
        "The gridding convolution functions, from :meth:`make_gcf_xds`; for a\n"
        "gridder with :attr:`applies_beam` those of\n"
        ":func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_wide_field_products`."
    ),
    "round_beam": (
        "``(radius, power_beam)`` from\n"
        ":func:`~astroviper.processing_functions.antenna_beams.round_beam.make_round_beam`,\n"
        "for the frequencies of the image: the beam that the gridder applies to the\n"
        "image of each pointing. For data beside the frequency of their image channel\n"
        "it is narrower or wider by the ratio of the two frequencies. ``None``\n"
        "(default): not a round beam."
    ),
    "primary_beam_params": (
        "The primary beam of the imager, the power pattern that gives the clean\n"
        "mask and the primary beam correction. ``None`` is the textbook obscured\n"
        "Airy disk of the antennas of the data, without a cut: their dish and\n"
        "blockage diameters are looked up with\n"
        ":func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_diameters`.\n"
        "``effective_dish_diameter`` and ``blockage_diameter`` (metres) replace\n"
        "these diameters, and ``max_rad_1GHz`` (radians at 1 GHz, scaled as\n"
        "1 / frequency) is a cut, beyond which the beam is zero.\n"
        + _PRIMARY_BEAM_TELESCOPE_DOC
    ),
    "image_cube_mosaic.primary_beam_params": (
        "Must be ``None``: the primary beam is that of ``beam_models``."
    ),
    "primary_beam_radius.primary_beam_params": _PRIMARY_BEAM_WITHOUT_ANTENNAS_DOC,
    "field_of_view.primary_beam_params": _PRIMARY_BEAM_WITHOUT_ANTENNAS_DOC,
    "cycle_control_params": (
        "CLEAN cycle controls. An **imaging cycle** (below simply a cycle)\n"
        "is one **residual update** (degrid the model, form residual\n"
        "visibilities, grid and inverse FFT them into the residual image)\n"
        "followed by one **model update** (deconvolve the residual image into\n"
        "the sky model). Every limit and threshold is applied independently to\n"
        "each image plane, unless ``polarization_threshold_fraction`` couples\n"
        "the polarization planes: a plane stops when it meets its own criterion.\n"
        "Cube imaging runs the cycle loop separately for every frequency channel\n"
        "(one channel per node task); continuum imaging has one controller for\n"
        "the Taylor stack after reduction across frequency partitions. **Cycle\n"
        "control** is the stop test between the residual update and the model\n"
        "update, which\n"
        "decides whether a plane gets another cycle and sets the limits of its\n"
        "next model update. It is made after every residual update, the first\n"
        "included, on the residual that update has just made, never on the\n"
        "residual a model update ends with, and the residual and restored\n"
        "images written are those of the last residual update. **Iteration\n"
        "control** is the stop test inside the model update, made by the\n"
        "deconvolver at every iteration against those limits. The CASA\n"
        "``tclean`` equivalent is given in brackets.\n"
        "Keys:\n"
        "\n"
        "- ``max_iter`` [CASA ``niter``] : Maximum number of deconvolution\n"
        "  iterations (flux components) per plane, summed over all cycles. A\n"
        "  plane stops once it has spent this budget. ``max_iter = 0`` makes\n"
        "  only the dirty image (no deconvolution). *Differs from CASA*: CASA's\n"
        "  ``niter`` is one budget for the whole image; here every plane gets\n"
        "  the full value, and no budget is shared or split between planes. The\n"
        "  regions of an image (``psf_region_size``) also spend iterations on\n"
        "  sources beside them, which are cleaned again in their own region.\n"
        "- ``max_cycles`` [CASA ``nmajor``] : Maximum number of cycles.\n"
        "  ``max_cycles = N`` performs at most ``N`` model updates and\n"
        "  ``N + 1`` residual updates: the first makes the dirty image, and\n"
        "  every model update is followed by a residual update, whose residual\n"
        "  the stop test checks; the last one's residual is written. With\n"
        "  ``beam_models`` one more follows if the last change of the sky model\n"
        "  was too long.\n"
        "  ``max_cycles = 0`` makes only the dirty image; ``max_cycles = -1``\n"
        "  removes the limit. Cube imaging counts this per frequency channel;\n"
        "  continuum imaging counts it once for the reduced Taylor stack.\n"
        '  ``max_cycles = "auto"`` predicts the limit of an imaging unit from\n'
        "  its dirty image: every plane takes ``P0``, its peak\n"
        "  residual at the start of the first cycle (the ``peak_residual``\n"
        "  below), ``f``, its PSF fraction (below), and ``L``, its threshold or,\n"
        "  when that is 0, its theoretical point source sensitivity, worked out\n"
        "  from the imaging weights as the ``SENSITIVITY`` of\n"
        "  ``point_spread_function_cube_single_field``;\n"
        "  ``n = ceil(ln(P0 / L) / ln(1 / f))`` cycles (at least 1) bring the\n"
        "  peak down to ``L``, and the plane's limit is ``n + 3`` against a\n"
        "  threshold and ``3 * n`` against the sensitivity (``EXTRA_CYCLES``\n"
        "  and ``NOISY_CYCLE_SAFETY`` of\n"
        "  :mod:`~astroviper.processing_functions.imaging.utils.cycle_control_heuristics`).\n"
        "  Continuum imaging with ``beam_models`` takes ``n + 3`` for both.\n"
        "  With a ``polarization_threshold_fraction`` ``F`` above 0.1 a plane that\n"
        "  has waited for a brighter one needs about\n"
        "  ``w = ceil(ln(F / 0.1) / ln(1 / f))`` cycles more: the limits are then\n"
        "  ``n + 3 + w`` and at least ``n + 1 + w``.\n"
        "  The sensitivity is the thermal noise of the plane when the weights\n"
        "  are absolute (``WEIGHT = 1 / sigma**2``). With unit weights, as a\n"
        "  simulation without noise writes them, it is not a noise level but\n"
        "  about 1 over the square root of the number of visibilities (natural\n"
        "  weighting; 1e-3 for a million) in the units of the data; the limit\n"
        "  grows only with ``ln(P0 / L)``, and on the same prediction ``3 * n``\n"
        "  cycles bring the peak down to ``P0 * (L / P0)**3``. The imaging unit's\n"
        "  ``max_cycles`` is the largest limit of its planes (at least 1; a\n"
        "  plane without a pixel in the clean mask, with a peak of 0 or without\n"
        "  data is left out) and then counts down like a number. Every plane\n"
        "  records its limit as ``max_cycles_auto`` in the returned convergence\n"
        "  record. Needs ``max_psf_fraction < 1``.\n"
        "- ``threshold`` [CASA ``threshold``] : Absolute stopping threshold, as a\n"
        "  float in Jy, or a list of one float per Stokes plane in the order of\n"
        "  ``polarization_coords`` (the floors of the Stokes planes of noise free\n"
        "  data scale with their fluxes). The distributed application and the\n"
        "  node task also take a nested list of shape (n_frequency,\n"
        "  n_polarization), one row per image channel in the order of the image\n"
        "  frequency coordinate; each channel gets its row. A plane stops when the\n"
        "  peak of its residual inside the clean mask, as the latest residual\n"
        "  update made it, falls to or below its threshold times\n"
        "  ``1 + threshold_tolerance``; the threshold is\n"
        "  also a hard floor on ``threshold_per_cycle``. ``0`` disables the\n"
        "  absolute stop. *Differs from CASA*: floats in Jy only, no ``'1mJy'``\n"
        "  strings. Continuum imaging with ``beam_models`` compares it with the\n"
        "  size of all Taylor terms of a pixel, whose noise peaks are higher:\n"
        "  where one image needs 5 times the noise, two, three and four terms\n"
        "  need 5.4, 5.6 and 5.9 times.\n"
        "- ``threshold_tolerance`` : Relative tolerance of the threshold stop,\n"
        "  a finite number ``>= 0``: a plane whose threshold is above 0 stops\n"
        "  with imaging stop code 2, and gets no iterations while other planes of\n"
        "  its channel go on, once the peak of its residual inside the clean mask\n"
        "  is at most ``threshold * (1 + threshold_tolerance)``; the model update\n"
        "  of a plane that goes on still cleans down to ``threshold_per_cycle``,\n"
        "  floored at the threshold itself. Default 0.02 (``THRESHOLD_TOLERANCE`` of\n"
        "  :mod:`~astroviper.processing_functions.imaging.utils.cycle_control_heuristics`).\n"
        "  No CASA equivalent.\n"
        "- ``polarization_threshold_fraction`` : Lower limit of the\n"
        "  ``threshold_per_cycle`` of a plane, as a fraction of the highest\n"
        "  ``psf_fraction * peak_residual`` (below) of the polarization planes of\n"
        "  its time and channel, a finite number in ``[0, 1]``. With ``0`` every\n"
        "  plane has its own level, with ``1`` they all share the highest one. A\n"
        "  wide field needs a value above 0, for example 0.5: a model update leaves\n"
        "  a part of a bright source of Stokes I there, and the polarized response\n"
        "  of the beam puts some of it into Q, U and V, which get false emission if\n"
        "  they are cleaned below this pattern. A plane whose peak is not above the\n"
        "  raised value waits until the brighter plane is cleaned further. It does\n"
        "  not wait for a plane that stands still, as Stokes I can with very\n"
        "  extended emission: if the highest value stays above 0.8 times its lowest\n"
        "  one so far in two residual updates in a row, the fraction is halved, and\n"
        "  again after each further one, down to 0.1 (a smaller one that is given\n"
        "  stays as it is). When the value falls, the fraction is the given one\n"
        "  again. If no plane that goes on has a peak above its\n"
        "  ``threshold_per_cycle``, the fraction is 0.1 at once, and planes that are\n"
        "  still not above it end above their ``threshold``, with the no progress\n"
        "  stop code (4). With ``beam_models`` a plane with an empty clean mask\n"
        "  counts, too, with its largest residual inside ``primary_beam_limit``: it\n"
        "  is never cleaned, and its pattern stays in the other planes. Default 0,\n"
        "  with ``beam_models`` 0.5\n"
        "  (``POLARIZATION_THRESHOLD_FRACTION`` and ``WIDE_FIELD_CYCLE_CONTROL`` of\n"
        "  :mod:`~astroviper.processing_functions.imaging.utils.cycle_control_heuristics`).\n"
        "  No CASA equivalent.\n"
        "- ``threshold_sigma`` [CASA ``nsigma``] : Noise based stopping threshold\n"
        "  per plane, as a multiple of the plane's robust residual rms\n"
        "  (``1.4826 * MAD``). The effective threshold of a plane is\n"
        "  ``max(threshold, threshold_sigma * rms)`` and it floors\n"
        "  ``threshold_per_cycle`` in the same way. ``0`` disables it. Reserved:\n"
        "  accepted but not yet implemented.\n"
        "- ``primary_beam_limit`` [CASA ``pblimit`` / ``pbmask``] : Primary beam\n"
        "  mask cutoff, in ``[0, 1]``. Pixels where the primary beam is below\n"
        "  it are excluded from cleaning. The primary beam is 1 at the best place\n"
        "  of the field, also when this place is outside of the image. With\n"
        "  ``beam_models`` it is 1 at the best place in the image or directly beside\n"
        "  it. A masking cutoff, distinct from ``threshold``. Cube\n"
        "  imaging reads this key (default 0). With ``beam_models`` the default is\n"
        "  0.05 and less than 0.005 is refused: where the beams are weaker, the\n"
        "  errors and the noise of the image make false sources, which grow in every\n"
        "  cycle. The noise of an image, in the record and in the statistics, is then\n"
        "  that of the pixels above this limit.\n"
        "  A gridder that applies a beam needs at least 0.006. Strong sources\n"
        "  in the sidelobes of the beam need a lower limit than 0.05: a source that\n"
        "  is not cleaned leaves its sidelobes in the whole image. A gridder with a\n"
        "  round beam does not see sources beyond the first minimum of the beams:\n"
        "  they must be subtracted from the data before the imaging\n"
        "  (``sky_components``). Continuum imaging instead takes\n"
        "  the top-level ``primary_beam_limit`` (default 0.2) and injects it into\n"
        "  cycle control so cleaning and PB correction use one cutoff.\n"
        "- ``gain`` [CASA ``gain``] : CLEAN loop gain, the fraction of the\n"
        "  selected peak flux subtracted from the residual image at each\n"
        "  deconvolution iteration (``0 < gain <= 1``).\n"
        "- ``psf_sidelobe_factor`` [CASA ``cyclefactor``] : Multiplier applied to\n"
        "  the measured peak PSF sidelobe level (``max_psf_sidelobe``) when\n"
        "  setting how deep one model update cleans (see\n"
        "  ``threshold_per_cycle``). Larger values trigger the next residual\n"
        "  update sooner; smaller values clean deeper before each residual\n"
        "  update. With ``beam_models`` take about 2. Every source has its own\n"
        "  point spread function there, and a model update that cleans below the\n"
        "  difference adds false components, which can stay in the model although\n"
        "  the residual becomes small: with 0.5 they had 10 % of the brightest\n"
        "  source in a test without noise. The regions of an image\n"
        "  (``psf_region_size``) leave a smaller difference, but 2 gives a better\n"
        "  model there as well, and with 726 instead of 100,000 iterations in a\n"
        "  test with point sources.\n"
        "- ``max_iter_per_cycle`` [CASA ``cycleniter``] : Maximum number of\n"
        "  deconvolution iterations a plane may run in one cycle's model update\n"
        "  before the next residual update is triggered. ``max_iter_per_cycle =\n"
        "  -1`` lets the adaptive ``threshold_per_cycle`` govern the depth\n"
        "  instead; otherwise the count is clamped to never exceed the plane's\n"
        "  remaining ``max_iter``. The regions of an image (``psf_region_size``)\n"
        "  share it: none gets more than an equal part of what is left for them,\n"
        "  but at least 100. With ``refinement_fraction`` up to half of them go\n"
        "  to the sources that are known. A small limit, as 100 for a field with\n"
        "  20 sources, takes its gain away: take a larger one or ``-1``.\n"
        "- ``min_psf_fraction`` [CASA ``minpsffraction``] : Lower clamp on the PSF\n"
        "  fraction defined below. Raising it limits how deep a single model\n"
        "  update cleans. With ``beam_models`` it can be left out, the default is\n"
        "  0.5: where the sidelobes of the point spread function are low,\n"
        "  ``psf_sidelobe_factor`` alone lets an update clean below the\n"
        "  differences between the sources. In tests without noise updates down\n"
        "  to a quarter of the peak left errors of up to 4e-5 of the brightest\n"
        "  source in the restored image, with a residual of 1e-7. Take 0.8 if\n"
        "  only a part of the baselines sees a source, because it is near the\n"
        "  end of the beams or between the ends of two kinds of antennas: it has\n"
        "  the point spread function of these baselines alone.\n"
        "- ``max_psf_fraction`` [CASA ``maxpsffraction``] : Upper clamp on the\n"
        "  same PSF fraction; it guarantees a minimum amount of cleaning per\n"
        "  model update even when the PSF sidelobe level is high.\n"
        "- ``refinement_fraction`` : Lower level of a model update for the point\n"
        "  sources that the sky model has already, as a fraction of the peak\n"
        "  residual, above 0 and at most 1. A model update first cleans the\n"
        "  pixels with a component where the residual still looks like a point\n"
        "  source at the centre of the pixel down to this level. Then it looks\n"
        "  for new sources down to ``threshold_per_cycle``, in small steps, and\n"
        "  cleans the point sources that it knows by then after each of them.\n"
        "  Below that level the sidelobes of the other sources move the peak of a\n"
        "  faint source, and a component beside it would stay in the model.\n"
        "  Everything else is cleaned down to ``threshold_per_cycle`` only.\n"
        "  An update of Taylor terms with ``beam_models`` first moves the components\n"
        "  around a point source to its pixel. In\n"
        "  tests without noise on 104 fields with 20 sources at the centres of\n"
        "  pixels all but one were ready after 13 to 30 cycles. With one level 97\n"
        "  were not ready after 40. A source between the pixels that is not in\n"
        "  the list of ``max_point_sources`` needs components at several of them,\n"
        "  and keeps an error. In four mosaics with such sources and noise the\n"
        "  largest error was 0.4 to 1 times that with one level, and the rms\n"
        "  error away from the sources 0.3 to 1.2 times.\n"
        "  A channel whose fit gets worse goes on without this level, from the\n"
        "  best sky model that it had (``beam_models``).\n"
        "  ``None`` cleans everything down to ``threshold_per_cycle``. It can be\n"
        "  better for sources in neighbouring pixels, for sources wider than the\n"
        "  clean beam, for a mask as narrow as a source, for thin uv coverage\n"
        "  (few antennas in a short observation), and for a ``threshold`` below\n"
        "  three times the noise, because two levels clean noise about 8 times\n"
        "  faster. A small ``max_iter_per_cycle`` takes the gain away.\n"
        "  Hogbom deconvolvers of cube imaging only. Default ``None``. With\n"
        "  ``beam_models`` it is 0.1, if every ``threshold`` is above 0. No CASA\n"
        "  equivalent.\n"
        "- ``max_point_sources`` : Length of the list of point sources in the sky\n"
        "  model of each channel, for sources between the pixels. On pixels such\n"
        "  a source needs many components of both signs, and its restored image\n"
        "  keeps errors of some tenths of a per cent of its flux. So each model\n"
        "  update first fits the flux and the place of all listed sources\n"
        "  together to the residual image, the place to Stokes I, and looks for\n"
        "  new ones: peaks of Stokes I above ``threshold_per_cycle`` that look\n"
        "  like a point source, and components on the pixels that stand alone.\n"
        "  The deconvolver then cleans what is left: extended emission, and the\n"
        "  point sources for which a full list has no place. In four tests with\n"
        "  40 sources and noise 9 or 10 cycles were enough, with errors at the\n"
        "  noise, and without the list 20 left errors 12 to 16 times as large.\n"
        "  Two sources closer than 0.8 widths of the clean beam can stay partly\n"
        "  on the pixels, with larger errors. Strong sources outside of the\n"
        "  image belong in ``sky_components``. The image store has the list as\n"
        "  ``POINT_SOURCE_FLUX`` and ``POINT_SOURCE_RA_DEC``: the flux densities\n"
        "  of the sky itself, and the places. ``SKY_MODEL`` does not hold these\n"
        "  sources, the restored images do. A listed flux density is what was\n"
        "  subtracted from the data. It is 0 in Q, U or V if nothing above the\n"
        "  level of this plane was there. To measure a source, read the restored\n"
        "  image at its place, which also has what the residual image has there.\n"
        "  Needs ``beam_models``, Stokes I, one image time and\n"
        '  ``output_image_format="zarr"``. 0 for no list. Default 0, with\n'
        "  ``beam_models`` 100 where a list is possible. Cube imaging only. No\n"
        "  CASA equivalent.\n"
        "- ``max_iter_divergence`` : Divergence test of the model update.\n"
        "  Number of consecutive deconvolution iterations the RMS of\n"
        "  a plane's residual, taken over the clean mask, may be above\n"
        "  ``(1 + gain / 10)`` times the lowest RMS it has reached in the model\n"
        "  update before that model update is stopped as diverged. For Hogbom\n"
        "  a peak above ``(1 + gain)`` times the peak at the start of the\n"
        "  model update stops it at once. Asp, whose least-squares components\n"
        "  can raise the peak of a healthy residual, has no peak limit and\n"
        "  allows ``(1 + gain)`` times the lowest RMS instead. An infinite peak\n"
        "  always stops the model update. The next residual update then\n"
        "  recomputes the true residual, the stop test is made on it, and the\n"
        "  cycles go on (see ``max_cycles_divergence``). In an image with regions\n"
        "  (``psf_region_size``) the test is made for each of them, a region that\n"
        "  diverges keeps only the components up to its lowest RMS, and the\n"
        "  others are cleaned as before. Default 1, the first such iteration, and\n"
        "  10 with ``beam_models``: in the small mask around one strong source\n"
        "  between pixels the RMS can rise in the first iteration although the\n"
        "  clean converges. With 10 a model update can spend more iterations on\n"
        "  the sidelobes of sources that the clean mask misses; a smaller value,\n"
        "  2 or 3, stops it earlier. ``-1`` disables the two limits.\n"
        "- ``max_cycles_divergence`` : Divergence stop of the cycle control. A\n"
        "  plane whose last ``max_cycles_divergence`` model updates all ended\n"
        "  diverged (see ``max_iter_divergence``) gets no more iterations and\n"
        "  is stopped with imaging stop code 5 by the stop test after the next\n"
        "  residual update (unless a stop that takes precedence applies there:\n"
        "  an empty mask, ``max_iter`` spent, the threshold or the entropy\n"
        "  stop, codes 7, 1, 2 and 10), while the other planes of its channel\n"
        "  carry on. In an image with regions (``psf_region_size``) one region can\n"
        "  diverge while the others are cleaned: there a model update counts only\n"
        "  if the largest residual of the plane, inside its clean mask, did not\n"
        "  get smaller. Default ``-1``, off.\n"
        "- ``entropy_stop`` : If ``True``, a plane stops once the entropy of\n"
        "  its residual has passed its maximum. The entropy (Homan, Roth and\n"
        "  Pushkarev 2024, AJ 167, 11) measures how much the residual looks\n"
        "  like noise everywhere. It rises while the clean removes emission\n"
        "  and falls once the clean fits noise. It is worked out after every\n"
        "  residual update, and the plane stops when it is lower than in an\n"
        "  earlier cycle. The fall is noticed one model update after the\n"
        "  maximum and the model of that model update is kept, so a small\n"
        "  ``max_iter_per_cycle`` makes the stop sharper. Default ``False``.\n"
        "  No CASA equivalent.\n"
        "- ``entropy_max_snr`` : The entropy of a plane is followed once the\n"
        "  peak of its residual inside the clean mask is at most this many\n"
        "  times the RMS of the residual. Above it the residual is dominated\n"
        "  by the pattern of the point spread function. Default 6.\n"
        "- ``entropy_spatial_bins`` : Number of spatial bins along each of the\n"
        "  two image axes used for the entropy. Default 7.\n"
        "- ``entropy_flux_bins`` : Number of flux bins per unit of RMS used for\n"
        "  the entropy. Default 10.\n"
        "- ``record_iteration_history`` : If ``True``, every model update\n"
        "  records, for every plane and every component it subtracts, the\n"
        "  signed peak of the residual inside the clean mask before the\n"
        "  component (the peak the threshold test sees; for MT-MFS that of\n"
        "  Taylor term zero, and for a residual-shaped component of Asp with\n"
        "  ``asp_residual_component_positive_only`` the largest\n"
        "  positive residual), the RMS of that residual inside the clean mask\n"
        "  after it, the model flux after it, and the component: its pixel\n"
        "  along ``l`` and ``m``, its scale in pixels (0 for a point, -1 for an\n"
        "  Asp residual-shaped component) and its flux, to follow the\n"
        "  deconvolution in detail. The returned convergence record holds them\n"
        "  as ``iteration_peak_residual``, ``iteration_residual_rms``,\n"
        "  ``iteration_model_flux``, ``iteration_component_l``,\n"
        "  ``iteration_component_m``, ``iteration_component_scale`` and\n"
        "  ``iteration_component_flux``: per plane one array per cycle, with one\n"
        "  value per component of that cycle's model update (empty for a cycle\n"
        "  without one), so the record grows by seven float64 values per\n"
        "  component. Asp counts in ``iter_done`` the iteration that ends a\n"
        "  model update on one of its tests, which subtracts nothing. A\n"
        "  debugging and tuning tool for every deconvolver: the images are the\n"
        "  same to the bit with and without it, and the RMS comes from the sum\n"
        "  of squares the peak search makes anyway, so it costs no extra pass\n"
        "  over the image per component. Default ``False``. No CASA equivalent.\n"
        "- ``psf_region_size`` : For a mosaic, and for continuum imaging with\n"
        "  ``beam_models``, in rad. Each source of such an image has its own point\n"
        "  spread function (PSF): other pointings see each source of a mosaic, and\n"
        "  the beam of each channel gives the channels other weights at each place.\n"
        "  The image is divided into squares with at most this side, rounded to\n"
        "  pixels, and the PSF of a square is the image of a point source in\n"
        "  it. A model update cleans the squares one after the other, down to one\n"
        "  ``threshold_per_cycle`` with the largest sidelobe of all these PSFs.\n"
        "  Smaller squares need fewer cycles for extended emission, but more\n"
        "  time for the PSFs. A PSF is three squares wide, so that all take\n"
        "  about the memory of nine image planes. If the whole PSFs, twice as\n"
        "  long as the image, have at most 2**23 pixels (32 MB) in a channel,\n"
        "  they are not cut. In a continuum image\n"
        "  a region has a PSF for each order. Only one region is kept in\n"
        "  memory at a time. Without this key it is half the width\n"
        "  (FWHM) of the beam at the highest frequency of the image, and none for\n"
        "  ``continuum_wide_field_setup``. ``None``: one PSF for the whole\n"
        "  image, which ``clean_box`` and ``record_iteration_history`` need. For\n"
        "  a continuum image it is that of a source at the centre. In tests with\n"
        "  20 sources without noise this left up to 4e-5 of the brightest source\n"
        "  in the residual after 16 cycles, and false components in the model.\n"
        "  With the squares it was less than 2e-7. This needs low sidelobes\n"
        "  beyond three squares, where the PSFs of the squares of a larger image\n"
        "  end: with few channels and integrations a warning tells that they are\n"
        "  high. No CASA equivalent.\n"
        "- ``exact_psf_subtraction`` : If ``True``, a Hogbom model update\n"
        "  subtracts the PSF of every component it finds from the whole residual\n"
        "  image, with a PSF of twice the image size made once per channel from\n"
        "  the same imaging weights, cell size and gridding kernel. With\n"
        "  ``False`` it subtracts the image-sized PSF, which reaches about\n"
        "  ``n/2`` pixels either side of the component along each axis\n"
        "  (``n`` the image size in pixels), so farther pixels keep the\n"
        "  sidelobes of the flux cleaned until the next residual update. The\n"
        "  beam fit, ``max_psf_sidelobe`` and the PSF written use the\n"
        "  image-sized PSF either way. Costs a second PSF per channel (four\n"
        "  times the pixels, kept through the channel's cycles) and a\n"
        "  subtraction over the whole image at every iteration. Hogbom\n"
        '  deconvolvers of cube imaging only: ``deconvolver="asp"``, continuum\n'
        "  imaging and a mosaic raise ``ValueError``. Default ``False``. No CASA\n"
        "  equivalent.\n"
        "- ``asp_stop_after_hogbom_run`` : If ``True``, an Asp model update ends\n"
        "  after each of its Hogbom runs (51 or 510 point components) unless\n"
        "  the RMS of the residual has fallen, by less than a factor 1.5, since\n"
        "  the model update started, as in CASA and LibRA. Their residual drifts\n"
        "  from the true one during a model update; the Asp residual of\n"
        "  AstroVIPER is the exact one, so with ``False`` the model update goes\n"
        "  on to its ``threshold_per_cycle``, its iteration limit or the\n"
        "  divergence test, which takes fewer imaging cycles. Asp only.\n"
        "  Default ``False``.\n"
        "- ``asp_residual_components`` : If ``True``, each Asp model update\n"
        "  starts with components shaped by the residual (Ma, Zhang & Zhang\n"
        "  2026, A&A 713, A164) down to ``threshold_per_cycle``, and the Asp\n"
        "  iterations go on from there. They remove the ring residuals Asp\n"
        "  leaves on resolved emission in far fewer iterations, and take no\n"
        "  residual below ``threshold_per_cycle``. Further keys\n"
        "  (``asp_residual_component_*``) are described in\n"
        "  :func:`~astroviper.processing_functions.imaging.model_update.deconvolve.asp_clean`.\n"
        "  Take ``False`` for point sources in a mask of a few pixels: these\n"
        "  components spread a point over the mask, and some of its sidelobes\n"
        "  stay. In a test their largest residual was 3e-3 of the brightest\n"
        "  source, and 1e-6 with ``False``.\n"
        "  Asp only. Default ``True``. No CASA equivalent.\n"
        "- ``asp_residual_component_positive_only`` : If ``True``, the components\n"
        "  shaped by the residual are only for positive residual. With ``None``\n"
        "  this is so for Stokes I, and the other planes get both signs: a plane\n"
        "  that can be negative gets a false flux on the scales that no baseline\n"
        "  measures if these wide components have only one sign. Asp only.\n"
        "  Default ``True``, with ``beam_models`` ``None``. No CASA equivalent.\n"
        "- ``asp_min_mask_coverage`` : The least share of the flux of a wide\n"
        "  component that must lie on the clean mask, at least 0 and below 1.\n"
        "  With 0.995 no component is wider than about a third of the mask, and a\n"
        "  part of the broad emission stays in the residual. A low value lets\n"
        "  components put flux beside the mask. Asp only. Default 0.995, with\n"
        "  ``beam_models`` 0.7. No CASA equivalent.\n"
        "- ``asp_scale_significance`` : If ``True``, Asp measures the noise of\n"
        "  the residual smoothed with each of its initial scales and, once the\n"
        "  peak is below ``threshold_per_cycle``, goes on cleaning the most\n"
        "  significant smoothed residual while it is as significant as the\n"
        "  threshold is at the smallest scale. The noise is measured on the\n"
        "  pixels outside the clean mask, without the outermost row and column\n"
        "  of the image, sampling one in every ``max(1, npix // 400000)`` of\n"
        "  the ``npix`` pixels of the image (one in 2 at 1024 x 1024, one in 10\n"
        "  at 2048 x 2048). With fewer than 100 sampled pixels (a clean mask\n"
        "  that covers the image, for example), or a noise of 0 there (a\n"
        "  residual that is mostly 0 outside the mask), nothing is cleaned\n"
        "  below ``threshold_per_cycle``. In the model updates that go down to\n"
        "  ``threshold``, the noise of a scale is at most the one that follows\n"
        "  from the noise of the residual and the point spread function, because\n"
        "  the negative bowl around broad emission makes the measured one too\n"
        "  large. A scale that is too wide for the shortest baselines is not\n"
        "  used. Every component must lower the chi squared of the visibilities:\n"
        "  one of the fit that would raise it, or hardly lower it, is replaced by\n"
        "  one with the width of the tested scale and the amplitude that lowers\n"
        "  the chi squared most. Asp only. Default ``True``. No CASA equivalent.\n"
        "\n"
        "A plane whose model updates do no iteration any more (two in a row)\n"
        "is stopped with the no progress stop code at the next stop test, so\n"
        "an all-zero plane cannot keep its channel cycling. With a\n"
        "``polarization_threshold_fraction`` above 0, model updates that subtract\n"
        "nothing from a plane count instead, but not while it waits: its peak is\n"
        "not above its ``threshold_per_cycle``, and a brighter polarization plane\n"
        "is still cleaned or the fraction can still get smaller. With\n"
        "``beam_models`` those that leave the sky model of a plane as it was\n"
        "count, too, for example with components smaller than the rounding of its\n"
        "pixels. The polarization planes of a time and channel that still go on\n"
        "are all stopped at once, before another model update, when none of them\n"
        "has a peak above its ``threshold_per_cycle`` with the lowest fraction,\n"
        "0.1 or a smaller one that is given.\n"
        "\n"
        "Derived per plane before each model update (not set by the caller):\n"
        "``psf_fraction = clamp(max_psf_sidelobe * psf_sidelobe_factor,\n"
        "min_psf_fraction, max_psf_fraction)`` is the fraction of the current\n"
        "peak residual down to which one model update cleans, and\n"
        "``threshold_per_cycle = max(psf_fraction * peak_residual, threshold)``,\n"
        "raised where ``polarization_threshold_fraction`` asks for more, is the\n"
        "stopping threshold of that model update, where\n"
        "``peak_residual`` is the plane's peak residual inside the clean mask\n"
        "after the residual update of the same cycle (the peak of the stop\n"
        "test); ``refinement_threshold_per_cycle`` is the same level with\n"
        "``refinement_fraction`` in place of ``psf_fraction``, if this is lower;\n"
        "and\n"
        "``max_iter_per_cycle_updated = min(max_iter_per_cycle,\n"
        "max_iter_remaining)`` is the iteration limit of that model update (0\n"
        "for a plane the entropy or divergence stop has ended), where\n"
        "``max_iter_remaining`` is what is left of ``max_iter``.\n"
    ),
    "processing_set_data_group_name": (
        'Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).'
    ),
    "stored_data_group.processing_set_data_group_name": (
        "Name of the data group, a key of the MSv4's ``data_groups`` attribute."
    ),
    "deconvolver": (
        "Deconvolution algorithm for the model update. One of ``"
        '"hogbom"`` (C++, threaded across planes), ``"hogbom_many_threads"``\n'
        "(C++, threaded across *and* within planes -- faster when there are\n"
        'few planes, e.g. single-channel imaging) or ``"asp"``. The regions of a\n'
        "mosaic (``psf_region_size``) are cleaned one plane after the other, where\n"
        '``"hogbom"`` has one thread only.'
    ),
    "image_continuum_single_field.deconvolver": _CONTINUUM_DECONVOLVER_DOC,
    "image_continuum_mosaic.deconvolver": _WIDE_FIELD_CONTINUUM_DECONVOLVER_DOC,
    "check_continuum_model_products.deconvolver": _CONTINUUM_DECONVOLVER_DOC,
    "residual_update_continuum_single_field.deconvolver": (_CONTINUUM_DECONVOLVER_DOC),
    "model_update_continuum_single_field.deconvolver": _CONTINUUM_DECONVOLVER_DOC,
    "model_update_continuum_wide_field.deconvolver": (
        _WIDE_FIELD_CONTINUUM_DECONVOLVER_DOC
    ),
    "instrument_polarization_basis": (
        "Correlation (instrument) polarization basis the gridding is performed in:\n"
        '``"linear"`` or ``"circular"``. The residual update grids and degrids the\n'
        "correlations of this basis and the model update deconvolves in the\n"
        "Stokes basis, in which the image is written. The Stokes planes requested\n"
        'in ``image_params["polarization_coords"]`` fix the correlations that are\n'
        "loaded and gridded: the two parallel hands give ``I, Q`` (linear) or\n"
        "``I, V`` (circular), all four correlations give ``I, Q, U, V``. A sample\n"
        "is used only if none of its loaded correlations is flagged."
    ),
    "single_precision_image": (
        "If ``True`` the image-domain arrays (gridded uv grids and sky/PSF/model\n"
        "images) are single precision (``complex64`` / ``float32``) and the model\n"
        "update runs in single precision. If ``False`` they are double precision.\n"
        "The visibilities that a gridder predicts always have double precision."
    ),
    "weight_memory_mode": (
        "Storage policy for calculated continuum imaging weights.\n"
        '``"in_memory"``\n'
        "returns task-local weights to the driver and embeds them in subsequent\n"
        'graphs. ``"in_place"`` writes each task\'s weights into a temporary group\n'
        "in the output image store and reloads only the required partition during\n"
        "each imaging cycle. It is the default because it bounds scheduler and\n"
        "worker memory without modifying the input Processing Set. The temporary\n"
        "group is removed when the run ends, also after an error. A completed cache\n"
        "is copied into the input only when ``write_imaging_weights_to_ps=True``.\n"
        "This option remains separate from ``memory_mode`` for now; the policies\n"
        "may be unified later."
    ),
    "visibility_memory_mode": (
        "Continuum residual-update storage policy for observed visibility grids.\n"
        '``"in_memory"`` retains the first-cycle grid in driver memory, while\n'
        '``"in_place"`` stores it temporarily in the image Zarr store. Later\n'
        "cycles grid only the predicted-model contribution and subtract it from\n"
        'the cached observed grid. ``"recompute"`` instead reloads the original\n'
        "observed visibilities and grids their visibility-domain residual every\n"
        "cycle. MFS caches the globally reduced Taylor UV grid; MVC caches each\n"
        "map task's exclusively owned frequency-resolved UV planes."
    ),
    "observed_visibility_grid_xds": (
        "Task-local cached observed visibility grid used by later residual-update\n"
        "cycles. The distributed application supplies this only for in-memory MVC\n"
        "caching; other modes and first cycles leave it unset."
    ),
    "wideband_primary_beam_memory_mode": (
        "MVC-only storage policy for the frequency-dependent primary beam.\n"
        '``"in_place"`` stores it temporarily in the image Zarr store and reads\n'
        'only task-local channels. The default ``"recompute"`` regenerates the\n'
        'analytic beam inside every later map, and ``"in_memory"`` retains it at\n'
        "the driver but passes each map only its local beam. The setting is ignored\n"
        "for MFS."
    ),
    "imager_params": (
        "Options that only the selected imager reads, keyed by name (its\n"
        "``own_params``). ``continuum_mvc_single_field`` has\n"
        '``mvc_model_update_approximation``, ``"local_beam_moments"`` when\n'
        "left out. ``None`` takes every default."
    ),
    "mvc_model_update_approximation": (
        "MVC approximation used to construct the Taylor residuals and PSFs.\n"
        'The default ``"local_beam_moments"`` is the least-squares-consistent\n'
        "operator used by the main MVC path.\n"
        '``"channel_psf"`` retains the frequency-dependent channel PSFs while\n'
        "approximating the channel-to-common-beam ratio as one and is retained\n"
        "as the CASA-comparison option. On wide bands at low effective primary-\n"
        "beam response it can satisfy the Taylor-zero stopping threshold while\n"
        "silently biasing compact-source flux and spectral index.\n"
        '``"local_beam_moments"`` retains local frequency-dependent primary-beam\n'
        "moments while approximating the channel PSFs by a common response. The\n"
        "setting is ignored by MFS."
    ),
    "io_engine": (
        'I/O engine of the node tasks. ``"chunk"`` reads and writes Zarr chunk\n'
        "blobs (and FITS data blocks) directly by byte offset\n"
        '(:mod:`astroviper.utils.io.chunk_io`); ``"xradio"`` reads with XRADIO\'s\n'
        "loaders and xarray and writes with zarr-python. A Measurement Set v2\n"
        "and CASA or FITS images are read through XRADIO by both. Default\n"
        '``"chunk"``.'
    ),
    "open_metadata.io_engine": (
        "I/O engine of an on-disk image, passed to\n"
        ":func:`~astroviper.node_tasks.load_data.open_image`; not used for an\n"
        "in-memory ``image``."
    ),
    "processing_function_threads": (
        "Number of threads handed to the per-processing-function (C++ / FFT)\n"
        "kernels. A distributed application resolves ``0`` (auto) once, before\n"
        "its checks, to the CPUs per Dask worker thread of the host with the\n"
        "fewest, at least 1 (1 where these are not known, as under MPI), and\n"
        "warns when a host's worker threads times the count exceed its CPUs\n"
        "(see\n"
        ":func:`~astroviper.utils.data_partitioning.resolve_processing_function_threads`).\n"
        "Node tasks and processing functions do not resolve ``0``; those that\n"
        "check the count refuse it. Given a count below 1, a C++ kernel and the\n"
        "PSF fit run one thread, and the Python FFTs pass the count to scipy.fft\n"
        "and pyfftw, whose scipy interfaces refuse ``0`` and read a negative\n"
        "``n`` (down to ``-os.cpu_count()``) as ``os.cpu_count() + 1 + n``.\n"
        'numpy.fft takes no count: under ``"numpy"`` the Python FFTs run one\n'
        "thread."
    ),
    "n_planes_at_once": (
        "The most image planes (one for each time, frequency and polarization)\n"
        "that a model update cleans at the same time, at least 1. ``None``\n"
        "(default) cleans as many as ``processing_function_threads``. The images\n"
        "do not depend on it. With ``asp`` every plane that is being cleaned has\n"
        "work arrays of its own, so fewer planes at once need less memory; the\n"
        "threads that are left go to the FFTs of these planes. With ``asp=gpu`` in\n"
        "``kernels`` it is also the largest number of planes on the device.\n"
        "``hogbom`` has no such arrays, and fewer planes at once only take longer.\n"
        "``hogbom_many_threads`` cleans all planes together, and a mosaic with the\n"
        "PSFs of its regions (``psf_region_size``) one after the other; they do not\n"
        "use it. Nor does ``mtmfs``, which cleans the Stokes planes one after the\n"
        "other. In a continuum image with regions and one Taylor term these are the\n"
        "Stokes planes that are cleaned at the same time in one region."
    ),
    "apply_flat_noise_matrix.processing_function_threads": (
        "Number of threads, each of which changes another block of rows. A count\n"
        "below 1 runs one thread."
    ),
    "fft_backend": (
        'FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or\n'
        '``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++\n'
        "kernels' FFTs do not use it."
    ),
    "kernels": (
        "Implementations of the compute kernels: the DFT prediction (``dft``),\n"
        "the DFT imaging (``dft_image``), the Hogbom and Asp model updates\n"
        "(``hogbom``, ``asp``), the uv <-> lm FFTs, and in the model update of\n"
        "a mosaic the subtraction of many components by FFTs (``fft``), the\n"
        "gridder (``grid``), the gridder with the beams of the antennas (``aw``), the\n"
        "gridders with w layers as a whole (``aw_image``, ``w_image``), the\n"
        "imaging-weight gridder (``weights``) and the visibilities\n"
        "of point sources with the beam of each antenna (``vis``). It does not\n"
        "choose the gridding convolution kernel (the table that ``grid``\n"
        "convolves with). ``None`` (default) calls the reference kernels, as\n"
        "without this parameter. A string selects implementations: an optional\n"
        "leading ``<impl>`` for every kernel that has it, then ``<kernel>=<impl>``\n"
        'tokens, such as ``"fast"`` or ``"fast,hogbom=gpu"``; kernels not named\n'
        'stay ``"ref"``. ``fast`` and ``gpu`` give the reference\'s results\n'
        "bit for bit except ``dft=fast``, ``dft=gpu``, ``fft=gpu``, ``aw=fast``,\n"
        "``aw_image=gpu``, ``w_image=gpu``,\n"
        "``dft_image=fast``, ``dft_image=gpu``, ``vis=fast`` and ``vis=gpu``,\n"
        "which agree to rounding, and ``grid=fast`` and ``grid=gpu``, which give\n"
        "``grid=ref1``'s bits on the calls they take; a call they decline (a\n"
        "float32 ``weight`` or a strided ``vis_data``, for example: see\n"
        ":mod:`astroviper._kernels.fast.grid`) runs the reference as given, on\n"
        "``processing_function_threads`` threads. ``vis=gpu`` calculates in single\n"
        "precision only: where double precision is needed, as in the simulator, it\n"
        "runs ``vis=fast``.\n"
        "``grid=ref1`` is the reference gridder at one thread, whose grids do\n"
        'not change from run to run. A dict holds the string under ``"selection"``\n'
        'with the options ``"gpu_min_size"`` (a dict ``{kernel: size}``: for each\n'
        "kernel, the size, in its unit, below which a ``gpu`` call of it runs on\n"
        'the CPU), ``"gpu_memory_limit"`` (bytes, or a percentage such as\n'
        '``"50%"``, of the device memory; a ``gpu`` call that does not fit in it or\n'
        'in the free device memory runs on the CPU) and ``"trace"`` (a directory\n'
        "for one JSON line per kernel call); see :mod:`astroviper._kernels`."
    ),
    "image_data_variables_keep": (
        'Logical image-variable keys to retain on disk (e.g. ``"sky_residual"``,\n'
        '``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``, ``"mask"``).\n'
        "The distributed cube writer does not publish UV grids; standalone\n"
        "processing functions may retain their working grids in memory. If the sky\n"
        "model can have a list of point sources (``max_point_sources``), the\n"
        'distributed applications add ``"point_source_flux"`` and\n'
        '``"point_source_ra_dec"``: the pixels of the model do not hold them.'
    ),
    "uv_to_image.image_data_group_in_name": (
        "Image data group of the accumulated arrays; not read by a gridder\n"
        "that accumulates into the images."
    ),
    "uv_to_image.to_stokes": (
        "Whether the sky gets the planes I, Q, U and V in place of the four complex\n"
        "images of the correlations, which are then not in memory together. The\n"
        "polarization labels of ``img_xds`` do not change. Only for a gridder with a uv\n"
        'grid (``"visibility"`` in :attr:`grid_roles`); the others raise a\n'
        "``ValueError``. Default: ``False``."
    ),
    "image_to_uv.image_data_group_in_name": "Image data group of the model images.",
    "uv_to_image.image_data_variables_keep": (
        "Roles of the uv grids kept in ``img_xds`` after the transform\n"
        '(``"visibility"``, ``"uv_sampling"``); the other grids transformed\n'
        "in this call are deleted from it. ``None`` keeps none."
    ),
    "image_to_uv.image_data_variables_keep": (
        "Roles of the images kept in ``img_xds`` after the transform\n"
        '(``"sky"``); the other images transformed in this call are deleted\n'
        "from it. ``None`` keeps none."
    ),
    "restore_continuum_image.continuum_mode": (
        "Continuum construction convention. When omitted, infer it from the\n"
        "residual or image metadata. An explicit value must agree with any\n"
        "stored metadata. MFS corrects the Taylor polynomial as a whole; MVC\n"
        "divides each coefficient by its already-constructed common primary\n"
        "beam."
    ),
    "restore_continuum_image.deconvolver": (
        "Deconvolver that produced the model. MT-MFS restoration applies the\n"
        "Taylor Hessian's principal solution to a private copy of every residual\n"
        "Taylor term before restoration. The stored residual remains unchanged."
    ),
    "clean_beam_kernel_ft.beam_params": (
        "``[major, minor, pa]`` of the clean beam: FWHM of the major and minor\n"
        "axes and position angle, in radians."
    ),
    "restore_image_arrays.restoring_beam": _RESTORE_ARRAYS_TARGET_BEAM_DOC,
    "restore_taylor_terms.restoring_beam": _RESTORE_ARRAYS_TARGET_BEAM_DOC,
    "correcting_covariance.restoring_beam": _COMMON_BEAM_TARGET_BEAM_DOC,
    "growth_factor.restoring_beam": _COMMON_BEAM_TARGET_BEAM_DOC,
    "restore_taylor_sky.restoring_beam": _TAYLOR_SKY_TARGET_BEAM_DOC,
    "imaging_conclude_continuum_wide_field.restoring_beam": _TAYLOR_SKY_TARGET_BEAM_DOC,
    "restore_taylor_terms.restoration_output": (
        'Products to compute: ``"apparent"``, ``"primary_beam_corrected"`` or\n'
        '``"both"``.'
    ),
    "restoration_output": (
        'Restored products to compute: ``"apparent"``, ``"primary_beam_corrected"``,\n'
        'or ``"both"``. Cube outputs are ``SKY_RESTORED`` and\n'
        "``SKY_RESTORED_PRIMARY_BEAM_CORRECTED``; continuum outputs are\n"
        "``SKY_RESTORED_FLAT_NOISE`` and ``SKY_RESTORED_FLAT_SKY``.\n"
        "Cube corrects the model and residual by the channel power primary beam\n"
        "before convolution. MFS divides their Taylor polynomials; MVC divides\n"
        "by its common power primary beam. Corrected pixels below\n"
        "``primary_beam_limit`` are blanked with NaN. Imaging workflows use this\n"
        "selector only when ``restore=True``."
    ),
    "restoring_beam": _RESTORING_BEAM_DOC,
    "image_continuum_single_field.restoring_beam": (
        _RESTORING_BEAM_DOC + "\n"
        "With ``beam_models`` a target that does not contain the PSF beam is refused\n"
        "after the setup, before the first residual update.\n"
        + _TAYLOR_SKY_LARGER_BEAM_DOC
    ),
    **{
        f"{function}.restoring_beam": (
            "For an imager with beam models: the ``restoring_beam`` of the images, of which\n"
            "the setup reads only whether there is one. Then it also makes all\n"
            "``2 n_taylor_terms - 1`` orders of the point spread function for an image with\n"
            "regions (``psf_region_size``), as the restoration needs them. ``None``\n"
            "(default): the clean beam is the fit to the PSF."
        )
        for function in (
            "ImagerContinuum.imaging_setup",
            "continuum_wide_field_setup",
            "continuum_wide_field_setup_node",
        )
    },
    "psf_fitting_method": (
        'Beam-fit algorithm for the PSF: ``"astroviper"`` (default) or\n'
        '``"casa"``, the C++ port of CASA\'s ``StokesImageUtil::FitGaussianPSF``\n'
        "(the fit behind ``tclean``'s restoring beam)."
    ),
    "restore": (
        "If ``True`` produce a restored image after deconvolution: the model\n"
        "convolved with the clean beam (the Gaussian fit to the PSF) plus the\n"
        "residual, written to the ``sky_restored`` (``SKY_RESTORED``) variable."
    ),
    "image_continuum_mosaic.image_data_variables_keep": (
        _CONTINUUM_VARIABLES_KEEP_DOC
        + "``N_TAYLOR_TERMS`` is always written. Unavailable products are rejected before\n"
        "anything is read or written."
    ),
    "image_continuum_single_field.image_data_variables_keep": (
        _CONTINUUM_VARIABLES_KEEP_DOC
        + "MFS can retain the Taylor UV grids ``visibility`` and ``uv_sampling``;\n"
        "MVC cannot publish channel UV grids. Kept UV grids and normalizations\n"
        "are written and returned in the Stokes basis of the image. Unavailable\n"
        "products are rejected before input reads or graph construction."
    ),
    "imaging_conclude_continuum_wide_field.restore": (
        "``True`` (default): the restored Taylor terms, and with two terms or more the\n"
        "images of the spectral index. ``False``: only the images of the model and of\n"
        "the residual."
    ),
    "image_continuum_mosaic.restore": (
        "If ``True`` write the restored Taylor terms that ``restoration_output`` selects.\n"
        "With two terms or more also ``ALPHA``, the spectral index, and ``ALPHA_ERROR``, its\n"
        "standard deviation from the noise of the restored terms, if the weights of the data\n"
        "are 1 / variance: ``CHI_SQUARED / (2 N_VALID)`` in the ``chi_squared_xds`` of the\n"
        "record is then near 1 at the end. With three terms or more also ``BETA``, the change\n"
        "of the index with the frequency."
    ),
    "image_continuum_mosaic.restoration_output": (
        '``"apparent"``: the terms of the sky times ``PRIMARY_BEAM``, with the same noise\n'
        'everywhere (``SKY_RESTORED_FLAT_NOISE``). ``"primary_beam_corrected"`` (default):\n'
        "the terms of the sky (``SKY_RESTORED_FLAT_SKY``), NaN where ``PRIMARY_BEAM`` is\n"
        'below ``primary_beam_limit``. ``"both"``: both. Only with ``restore=True``.'
    ),
    "image_continuum_mosaic.primary_beam_limit": (
        "Where ``PRIMARY_BEAM`` is below this value nothing is cleaned, and the corrected\n"
        "images are NaN [CASA ``pblimit`` / ``pbmask``]. ``None`` (default): the value in\n"
        "``cycle_control_params``, or 0.05. Two values that differ are refused."
    ),
    "image_continuum_mosaic.n_mapping_parallelism": (
        'The number of tasks of a graph, as ``{"frequency": count}``: each task makes one\n'
        "image channel or more. ``None`` (default), also as the count: as many tasks as the\n"
        "memory of the workers allows, at most one for each Dask thread. A run that does not\n"
        "fit into a worker is refused before anything is written (see Notes). With a ``count``\n"
        "it starts, and the same message is a warning."
    ),
    "image_continuum_single_field.restore": (
        "If ``True`` restore every Taylor coefficient after deconvolution and\n"
        "write the products selected by ``restoration_output``. With at least\n"
        "two Taylor terms also write ``ALPHA`` and ``ALPHA_ERROR``; with at least\n"
        "three also write ``BETA``. ``ALPHA_ERROR`` is a pixel-residual diagnostic,\n"
        "not a statistically calibrated one-sigma uncertainty. With ``beam_models`` it\n"
        "is the standard deviation of ``ALPHA`` from the noise of the restored terms, if\n"
        "the weights of the data are 1 / variance: ``CHI_SQUARED / (2 N_VALID)`` in the\n"
        "``chi_squared_xds`` of the record is then near 1 at the end."
    ),
    "clean_mask": (
        'Two-dimensional CLEAN mask of shape ``image_params["image_size"]``:\n'
        "the path of a NumPy ``.npy`` file for the distributed applications and\n"
        "the bool plane loaded from it\n"
        "(:func:`~astroviper.distributed_applications.imaging.driver_steps.load_clean_mask`, finite values\n"
        "greater than 0.5) for the layers below. It selects the pixels of every\n"
        "residual plane that the model update cleans: in cube imaging in place\n"
        "of the primary-beam mask of ``primary_beam_limit``, in continuum\n"
        "imaging within it. With ``beam_models`` its pixels where\n"
        "``PRIMARY_BEAM`` is below 0.005 are not cleaned, and a warning tells their\n"
        "number. Asp measures the noise of its significance test\n"
        "(``asp_scale_significance``) outside the pixels it cleans. Without\n"
        "``auto_mask_params``, ``None`` keeps the primary-beam mask."
    ),
    "auto_mask_params": (
        "Automatic CLEAN mask (CASA ``usemask='auto-multithresh'``, Kepley et\n"
        "al. 2020, PASP 132, 024505). ``None`` makes no automatic mask; a dict,\n"
        "empty for the defaults, updates the mask of every plane from its\n"
        "residual after every residual update, before the stop test. It is\n"
        "refused together with ``clean_mask``. A mask never loses pixels and\n"
        "holds none outside ``primary_beam_limit``; a plane with an empty mask\n"
        "stops with stop code 7. With a ``polarization_threshold_fraction`` above\n"
        "0 a polarization plane without a sky model gets a new mask after every\n"
        "residual update, also when it had none: the beams bring emission of the\n"
        "brighter planes into its residual, which goes when they are cleaned.\n"
        "A plane whose last two model updates did no\n"
        "iteration gets stop code 4 when its mask grows onto pixels above the\n"
        "threshold, and is cleaned again only if another plane keeps the imaging\n"
        "cycles going. Continuum imaging makes the mask from Taylor term zero\n"
        "and applies it to every term. With ``beam_models`` it makes a mask of\n"
        "each term in Q, U and V, whose mean over the band can be 0, and takes\n"
        "them together. In I a source whose mean over the band is 0 is never in\n"
        "the mask: give a ``clean_mask`` for it.\n"
        "*Differs from CASA*: the clean beam and\n"
        "the largest PSF sidelobe are those of each plane, not of the whole\n"
        "cube; a plane stops updating on its own, from its own\n"
        "``threshold_per_cycle``, not with its channel or the peak of the cube;\n"
        "``max_iter = 0`` makes a mask, ``niter=0`` none; and the mask written\n"
        "includes the update after the last model update.\n"
        "Keys, with the default and the CASA name in brackets:\n"
        "\n"
        "- ``sidelobe_threshold`` (3.0) [``sidelobethreshold``] : The mask starts\n"
        "  from the pixels above this times the largest PSF sidelobe times the\n"
        "  peak residual (the sidelobe level) or, when larger,\n"
        "  ``noise_threshold`` times the noise. This is the sidelobe of the PSF of\n"
        "  the image, also with regions (``psf_region_size``). ``None``\n"
        "  is the default of the applications with ``beam_models``, and\n"
        "  possible only there. The sidelobe level is then 2 times the largest\n"
        "  sidelobe times the peak, because a model update does not look for new\n"
        "  sources deeper (``psf_sidelobe_factor``), but at most\n"
        "  exp(-2 ``min_beam_fraction``) of the peak: pruning never removes the\n"
        "  strongest unresolved source. The peak is then that of the signs which\n"
        "  the mask takes. In I it is the largest positive value, so the negative\n"
        "  bowl that missing short baselines leave around extended emission keeps\n"
        "  nothing out of the mask. A snapshot of an array can have sidelobes of\n"
        "  0.25 and more, for which 3.0 leaves out all unresolved sources.\n"
        "- ``noise_threshold`` (5.0) [``noisethreshold``] : The noise is\n"
        "  1.4826 times the median absolute deviation; every threshold is\n"
        "  relative to the median of the noise sample. A large image has more\n"
        "  peaks of the noise: in 600,000 beams about 150 are above 4.0 times\n"
        "  the noise and 3 above 5.0. Use 5.0 or more for a mosaic.\n"
        "- ``low_noise_threshold`` (1.5) [``lownoisethreshold``] : The mask grows\n"
        "  through the pixels above this times the noise or, when larger, the\n"
        "  sidelobe level.\n"
        "- ``negative_threshold`` (0.0) [``negativethreshold``] : Above 0, the\n"
        "  mask takes the pixels below minus this times the noise or, when\n"
        "  lower, minus the sidelobe level, and smooths them. With ``None``, the\n"
        "  default of the applications with ``beam_models``, it takes none\n"
        "  in I. In Q, U and V, whose sources have both signs, it treats the\n"
        "  negative features as the positive ones: the same thresholds, pruning,\n"
        "  smoothing and growth.\n"
        "- ``smooth_factor`` (1.0) [``smoothfactor``] : Every part of the mask is\n"
        "  smoothed with the clean beam scaled by this.\n"
        "- ``min_beam_fraction`` (0.3) [``minbeamfrac``] : Positive regions\n"
        "  smaller than this fraction of the clean beam area are removed before\n"
        "  smoothing; 0 keeps them. An unresolved source is removed whatever its\n"
        "  signal to noise when a ``sidelobe_threshold`` times the largest PSF\n"
        "  sidelobe is above exp(-``min_beam_fraction``), and a warning is logged.\n"
        "- ``cut_threshold`` (0.01) [``cutthreshold``] : A smoothed mask is cut\n"
        "  at this fraction of its peak, in (0, 1).\n"
        "- ``grow_iterations`` (75) [``growiterations``] : Largest number of\n"
        "  binary dilation steps in one update, before smoothing; 0 does not\n"
        "  grow it.\n"
        "- ``grow_prune`` (``True``) [``dogrowprune``] : Remove small regions\n"
        "  from the grown mask too.\n"
        "- ``min_percent_change`` (-1.0) [``minpercentchange``] : At or above 0,\n"
        "  a plane whose threshold is set by the noise stops updating its mask\n"
        "  once the ``threshold_per_cycle`` of its model update is the absolute\n"
        "  ``threshold`` and the mask then did not change or changed by less\n"
        "  than this percentage. Whatever the value, such a plane stops updating\n"
        "  when its mask is empty.\n"
        "- ``fast_noise`` (``True``) [``fastnoise``] : Measure the noise on every\n"
        "  pixel inside ``primary_beam_limit``. ``False`` measures it outside the\n"
        "  mask or, without a mask, on the pixels Chauvenet's criterion leaves."
    ),
    "image_store": "Path/URL of the on-disk Zarr image cube.",
    # Shared by every distributed application that makes a report.
    "report": _REPORT_DOC + "\n``None`` (default): no report.",
    **{
        f"{application}.report": (
            _REPORT_DOC
            + "\nThe report of a finished run can also be made later, from the dict\n"
            "it returns, with\n"
            f":func:`~astroviper.distributed_applications.imaging.{application}.make_report`\n"
            "(a run without ``report`` records less for it; see its Notes). For\n"
            'memos its ``figure_formats=("png", "pdf")`` also writes each figure as\n'
            "a PDF file.\n"
            "``None`` (default): no report."
        )
        for application in (
            "image_cube_single_field",
            "image_cube_mosaic",
            "image_continuum_single_field",
            "image_continuum_mosaic",
        )
    },
    "report_known_sky_image": (
        _KNOWN_SKY_IMAGE_DOC + "\n"
        "Of a cube with more than 64 channels 64 are compared, evenly spread over the\n"
        "band, and among them the one with the most flux. ``None`` (default): no\n"
        "comparison."
    ),
    **{
        f"{application}.report_known_sky_image": (
            _KNOWN_SKY_IMAGE_DOC + "\n"
            "The Taylor terms of the image are compared with those of the polynomial that\n"
            "is nearest to the spectrum of the sky at the frequencies of the image channels,\n"
            "with the weights of the imaging. ``None`` (default): no comparison."
        )
        for application in ("image_continuum_single_field", "image_continuum_mosaic")
    },
    "image_cube_mosaic.find_continuum_first_round": (
        "Must be ``False``: the first round is not implemented for a mosaic."
    ),
    "image_cube_mosaic.find_continuum_first_round_params": (
        "Must be ``None``: the first round is not implemented for a mosaic."
    ),
    "image_cube_mosaic.parameters_file": (
        'JSON file whose ``"image_cube_mosaic"`` block gives the arguments.\n'
        "An argument passed in the call replaces the file's value as a whole\n"
        "(an ``image_params`` given replaces the file's ``image_params``).\n"
        "``None`` (default): every argument comes from the call."
    ),
    # The make_report functions of the imaging applications and of
    # find_continuum_ultra.
    "make_report.return_dict": (
        "The dict the distributed application returned, with or without\n"
        "``report`` (also a copy saved with ``pickle``, when everything in its\n"
        '``"report_arguments"`` pickles): its results and ``"report_arguments"``,\n'
        "what the report reads besides them. It is not modified."
    ),
    "make_report.report": (
        'The report to make: ``"html"`` (default; one self contained file) or\n'
        '``"pdf"``, written where a run of the application with this\n'
        '``report`` writes it, or ``"notebook"``, displayed in the calling\n'
        "Jupyter notebook."
    ),
    "make_report.figure_formats": (
        "The files that the report writes of each figure into\n"
        '``<name>_report_files/figures``. Default ``("png",)``. For memos\n'
        '``("png", "pdf")``: the text and the lines of a PDF file are vectors.\n'
        "With the PDF files the report takes up to one and a half times as long."
    ),
    "make_report.known_sky_image": (
        "An image of the known sky in Jy/pixel, as for ``report_known_sky_image`` of the\n"
        "application. ``None`` (default): the ``report_known_sky_image`` of the run."
    ),
    # The comparison of several runs, a report of its own.
    "compare_runs.known_sky_image": (
        "An image of the known sky in Jy/pixel, as for :func:`make_report`. ``None``\n"
        "(default): the runs are compared with the first one, also if they had a\n"
        "``report_known_sky_image``."
    ),
    "compare_runs.report": (
        '``"html"`` (default), ``"pdf"`` or ``"notebook"``, displayed in the calling\n'
        "Jupyter notebook."
    ),
    "compare_runs.figure_formats": (
        "The files that the report writes of each figure into the folder ``figures`` in\n"
        '``<path without its ending>_files``. Default ``("png",)``. For memos\n'
        '``("png", "pdf")``: the text and the lines of a PDF file are vectors.'
    ),
    "task_id": "Identifier of the parallel chunk being processed.",
    "log_warnings": (
        "Whether an image with ``beam_models`` logs its warnings on the data and on the\n"
        "images. Default ``True``. ``False`` is for a caller with a part of the\n"
        "channels: it gets their record, from which the warnings of the whole run\n"
        "come\n"
        "(:mod:`~astroviper.processing_functions.imaging.utils.wide_field_record`)."
    ),
    "task_coords": (
        "Per-chunk coordinate mapping; ``task_coords[<parallel dim>]`` supplies\n"
        'this chunk\'s parallel coordinate values (``"data"``) and its\n'
        '``"slice"`` into the full output array (for cube imaging the\n'
        "parallel dim is ``frequency``)."
    ),
    "residual": (
        "Residual ``r`` before the model update, with dimensions including\n"
        "``l`` and ``m`` and optionally ``taylor_term``."
    ),
    "model_increment": (
        "Model increment ``z`` of the model update: the model it made minus\n"
        "the model it started from."
    ),
    "cycle_acceleration_state_xds": (
        "State returned by the preceding call, or ``None`` in the first\nimaging cycle."
    ),
    "momentum_coefficient": (
        "Cap ``mu`` of the momentum coefficient\n"
        "``mu_j = min(mu, (j - 1) / (j + 2))`` in\n"
        '``cycle_acceleration="nesterov_momentum"``, with ``j`` the imaging\n'
        "cycles since a plane's last start or restart; in ``[0, 1)``. 0 gives\n"
        "the plain imaging cycle. Default 0.5, the constant coefficient of\n"
        "Müller, Hsieh and Bhatnagar (2026), which the ramp reaches at ``j = 4``.\n"
        "A higher cap acts only on planes that run longer without a restart\n"
        "(0.9 at ``j = 28``). On simulated data with shallow MT-MFS model\n"
        "updates, caps of 0.7 and 0.9 needed 18 imaging cycles, 0.5 needed 22\n"
        'and ``"none"`` 33; the paper found models oscillating with constant\n'
        "coefficients of 0.7 to 0.9."
    ),
    "convert_primary_beam_to_reference_frequency.image_params": (
        _CONTINUUM_PRIMARY_BEAM_IMAGE_PARAMS_DOC
    ),
    "convert_primary_beam_to_reference_frequency.image_data_group_in_name": (
        "Image data group that gets the ``primary_beam_reference`` role.\n"
        'Default ``"residual"``.'
    ),
    "add_grid_single_field.image_data_group_in_name": (
        'Key of the image input data group in ``img_xds.attrs["data_groups"]``;\n'
        "the output data group takes its roles, with\n"
        "``image_data_group_out_modified`` on top."
    ),
    **{
        f"find_continuum.{name}": description
        for name, description in _FIND_CONTINUUM_PARAM_DOCS.items()
    },
    **_FIND_CONTINUUM_ULTRA_PARAM_DOCS,
}
