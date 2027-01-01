import contextlib
import copy
import functools
import inspect
import json
import os
from typing import Any

import toolviper.utils.parameter
import zarr
from numcodecs import Blosc

import astroviper.node_tasks as node_tasks
from astroviper.distributed_applications.imaging.driver_steps import (
    read_only_mappings_as_dicts,
)
from astroviper.utils.param_docs import shares_param_docs

# toolviper reads the parameter-check schemas of this module's functions from
# parameter_json/<module name>.param.json beside it.
_PARAM_CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "parameter_json"
)


# Phase layout for the driver-level ("distributed application") timing dict that
# :func:`image_cube_single_field` accumulates and logs before returning.  It is
# consumed by :func:`astroviper.utils.timing.format_timing_summary`: a single
# phase lists every driver step as a leaf and ``T_total`` holds the grand total.
DISTRIBUTED_APPLICATION_TIMING_PHASES = [
    (
        "DISTRIBUTED APPLICATION (driver)",
        None,
        [
            ("create empty image xds", "T_make_empty_image_xds"),
            (
                "determine chunks + parallel coords",
                "T_determine_chunks_and_parallel_coords",
            ),
            # Measurement Set v2 input: opened before the empty image.
            ("open processing set", "T_open_processing_set"),
            ("interpolate data coords", "T_interpolate_data_coords"),
            # Measurement Set v2 input only (0.0 for a processing set).
            ("add lazy input data", "T_add_lazy_input_data"),
            ("input preflight", "T_input_preflight"),
            ("write empty image to disk", "T_write_empty_image"),
            ("create empty data vars on disk", "T_create_empty_data_variables"),
            ("create map/reduce graph", "T_create_map_reduce_graph"),
            ("get compute resources", "T_get_compute_resources"),
            ("generate dask graph", "T_generate_dask_graph"),
            ("compute dask graph", "T_compute_dask_graph"),
            # With find_continuum_first_round (0.0 without).
            ("write find_continuum first round", "T_find_continuum_first_round_write"),
            ("drain find_continuum moments", "T_find_continuum_first_round_drain"),
            ("consolidate metadata", "T_consolidate_metadata"),
        ],
    ),
]

DISTRIBUTED_APPLICATION_TIMING_TOTAL_KEY = "T_total"

# The image_params entries a parameters file holds as JSON lists and the imager
# takes as arrays.
_PARAMETERS_FILE_ARRAY_IMAGE_PARAMS = (
    "cell_size",
    "phase_direction",
    "frequency_coords",
)


def read_parameters_file(parameters_file, application_name="image_cube_single_field"):
    """The arguments of an application in a parameters file.

    Parameters
    ----------
    parameters_file : str
        JSON file whose block ``application_name`` maps argument
        names to values, as
        :func:`~astroviper.distributed_applications.imaging.image_cube_single_field_delphi.image_cube_single_field_delphi`
        writes it.
    application_name : str, optional
        Name of the application, and of its block. Default
        ``"image_cube_single_field"``.

    Returns
    -------
    dict
        The block, with the ``cell_size``, ``phase_direction`` and
        ``frequency_coords`` of ``image_params`` as float arrays and without a
        ``parameters_file`` entry.
    """
    import numpy as np

    with open(parameters_file) as file:
        arguments = dict(json.load(file)[application_name])
    arguments.pop("parameters_file", None)
    if isinstance(arguments.get("image_params"), dict):
        image_params = dict(arguments["image_params"])
        for key in _PARAMETERS_FILE_ARRAY_IMAGE_PARAMS:
            if image_params.get(key) is not None:
                image_params[key] = np.asarray(image_params[key], dtype=float)
        arguments["image_params"] = image_params
    return arguments


def _apply_parameters_file(function):
    """Fill the arguments of ``function`` that the caller leaves out from its ``parameters_file``.

    The block of the file has the name of the function.

    The arguments the caller passes (by position or keyword) are found by
    binding the call to the signature and win over the file; without a
    ``parameters_file`` the call is forwarded as it is. Read-only mappings in
    the caller's arguments become dicts (:func:`read_only_mappings_as_dicts`).
    """
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        args = [read_only_mappings_as_dicts(value) for value in args]
        kwargs = {
            name: read_only_mappings_as_dicts(value) for name, value in kwargs.items()
        }
        arguments = signature.bind_partial(*args, **kwargs).arguments
        if arguments.get("parameters_file") is None:
            return function(*args, **kwargs)
        from_file = read_parameters_file(
            arguments["parameters_file"], function.__name__
        )
        return function(**{**from_file, **arguments})

    return wrapper


@shares_param_docs
@_apply_parameters_file
@toolviper.utils.parameter.validate(config_dir=_PARAM_CONFIG_DIR)
def image_cube_single_field(
    ps_store: str,
    image_store: str,
    image_params: dict[str, Any],
    imaging_weights_params: dict[str, Any],
    cycle_control_params: dict[str, Any],
    gridder="anti_alias",
    deconvolver="hogbom",
    instrument_polarization_basis: str = "linear",
    scan_intents: list[str] | None = ["OBSERVE_TARGET#ON_SOURCE"],  # noqa: B006 - None means every intent, so the default stays a list; never mutated
    field_name: str = None,
    image_data_variables_keep: list[str] = [  # noqa: B006 - param.json schema requires a list (not nullable); never mutated
        "sky_residual",
        "sky_model",
        "point_spread_function",
        "primary_beam",
    ],
    compressor=None,
    processing_set_data_group_name: str = "corrected",
    single_precision_image: bool = True,
    thread_info: dict = None,
    processing_function_threads: int = 1,
    n_mapping_parallelism: dict[str, int | None] | None = None,
    image_chunking: dict[str, int] | None = None,
    overwrite: bool = False,
    memory_mode: str = "in_memory",
    cache_directory: str = None,
    write_visibility_model_to_ps: bool = False,
    write_imaging_weights_to_ps: bool = False,
    clear_cache: bool = True,
    vizualize_graph: bool = False,
    fft_backend="scipy",
    restore: bool = False,
    restoration_output: str = "apparent",
    restoring_beam: list[float] | None = None,
    psf_fitting_method: str = "astroviper",
    gridding_kernel_params: dict[str, Any] | None = None,
    primary_beam_params: dict[str, Any] | None = None,
    clean_mask: str | None = None,
    auto_mask_params: dict[str, Any] | None = None,
    io_engine: str = "chunk",
    compute_backend: str = "dask",
    mpi_cluster_setup: dict[str, Any] | None = None,
    reduce_mode: str = "tree",
    reduce_n_batch: int = 2,
    image_sharding: dict[str, int] | None = None,
    output_image_format: str = "zarr",
    task_time_kill_switch_seconds: float | None = None,
    monitor_resources_seconds: float | None = None,
    msv2_open_options: dict[str, Any] | None = None,
    report: str | None = None,
    report_known_sky_image: str | None = None,
    find_continuum_first_round: bool = False,
    parameters_file: str | None = None,
    *,
    kernels: str | dict | None = None,
    input_checked: bool = False,
    beam_models: list | None = None,
    beam_model_map: list | dict | None = None,
    beam_params: dict | None = None,
    visibility_prediction_params: dict | None = None,
    pointing: str = "pointing_table",
    parallactic_angle_site: str | None = None,
    data_effects: list[str] | None = None,
    sky_components: list | None = None,
):  # -> Tuple[xr.Dataset, dict]:
    """
    Create a spectral cube.

    Parameters
    ----------
    ps_store : str
        Path of the input visibilities: a processing set (Zarr store) or a
        Measurement Set v2 (a casacore table directory, see
        :func:`~astroviper.utils.io.measurement_set_v2.is_measurement_set_v2`).
        A Measurement Set v2 is imaged without converting it: the driver opens
        it with XRADIO's ``xradio_msv2`` engine
        (:func:`xradio.measurement_set.open_msv2`, in the XRADIO releases that
        carry it, with its arcae backend) and every node task reads only its own
        selection through the engine. The images equal those of its
        conversion (:func:`xradio.measurement_set.convert_msv2_to_processing_set`
        with the same ``partition_scheme``, see ``msv2_open_options``): the
        same MSv4s, data groups, frequencies, correlations and visibility
        values are imaged. ``write_visibility_model_to_ps`` and
        ``write_imaging_weights_to_ps`` are refused, and with the default open
        options the run never writes into the Measurement Set (a
        ``partition_cache`` that stores partitions writes them into it, see
        ``msv2_open_options``). These errors are raised before anything is
        written: no engine, a write-back flag, a
        refused ``msv2_open_options`` key, no MSv4 left after
        ``scan_intents``, or an MSv4 without the data group
        ``processing_set_data_group_name`` or without one of the roles the
        imaging reads (a single-dish MSv4 has no ``uvw``). See the Notes for
        deployment.
    image_store : str
        Path/URL of the on-disk Zarr image cube.
    image_params : dict
        Image geometry and output coordinates: ``image_size`` (pixels), ``cell_size``
        and ``phase_direction`` (rad), ``frequency_coords``, the centres of the image
        channels (Hz), ``time_coords``, ``polarization_coords`` and the
        ``fft_padding`` gridding/FFT padding factor. ``polarization_coords`` is
        ``["I", "Q"]`` (linear feeds) or ``["I", "V"]`` (circular feeds) to image
        the two parallel hands, or ``["I", "Q", "U", "V"]`` to image all four
        correlations (see ``instrument_polarization_basis``). The labels must be a
        nonempty one-dimensional vector. An xarray DataArray must have exactly
        the dimension ``polarization``; other dimension names are rejected.
        ``time_coords`` accepts XRADIO image-factory time formats: numeric MJD
        (UTC) days, numeric strings, ISO time strings, datetime64 values, Python
        datetime objects, or Astropy Time, as scalars or one-dimensional sequences.
        Times must be finite and nonempty; validation preserves the supplied values.
        ``direction_reference``, the frame of ``phase_direction`` and of the image, is
        ``"fk5"`` (default) or ``"icrs"``. With ``beam_models`` the applications
        ``image_cube_single_field`` and ``image_continuum_single_field`` take that of the
        phase centre of the data by default, and their node tasks need it.
        Distributed single-field imagers require exactly one image time plane and
        an explicit ``fft_padding``. Designed kernels, including the default,
        require padding at least 1.05; CASA's fixed kernel permits 1.0.
    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
        ``weighting_scope`` is ``"local"`` (default) for a density per
        frequency channel or ``"global"`` for one density across all selected
        channels in distributed continuum imaging. Natural weighting is
        independent of this scope.
    cycle_control_params : dict
        CLEAN cycle controls. An **imaging cycle** (below simply a cycle)
        is one **residual update** (degrid the model, form residual
        visibilities, grid and inverse FFT them into the residual image)
        followed by one **model update** (deconvolve the residual image into
        the sky model). Every limit and threshold is applied independently to
        each image plane, unless ``polarization_threshold_fraction`` couples
        the polarization planes: a plane stops when it meets its own criterion.
        Cube imaging runs the cycle loop separately for every frequency channel
        (one channel per node task); continuum imaging has one controller for
        the Taylor stack after reduction across frequency partitions. **Cycle
        control** is the stop test between the residual update and the model
        update, which
        decides whether a plane gets another cycle and sets the limits of its
        next model update. It is made after every residual update, the first
        included, on the residual that update has just made, never on the
        residual a model update ends with, and the residual and restored
        images written are those of the last residual update. **Iteration
        control** is the stop test inside the model update, made by the
        deconvolver at every iteration against those limits. The CASA
        ``tclean`` equivalent is given in brackets.
        Keys:

        - ``max_iter`` [CASA ``niter``] : Maximum number of deconvolution
          iterations (flux components) per plane, summed over all cycles. A
          plane stops once it has spent this budget. ``max_iter = 0`` makes
          only the dirty image (no deconvolution). *Differs from CASA*: CASA's
          ``niter`` is one budget for the whole image; here every plane gets
          the full value, and no budget is shared or split between planes. The
          regions of an image (``psf_region_size``) also spend iterations on
          sources beside them, which are cleaned again in their own region.
        - ``max_cycles`` [CASA ``nmajor``] : Maximum number of cycles.
          ``max_cycles = N`` performs at most ``N`` model updates and
          ``N + 1`` residual updates: the first makes the dirty image, and
          every model update is followed by a residual update, whose residual
          the stop test checks; the last one's residual is written. With
          ``beam_models`` one more follows if the last change of the sky model
          was too long.
          ``max_cycles = 0`` makes only the dirty image; ``max_cycles = -1``
          removes the limit. Cube imaging counts this per frequency channel;
          continuum imaging counts it once for the reduced Taylor stack.
          ``max_cycles = "auto"`` predicts the limit of an imaging unit from
          its dirty image: every plane takes ``P0``, its peak
          residual at the start of the first cycle (the ``peak_residual``
          below), ``f``, its PSF fraction (below), and ``L``, its threshold or,
          when that is 0, its theoretical point source sensitivity, worked out
          from the imaging weights as the ``SENSITIVITY`` of
          ``point_spread_function_cube_single_field``;
          ``n = ceil(ln(P0 / L) / ln(1 / f))`` cycles (at least 1) bring the
          peak down to ``L``, and the plane's limit is ``n + 3`` against a
          threshold and ``3 * n`` against the sensitivity (``EXTRA_CYCLES``
          and ``NOISY_CYCLE_SAFETY`` of
          :mod:`~astroviper.processing_functions.imaging.utils.cycle_control_heuristics`).
          Continuum imaging with ``beam_models`` takes ``n + 3`` for both.
          With a ``polarization_threshold_fraction`` ``F`` above 0.1 a plane that
          has waited for a brighter one needs about
          ``w = ceil(ln(F / 0.1) / ln(1 / f))`` cycles more: the limits are then
          ``n + 3 + w`` and at least ``n + 1 + w``.
          The sensitivity is the thermal noise of the plane when the weights
          are absolute (``WEIGHT = 1 / sigma**2``). With unit weights, as a
          simulation without noise writes them, it is not a noise level but
          about 1 over the square root of the number of visibilities (natural
          weighting; 1e-3 for a million) in the units of the data; the limit
          grows only with ``ln(P0 / L)``, and on the same prediction ``3 * n``
          cycles bring the peak down to ``P0 * (L / P0)**3``. The imaging unit's
          ``max_cycles`` is the largest limit of its planes (at least 1; a
          plane without a pixel in the clean mask, with a peak of 0 or without
          data is left out) and then counts down like a number. Every plane
          records its limit as ``max_cycles_auto`` in the returned convergence
          record. Needs ``max_psf_fraction < 1``.
        - ``threshold`` [CASA ``threshold``] : Absolute stopping threshold, as a
          float in Jy, or a list of one float per Stokes plane in the order of
          ``polarization_coords`` (the floors of the Stokes planes of noise free
          data scale with their fluxes). The distributed application and the
          node task also take a nested list of shape (n_frequency,
          n_polarization), one row per image channel in the order of the image
          frequency coordinate; each channel gets its row. A plane stops when the
          peak of its residual inside the clean mask, as the latest residual
          update made it, falls to or below its threshold times
          ``1 + threshold_tolerance``; the threshold is
          also a hard floor on ``threshold_per_cycle``. ``0`` disables the
          absolute stop. *Differs from CASA*: floats in Jy only, no ``'1mJy'``
          strings. Continuum imaging with ``beam_models`` compares it with the
          size of all Taylor terms of a pixel, whose noise peaks are higher:
          where one image needs 5 times the noise, two, three and four terms
          need 5.4, 5.6 and 5.9 times.
        - ``threshold_tolerance`` : Relative tolerance of the threshold stop,
          a finite number ``>= 0``: a plane whose threshold is above 0 stops
          with imaging stop code 2, and gets no iterations while other planes of
          its channel go on, once the peak of its residual inside the clean mask
          is at most ``threshold * (1 + threshold_tolerance)``; the model update
          of a plane that goes on still cleans down to ``threshold_per_cycle``,
          floored at the threshold itself. Default 0.02 (``THRESHOLD_TOLERANCE`` of
          :mod:`~astroviper.processing_functions.imaging.utils.cycle_control_heuristics`).
          No CASA equivalent.
        - ``polarization_threshold_fraction`` : Lower limit of the
          ``threshold_per_cycle`` of a plane, as a fraction of the highest
          ``psf_fraction * peak_residual`` (below) of the polarization planes of
          its time and channel, a finite number in ``[0, 1]``. With ``0`` every
          plane has its own level, with ``1`` they all share the highest one. A
          wide field needs a value above 0, for example 0.5: a model update leaves
          a part of a bright source of Stokes I there, and the polarized response
          of the beam puts some of it into Q, U and V, which get false emission if
          they are cleaned below this pattern. A plane whose peak is not above the
          raised value waits until the brighter plane is cleaned further. It does
          not wait for a plane that stands still, as Stokes I can with very
          extended emission: if the highest value stays above 0.8 times its lowest
          one so far in two residual updates in a row, the fraction is halved, and
          again after each further one, down to 0.1 (a smaller one that is given
          stays as it is). When the value falls, the fraction is the given one
          again. If no plane that goes on has a peak above its
          ``threshold_per_cycle``, the fraction is 0.1 at once, and planes that are
          still not above it end above their ``threshold``, with the no progress
          stop code (4). With ``beam_models`` a plane with an empty clean mask
          counts, too, with its largest residual inside ``primary_beam_limit``: it
          is never cleaned, and its pattern stays in the other planes. Default 0,
          with ``beam_models`` 0.5
          (``POLARIZATION_THRESHOLD_FRACTION`` and ``WIDE_FIELD_CYCLE_CONTROL`` of
          :mod:`~astroviper.processing_functions.imaging.utils.cycle_control_heuristics`).
          No CASA equivalent.
        - ``threshold_sigma`` [CASA ``nsigma``] : Noise based stopping threshold
          per plane, as a multiple of the plane's robust residual rms
          (``1.4826 * MAD``). The effective threshold of a plane is
          ``max(threshold, threshold_sigma * rms)`` and it floors
          ``threshold_per_cycle`` in the same way. ``0`` disables it. Reserved:
          accepted but not yet implemented.
        - ``primary_beam_limit`` [CASA ``pblimit`` / ``pbmask``] : Primary beam
          mask cutoff, in ``[0, 1]``. Pixels where the primary beam is below
          it are excluded from cleaning. The primary beam is 1 at the best place
          of the field, also when this place is outside of the image. With
          ``beam_models`` it is 1 at the best place in the image or directly beside
          it. A masking cutoff, distinct from ``threshold``. Cube
          imaging reads this key (default 0). With ``beam_models`` the default is
          0.05 and less than 0.005 is refused: where the beams are weaker, the
          errors and the noise of the image make false sources, which grow in every
          cycle. The noise of an image, in the record and in the statistics, is then
          that of the pixels above this limit.
          A gridder that applies a beam needs at least 0.006. Strong sources
          in the sidelobes of the beam need a lower limit than 0.05: a source that
          is not cleaned leaves its sidelobes in the whole image. A gridder with a
          round beam does not see sources beyond the first minimum of the beams:
          they must be subtracted from the data before the imaging
          (``sky_components``). Continuum imaging instead takes
          the top-level ``primary_beam_limit`` (default 0.2) and injects it into
          cycle control so cleaning and PB correction use one cutoff.
        - ``gain`` [CASA ``gain``] : CLEAN loop gain, the fraction of the
          selected peak flux subtracted from the residual image at each
          deconvolution iteration (``0 < gain <= 1``).
        - ``psf_sidelobe_factor`` [CASA ``cyclefactor``] : Multiplier applied to
          the measured peak PSF sidelobe level (``max_psf_sidelobe``) when
          setting how deep one model update cleans (see
          ``threshold_per_cycle``). Larger values trigger the next residual
          update sooner; smaller values clean deeper before each residual
          update. With ``beam_models`` take about 2. Every source has its own
          point spread function there, and a model update that cleans below the
          difference adds false components, which can stay in the model although
          the residual becomes small: with 0.5 they had 10 % of the brightest
          source in a test without noise. The regions of an image
          (``psf_region_size``) leave a smaller difference, but 2 gives a better
          model there as well, and with 726 instead of 100,000 iterations in a
          test with point sources.
        - ``max_iter_per_cycle`` [CASA ``cycleniter``] : Maximum number of
          deconvolution iterations a plane may run in one cycle's model update
          before the next residual update is triggered. ``max_iter_per_cycle =
          -1`` lets the adaptive ``threshold_per_cycle`` govern the depth
          instead; otherwise the count is clamped to never exceed the plane's
          remaining ``max_iter``. The regions of an image (``psf_region_size``)
          share it: none gets more than an equal part of what is left for them,
          but at least 100. With ``refinement_fraction`` up to half of them go
          to the sources that are known. A small limit, as 100 for a field with
          20 sources, takes its gain away: take a larger one or ``-1``.
        - ``min_psf_fraction`` [CASA ``minpsffraction``] : Lower clamp on the PSF
          fraction defined below. Raising it limits how deep a single model
          update cleans. With ``beam_models`` it can be left out, the default is
          0.5: where the sidelobes of the point spread function are low,
          ``psf_sidelobe_factor`` alone lets an update clean below the
          differences between the sources. In tests without noise updates down
          to a quarter of the peak left errors of up to 4e-5 of the brightest
          source in the restored image, with a residual of 1e-7. Take 0.8 if
          only a part of the baselines sees a source, because it is near the
          end of the beams or between the ends of two kinds of antennas: it has
          the point spread function of these baselines alone.
        - ``max_psf_fraction`` [CASA ``maxpsffraction``] : Upper clamp on the
          same PSF fraction; it guarantees a minimum amount of cleaning per
          model update even when the PSF sidelobe level is high.
        - ``refinement_fraction`` : Lower level of a model update for the point
          sources that the sky model has already, as a fraction of the peak
          residual, above 0 and at most 1. A model update first cleans the
          pixels with a component where the residual still looks like a point
          source at the centre of the pixel down to this level. Then it looks
          for new sources down to ``threshold_per_cycle``, in small steps, and
          cleans the point sources that it knows by then after each of them.
          Below that level the sidelobes of the other sources move the peak of a
          faint source, and a component beside it would stay in the model.
          Everything else is cleaned down to ``threshold_per_cycle`` only.
          An update of Taylor terms with ``beam_models`` first moves the components
          around a point source to its pixel. In
          tests without noise on 104 fields with 20 sources at the centres of
          pixels all but one were ready after 13 to 30 cycles. With one level 97
          were not ready after 40. A source between the pixels that is not in
          the list of ``max_point_sources`` needs components at several of them,
          and keeps an error. In four mosaics with such sources and noise the
          largest error was 0.4 to 1 times that with one level, and the rms
          error away from the sources 0.3 to 1.2 times.
          A channel whose fit gets worse goes on without this level, from the
          best sky model that it had (``beam_models``).
          ``None`` cleans everything down to ``threshold_per_cycle``. It can be
          better for sources in neighbouring pixels, for sources wider than the
          clean beam, for a mask as narrow as a source, for thin uv coverage
          (few antennas in a short observation), and for a ``threshold`` below
          three times the noise, because two levels clean noise about 8 times
          faster. A small ``max_iter_per_cycle`` takes the gain away.
          Hogbom deconvolvers of cube imaging only. Default ``None``. With
          ``beam_models`` it is 0.1, if every ``threshold`` is above 0. No CASA
          equivalent.
        - ``max_point_sources`` : Length of the list of point sources in the sky
          model of each channel, for sources between the pixels. On pixels such
          a source needs many components of both signs, and its restored image
          keeps errors of some tenths of a per cent of its flux. So each model
          update first fits the flux and the place of all listed sources
          together to the residual image, the place to Stokes I, and looks for
          new ones: peaks of Stokes I above ``threshold_per_cycle`` that look
          like a point source, and components on the pixels that stand alone.
          The deconvolver then cleans what is left: extended emission, and the
          point sources for which a full list has no place. In four tests with
          40 sources and noise 9 or 10 cycles were enough, with errors at the
          noise, and without the list 20 left errors 12 to 16 times as large.
          Two sources closer than 0.8 widths of the clean beam can stay partly
          on the pixels, with larger errors. Strong sources outside of the
          image belong in ``sky_components``. The image store has the list as
          ``POINT_SOURCE_FLUX`` and ``POINT_SOURCE_RA_DEC``: the flux densities
          of the sky itself, and the places. ``SKY_MODEL`` does not hold these
          sources, the restored images do. A listed flux density is what was
          subtracted from the data. It is 0 in Q, U or V if nothing above the
          level of this plane was there. To measure a source, read the restored
          image at its place, which also has what the residual image has there.
          Needs ``beam_models``, Stokes I, one image time and
          ``output_image_format="zarr"``. 0 for no list. Default 0, with
          ``beam_models`` 100 where a list is possible. Cube imaging only. No
          CASA equivalent.
        - ``max_iter_divergence`` : Divergence test of the model update.
          Number of consecutive deconvolution iterations the RMS of
          a plane's residual, taken over the clean mask, may be above
          ``(1 + gain / 10)`` times the lowest RMS it has reached in the model
          update before that model update is stopped as diverged. For Hogbom
          a peak above ``(1 + gain)`` times the peak at the start of the
          model update stops it at once. Asp, whose least-squares components
          can raise the peak of a healthy residual, has no peak limit and
          allows ``(1 + gain)`` times the lowest RMS instead. An infinite peak
          always stops the model update. The next residual update then
          recomputes the true residual, the stop test is made on it, and the
          cycles go on (see ``max_cycles_divergence``). In an image with regions
          (``psf_region_size``) the test is made for each of them, a region that
          diverges keeps only the components up to its lowest RMS, and the
          others are cleaned as before. Default 1, the first such iteration, and
          10 with ``beam_models``: in the small mask around one strong source
          between pixels the RMS can rise in the first iteration although the
          clean converges. With 10 a model update can spend more iterations on
          the sidelobes of sources that the clean mask misses; a smaller value,
          2 or 3, stops it earlier. ``-1`` disables the two limits.
        - ``max_cycles_divergence`` : Divergence stop of the cycle control. A
          plane whose last ``max_cycles_divergence`` model updates all ended
          diverged (see ``max_iter_divergence``) gets no more iterations and
          is stopped with imaging stop code 5 by the stop test after the next
          residual update (unless a stop that takes precedence applies there:
          an empty mask, ``max_iter`` spent, the threshold or the entropy
          stop, codes 7, 1, 2 and 10), while the other planes of its channel
          carry on. In an image with regions (``psf_region_size``) one region can
          diverge while the others are cleaned: there a model update counts only
          if the largest residual of the plane, inside its clean mask, did not
          get smaller. Default ``-1``, off.
        - ``entropy_stop`` : If ``True``, a plane stops once the entropy of
          its residual has passed its maximum. The entropy (Homan, Roth and
          Pushkarev 2024, AJ 167, 11) measures how much the residual looks
          like noise everywhere. It rises while the clean removes emission
          and falls once the clean fits noise. It is worked out after every
          residual update, and the plane stops when it is lower than in an
          earlier cycle. The fall is noticed one model update after the
          maximum and the model of that model update is kept, so a small
          ``max_iter_per_cycle`` makes the stop sharper. Default ``False``.
          No CASA equivalent.
        - ``entropy_max_snr`` : The entropy of a plane is followed once the
          peak of its residual inside the clean mask is at most this many
          times the RMS of the residual. Above it the residual is dominated
          by the pattern of the point spread function. Default 6.
        - ``entropy_spatial_bins`` : Number of spatial bins along each of the
          two image axes used for the entropy. Default 7.
        - ``entropy_flux_bins`` : Number of flux bins per unit of RMS used for
          the entropy. Default 10.
        - ``record_iteration_history`` : If ``True``, every model update
          records, for every plane and every component it subtracts, the
          signed peak of the residual inside the clean mask before the
          component (the peak the threshold test sees; for MT-MFS that of
          Taylor term zero, and for a residual-shaped component of Asp with
          ``asp_residual_component_positive_only`` the largest
          positive residual), the RMS of that residual inside the clean mask
          after it, the model flux after it, and the component: its pixel
          along ``l`` and ``m``, its scale in pixels (0 for a point, -1 for an
          Asp residual-shaped component) and its flux, to follow the
          deconvolution in detail. The returned convergence record holds them
          as ``iteration_peak_residual``, ``iteration_residual_rms``,
          ``iteration_model_flux``, ``iteration_component_l``,
          ``iteration_component_m``, ``iteration_component_scale`` and
          ``iteration_component_flux``: per plane one array per cycle, with one
          value per component of that cycle's model update (empty for a cycle
          without one), so the record grows by seven float64 values per
          component. Asp counts in ``iter_done`` the iteration that ends a
          model update on one of its tests, which subtracts nothing. A
          debugging and tuning tool for every deconvolver: the images are the
          same to the bit with and without it, and the RMS comes from the sum
          of squares the peak search makes anyway, so it costs no extra pass
          over the image per component. Default ``False``. No CASA equivalent.
        - ``psf_region_size`` : For a mosaic, and for continuum imaging with
          ``beam_models``, in rad. Each source of such an image has its own point
          spread function (PSF): other pointings see each source of a mosaic, and
          the beam of each channel gives the channels other weights at each place.
          The image is divided into squares with at most this side, rounded to
          pixels, and the PSF of a square is the image of a point source in
          it. A model update cleans the squares one after the other, down to one
          ``threshold_per_cycle`` with the largest sidelobe of all these PSFs.
          Smaller squares need fewer cycles for extended emission, but more
          time for the PSFs. A PSF is three squares wide, so that all take
          about the memory of nine image planes. If the whole PSFs, twice as
          long as the image, have at most 2**23 pixels (32 MB) in a channel,
          they are not cut. In a continuum image
          a region has a PSF for each order. Only one region is kept in
          memory at a time. Without this key it is half the width
          (FWHM) of the beam at the highest frequency of the image, and none for
          ``continuum_wide_field_setup``. ``None``: one PSF for the whole
          image, which ``clean_box`` and ``record_iteration_history`` need. For
          a continuum image it is that of a source at the centre. In tests with
          20 sources without noise this left up to 4e-5 of the brightest source
          in the residual after 16 cycles, and false components in the model.
          With the squares it was less than 2e-7. This needs low sidelobes
          beyond three squares, where the PSFs of the squares of a larger image
          end: with few channels and integrations a warning tells that they are
          high. No CASA equivalent.
        - ``exact_psf_subtraction`` : If ``True``, a Hogbom model update
          subtracts the PSF of every component it finds from the whole residual
          image, with a PSF of twice the image size made once per channel from
          the same imaging weights, cell size and gridding kernel. With
          ``False`` it subtracts the image-sized PSF, which reaches about
          ``n/2`` pixels either side of the component along each axis
          (``n`` the image size in pixels), so farther pixels keep the
          sidelobes of the flux cleaned until the next residual update. The
          beam fit, ``max_psf_sidelobe`` and the PSF written use the
          image-sized PSF either way. Costs a second PSF per channel (four
          times the pixels, kept through the channel's cycles) and a
          subtraction over the whole image at every iteration. Hogbom
          deconvolvers of cube imaging only: ``deconvolver="asp"``, continuum
          imaging and a mosaic raise ``ValueError``. Default ``False``. No CASA
          equivalent.
        - ``asp_stop_after_hogbom_run`` : If ``True``, an Asp model update ends
          after each of its Hogbom runs (51 or 510 point components) unless
          the RMS of the residual has fallen, by less than a factor 1.5, since
          the model update started, as in CASA and LibRA. Their residual drifts
          from the true one during a model update; the Asp residual of
          AstroVIPER is the exact one, so with ``False`` the model update goes
          on to its ``threshold_per_cycle``, its iteration limit or the
          divergence test, which takes fewer imaging cycles. Asp only.
          Default ``False``.
        - ``asp_residual_components`` : If ``True``, each Asp model update
          starts with components shaped by the residual (Ma, Zhang & Zhang
          2026, A&A 713, A164) down to ``threshold_per_cycle``, and the Asp
          iterations go on from there. They remove the ring residuals Asp
          leaves on resolved emission in far fewer iterations, and take no
          residual below ``threshold_per_cycle``. Further keys
          (``asp_residual_component_*``) are described in
          :func:`~astroviper.processing_functions.imaging.model_update.deconvolve.asp_clean`.
          Take ``False`` for point sources in a mask of a few pixels: these
          components spread a point over the mask, and some of its sidelobes
          stay. In a test their largest residual was 3e-3 of the brightest
          source, and 1e-6 with ``False``.
          Asp only. Default ``True``. No CASA equivalent.
        - ``asp_residual_component_positive_only`` : If ``True``, the components
          shaped by the residual are only for positive residual. With ``None``
          this is so for Stokes I, and the other planes get both signs: a plane
          that can be negative gets a false flux on the scales that no baseline
          measures if these wide components have only one sign. Asp only.
          Default ``True``, with ``beam_models`` ``None``. No CASA equivalent.
        - ``asp_min_mask_coverage`` : The least share of the flux of a wide
          component that must lie on the clean mask, at least 0 and below 1.
          With 0.995 no component is wider than about a third of the mask, and a
          part of the broad emission stays in the residual. A low value lets
          components put flux beside the mask. Asp only. Default 0.995, with
          ``beam_models`` 0.7. No CASA equivalent.
        - ``asp_scale_significance`` : If ``True``, Asp measures the noise of
          the residual smoothed with each of its initial scales and, once the
          peak is below ``threshold_per_cycle``, goes on cleaning the most
          significant smoothed residual while it is as significant as the
          threshold is at the smallest scale. The noise is measured on the
          pixels outside the clean mask, without the outermost row and column
          of the image, sampling one in every ``max(1, npix // 400000)`` of
          the ``npix`` pixels of the image (one in 2 at 1024 x 1024, one in 10
          at 2048 x 2048). With fewer than 100 sampled pixels (a clean mask
          that covers the image, for example), or a noise of 0 there (a
          residual that is mostly 0 outside the mask), nothing is cleaned
          below ``threshold_per_cycle``. In the model updates that go down to
          ``threshold``, the noise of a scale is at most the one that follows
          from the noise of the residual and the point spread function, because
          the negative bowl around broad emission makes the measured one too
          large. A scale that is too wide for the shortest baselines is not
          used. Every component must lower the chi squared of the visibilities:
          one of the fit that would raise it, or hardly lower it, is replaced by
          one with the width of the tested scale and the amplitude that lowers
          the chi squared most. Asp only. Default ``True``. No CASA equivalent.

        A plane whose model updates do no iteration any more (two in a row)
        is stopped with the no progress stop code at the next stop test, so
        an all-zero plane cannot keep its channel cycling. With a
        ``polarization_threshold_fraction`` above 0, model updates that subtract
        nothing from a plane count instead, but not while it waits: its peak is
        not above its ``threshold_per_cycle``, and a brighter polarization plane
        is still cleaned or the fraction can still get smaller. With
        ``beam_models`` those that leave the sky model of a plane as it was
        count, too, for example with components smaller than the rounding of its
        pixels. The polarization planes of a time and channel that still go on
        are all stopped at once, before another model update, when none of them
        has a peak above its ``threshold_per_cycle`` with the lowest fraction,
        0.1 or a smaller one that is given.

        Derived per plane before each model update (not set by the caller):
        ``psf_fraction = clamp(max_psf_sidelobe * psf_sidelobe_factor,
        min_psf_fraction, max_psf_fraction)`` is the fraction of the current
        peak residual down to which one model update cleans, and
        ``threshold_per_cycle = max(psf_fraction * peak_residual, threshold)``,
        raised where ``polarization_threshold_fraction`` asks for more, is the
        stopping threshold of that model update, where
        ``peak_residual`` is the plane's peak residual inside the clean mask
        after the residual update of the same cycle (the peak of the stop
        test); ``refinement_threshold_per_cycle`` is the same level with
        ``refinement_fraction`` in place of ``psf_fraction``, if this is lower;
        and
        ``max_iter_per_cycle_updated = min(max_iter_per_cycle,
        max_iter_remaining)`` is the iteration limit of that model update (0
        for a plane the entropy or divergence stop has ended), where
        ``max_iter_remaining`` is what is left of ``max_iter``.
    gridder : str
        Registry name of the gridder (a key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
        ``"anti_alias"`` (the default) only while ``|w| (1 - n)``, the phase
        error in turns, is small over the image (``w`` in wavelengths,
        ``n = sqrt(1 - l**2 - m**2)``), ``"w_projection"`` otherwise, and
        ``"direct_fourier_transform"`` as the exact reference for small images.
        ``"anti_alias"`` is convolutional gridding with the anti-aliasing kernel
        of ``gridding_kernel_params`` (by default the ``least_misfit`` kernel of
        support 9, oversampling 300 and linear lookup), without a w term.
        ``"w_projection"`` convolves with that kernel along ``w`` too, onto
        layers of constant ``w``, and agrees with ``"direct_fourier_transform"``
        to the error of the kernel: about 1e-5 of a source with the default
        kernel, 5e-7 with an ``exponential_semicircle`` of support 13 and
        oversampling 10000 (both at ``fft_padding`` 1.2), but 1e-2 with CASA's
        kernel, also at the phase centre. Every sample is gridded onto as many
        layers as the support of the kernel. There is one FFT of the padded image
        for each layer, image plane and measurement set, so a continuum image of
        16 spectral windows takes 16 times the FFTs of one. The layers are about
        ``max(fft_padding, 1.2) (w_max - w_min) max(1 - n)`` plus the support of
        the kernel. ``"direct_fourier_transform"`` replaces the gridding and the FFTs
        by the exact direct Fourier transform over the unpadded image: with the
        phase ``2 pi (u l + v m + w (n - 1))``, the model visibilities are
        ``sum M exp(+i phase) / n`` over the model pixels and the image is
        ``n sum W V exp(-i phase) / sum W`` over the samples, so that a source of
        flux density ``S`` has the value ``n S``. It uses no kernel and no
        ``fft_padding``. Its cost is proportional to the samples times the image
        pixels (30 to 40 s per residual update of 451,500 samples, four
        correlations and 160 x 160 pixels on one core), so give it several
        ``processing_function_threads``; its results do not depend on their
        number. Its ``VISIBILITY_NORMALIZATION`` and ``UV_SAMPLING_NORMALIZATION``
        hold the sum of the imaging weights, those of the other gridders that sum
        times the kernel's stencil sums.
        Two more gridders need ``beam_models``. ``"aw_projection"`` gives each
        visibility the beam of its two antennas while it grids it, with the ``w``
        term, and ``"a_projection"`` does it without the ``w`` term, for short
        baselines. They image the data of many pointings together: the beam is the
        weight of a pointing in the image, and the weight matrix takes it out again.
        With their default, a round beam, the image ends at the first minimum of the
        beams. A strong source beyond it cannot be cleaned, and its pattern stays in
        the image: give it in ``sky_components``, or image a single field with
        ``"w_projection"`` and a low ``primary_beam_limit``. Their normalization is
        the sum of the imaging weights.
    deconvolver : str
        Deconvolution algorithm for the model update. One of ``"hogbom"`` (C++, threaded across planes), ``"hogbom_many_threads"``
        (C++, threaded across *and* within planes -- faster when there are
        few planes, e.g. single-channel imaging) or ``"asp"``. The regions of a
        mosaic (``psf_region_size``) are cleaned one plane after the other, where
        ``"hogbom"`` has one thread only.
    instrument_polarization_basis : str
        Correlation (instrument) polarization basis the gridding is performed in:
        ``"linear"`` or ``"circular"``. The residual update grids and degrids the
        correlations of this basis and the model update deconvolves in the
        Stokes basis, in which the image is written. The Stokes planes requested
        in ``image_params["polarization_coords"]`` fix the correlations that are
        loaded and gridded: the two parallel hands give ``I, Q`` (linear) or
        ``I, V`` (circular), all four correlations give ``I, Q, U, V``. A sample
        is used only if none of its loaded correlations is flagged.
    scan_intents : list[str] or None
        The scan intents to image. ``None`` images every scan intent (a
        Measurement Set v2 from CASA often lacks the default
        ``"OBSERVE_TARGET#ON_SOURCE"``). The target scans of the VLA have
        ``"OBSERVE_TARGET#UNSPECIFIED"``.
    field_name : str
        Reserved field-selection argument, retained for future support. It does
        not currently filter fields; prepare a single-field input Processing Set.
    image_data_variables_keep : list of str, optional
        Logical image-variable keys to retain on disk (e.g. ``"sky_residual"``,
        ``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``, ``"mask"``).
        The distributed cube writer does not publish UV grids; standalone
        processing functions may retain their working grids in memory. If the sky
        model can have a list of point sources (``max_point_sources``), the
        distributed applications add ``"point_source_flux"`` and
        ``"point_source_ra_dec"``: the pixels of the model do not hold them.
    compressor : numcodecs compressor
        Compressor applied to each chunk of the on-disk image.
    processing_set_data_group_name : str
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
    single_precision_image : bool
        If ``True`` the image-domain arrays (gridded uv grids and sky/PSF/model
        images) are single precision (``complex64`` / ``float32``) and the model
        update runs in single precision. If ``False`` they are double precision.
        The visibilities that a gridder predicts always have double precision.
    thread_info : dict, optional
        Thread information as returned by
        :func:`~astroviper.utils.data_partitioning.get_thread_info`. Queried
        automatically when ``None``.
    n_mapping_parallelism : dict, optional
        Mapping parallelism of the distributed graph, as ``{parallel_axis:
        n_chunks}``: the named axis is split into ``n_chunks`` chunks, with one
        node task mapped over each chunk. Cube imaging always maps over
        ``frequency``, so the only allowed key is ``"frequency"`` (e.g.
        ``{"frequency": 500}``). An entry value of ``None``, or omitting the
        parameter entirely (default), auto-determines the chunk count from the
        image size, memory constraints, and available parallelism.
    image_chunking : dict, optional
        On-disk (Zarr) chunk shape of the written image, as ``{dimension_name:
        chunk_size}`` with keys that appear in the image coordinates (e.g.
        ``{"l": 1024, "m": 1024}`` to chunk the sky plane, or ``{"frequency":
        1}`` to write and free every finished channel of a multi-channel node
        task as soon as it is imaged). A dimension not listed keeps its
        default: the node task's chunk on ``frequency`` and the full extent of
        every other dimension. A chunk size may not exceed the node task's
        extent on that dimension, and on ``frequency`` must divide the per-task
        chunk so no on-disk chunk straddles two node tasks. The node task
        writes each on-disk frequency chunk as soon as its channels are
        imaged, holding at most one chunk in memory. With ``image_sharding``
        the values are the *inner* chunk shape of the sharded arrays. Not
        applicable to ``output_image_format="fits"``. ``None`` (default)
        writes one chunk per node task and variable.
    processing_function_threads : int, optional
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
    overwrite : bool
        Whether to overwrite existing image. Default is False.
    memory_mode : str
        The memory mode to use. Default is "in_memory".
        The image data partition is always kept in memory until the final image is written to disk. The memory mode determines how the processing set (PS) partition is handled during imaging.
        Options are:
        - "in_memory": The PS partition is kept entirely in memory.
        - "in_place": Only a single MSv4 of the PS partition is kept in memory. Imaging weights and the model are written to the original on-disk PS and removed after imaging, unless `write_visibility_model_to_ps` or `write_imaging_weights_to_ps` is `True`. In this mode, the visibility data is read in each cycle (higher I/O).
        - "cache": Only a single MSv4 of the PS partition is kept in memory. In each cycle, the cache is queried to check whether the relevant partition of the PS is present. If not, the required partition is read from the original PS and written to the cache. The visibility model and imaging weights are always written to the cache. After imaging, the cache is cleared if `clear_cache` is `True`. In this mode, the visibility data is read in each cycle, but the cache is always checked first. Therefore, if there is a data scatter stage in a workflow, the PS partition will only be read from the cache. This could provide better performance than `"in_place"` if the cache resides on fast local storage.
    cache_directory : str, optional
        The directory to use for caching. Default is None.
    write_visibility_model_to_ps : bool
        Whether to write the visibility model to the processing set. Default is False.
    write_imaging_weights_to_ps : bool
        Whether to write the imaging weights to the processing set. Default is False.
    clear_cache : bool
        Whether to clear the cache after imaging. Default is True.
    vizualize_graph : bool
        Whether to vizualize the graph. Default is False.
    fft_backend : str
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    restore : bool
        If ``True`` produce a restored image after deconvolution: the model
        convolved with the clean beam (the Gaussian fit to the PSF) plus the
        residual, written to the ``sky_restored`` (``SKY_RESTORED``) variable.
    restoration_output : {"apparent", "primary_beam_corrected", "both"}, optional
        Restored products to compute: ``"apparent"``, ``"primary_beam_corrected"``,
        or ``"both"``. Cube outputs are ``SKY_RESTORED`` and
        ``SKY_RESTORED_PRIMARY_BEAM_CORRECTED``; continuum outputs are
        ``SKY_RESTORED_FLAT_NOISE`` and ``SKY_RESTORED_FLAT_SKY``.
        Cube corrects the model and residual by the channel power primary beam
        before convolution. MFS divides their Taylor polynomials; MVC divides
        by its common power primary beam. Corrected pixels below
        ``primary_beam_limit`` are blanked with NaN. Imaging workflows use this
        selector only when ``restore=True``.
    restoring_beam : list of float or None, optional
        ``None`` restores each plane with its own PSF fit [CASA ``tclean``
        ``restoringbeam=''``]. ``[major, minor, pa]`` (FWHM and position angle
        in radians, as ``BEAM_FIT_PARAMS``; ``major >= minor > 0``,
        ``|pa| <= pi``) restores every plane to that beam as ``tclean`` does
        since CASA 5.6 (CAS-12148): the model is convolved with the unit-peak
        target beam, and the residual with the Gaussian that takes the plane's
        PSF beam to the target, times the ratio of the beam areas, so it is in
        Jy per target beam. ``SKY_RESIDUAL`` is unchanged. A plane whose PSF
        beam the target does not contain, or that has no PSF fit, keeps its
        residual unconvolved and unscaled, as ``tclean`` does, and is named in a
        warning. The continuum imager refuses a target that does not contain its
        PSF beam, and any target when its PSF fit failed, right after that fit
        in its first imaging cycle: the residual update has run, but no model
        update. With primary-beam correction a restore cutoff below 1e-3 is
        refused (``primary_beam_limit``; in cube imaging that of
        ``cycle_control_params``, where 0 restores at 0.2): in the transform to
        the target, the float32 rounding of the residual divided by the primary
        beam, large near its nulls, would spread over the corrected image. The
        beam is recorded as ``BEAM_FIT_PARAMS_SKY_RESTORED``. For
        ``tclean``'s ``restoringbeam='common'``, see
        :func:`~astroviper.processing_functions.image_analysis.common_beam.common_beam`.
    psf_fitting_method : str, optional
        Beam-fit algorithm for the PSF: ``"astroviper"`` (default) or
        ``"casa"``, the C++ port of CASA's ``StokesImageUtil::FitGaussianPSF``
        (the fit behind ``tclean``'s restoring beam).
    gridding_kernel_params : dict, optional
        The gridding convolution kernel the gridder and degridder use:
        ``type`` (``"prolate_spheroidal_casa"``, Schwab's rational
        approximation of the ``m = 6``, ``alpha = 1`` function with its
        analytic correction, the kernel CASA uses; ``"prolate_spheroidal"``,
        the generalised prolate spheroidal function of Schwab 1984 with its
        bandwidth and weight exponent chosen for the image region the
        ``fft_padding`` keeps; ``"exponential_semicircle"``, the modified
        exponential of a semicircle of Barnett et al. 2019 and Arras et al.
        2021 shaped for that region; or
        ``"least_misfit"``, the table that minimises the map error over that
        region for the lookup used, after Ye et al. 2020), ``support`` (the
        odd number of grid points the kernel spans along one axis; 7 for the
        ``prolate_spheroidal_casa`` kernel, any odd number from 3 for the others),
        ``oversampling`` (samples of the kernel table per uv cell) and
        ``interpolation`` (how the gridders read the table at a stencil
        point: ``"nearest"`` takes the nearest sample, so the lookup error,
        and with it the floor the imaging cycle converges to, falls as 1 over
        the oversampling; ``"linear"`` interpolates the two neighbouring
        samples and the error falls as 1 over its square). Missing keys take
        the defaults ``{"type": "least_misfit", "support": 9,
        "oversampling": 300, "interpolation": "linear"}``, the kernel RADPS
        Memo 13a selects for kernel errors of at most 0.1 sigma at a dynamic
        range of 1e4 (its table for ``fft_padding`` 1.2 ships with the
        package, other paddings solve it at run time); ``None`` is all
        defaults. With the type ``"prolate_spheroidal_casa"`` missing keys
        take CASA's values instead, so that type alone is CASA's kernel and
        sampling, ``{"type": "prolate_spheroidal_casa", "support": 7,
        "oversampling": 100, "interpolation": "nearest"}``, with Schwab's
        analytic correction. A ``prolate_spheroidal``,
        ``exponential_semicircle`` or ``least_misfit`` kernel whose image
        plane correction falls below 1e-6 of its centre value at the edge of
        the image kept (a support too large for the ``fft_padding``, e.g. 17
        at 1.05) is refused. ``"w_projection"`` divides by the corrections of
        three axes and refuses narrower kernels, e.g. a support of 13 at 1.05.
        The kernel of the
        former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,
        not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``
        uses no kernel: ``gridding_kernel_params`` must then be ``None``.
        For ``"aw_projection"`` and ``"a_projection"`` this is the kernel of the point
        spread function only. They have other keys for the images of the sky.
        ``mueller_selection`` is the beam that they give to the data: ``None``
        (default) for one round beam for all antennas and correlations, or a list of
        elements of the Mueller matrix, 0 to 15, for the Jones matrices of the beam
        models. The round beam is the right choice for most images: the weight matrix
        and the prediction of the sky model have the Jones matrices in any case, so
        the sky is the same. With Jones matrices in the gridder an image of the VLASS
        takes 5 to 7 times as long, and their table needs up to 0.07 GB for each
        channel and pair of beam models. Where the image reaches the end of beams that
        turn on the sky, they need a ``min_psf_fraction`` of 0.33 or more (the default
        with beam models is 0.5). Dishes of two sizes need them if a
        ``primary_beam_limit`` below 0.05 lets in sources near the first null of the
        large dishes: with the round beam the cycles stop there, with a few 1e-3 of the
        brightest source left. All 16 elements always work. A part of them needs
        circular receptors, the elements 0, 5, 10 and 15 (0 and 15 for two
        correlations), and with an element ``(ab, cd)`` also ``(ba, dc)``.
        ``n_w_layers``, for ``"aw_projection"`` only, is the number of w layers. It
        changes the time and the memory, not the result, and ``None`` (default)
        chooses it from the data.
    primary_beam_params : dict, optional
        The primary beam of the imager, the power pattern that gives the clean
        mask and the primary beam correction. ``None`` is the textbook obscured
        Airy disk of the antennas of the data, without a cut: their dish and
        blockage diameters are looked up with
        :func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_diameters`.
        ``effective_dish_diameter`` and ``blockage_diameter`` (metres) replace
        these diameters, and ``max_rad_1GHz`` (radians at 1 GHz, scaled as
        1 / frequency) is a cut, beyond which the beam is zero.
        ``telescope`` selects a beam by name and not from the antennas:
        ``"alma"``, ``"aca"``, ``"ngvla"`` or ``"vla_nvss"``, the Airy disk of
        :func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_model`,
        of which the diameters and the cut can be replaced;
        or ``"vla"``, the EVLA beam polynomial of CASA's ``PBMath1DEVLA``,
        with the coefficients CASA picks for each channel (of its two 10052 MHz
        rows, the first), at the exact radius and zero beyond 58 arcmin at
        1 GHz, past the 5 percent power level its polynomials were fitted to; it
        refuses the diameters.
        ``beam_model``, alone, is an analytic dict
        or a beam-polynomial dataset as ``simulate_processing_set`` takes it in
        ``beam_models`` (``"vla"`` is
        ``read_beam_polynomial_coefficients("EVLA_")``). The beam is the square
        of the voltage pattern the simulator applies for the model, computed by
        the same function
        (:func:`~astroviper.processing_functions.antenna_beams.symmetric_beams.symmetric_beam_response`);
        an Airy disk (``func="airy"``) the imager interpolates from a radial
        table, within 1e-9 of it.
        The CASA variants, to compare with the ``.pb`` of ``tclean``, are such
        models: ``airy_disk_model(telescope, func="casa_airy")`` and
        ``read_beam_polynomial_coefficients("EVLA_", n_sample=10000)``.
        Aperture (Zernike) models are not supported: they are not azimuthally
        symmetric and turn on the sky with the parallactic angle. Cube imaging
        takes them as ``beam_models``.
    clean_mask : str or None, optional
        Two-dimensional CLEAN mask of shape ``image_params["image_size"]``:
        the path of a NumPy ``.npy`` file for the distributed applications and
        the bool plane loaded from it
        (:func:`~astroviper.distributed_applications.imaging.driver_steps.load_clean_mask`, finite values
        greater than 0.5) for the layers below. It selects the pixels of every
        residual plane that the model update cleans: in cube imaging in place
        of the primary-beam mask of ``primary_beam_limit``, in continuum
        imaging within it. With ``beam_models`` its pixels where
        ``PRIMARY_BEAM`` is below 0.005 are not cleaned, and a warning tells their
        number. Asp measures the noise of its significance test
        (``asp_scale_significance``) outside the pixels it cleans. Without
        ``auto_mask_params``, ``None`` keeps the primary-beam mask.
    auto_mask_params : dict or None, optional
        Automatic CLEAN mask (CASA ``usemask='auto-multithresh'``, Kepley et
        al. 2020, PASP 132, 024505). ``None`` makes no automatic mask; a dict,
        empty for the defaults, updates the mask of every plane from its
        residual after every residual update, before the stop test. It is
        refused together with ``clean_mask``. A mask never loses pixels and
        holds none outside ``primary_beam_limit``; a plane with an empty mask
        stops with stop code 7. With a ``polarization_threshold_fraction`` above
        0 a polarization plane without a sky model gets a new mask after every
        residual update, also when it had none: the beams bring emission of the
        brighter planes into its residual, which goes when they are cleaned.
        A plane whose last two model updates did no
        iteration gets stop code 4 when its mask grows onto pixels above the
        threshold, and is cleaned again only if another plane keeps the imaging
        cycles going. Continuum imaging makes the mask from Taylor term zero
        and applies it to every term. With ``beam_models`` it makes a mask of
        each term in Q, U and V, whose mean over the band can be 0, and takes
        them together. In I a source whose mean over the band is 0 is never in
        the mask: give a ``clean_mask`` for it.
        *Differs from CASA*: the clean beam and
        the largest PSF sidelobe are those of each plane, not of the whole
        cube; a plane stops updating on its own, from its own
        ``threshold_per_cycle``, not with its channel or the peak of the cube;
        ``max_iter = 0`` makes a mask, ``niter=0`` none; and the mask written
        includes the update after the last model update.
        Keys, with the default and the CASA name in brackets:

        - ``sidelobe_threshold`` (3.0) [``sidelobethreshold``] : The mask starts
          from the pixels above this times the largest PSF sidelobe times the
          peak residual (the sidelobe level) or, when larger,
          ``noise_threshold`` times the noise. This is the sidelobe of the PSF of
          the image, also with regions (``psf_region_size``). ``None``
          is the default of the applications with ``beam_models``, and
          possible only there. The sidelobe level is then 2 times the largest
          sidelobe times the peak, because a model update does not look for new
          sources deeper (``psf_sidelobe_factor``), but at most
          exp(-2 ``min_beam_fraction``) of the peak: pruning never removes the
          strongest unresolved source. The peak is then that of the signs which
          the mask takes. In I it is the largest positive value, so the negative
          bowl that missing short baselines leave around extended emission keeps
          nothing out of the mask. A snapshot of an array can have sidelobes of
          0.25 and more, for which 3.0 leaves out all unresolved sources.
        - ``noise_threshold`` (5.0) [``noisethreshold``] : The noise is
          1.4826 times the median absolute deviation; every threshold is
          relative to the median of the noise sample. A large image has more
          peaks of the noise: in 600,000 beams about 150 are above 4.0 times
          the noise and 3 above 5.0. Use 5.0 or more for a mosaic.
        - ``low_noise_threshold`` (1.5) [``lownoisethreshold``] : The mask grows
          through the pixels above this times the noise or, when larger, the
          sidelobe level.
        - ``negative_threshold`` (0.0) [``negativethreshold``] : Above 0, the
          mask takes the pixels below minus this times the noise or, when
          lower, minus the sidelobe level, and smooths them. With ``None``, the
          default of the applications with ``beam_models``, it takes none
          in I. In Q, U and V, whose sources have both signs, it treats the
          negative features as the positive ones: the same thresholds, pruning,
          smoothing and growth.
        - ``smooth_factor`` (1.0) [``smoothfactor``] : Every part of the mask is
          smoothed with the clean beam scaled by this.
        - ``min_beam_fraction`` (0.3) [``minbeamfrac``] : Positive regions
          smaller than this fraction of the clean beam area are removed before
          smoothing; 0 keeps them. An unresolved source is removed whatever its
          signal to noise when a ``sidelobe_threshold`` times the largest PSF
          sidelobe is above exp(-``min_beam_fraction``), and a warning is logged.
        - ``cut_threshold`` (0.01) [``cutthreshold``] : A smoothed mask is cut
          at this fraction of its peak, in (0, 1).
        - ``grow_iterations`` (75) [``growiterations``] : Largest number of
          binary dilation steps in one update, before smoothing; 0 does not
          grow it.
        - ``grow_prune`` (``True``) [``dogrowprune``] : Remove small regions
          from the grown mask too.
        - ``min_percent_change`` (-1.0) [``minpercentchange``] : At or above 0,
          a plane whose threshold is set by the noise stops updating its mask
          once the ``threshold_per_cycle`` of its model update is the absolute
          ``threshold`` and the mask then did not change or changed by less
          than this percentage. Whatever the value, such a plane stops updating
          when its mask is empty.
        - ``fast_noise`` (``True``) [``fastnoise``] : Measure the noise on every
          pixel inside ``primary_beam_limit``. ``False`` measures it outside the
          mask or, without a mask, on the pixels Chauvenet's criterion leaves.
    io_engine : {"chunk", "xradio"}
        I/O engine of the node tasks. ``"chunk"`` reads and writes Zarr chunk
        blobs (and FITS data blocks) directly by byte offset
        (:mod:`astroviper.utils.io.chunk_io`); ``"xradio"`` reads with XRADIO's
        loaders and xarray and writes with zarr-python. A Measurement Set v2
        and CASA or FITS images are read through XRADIO by both. Default
        ``"chunk"``.
    compute_backend : str
        Engine used to execute the map/reduce graph. ``"dask"`` (default) builds
        a ``dask.delayed`` graph with
        :func:`graphviper.graph_tools.generate_dask_workflow` and runs
        ``dask.compute``. ``"mpi"`` instead executes the same graph with
        :func:`graphviper.graph_tools.processes_with_mpi` on an
        ``mpi4py.futures`` manager-worker pool; the program must then be launched
        in the static model (``... python -m mpi4py.futures <script>``), where the
        rank running this function is the manager and the other ranks are the
        worker pool. The Dask client is unused in MPI mode.
    mpi_cluster_setup : dict, optional
        Options forwarded to :func:`graphviper.graph_tools.processes_with_mpi`
        when ``compute_backend="mpi"`` (e.g. ``max_workers``, ``chunksize``,
        ``reduce_in_pool``, ``progress_every``). Ignored for the Dask backend.
    reduce_mode : str
        Reduction topology passed to :func:`graphviper.graph_tools.reduce`:
        ``"tree"`` (binary, default), ``"single_node"`` (all chunks to one reduce
        node), or ``"tree_n"`` (combine ``reduce_n_batch`` chunks per reduce node
        per layer). Honoured by both backends.
    reduce_n_batch : int
        Fan-in per reduce node when ``reduce_mode="tree_n"`` (must be ``>= 2``).
        Ignored for the other modes.
    image_sharding : dict, optional
        If set (requires ``io_engine="chunk"``), write the output image as Zarr v3
        **sharded** arrays with shard shape ``{dimension_name: shard_size}``,
        e.g. ``{"frequency": 200}`` packs 200 channels into each shard file and
        ``{"frequency": 32, "l": 2048, "m": 2048}`` also tiles the sky plane.
        A shard must be a multiple of the on-disk chunk on its dimension
        (``image_chunking``); a shard larger than the axis is clipped to it,
        and a dimension not listed gets one shard per node task chunk on
        ``frequency`` and the full axis elsewhere. Shards may span several node
        tasks: they write into shared, pre-created shard files at disjoint
        offsets (the TACC "single parallel file" pattern), cutting the output
        file count and greatly relieving the parallel-filesystem metadata
        server. ``None`` (default) keeps one file per written chunk.
    output_image_format : str
        On-disk format of the output image: ``"zarr"`` (default) or ``"fits"``
        (requires ``io_engine="chunk"``; incompatible with
        ``image_sharding``). With ``"fits"`` the driver pre-creates one
        XRADIO-conformant FITS file per kept image variable
        (``<image_store>/<VARIABLE>.fits``, readable with
        :func:`xradio.image.open_image`) with a sparse full-cube data area, and
        each node task ``pwrite``\\ s its frequency chunk -- a contiguous byte
        range, since frequency is the slowest-varying FITS axis -- directly
        into the shared files (no locking, no file creation). Kept
        beam-fit-params variables become CASA-style multi-beam ``BEAMS`` table
        extensions, whose rows of planes without a fit hold the beam ``tclean``
        gives them, except that a ``restoring_beam`` is the header beam
        (``BMAJ``, ``BMIN``, ``BPA``) of the restored images; without one the
        primary beam corrected image has no beam.
        uv-domain / complex variables cannot be written to FITS.
    task_time_kill_switch_seconds : float, optional
        Watchdog: if a node task's total wall time exceeds this many seconds, it
        writes an error log with that task's full timing breakdown and then raises,
        aborting the whole distributed computation. Use to fail fast (and capture
        the offending task) when a node hits a pathological I/O / compute stall
        instead of hanging the run. ``None`` (default) disables the watchdog.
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
    msv2_open_options : dict, optional
        Options of XRADIO's ``xradio_msv2`` engine for a Measurement Set v2
        ``ps_store`` (ignored for a processing set); they override the
        driver's defaults: ``with_pointing=False`` (``True`` with ``beam_models``
        and ``pointing="pointing_table"``, which refuse ``False``: other imaging
        does not read the pointing) and ``partition_cache="read"`` unless the environment
        variable ``XRADIO_MSV2_PARTITION_CACHE`` is set (partitions stored in
        the Measurement Set by an earlier open are used, but none are stored:
        the run never writes into its input). A ``partition_cache`` mode that
        stores partitions (``"auto"`` or ``"rebuild"``), given here or in that
        environment variable, writes them into the Measurement Set (an
        ``XRADIO_PARTITIONS`` sub-table). Other engine options include
        ``partition_scheme`` (default ``[]``, as the converter's, so the MSv4s
        are those of a default conversion) and ``skip_columns``.
        ``array_backend`` and ``scan_intents`` are set by the driver and
        refused here (``ValueError``; pass the ``scan_intents`` parameter).
        ``None`` (default): the defaults.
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
        The report of a finished run can also be made later, from the dict
        it returns, with
        :func:`~astroviper.distributed_applications.imaging.image_cube_single_field.make_report`
        (a run without ``report`` records less for it; see its Notes). For
        memos its ``figure_formats=("png", "pdf")`` also writes each figure as
        a PDF file.
        ``None`` (default): no report.
    report_known_sky_image : str, optional
        For the report (made with ``report``, or later by :func:`make_report`, which
        takes another one, too): an image of the known sky in Jy/pixel, as
        :func:`~astroviper.distributed_applications.simulation.simulate_processing_set.simulate_processing_set`
        takes it (``sky_model_image``) or writes it (``sky_image_params``). The report
        then compares the restored image with this sky, convolved with the restoring
        beam. Its cells must have the size and the places of those of the image, their
        number may differ; a run checks this before the imaging. A channel of the image
        takes the mean of the planes of the sky inside of it, or the nearest plane. The
        point sources that ``sky_image_params`` lists beside the pixels are compared at
        their exact places. The other pixels are point sources at their centres, or, if
        the attribute ``pixels_hold_integrals`` of ``SKY`` is true, as in the image that
        ``sky_image_params`` writes, the integrals of the brightness over the pixels.
        Of a cube with more than 64 channels 64 are compared, evenly spread over the
        band, and among them the one with the most flux. ``None`` (default): no
        comparison.
    find_continuum_first_round : bool, optional
        Also make findContinuum's first round of the Stokes I cube as each
        chunk is written, into a store next to the image store
        (``cube.img.zarr`` gives ``cube_find_continuum_first_round.zarr``,
        store version 3): per channel the primary-beam limit mask at the
        ``primary_beam_limit`` of ``cycle_control_params`` (0.2,
        findContinuum's default, when the key is absent, although cube
        imaging then cleans to a limit of 0; with ``beam_models`` both take
        0.05) and the spectrum mask above
        0.21 inside it, their tile occupancy, the count, minimum and maximum
        of the finite residual and the count and minimum of the finite
        primary beam inside the limit, and with the Dask backend the
        integrated and maximum moments of the residual of every spectral
        window (a linear run of channels), accumulated in the worker
        processes and merged after the imaging. The store is bound to the
        cube as written and refused for any other. A part of the first round
        that cannot be written (after the retries of transient I/O errors)
        leaves it, or a window's moments, incomplete and is logged; the
        imaging goes on. If the imaging compute raises, the worker processes
        drop the moments of the run and their slots are removed. Keeps the
        variables find_continuum reads (``sky_residual``, ``primary_beam``
        and ``beam_fit_params_point_spread_function``). Needs Stokes I and
        ``output_image_format="zarr"``. Default ``False``.
    parameters_file : str, optional
        JSON file whose ``"image_cube_single_field"`` block gives the
        arguments, as
        :func:`~astroviper.distributed_applications.imaging.image_cube_single_field_delphi.image_cube_single_field_delphi`
        writes it (every argument but this one, so that
        ``image_cube_single_field(parameters_file=...)`` reproduces its run).
        An argument passed in the call replaces the file's value as a whole
        (an ``image_params`` given replaces the file's ``image_params``).
        ``None`` (default): every argument comes from the call.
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

    input_checked : bool, optional
        Skip configuration checks already performed by the calling layer.
        Runtime checks on newly created data always remain active. For graph nodes
        using an input_params dictionary, its input_checked entry also carries this
        flag. Set it only for an unchanged configuration in the same imaging mode.

    beam_models : list of str, dict or xarray.Dataset, or None, optional
        Beams of the antennas, as ``simulate_processing_set`` takes them
        (:mod:`~astroviper.processing_functions.antenna_beams.beam_models`): analytic
        dicts, beam polynomial datasets and aperture (Zernike) models, which have a
        full Jones matrix. The distributed application and the node task also take an
        aperture model as its path: ``<name>.arm.zarr`` for the default model of a
        store, or ``<name>.arm.zarr/<model>``. Give paths where you can: a dataset goes
        to every task through the graph, and a path is opened there. ``None`` (default):
        no beam enters the prediction of the visibilities, and the primary beam is that
        of ``primary_beam_params``.
        With beam models every pixel of the sky model is a point source, and its
        visibilities are the exact sum: through the Jones matrices of the two
        antennas, each with its own pointing and parallactic angle, with the ``w``
        term. If there are many pixels, a degridder predicts the faint ones
        (``visibility_prediction_params``). The gridder makes only the images. So the
        residual is zero where the sky model is right, also with beams that are
        different, turn on the sky or mix the polarizations.
        A model update can change the sky model too much, most of all where the
        emission is extended. Of such a change only the best part stays
        (:func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_model_step`).
        If the residual visibilities of a channel grow all the same, in two model
        updates one after the other, the channel gets the sky model back that fits the
        data best. It goes on with one level of the cleaning if it had two
        (``refinement_fraction``), else it stops. A channel that ends without reaching
        its ``threshold``, for example by ``max_cycles``, has the best one, too
        (:func:`~astroviper.processing_functions.imaging.residual_update.chi_squared.return_to_best_model`).
        ``PRIMARY_BEAM`` is then the effective primary beam
        (:mod:`~astroviper.processing_functions.imaging.normalization.weight_matrix`),
        the same in all Stokes planes. It is 0 where the beams of the antennas have
        ended: nothing is cleaned there. The residual, the sky model and the apparent
        restored image are the sky times this beam and have flat noise in Stokes I;
        the primary beam corrected image is the sky. In Q, U and V the noise is about
        the same where ``PRIMARY_BEAM`` is above 0.01. Near the first null of the beams
        a gridder without a beam, such as ``w_projection``, makes it many times larger,
        because the beams of the two receptors cancel there: do not use these planes
        there. Q and U of the images refer to north at each pixel. During the imaging
        cycles they refer to the axis ``m`` of the image, which is north at its centre:
        so do the thresholds, the automatic masks and the record of the cycles in these
        two planes. An image of I and Q has no U for the turn to north, which makes Q
        too small far from the centre, most near a pole
        (:func:`~astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north.turn_linear_polarization`).
        The time of the sum is proportional to the visibilities times the pixels of the
        sky model that are not zero. ``kernels`` chooses its implementation (``vis``),
        and ``single_precision_image`` sets the precision of its result. One thread of the
        reference does about 2e7 visibilities times pixels in a second. A model that holds
        noise, or the wide components of Asp, fills the image and makes every prediction
        slow: give a ``threshold`` of some times the noise, or a mask.
        The visibilities must be corrected for the parallactic angle of each antenna
        at the phase centre, which must be one, at the centre of the image. The
        processing functions need them with their geometry, from
        :func:`~astroviper.processing_functions.coordinates.observation_geometry.add_observation_geometry`,
        which the node task calls. A sample counts as flagged if in one correlation its
        weight is not positive or its visibility not finite, if its ``uvw`` is not finite,
        or if it is beyond the uv grid because the cells of the image are too large. A
        channel without a sample on the grid is refused.
        ``primary_beam_params`` must be ``None``. All gridders, weightings,
        deconvolvers and masks and the other options work as without beam models, also
        ``report`` and ``find_continuum_first_round`` of the application.
        A warning tells of channels without a valid sample, and of a strong source where
        ``PRIMARY_BEAM`` is below ``primary_beam_limit``: it is not cleaned, and its
        sidelobes stay in the whole image.
        The imager refuses a gridder without the ``w`` term if ``|w| (1 - n)`` is above
        0.16 turns at the farthest pixel that the sky model can use, given by
        ``primary_beam_limit`` or ``clean_mask``; above 0.07 turns the cycles are slow
        and the sky model can keep false components. The attribute
        ``measurement_equation`` of the image tells this phase, the radius up to which
        the beams were used, and what was assumed
        (:func:`~astroviper.processing_functions.imaging.config_check.wide_field.check_wide_field_data`).
        The gridders ``"aw_projection"`` and ``"a_projection"`` (``gridder``) give the
        data the beams, too, to image many pointings together.
    beam_model_map : dict of int, sequence of int, or None, optional
        Number in ``beam_models`` of the beam model of each antenna:
        ``{antenna name: number}``, or a list in the order of the antennas of the data.
        The names are those of ``antenna_xds``; XRADIO calls the antennas of a
        Measurement Set v2 ``<antenna>_<station>``. A dict serves Measurement Sets with
        different antennas, and may have more antennas than the data; a list needs the
        same antennas in all of them.
        ``None`` (default): all antennas have the one model of ``beam_models``.
    beam_params : dict or None, optional
        Evaluation of ``beam_models``: ``mueller_selection``, the row-major indices
        of the elements of the 4x4 Mueller matrix of a baseline to apply, the others
        being zero (default all 16; it needs 0, 5, 10 and 15, or 0 and 15 for an
        image from two correlations); ``frequency_interpolation``, how an aperture
        model is taken between its frequencies: ``"linear"`` (default) or
        ``"nearest"``; and ``beyond_valid_radius``, the beam of an aperture model
        beyond its valid radius: ``"extrapolate"`` (default), the far field of the
        fitted aperture field, with sidelobes at the right places, but not measured
        there (the attribute ``measurement_equation`` of the image tells how far it
        was used), or ``"zero"``, the default of ``simulate_processing_set``. Analytic
        models and beam polynomials always end at their own radius.
    visibility_prediction_params : dict or None, optional
        How the visibilities of the sky model are predicted with ``beam_models``;
        ``None`` without them. ``None`` or a dict with some of these keys:

        - ``predict``: ``"dft"``, the exact sum over all pixels of the sky model that
          are not zero, or ``"gridded"``, this sum over the ``n_dft_pixels`` pixels
          with the largest absolute value in any Stokes parameter or channel, and a
          degridder for the others. The degridder is that of
          ``gridder="aw_projection"`` with the Jones matrices of the beam models, for
          every ``gridder``. ``None`` (default): ``"gridded"`` where there can be a
          table of the beams, else ``"dft"``. There is none for a beam model that
          depends on the elevation, for a ``mueller_selection`` without all 16
          elements for linear receptors, or with an element ``(ab, cd)`` but not
          ``(ba, dc)``, and if the tables at one frequency need more than 2 GiB: for
          many beam models, or for a beam that ends with an edge, as beam polynomials
          do, with a small tolerance.
        - ``n_dft_pixels``: with fewer pixels the degridder is not used. ``None``
          (default): 1000000, or fewer if these pixels times the visibilities of a
          channel of the data are more than 3.1e11. For one channel of the VLASS
          (303000 visibilities, an image of 7200 x 7200 pixels, 4 threads) the sum with
          its fast kernel takes about as long for 1000000 pixels as the degridder. With
          the reference kernel this is so for 60000 pixels, and in a smaller image for
          fewer, too. 0: no sum. The attribute ``measurement_equation`` of the image
          has the number.
        - ``convolution_function_tolerance`` (default 1e-4, 3e-5 to 1e-2): the error
          of the degridder, rms, in units of the visibilities of its pixels. It sets
          the steps, the support and the radius of the tables of the beams, and their
          number: with the default nearly each channel of the data has its own.

        One table for one beam model takes 0.44 GiB at a tolerance of 1e-4 and 0.02
        GiB at 1e-3 for the VLASS. Each prediction makes them again, for one channel
        of the image after the other, and has at most 2 GiB of them in the memory at a
        time, unless one alone has more.

        Of the ``data_effects`` the degridder has the aberration only. The pixels that go
        through it do not get the mean over a channel or its smoothing, nor the mean over an
        integration. A larger ``n_dft_pixels`` keeps these effects. In a continuum image with
        these effects the sum gets the pixels for which the degridder would make the largest
        error, and far from the phase centres these can be faint.

        The degridder takes the mean of the pointings and of the parallactic angles of
        two antennas. If they differ, its error is larger than the tolerance: for the
        VLASS 7e-4 (2e-3 in RL and LR) with 20 arcsec between the pointings (rms), and
        more for antennas with different beams. Each prediction measures the error
        with a part of the data. There is a warning if it is more than 10 times the
        tolerance in units of the visibilities of all pixels. The record of the
        deconvolution has the error in units of the visibilities of the faint pixels
        as ``gridded_prediction_error`` (NaN: not measured), and as
        ``gridded_model_flux`` the flux that went through the degridder.
    pointing : {"pointing_table", "phase_center"}, optional
        Where the antennas point, with ``beam_models``. ``"pointing_table"`` (default):
        each antenna points where the pointing table of the data (``pointing_xds``)
        tells, interpolated to the times of the visibilities; data without a pointing
        table are refused. Where the samples of an antenna are missing for more than an
        integration, its direction is not known, and its data get no weight: a warning
        names the antennas and the part of the weight, and more than half of it is an
        error. ``"phase_center"``: every antenna points at the phase centre.
    parallactic_angle_site : {"antenna", "array"} or None, optional
        Place whose vertical is the azimuth axis of the antennas, for their
        parallactic angles and elevations: ``"antenna"``, each antenna stands on
        its own horizon, or ``"array"``, all mounts are parallel to the vertical at
        the reference position of the array, so that all antennas have one
        parallactic angle.  ``None`` (default) is ``"array"`` for the VLA and the
        ATCA, which are built so, and ``"antenna"`` for all other telescopes.  The
        axis of an equatorial mount is that of the Earth.
    data_effects : list of str or None, optional
        Effects of measured data that the prediction of the visibilities has with
        ``beam_models``. ``None`` (default): none, which is right for the data of
        ``simulate_processing_set`` without its ``data_effects``. Measured data need
        ``"aberration"`` and ``"integration_time"``, those of antennas that move while they
        observe also ``"beam_motion"``, averaged channels ``"channel_width"``, and data of the
        VLA after its pipeline, those of VLASS too, ``"hanning_smoothing"``. A list of these
        names:

        - ``"aberration"``: the array moves with the Earth and sees the sources in other
          directions. This changes their distances from the phase centre, and from the axis
          of a beam, by up to 1e-4, with another factor at each time and in each direction.
          Without it a source 18 arcmin from the phase centre is up to 0.1 arcsec from its
          place, and an image of two epochs with a beam of 2.5 arcsec keeps 4e-3 of a source
          at the half power point of the antennas in its residual. The ``uvw`` in data of
          the VLA and of ALMA do not have this scale. They get it in memory, for each
          integration, before anything else uses them; the stored data stay as they are.
          Data whose baselines have this scale already are refused if it differs from 1 by
          more than 1e-5: these are then longer or shorter than the distances between the
          antennas. The observer of the frequencies must be known: those that the array has
          measured (``TOPO``), or converted ones (``BARY``, ``lsrk``, ``lsrd``), which have a
          part of the effect already. Other observers are refused. The gridder has the first
          order only, which leaves 0.28 mas at 18 arcmin in the images of the cycles, and
          nothing in the sky model.
        - ``"channel_width"``: a visibility is the mean over its channel. Only for channels
          that are means over their width, for example averaged ones. Channels of the VLA and
          of ALMA that nobody averaged, also not the correlator, have no such loss, or that of
          ``"hanning_smoothing"``. On long baselines the mean makes a source weaker, the more
          the farther it is from the phase centre: a mean over 2 MHz at 3 GHz takes 3e-3 of a
          source at the half power point in the B configuration of the VLA, and 1.3e-2 at 14
          arcmin. An average of ``n`` channels without a taper loses ``1 - 1 / n^2`` of this.
          Smoothed channels that were averaged afterwards need this name, too (``mstransform``
          with ``chanbin`` after the pipeline). Of their loss about 55 % is left with 2
          channels, a quarter with 4 and 7 % with 8, because the smoothing before the mean is
          left out. It needs the attribute ``channel_width`` of ``frequency``.
        - ``"hanning_smoothing"``: a visibility has 1/4, 1/2 and 1/4 of those of three
          neighbouring channels. The pipeline of the VLA smooths continuum windows in this
          way, and line windows with a possible maser line, but none at all if the correlator
          averaged the channels of one science window. Raw data of the VLA do not need it. The
          correlator of ALMA smooths, too: its wide windows (TDM) are not averaged after this,
          the others mostly are, by two or more channels. A source loses six times as much as
          in a mean over the same width: with 2 MHz at 3 GHz 1.8e-2 at the half power point in
          the B configuration, and 7e-2 at 14 arcmin. Nothing is left of it on baselines where
          its delay is longer than half of the inverse of the width: the correlator does not
          measure this. CASA flags the first and the last channel of a window, and both
          neighbours of a flagged channel, so every channel that is left has this response. It
          needs the attribute ``channel_width`` of ``frequency``, which the smoothing leaves as
          it is, and cannot come with ``"channel_width"``. The noise of such channels is
          correlated by 2/3 with that of the next one. ``hanningsmooth`` multiplies the weights
          by 2.7, and ``statwt`` finds the same factor afterwards. This is right for one
          channel, but 2.7 times too large for an image of many channels, and the noise that a
          report takes from them is 1.6 times too small.
        - ``"integration_time"``: a visibility is the mean over its integration, in which
          the Earth turns the baselines. In 0.45 s a source at 14 arcmin loses 1.3e-5 in the
          same data, and 4e-4 on their longest baseline; the loss grows with the square of
          the time. It needs the attribute ``integration_time`` of ``time``. If the data have
          ``EFFECTIVE_INTEGRATION_TIME``, the length of each integration is the median of this
          over its samples without a flag, also for ``"beam_motion"``.
        - ``"beam_motion"``: the antennas move over the sky while they observe, as in the
          scans of VLASS: 1.5 arcmin in an integration change a source at the half power
          point by 1.5e-3. The motion comes from the pointing table, at the neighbouring
          integrations of the same Measurement Set. It is not for antennas that go from one
          pointing to the next between two integrations: with a gap in the times they do not
          move, and without one the motion would be wrong.

        The noise tells whether channels were smoothed, whoever did it: it is correlated by 2/3
        with that of the next channel and by 1/6 with that of the one after it, in raw channels
        not at all. In ``SPECTRAL_WINDOW`` of a Measurement Set ``OFFLINE_HANNING_SMOOTH`` is
        True if the pipeline smoothed (without this column see ``hanningsmooth`` in ``HISTORY``),
        ``SDM_NUM_BIN`` is above 1 if the correlator averaged, and ``SDM_WINDOW_FUNCTION`` is
        ``HANNING`` if it smoothed. A processing set has none of these.

        The names hold for all Measurement Sets of the processing set: image windows that were
        smoothed and windows that were not apart from each other.

        The width of the channels is one number for each Measurement Set: different ones
        (``EFFECTIVE_CHANNEL_WIDTH``) are not covered. The change of the beams within a
        channel and an integration is that of a mean antenna for each beam model, or for each
        size of the dishes with more than four models. In a scan of 1.5 arcmin in an
        integration, pointing errors of 20 arcsec then leave 1e-5 of a source in the residual.
        The PSF of a field and the primary beam do not have these means, because the cycles
        correct it.

        Such errors of the prediction, about 1e-5 of the brightest source, are a limit for
        ``threshold``: below it the model updates clean them, which takes several times as
        long and puts false sources into the sky model. ``sky_components`` leave the same
        errors.

        Not corrected are:

        - a delay that is longer than half of the inverse of the width of a channel, if this
          is one of the correlator (2 MHz and 11 km: from 23 arcmin on). The data have nothing
          of the source on this baseline; the prediction has it, except with
          ``"hanning_smoothing"``;
        - the axes of the baselines in the data. They were turned against those of the
          prediction by up to 3 arcsec in data of ALMA, and by less than 1 arcsec in data of
          the VLA: this moves a source by up to 1.3e-5 of its distance from the phase centre;
        - a phase centre that was moved after the observation: the means are those about the
          old one, and baselines without the scale leave 1e-4 of the move;
        - with converted frequencies the coefficients of an aperture model, which are those at
          the converted frequency, not at the measured one: up to 3e-5 of the power beam for
          the models of the VLA, and 1.7e-4 for that of MeerKAT at 1.4 GHz;
        - the change of these coefficients within a channel. Where a channel of 2 MHz holds a
          frequency of the model, it leaves up to 8e-5 of a source for the VLA in the S band
          and 2e-4 for the VLA and MeerKAT in the L band, elsewhere less than 1e-6;
        - the turn of the antennas about their axes: in a scan 8e-6 of a source for 1.5 arcmin
          in an integration and a beam with asymmetric terms of 5 %, and 4e-5 at 1 degree from
          the zenith. In a field that they follow it grows with the square of the time: for
          the VLA at 3 GHz with 3 s and 11 km 7e-7 at 23 degrees from the zenith and 2e-5 at
          1 degree; with 100 s, 370 m and very asymmetric beams 1e-4 and 5e-3;
        - the bending of the light by the Sun, up to 2.5e-7 of a distance farther than 23
          degrees from the Sun and 1.3e-6 at 10 degrees, and refraction.

        The node task calls
        :func:`~astroviper.processing_functions.visibility_prediction.data_effects.add_data_effects`
        for this; a processing function needs data after this call. The attribute
        ``measurement_equation`` of the image names the effects.
    sky_components : list of dict or None, optional
        Known sources that are subtracted from the data once, before the imaging; the
        images do not hold them. It is for strong sources outside of the image: the sky
        model has only the pixels of the image, and the sidelobes of such a source would
        stop the cycles. Needs ``beam_models``, through which the sources are seen as in
        the prediction. The components are those of ``simulate_processing_set``
        (:mod:`~astroviper.processing_functions.simulation.sky_components`), in the frame
        of the image. ``flux`` is the true flux density in Jy, not that behind the
        primary beam: a scalar for a source without polarization, or the four
        correlations of the data, ``[I + V, Q + iU, Q - iU, I - V]`` for circular feeds and
        ``[I + Q, U + iV, U - iV, I - Q]`` for linear ones. ``stokes`` takes its place
        with the Stokes parameters, ``[I, Q, U, V]``. Their axis of the frequency is that
        of the image channels, for a continuum image that of the ``frequency_coords`` given
        to the application, or has length 1; an axis of the time must have length 1.
        :func:`~astroviper.processing_functions.simulation.sky_components.sky_components_from_point_source_list`
        makes them of the listed point sources of an image with the same channels.
        ``None`` (default): nothing is subtracted.

    Returns
    -------
    dict
        ``{"timing_node_tasks", "deconvolution", "image_statistics",
        "timing_distributed_application", "compute_resources",
        "report_arguments", "report"}``:

        * ``"timing_node_tasks"`` is a :class:`pandas.DataFrame` with one row per
          frequency chunk and a ``T_*`` column per processing function (the
          per-node-task timings concatenated across chunks).
        * ``"deconvolution"`` is the merged per-plane ``imaging_dict``
          (:mod:`~astroviper.processing_functions.imaging.utils.imaging_dict`)
          of convergence statistics (global channel numbering).
        * ``"image_statistics"`` is ``{image_variable_key: xarray.Dataset}``
          (``"sky_residual"``, ``"sky_restored"``, ``"sky_model"``, ... --
          whichever were in memory in the node tasks; not ``"sky_model"``
          when ``max_iter`` or ``max_cycles`` is 0) of NaN-ignoring
          per-plane statistics over ``(l, m)``, each dataset with dims
          ``(time, frequency, polarization)`` covering the whole cube in
          frequency order and one variable per statistic (``mean``, ``median``,
          ``max``, ``min``, ``peak``, ``sum``, ``rms``, ``std``, ``mad_sigma``,
          ``n_pixels`` and their ``_masked`` twins over the valid area --
          the clean mask, or ``PRIMARY_BEAM >= primary_beam_limit`` when no
          mask exists, e.g. ``max_iter=0``); see
          :func:`~astroviper.processing_functions.image_analysis.plane_statistics.calculate_plane_statistics`.
          Computed in every node task right before its chunk is written.
        * ``"timing_distributed_application"`` is a dict of the driver-level
          step timings (``T_*`` seconds: building/writing the empty image,
          opening the input, building the graph, computing it, writing
          find_continuum's first round and draining its moments, consolidating
          metadata; ``T_add_lazy_input_data`` is ``0.0`` for a processing set,
          the first-round steps without ``find_continuum_first_round``) plus
          the grand total ``T_total``.
        * ``"compute_resources"``: what the graphs ran on, see
          :func:`astroviper.utils.data_partitioning.get_compute_resources`.
        * ``"report_arguments"``, with or without ``report``: what the report
          of the run reads besides this dict, the keyword arguments that
          :func:`make_report` passes to the report function:
          ``image_store`` (the store written), ``output_image_format``,
          ``image_data_variables_keep`` (the variables written),
          ``restoring_beam``, ``planes_without_fit`` (FITS output: which
          planes ``(frequency, polarization)`` of each image variable had no
          beam fit before the run filled its ``BEAMS`` rows; ``None`` for
          Zarr), ``parameters`` (a copy of the call's arguments, those of a
          ``parameters_file`` included; a dataset in ``beam_models`` is its
          name), ``kernels`` (the value the node
          tasks were given), ``parameter_defaults`` (the defaults of this
          function's signature), ``kernel_selection`` (``{kernel:
          implementation}`` of ``kernels``; ``None`` without),
          ``known_sky_image`` (``report_known_sky_image``), ``fft_backend``
          and ``processing_function_threads`` (as resolved).
        * ``"measurement_equation"``, with ``beam_models``: what the imaging
          assumed and how far it used the beam models, from
          :func:`~astroviper.processing_functions.imaging.config_check.wide_field.check_wide_field_data`.
          A Zarr image has it as an attribute. There each image of the sky also has
          the attribute ``sky_convention``: ``"flat_noise"``, the sky times
          ``PRIMARY_BEAM``, or ``"flat_sky"``.
        * ``"report"`` is the path of the report file written (``None``
          without one, for ``report="notebook"`` and when the report failed;
          :func:`make_report` makes it later from this dict). With a report
          the image statistics of the residual also hold ``entropy``, the
          entropy of every plane's final residual, and ``sensitivity``, the
          noise of every plane in Jy/beam that the imaging weights give (the
          noise of the image if the weights are absolute). With
          ``beam_models`` it is in ``"deconvolution"``, also without a report.
        * ``"find_continuum_first_round"`` (with
          ``find_continuum_first_round=True``) is ``{"store",
          "primary_beam_limit", "complete", "moments_complete"}``: the path of
          the first-round store, the ``primary_beam_limit`` of
          ``cycle_control_params`` (when the key is absent 0.2, or 0.05 with
          ``beam_models``), ``True``, and
          per spectral window whether its moments are in the store (every
          channel added exactly once, every slot saved and merged; never with
          MPI); ``None`` when a chunk or its first round could not be
          written. The records of the moments' drain (``stage``
          ``"first_round_pop"`` and ``"first_round_merge"``) are added to
          ``"timing_reduce_nodes"``.

    Notes
    -----
    The report (made by :func:`make_report`, see
    :func:`~astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report.image_cube_single_field_report`)
    starts with the results. The sections are: a summary (a picture and a table of what
    was imaged, how, with which result and with how much work); with
    ``report_known_sky_image``, the comparison with this sky; the images and the
    brightest sources; the quality of the images (the noise, the point spread function,
    the beams, the coverage of the uv plane, the statistics); the convergence of the
    deconvolution; how the image was made (the parameters, the kernels, the input); and
    the time and the resources of the run. Give ``image_data_variables_keep`` the
    residual, the model, the primary beam and the point spread function for a complete
    report: what was not kept is left out with a note.

    A run with a report also counts the samples beyond the uv grid, which the gridders
    leave out (in its node task timing, ``uv_grid_*``; every run logs a warning about
    them), and works out the entropy of the final residual and the noise that the
    weights give. With a report and a kept
    ``point_spread_function``, or a report and a ``restoring_beam``,
    ``beam_fit_params_point_spread_function`` is kept too. With
    ``restore=True``, ``beam_fit_params_sky_restored`` is kept: the beams the
    restore applied (the ``restoring_beam``, or without one the PSF beam of
    the first Stokes plane in every plane of its channel), planes without a
    fit holding the beam ``tclean`` gives them, the first beam of largest area
    of the planes with one (a circle of 1e-6 arcsec when no plane has one).

    A :class:`types.MappingProxyType` (a read-only mapping) in the arguments,
    also inside a dict, list or tuple, is taken as a dict. The arguments are
    then deep-copied for ``"report_arguments"`` before any work: one that
    :func:`copy.deepcopy` cannot copy raises ``TypeError``.

    The Zarr image store is created with :func:`xradio.image.write_image`.
    XRADIO versions that give image Zarr stores the ``.img.zarr`` extension
    give it to an ``image_store`` without it (``cube.zarr`` gives
    ``cube.img.zarr``), and the image is written to that store; an
    ``image_store`` that ends in ``.img.zarr`` is kept by every version.

    Deploying a Measurement Set v2 ``ps_store``: python-casacore holds the
    GIL, so the Measurement Set reads of one process do not overlap. Run Dask
    with one thread per worker process (``threads_per_worker=1``) or the MPI
    backend; ``processing_function_threads`` still threads the C++ kernels
    and the writes. Every task reads the storage tiles of the Measurement Set
    that hold its channels, so check the DATA (or CORRECTED_DATA) tile shape
    before an at-scale run: when a tile spans every channel of a spectral
    window, every task reads whole rows, and converting the Measurement Set
    first (:func:`xradio.measurement_set.convert_msv2_to_processing_set`) or
    using fewer, wider tasks is faster.
    """
    return run_cube_imaging(
        "cube_single_field",
        ps_store=ps_store,
        image_store=image_store,
        image_params=image_params,
        imaging_weights_params=imaging_weights_params,
        cycle_control_params=cycle_control_params,
        gridder=gridder,
        deconvolver=deconvolver,
        instrument_polarization_basis=instrument_polarization_basis,
        scan_intents=scan_intents,
        field_name=field_name,
        image_data_variables_keep=image_data_variables_keep,
        compressor=compressor,
        processing_set_data_group_name=processing_set_data_group_name,
        single_precision_image=single_precision_image,
        thread_info=thread_info,
        processing_function_threads=processing_function_threads,
        n_mapping_parallelism=n_mapping_parallelism,
        image_chunking=image_chunking,
        overwrite=overwrite,
        memory_mode=memory_mode,
        cache_directory=cache_directory,
        write_visibility_model_to_ps=write_visibility_model_to_ps,
        write_imaging_weights_to_ps=write_imaging_weights_to_ps,
        clear_cache=clear_cache,
        vizualize_graph=vizualize_graph,
        fft_backend=fft_backend,
        restore=restore,
        restoration_output=restoration_output,
        restoring_beam=restoring_beam,
        psf_fitting_method=psf_fitting_method,
        gridding_kernel_params=gridding_kernel_params,
        primary_beam_params=primary_beam_params,
        clean_mask=clean_mask,
        auto_mask_params=auto_mask_params,
        io_engine=io_engine,
        compute_backend=compute_backend,
        mpi_cluster_setup=mpi_cluster_setup,
        reduce_mode=reduce_mode,
        reduce_n_batch=reduce_n_batch,
        image_sharding=image_sharding,
        output_image_format=output_image_format,
        task_time_kill_switch_seconds=task_time_kill_switch_seconds,
        monitor_resources_seconds=monitor_resources_seconds,
        msv2_open_options=msv2_open_options,
        report=report,
        report_known_sky_image=report_known_sky_image,
        find_continuum_first_round=find_continuum_first_round,
        parameters_file=parameters_file,
        kernels=kernels,
        input_checked=input_checked,
        beam_models=beam_models,
        beam_model_map=beam_model_map,
        beam_params=beam_params,
        visibility_prediction_params=visibility_prediction_params,
        pointing=pointing,
        parallactic_angle_site=parallactic_angle_site,
        data_effects=data_effects,
        sky_components=sky_components,
    )


def run_cube_imaging(
    imager,
    ps_store,
    image_store,
    image_params,
    imaging_weights_params,
    cycle_control_params,
    gridder,
    deconvolver,
    instrument_polarization_basis,
    scan_intents,
    field_name,
    image_data_variables_keep,
    compressor,
    processing_set_data_group_name,
    single_precision_image,
    thread_info,
    processing_function_threads,
    n_mapping_parallelism,
    image_chunking,
    overwrite,
    memory_mode,
    cache_directory,
    write_visibility_model_to_ps,
    write_imaging_weights_to_ps,
    clear_cache,
    vizualize_graph,
    fft_backend,
    restore,
    restoration_output,
    restoring_beam,
    psf_fitting_method,
    gridding_kernel_params,
    primary_beam_params,
    clean_mask,
    auto_mask_params,
    io_engine,
    compute_backend,
    mpi_cluster_setup,
    reduce_mode,
    reduce_n_batch,
    image_sharding,
    output_image_format,
    task_time_kill_switch_seconds,
    monitor_resources_seconds,
    msv2_open_options,
    report,
    report_known_sky_image,
    find_continuum_first_round,
    parameters_file,
    *,
    kernels: str | dict | None = None,
    input_checked,
    beam_models,
    beam_model_map,
    beam_params,
    visibility_prediction_params,
    pointing,
    parallactic_angle_site,
    data_effects,
    sky_components,
):
    """Run an application that makes a cube, with one imager.

    The body of :func:`image_cube_single_field` and of
    :func:`~astroviper.distributed_applications.imaging.image_cube_mosaic.image_cube_mosaic`,
    which hand over all their arguments.

    Parameters
    ----------
    imager : str
        Registry name of the imager (a key of
        :data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`), whose
        image has frequency channels. ``"image_" + imager`` is the name of the application,
        of its node task, of its processing function and of its block in a parameters file.

    The other parameters are those of :func:`image_cube_single_field`.

    Returns
    -------
    dict
        As for :func:`image_cube_single_field`, and ``"phase_centers"`` for a mosaic.
    """
    # The call as made, for the report: a copy, which the caller's later
    # changes do not reach and which shares no default list of this function.
    call_parameters = dict(locals())
    del call_parameters["imager"]
    if beam_models is not None:
        from astroviper.processing_functions.imaging.config_check.wide_field import (
            describe_beam_models,
        )

        call_parameters["beam_models"] = describe_beam_models(beam_models)
    call_parameters = copy.deepcopy(call_parameters)
    from astroviper.utils.data_partitioning import resolve_processing_function_threads

    processing_function_threads = resolve_processing_function_threads(
        processing_function_threads, compute_backend
    )

    from astroviper.distributed_applications.imaging.image_cube_mosaic import (
        image_cube_mosaic,
    )
    from astroviper.distributed_applications.imaging.image_cube_mosaic import (
        make_report as make_mosaic_report,
    )
    from astroviper.processing_functions.imaging.imager_registry import imaging_mode

    mode = imaging_mode(imager)
    is_mosaic = mode.field_layout == "mosaic"
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check import check_config

        check_config(locals(), mode=mode, require_complete=True)
        if find_continuum_first_round:
            from astroviper.processing_functions.imaging.config_check import (
                check_find_continuum_first_round,
            )

            check_find_continuum_first_round(image_params, output_image_format)

    from astroviper.processing_functions.imaging.utils.cycle_control import (
        can_have_point_sources,
        complete_cycle_control_params,
    )

    cycle_control_params = complete_cycle_control_params(
        cycle_control_params,
        wide_field=beam_models is not None,
        deconvolver=deconvolver,
        has_point_sources=can_have_point_sources(image_params, output_image_format),
    )

    from astroviper.utils.io.image_store import check_image_output_destination

    check_image_output_destination(
        image_store, overwrite=overwrite, output_image_format=output_image_format
    )

    import time

    import toolviper.utils.logger as logger
    from graphviper.graph_tools import (
        map,
        reduce,
    )
    from xradio.measurement_set import open_processing_set

    from astroviper.distributed_applications.imaging.driver_steps import (
        check_task_inputs,
        get_data_group_of_tasks,
        load_clean_mask,
        log_driver_timing,
        make_empty_image_xds,
        make_frequency_parallel_coords,
        map_tasks_to_input,
        select_correlations,
        select_integrations,
    )
    from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
        check_image_channels_have_data,
    )
    from astroviper.processing_functions.imaging.primary_beam.make_primary_beam import (
        complete_primary_beam_params,
    )
    from astroviper.processing_functions.imaging.utils.imaging_polarization import (
        correlation_selection,
        correlations_for_stokes,
    )
    from astroviper.utils.io.image_store import (
        create_empty_data_variables_on_disk,
        write_zarr_image_store,
    )
    from astroviper.utils.io.measurement_set_v2 import is_measurement_set_v2
    from astroviper.utils.io.measurement_set_v4 import require_measurement_sets
    from astroviper.utils.task_records import with_resource_usage

    if compressor is None:
        compressor = Blosc(cname="lz4", clevel=5)
    if compute_backend == "mpi":
        from astroviper.utils.data_partitioning import require_mpi4py

        require_mpi4py()

    # A Measurement Set v2 is read through XRADIO's xradio_msv2 engine by both
    # I/O engines. Checked here, before anything is written.
    input_is_msv2 = is_measurement_set_v2(ps_store)
    from astroviper.processing_functions.imaging.config_check.param_check_driver_workflow import (
        check_input_storage,
    )

    check_input_storage(locals(), input_is_msv2=input_is_msv2)
    if input_is_msv2:
        from astroviper.utils.io.measurement_set_v2_input import require_msv2_engine

        require_msv2_engine()

    clean_mask_array = load_clean_mask(clean_mask, image_params["image_size"])

    image_data_variables_keep = _kept_image_variables(
        image_data_variables_keep,
        restore,
        restoration_output,
        restoring_beam,
        report,
        find_continuum_first_round,
        cycle_control_params.get("max_point_sources", 0),
    )

    # Every driver step is timed into ``timing_distributed_application``; the
    # individual per-step timing log messages are replaced by the formatted
    # summary logged just before returning.
    timing_distributed_application = {}
    application_start = time.time()

    # The residual update grids in the instrument basis and the model update
    # deconvolves in Stokes, so the requested Stokes planes fix the correlations
    # that are loaded and gridded. Checked here, before anything is created.
    correlation_coords = correlations_for_stokes(
        image_params["polarization_coords"], instrument_polarization_basis
    )
    # The input is opened and checked before anything is written, so that an
    # error (no MSv4 left after scan_intents, antennas without a primary beam, a
    # Measurement Set v2 that the engine cannot read or without the data group)
    # leaves no image behind. Lazy: only the metadata is read.
    start = time.time()
    if input_is_msv2:
        from astroviper.utils.io.measurement_set_v2_input import (
            check_data_group_msv2,
            open_processing_set_msv2,
        )

        if beam_models is not None and pointing == "pointing_table":
            msv2_open_options = {**(msv2_open_options or {}), "with_pointing": True}
        ps_xdt = open_processing_set_msv2(
            ps_store, scan_intents=scan_intents, msv2_open_options=msv2_open_options
        )
        check_data_group_msv2(ps_xdt, processing_set_data_group_name)
    else:
        ps_xdt = open_processing_set(ps_store, scan_intents=scan_intents)
        require_measurement_sets(
            ps_xdt, ps_store, scan_intents, lambda: open_processing_set(ps_store)
        )
    timing_distributed_application["T_open_processing_set"] = time.time() - start
    # A frequency in GHz would also ask for the memory of a huge beam.
    check_image_channels_have_data(
        [ms_xdt.frequency.values for ms_xdt in ps_xdt.values()],
        image_params["frequency_coords"],
    )
    if beam_models is None:
        # One beam for all tasks.
        primary_beam_params = complete_primary_beam_params(primary_beam_params, ps_xdt)
    else:
        from astroviper.processing_functions.coordinates.observation_geometry import (
            phase_center_frame,
        )

        # The antennas point in the frame of the image. ICRS and FK5 differ by up to
        # 0.03 arcsec: by default it is that of the data.
        image_params = {
            "direction_reference": phase_center_frame(
                next(iter(ps_xdt.values())), processing_set_data_group_name
            ),
            **image_params,
        }

    # Create an empty image on disk with the correct coordinates and dimensions.
    img_xds = make_empty_image_xds(
        image_params,
        image_data_variables_keep,
        f"image_{imager}",
        timing_distributed_application,
    )

    timing_distributed_application["T_write_empty_image"] = 0.0

    # Determine the mapping parallelism (the number of frequency chunks, one
    # node task per chunk). Cube imaging always maps over frequency, so the
    # only consulted entry of n_mapping_parallelism is "frequency" (validated
    # above); None auto-determines the count.
    start = time.time()
    from astroviper.distributed_applications.imaging.task_memory import (
        memory_beside_images,
    )

    n_frequency_chunks = (
        None if n_mapping_parallelism is None else n_mapping_parallelism["frequency"]
    )
    memory_of_task = {}
    if n_frequency_chunks is None:
        config = {**locals(), "clean_mask": clean_mask_array, "kernels": kernels}
        memory_of_task = memory_beside_images(ps_xdt, img_xds, config, mode)
    n_frequency_chunks = int(
        calculate_mapping_parallelism_for_cube_imaging(
            img_xds,
            single_precision_image,
            n_frequency_chunks,
            thread_info,
            exact_psf_subtraction=cycle_control_params.get(
                "exact_psf_subtraction", False
            ),
            fft_padding=image_params.get("fft_padding"),
            gridder=gridder,
            **memory_of_task,
        )
    )

    # Make Parallel Coords
    parallel_coords, frequency_boundaries = make_frequency_parallel_coords(
        img_xds, n_frequency_chunks
    )

    # Check write alignment against the constructed image and automatic tasks.
    from astroviper.processing_functions.imaging.config_check.output import (
        check_output_layout,
    )

    check_output_layout(
        locals(), parallel_coords=parallel_coords, image_shape=dict(img_xds.sizes)
    )
    timing_distributed_application["T_determine_chunks_and_parallel_coords"] = (
        time.time() - start
    )

    timing_distributed_application["T_create_empty_data_variables"] = 0.0

    input_params = {}
    # Cube nodes obtain their frequency slice and precomputed
    # channel boundaries in task_coords, not the full axis in each payload.
    input_params["image_params"] = {
        name: value
        for name, value in image_params.items()
        if name != "frequency_coords"
    }
    # Each task's image covers its own channels; the whole image's spectral
    # reference keeps its velocities equal to the image store's.
    input_params["image_frequency_attrs"] = dict(img_xds.frequency.attrs)
    input_params["imaging_weights_params"] = imaging_weights_params
    input_params["image_store"] = image_store
    input_params["input_data_store"] = ps_store
    input_params["input_checked"] = True
    input_params["processing_set_data_group_name"] = processing_set_data_group_name
    input_params["image_data_variables_keep"] = image_data_variables_keep
    input_params["memory_mode"] = memory_mode
    input_params["processing_function_threads"] = processing_function_threads
    input_params["cycle_control_params"] = cycle_control_params
    input_params["gridder"] = gridder
    input_params["deconvolver"] = deconvolver
    input_params["instrument_polarization_basis"] = instrument_polarization_basis
    input_params["single_precision_image"] = single_precision_image
    input_params["fft_backend"] = fft_backend
    input_params["kernels"] = kernels
    input_params["restore"] = restore
    input_params["restoration_output"] = restoration_output
    input_params["restoring_beam"] = (
        None if restoring_beam is None else [float(value) for value in restoring_beam]
    )
    input_params["psf_fitting_method"] = psf_fitting_method
    input_params["gridding_kernel_params"] = gridding_kernel_params
    input_params["primary_beam_params"] = primary_beam_params
    input_params["clean_mask"] = clean_mask_array
    input_params["auto_mask_params"] = auto_mask_params
    input_params["io_engine"] = io_engine
    input_params["image_chunking"] = image_chunking
    input_params["image_sharding"] = image_sharding
    input_params["output_image_format"] = output_image_format
    input_params["task_time_kill_switch_seconds"] = task_time_kill_switch_seconds
    input_params["report_statistics"] = report is not None
    input_params["beam_models"] = beam_models
    input_params["beam_model_map"] = beam_model_map
    input_params["beam_params"] = beam_params
    input_params["visibility_prediction_params"] = visibility_prediction_params
    input_params["pointing"] = pointing
    input_params["parallactic_angle_site"] = parallactic_angle_site
    input_params["data_effects"] = data_effects
    input_params["sky_components"] = None

    node_task_data_mapping = map_tasks_to_input(
        parallel_coords,
        ps_xdt,
        img_xds,
        frequency_boundaries,
        timing_distributed_application,
    )

    # Load only the correlations that are needed: their index positions are
    # added to the selection of every measurement set that holds more (or
    # differently ordered) correlations. A set that holds exactly the needed
    # ones keeps its selection unchanged.
    select_correlations(
        node_task_data_mapping,
        {
            ms_name: correlation_selection(
                ms_xdt.polarization.values, correlation_coords, ms_name
            )
            for ms_name, ms_xdt in ps_xdt.items()
        },
    )

    spectral_diagnostics = check_task_inputs(
        node_task_data_mapping,
        ps_xdt,
        locals(),
        image_params=image_params,
        mode=mode,
        timing=timing_distributed_application,
    )
    img_xds.attrs["input_validation"] = spectral_diagnostics
    if beam_models is not None:
        from astroviper.node_tasks.imaging.config_check import (
            preflight_wide_field_inputs,
        )
        from astroviper.processing_functions.imaging.config_check.wide_field import (
            prediction_params_of_tasks,
        )

        start = time.time()
        measurement_equation, phase_centers, integrations = preflight_wide_field_inputs(
            ps_xdt, img_xds, {**locals(), "clean_mask": clean_mask_array}, mode=mode
        )
        img_xds.attrs["measurement_equation"] = measurement_equation
        input_params["visibility_prediction_params"] = prediction_params_of_tasks(
            visibility_prediction_params, measurement_equation
        )
        if "psf_region_size" in measurement_equation:
            input_params["cycle_control_params"] = {
                **cycle_control_params,
                "psf_region_size": measurement_equation["psf_region_size"],
            }
        if sky_components is not None:
            _give_sky_components_to_tasks(
                node_task_data_mapping, sky_components, img_xds, correlation_coords
            )
        if is_mosaic:
            select_integrations(
                node_task_data_mapping, ps_xdt, **integrations, pointing=pointing
            )
        timing_distributed_application["T_input_preflight"] += time.time() - start

    # Measurement Set v2: every task gets the lazily indexed data-group
    # variables of its final data selection (mapping key "lazy_input_data",
    # forwarded by graphviper's map to the node task), which it reads itself
    # through XRADIO's engine. Nothing is read here.
    timing_distributed_application["T_add_lazy_input_data"] = 0.0
    if input_is_msv2:
        from astroviper.processing_functions.visibility_prediction.data_effects import (
            needs_integration_times,
        )
        from astroviper.utils.io.measurement_set_v2_input import add_lazy_input_data

        start = time.time()
        add_lazy_input_data(
            ps_xdt,
            node_task_data_mapping,
            processing_set_data_group_name,
            load_sub_datasets=beam_models is not None,
            load_pointing_table=pointing == "pointing_table",
            load_integration_times=needs_integration_times(data_effects),
        )
        timing_distributed_application["T_add_lazy_input_data"] = time.time() - start

    # The chunk engine's node-task loader reconstructs the processing set from the
    # data group's variables only, so it needs the resolved role->variable
    # mapping. Read it once here and forward it to every node task rather than
    # re-reading it per task. (The lazy inputs of a Measurement Set v2 carry
    # each MSv4's own data group instead.)
    if io_engine == "chunk" and not input_is_msv2:
        input_params["data_group"] = get_data_group_of_tasks(
            node_task_data_mapping, ps_xdt, processing_set_data_group_name
        )

    start = time.time()
    if output_image_format == "zarr":
        # The store written can differ from the image_store given (the
        # ".img.zarr" extension of newer XRADIO versions); everything below
        # uses the store written.
        image_store = write_zarr_image_store(img_xds, image_store, overwrite=overwrite)
    # For FITS output the empty files (headers + sparse data areas) are created
    # after the processing set is opened, so the TELESCOP keyword can be read
    # from it.
    timing_distributed_application["T_write_empty_image"] = time.time() - start

    # Add nan images (these will be overwritten with the actual image data but this ensures the coordinates and dtypes are correct and allows for lazy writing of the data)
    start = time.time()
    if output_image_format == "zarr":
        create_empty_data_variables_on_disk(
            image_store,
            image_data_variables_keep,
            shape_dict={
                **img_xds.sizes,
                "point_source": cycle_control_params.get("max_point_sources", 0),
            },
            parallel_coords=parallel_coords,
            compressor=compressor,
            double_precision=not single_precision_image,
            data_variable_definitions=(
                "imaging"
                if beam_models is None
                else _definitions_of_wide_field_images(img_xds, single_precision_image)
            ),
            image_chunking=image_chunking,
            image_sharding=image_sharding,
        )
    first_round_params = None
    if find_continuum_first_round:
        from astroviper.distributed_applications.imaging.find_continuum_first_round import (
            create_find_continuum_first_round,
        )

        first_round_params = create_find_continuum_first_round(
            image_store,
            img_xds,
            cycle_control_params.get("primary_beam_limit", 0.2),
            compute_backend,
        )
    timing_distributed_application["T_create_empty_data_variables"] = (
        time.time() - start
    )

    # FITS output: pre-create one XRADIO-conformant FITS file per kept image
    # variable (complete header + sparse full-cube data area + zero-filled
    # BEAMS tables) so the node tasks only pwrite disjoint byte ranges. Done
    # here -- after the processing set is open -- so TELESCOP can be read from
    # it; timed into the same slot the Zarr path uses for its empty variables.
    if output_image_format == "fits":
        start = time.time()
        _create_empty_fits_images(
            image_store,
            img_xds,
            image_data_variables_keep,
            single_precision_image,
            ps_xdt,
            overwrite,
            restoring_beam,
        )
        timing_distributed_application["T_create_empty_data_variables"] += (
            time.time() - start
        )

    input_params["image_store"] = image_store
    input_params["find_continuum_first_round_params"] = first_round_params
    # Preflight diagnostics belong to the output metadata and driver result;
    # cube nodes do not consume them.
    if report is not None:
        from astroviper.distributed_applications.reports.report import report_kernels

        # The report says which implementation ran each kernel call: a
        # selection is traced (see report_kernels; results unchanged).
        kernels = report_kernels(kernels, image_store)
        input_params["kernels"] = kernels

    # Sharded output: dispatch the tasks in shard-interleaved "waves" (each wave
    # touches every shard file once) so the concurrently running tasks write to
    # all shard files -- and hence all Lustre OSTs -- instead of piling onto the
    # few shards that consecutive task_ids share. Derived from the on-disk shard
    # layout of the first kept variable, for any combination of sharded dims.
    # With find_continuum's moments the waves run one spectral window at a
    # time, so that a worker saves each window's moments about once.
    task_priorities = None
    if io_engine == "chunk" and image_sharding:
        task_priorities = _shard_task_priorities(
            image_store,
            image_data_variables_keep,
            node_task_data_mapping,
            first_round_params,
        )

    # The node task has an explicit, NumPy-documented standalone signature;
    # graphviper adapts the input_params dictionary to its declared arguments.
    start = time.time()
    viper_graph = map(
        input_data=ps_xdt,
        node_task_data_mapping=node_task_data_mapping,
        node_task=node_tasks.imaging.image_cube_mosaic
        if is_mosaic
        else node_tasks.imaging.image_cube_single_field,
        input_params=input_params,
        in_memory_compute=False,
        monitor_resources_seconds=monitor_resources_seconds,
        task_priorities=task_priorities,
    )

    reduce_input_params = {}

    viper_graph = reduce(
        viper_graph,
        combine_return_data_frames,
        reduce_input_params,
        mode=reduce_mode,
        n_batch=reduce_n_batch,
    )
    timing_distributed_application["T_create_map_reduce_graph"] = time.time() - start

    # One consolidated pre-compute summary of how the work is parallelized and
    # how the output image is laid out on disk (mapping parallelism, sharding,
    # chunking), so every run's log records the layout it actually used.
    n_map_tasks = len(parallel_coords["frequency"]["data_chunks"])
    _log_parallelism_and_layout(
        parallel_coords, output_image_format, image_sharding, image_chunking
    )

    # Compute cube. Two interchangeable backends execute the same backend-agnostic
    # viper_graph: the default Dask backend (generate_dask_workflow + dask.compute)
    # or the MPI backend (processes_with_mpi on an mpi4py.futures manager-worker
    # pool, selected with compute_backend="mpi" and launched via
    # `python -m mpi4py.futures`). The MPI backend builds no dask.delayed graph, so
    # there is no separate "generate" step (T_generate_dask_graph = 0).
    imaging_dict, compute_resources = _compute_cube_graph(
        viper_graph,
        compute_backend,
        mpi_cluster_setup,
        vizualize_graph,
        processing_function_threads,
        first_round_params,
        timing_distributed_application,
    )

    # Planes without a fit (a flagged channel, a failed fit, a skipped task)
    # take the beam tclean gives them, now that every task has written its
    # beams, and before the report, during which the teardown watchdog that
    # processes_with_mpi arms can end the process.
    planes_without_fit = None
    if output_image_format == "fits":
        from astroviper.utils.io.chunk_io import fill_fits_beams_without_fit

        planes_without_fit = fill_fits_beams_without_fit(
            image_store, image_data_variables_keep
        )
    elif "beam_fit_params_sky_restored" in image_data_variables_keep:
        from astroviper.utils.io.image_store import fill_zarr_restored_beams_without_fit

        fill_zarr_restored_beams_without_fit(image_store)

    # A graph of one map task has no reduce node: its result is the node
    # task's own dict, whose monitor series are folded in here as the reduce
    # folds them in.
    imaging_dict["input_validation"] = spectral_diagnostics
    if beam_models is not None:
        # A channel can have fewer regions than another one: its beams are smaller.
        n_psf_region = max(
            (
                fields.get("n_psf_region", 0)
                for fields in imaging_dict["deconvolution"].values()
            ),
            default=0,
        )
        if n_psf_region:
            measurement_equation["n_psf_region"] = n_psf_region
            logger.info(
                f"{n_psf_region} regions of the mosaic had a point spread function of "
                "their own. They are squares of "
                f"{measurement_equation['psf_region_size']:.4g} rad (psf_region_size)."
            )
        imaging_dict["measurement_equation"] = measurement_equation
    if is_mosaic:
        imaging_dict["phase_centers"] = phase_centers
    imaging_dict["compute_resources"] = compute_resources
    imaging_dict["timing_node_tasks"] = with_resource_usage(
        imaging_dict["timing_node_tasks"], imaging_dict.pop("resource_usage", None)
    )
    _log_uv_grid_coverage(imaging_dict["timing_node_tasks"])
    if beam_models is not None:
        from astroviper.processing_functions.imaging.utils.wide_field_record import (
            wide_field_warnings,
        )

        for message in wide_field_warnings(
            imaging_dict["deconvolution"],
            cycle_control_params["primary_beam_limit"],
            img_xds.frequency.values,
        ):
            logger.warning(message)

    timing_distributed_application["T_find_continuum_first_round_write"] = 0.0
    timing_distributed_application["T_find_continuum_first_round_drain"] = 0.0
    # A failure of the first round after the compute leaves it incomplete (or
    # its moments) and is logged; the imaging results are returned.
    if first_round_params is not None:
        from astroviper.distributed_applications.imaging.find_continuum_first_round import (
            bind_imager_first_round,
            write_imager_first_round,
        )

        first_round = write_imager_first_round(
            imaging_dict, first_round_params, img_xds, timing_distributed_application
        )

    # The processing set is not needed any more. Severing its parent<->child
    # links lets it, with the lazy arrays and dask graphs of every node, die by
    # reference counting when the driver returns, not as cyclic garbage.
    from astroviper.utils.data_tree import release_data_tree

    release_data_tree(ps_xdt)
    ps_xdt = None

    start = time.time()
    if output_image_format == "zarr":
        if "n_psf_region" in imaging_dict.get("measurement_equation", {}):
            zarr.open_group(image_store, mode="r+").attrs["measurement_equation"] = (
                measurement_equation
            )
        zarr.consolidate_metadata(image_store)
    timing_distributed_application["T_consolidate_metadata"] = time.time() - start

    if first_round_params is not None:
        bind_imager_first_round(
            imaging_dict,
            first_round_params,
            first_round,
            image_store,
            n_map_tasks,
            timing_distributed_application,
        )

    application_end = time.time()
    timing_distributed_application["T_total"] = application_end - application_start
    # Absolute anchors of the whole call, which place the driver's own steps on
    # the wall clock of the task stream.
    timing_distributed_application["application_start_unixtime"] = application_start
    timing_distributed_application["application_end_unixtime"] = application_end

    # The reduce already produced ``{"timing_node_tasks", "deconvolution"}``; add
    # the driver-level timing so the full return dict carries timing for both the
    # distributed application (this driver) and the per-chunk node tasks.
    imaging_dict["timing_distributed_application"] = timing_distributed_application

    from astroviper.processing_functions.imaging.utils import (
        IMAGING_TIMING_PHASES,
        IMAGING_TIMING_TOTAL_KEY,
    )
    from astroviper.utils.timing import node_task_timing_table

    # Driver-level ("distributed application") timing breakdown.
    log_driver_timing(
        timing_distributed_application,
        DISTRIBUTED_APPLICATION_TIMING_PHASES,
        DISTRIBUTED_APPLICATION_TIMING_TOTAL_KEY,
    )

    # Node-task timing over all frequency chunks, as in the report.
    timing_node_tasks = imaging_dict["timing_node_tasks"]
    logger.info(
        f"AstroVIPER node-task timing over the {len(timing_node_tasks)} frequency "
        "chunks (seconds)\n"
        + node_task_timing_table(
            timing_node_tasks, IMAGING_TIMING_PHASES, total_key=IMAGING_TIMING_TOTAL_KEY
        ).to_string(float_format="{:.3f}".format)
    )

    # What a report of the run reads besides this dict, with or without
    # report: the keyword arguments of the report function but return_dict,
    # report and figure_formats. The defaults are read here, as only CHAIN
    # functions may read this function's signature (test_kernels_threading).
    kernel_selection = None
    if kernels is not None:
        from astroviper._kernels import parse_kernels

        kernel_selection = dict(parse_kernels(kernels).selection)
    imaging_dict["report_arguments"] = {
        "image_store": image_store,
        "output_image_format": output_image_format,
        "image_data_variables_keep": list(image_data_variables_keep),
        "restoring_beam": call_parameters["restoring_beam"],
        "planes_without_fit": planes_without_fit,
        "parameters": call_parameters,
        "kernels": copy.deepcopy(kernels),
        "parameter_defaults": copy.deepcopy(
            {
                name: parameter.default
                for name, parameter in inspect.signature(
                    image_cube_mosaic if is_mosaic else image_cube_single_field
                ).parameters.items()
                if parameter.default is not inspect.Parameter.empty
            }
        ),
        "kernel_selection": kernel_selection,
        "known_sky_image": report_known_sky_image,
        "fft_backend": fft_backend,
        "processing_function_threads": processing_function_threads,
    }
    imaging_dict["report"] = None
    if report is not None:
        # The module, not its make_report: that name would be local to this
        # whole function.
        import astroviper.distributed_applications.reports.report

        imaging_dict["report"] = (
            astroviper.distributed_applications.reports.report.make_report(
                make_mosaic_report if is_mosaic else make_report,
                imaging_dict,
                report=report,
            )
        )
    return imaging_dict


@shares_param_docs
@toolviper.utils.parameter.validate(config_dir=_PARAM_CONFIG_DIR)
def make_report(
    return_dict: dict,
    report: str = "html",
    known_sky_image: str | None = None,
    figure_formats: tuple[str, ...] = ("png",),
) -> str | None:
    """Make the report of an ``image_cube_single_field`` run from its return dict.

    To choose the channel shown in the figures, use
    :func:`~astroviper.distributed_applications.imaging.image_cube_single_field.compare_runs`
    with two or more runs.

    A run given ``report`` makes its report with this function once its
    output is written, through :func:`astroviper.distributed_applications.reports.report.make_report`,
    which logs a failure and keeps the results. Called after the run, it
    makes the report of a run made without ``report``, again in another
    format, or after a report failed, also in another session from a return
    dict saved with ``pickle`` (its ``"report_arguments"`` holds the call's
    arguments, which must then pickle: a ``lambda`` as the
    ``partition_filter`` of ``msv2_open_options`` does not). It passes
    ``return_dict`` and its ``"report_arguments"`` to
    :func:`~astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report.image_cube_single_field_report`,
    which reads the files of the run.

    Parameters
    ----------
    return_dict : dict
        The dict the distributed application returned, with or without
        ``report`` (also a copy saved with ``pickle``, when everything in its
        ``"report_arguments"`` pickles): its results and ``"report_arguments"``,
        what the report reads besides them. It is not modified.
    report : str, optional
        The report to make: ``"html"`` (default; one self contained file) or
        ``"pdf"``, written where a run of the application with this
        ``report`` writes it, or ``"notebook"``, displayed in the calling
        Jupyter notebook.
    known_sky_image : str, optional
        An image of the known sky in Jy/pixel, as for ``report_known_sky_image`` of the
        application. ``None`` (default): the ``report_known_sky_image`` of the run.
    figure_formats : sequence of {"png", "pdf"}, optional
        The files that the report writes of each figure into
        ``<name>_report_files/figures``. Default ``("png",)``. For memos
        ``("png", "pdf")``: the text and the lines of a PDF file are vectors.
        With the PDF files the report takes up to one and a half times as long.

    Returns
    -------
    str or None
        The path of the report written, ``<name>_report.html`` or
        ``<name>_report.pdf`` next to the image store (``cube.img.zarr``
        gives ``cube.img_report.html``), replacing a report there; its figures as
        files are in ``<name>_report_files``.
        ``None`` for ``"notebook"``.

    Raises
    ------
    toolviper.utils.parameter.ParameterError
        A ``ValueError``, from the ``"make_report"`` block of the module's
        schema: ``report`` is not ``"html"``, ``"pdf"`` or ``"notebook"``,
        ``known_sky_image`` is not a str or ``None``, ``figure_formats`` holds something
        else than ``"png"`` and ``"pdf"``, or ``return_dict`` is not a dict holding
        ``"report_arguments"`` (not a return dict of the application, or one of an
        AstroVIPER without this function).

    See Also
    --------
    image_cube_single_field : The run, which makes this report with ``report``.
    astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report.image_cube_single_field_report

    Notes
    -----
    A direct call raises what the report raises (an image store that is
    gone, for example), where the run logs it.

    A run without ``report`` records less, and its report leaves out, each
    with a note:

    - the counts of the samples beyond the uv grid (the ``uv_grid_*``
      columns of ``timing_node_tasks`` are counted only for a report);
    - the entropy of the final residual, and the noise calculated from the
      weights;
    - what reads ``beam_fit_params_point_spread_function`` (the point spread
      function with its beam, the beams of the channels and, without a restored
      image, the brightest sources): a run keeps it for a report with
      ``point_spread_function`` or a restore to a ``restoring_beam``, otherwise
      only when ``image_data_variables_keep`` names it or
      ``find_continuum_first_round`` is set. Of a run with a ``restoring_beam``
      that kept its ``point_spread_function``, the report makes these fits;
    - the kernel trace of a ``kernels`` selection without a ``"trace"``: the
      kernels section then shows the selection, not what ran.

    Naming that variable and giving a ``"trace"`` records the last two
    without a report.

    The report reads the files where the run had them: the image store,
    the input processing set, ``clean_mask``, the known sky and the kernel
    trace; a relative path is resolved from the current working directory.
    For an image store that was moved, pass a copy of ``return_dict`` whose
    ``"report_arguments"`` holds the new ``"image_store"``. The dict that
    :func:`~astroviper.distributed_applications.imaging.image_cube_single_field_delphi.image_cube_single_field_delphi`
    returns works too.

    An image can be larger than the memory: the report reads the channels one
    after the other, and of large images one Stokes plane after the other. The
    comparison with the true sky needs the most memory. For a channel of
    5400 x 5400 pixels with four Stokes planes the whole report took 3.1 GB and
    70 s with four threads.

    Import this function with ``from ... import make_report``, as in the
    Examples: the package ``astroviper.distributed_applications.imaging``
    binds the function ``image_cube_single_field`` over the module's name,
    so ``import astroviper.distributed_applications.imaging.image_cube_single_field as module``
    gives that function, which has no ``make_report``.

    Examples
    --------
    >>> from astroviper.distributed_applications.imaging.image_cube_single_field import (
    ...     make_report,
    ... )
    >>> path = make_report(return_dict, report="pdf")  # doctest: +SKIP
    >>> path = make_report(
    ...     return_dict, known_sky_image="sky.img.zarr", figure_formats=("png", "pdf")
    ... )  # doctest: +SKIP
    """
    # Imported here: the tests replace it, and only a report needs it.
    from astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report import (
        image_cube_single_field_report,
    )

    arguments = dict(return_dict["report_arguments"])
    if known_sky_image is not None:
        arguments["known_sky_image"] = known_sky_image
    return image_cube_single_field_report(
        return_dict,
        report=report,
        figure_formats=figure_formats,
        **arguments,
    )


@shares_param_docs
@toolviper.utils.parameter.validate(config_dir=_PARAM_CONFIG_DIR)
def compare_runs(
    return_dicts: list[dict],
    names: list[str],
    known_sky_image: str | None = None,
    report: str = "html",
    path: str | None = None,
    figure_formats: tuple[str, ...] = ("png",),
    figure_channel: int | None = None,
) -> str | None:
    """Compare several runs of the same data, for example with and without a correction.

    The report shows the same parts of the images of the runs beside each other with one
    scale of colors. With ``known_sky_image`` the true sky with the restoring beam comes
    first, and then for each run the restored image and F, its difference from the true sky
    as a part of the peak: that of Stokes I, the length of that of the linear polarization,
    and that of Stokes V. Without it there are the restored images, their differences from
    that of the first run, and the residuals. A figure and a table give the largest and the
    rms value for each Stokes parameter and run, and tables tell which corrections and
    parameters are different, and which results and how much work the runs had.

    The brightness on the sky is compared: the restored image of each run is corrected for
    the primary beam of this run. If a run kept only the image that is not corrected, the
    corrected one is made from this image, the model and the primary beam.

    Parameters
    ----------
    return_dicts : list of dict
        What :func:`image_cube_single_field` returned for each run, also copies saved with
        ``pickle``; at least two. Each run kept its restored image, and the images have the
        same pixels, channels and Stokes planes. The runs may have different restoring
        beams: each one is compared with the true sky at its own beam. The dicts are not
        modified.
    names : list of str
        A short name of each run, for the columns of the figures and for the tables.
    known_sky_image : str, optional
        An image of the known sky in Jy/pixel, as for :func:`make_report`. ``None``
        (default): the runs are compared with the first one, also if they had a
        ``report_known_sky_image``.
    report : str, optional
        ``"html"`` (default), ``"pdf"`` or ``"notebook"``, displayed in the calling
        Jupyter notebook.
    path : str, optional
        The file to write, replacing one there. ``None`` (default):
        ``<name>_compared.html`` or ``<name>_compared.pdf`` next to the image store of the
        first run (``cube.img.zarr`` gives ``cube.img_compared.html``).
    figure_formats : sequence of {"png", "pdf"}, optional
        The files that the report writes of each figure into the folder ``figures`` in
        ``<path without its ending>_files``. Default ``("png",)``. For memos
        ``("png", "pdf")``: the text and the lines of a PDF file are vectors.
    figure_channel : int, optional
        Zero-based image channel for the figures, their tables and the results of each run.
        It must have data in every run. By default the channel with the most flux in the
        true sky is shown, or in the model of the first run without a true sky. The summary
        uses the same channels for every choice of ``figure_channel``.

    Returns
    -------
    str or None
        The path of the report, ``None`` for ``"notebook"``.

    Raises
    ------
    toolviper.utils.parameter.ParameterError
        A ``ValueError``, from the ``"compare_runs"`` block of the module's schema: an
        argument has another type or value.
    ValueError
        If there are fewer than two runs, if there is not one name for each run, if two
        runs have the same name, if the images of the runs do not have the same pixels,
        channels and Stokes planes, if a run did not keep its restored image, if no channel
        has data in all runs, if ``figure_channel`` cannot be shown, or if a run cannot be
        compared.

    See Also
    --------
    make_report : The report of one run.
    astroviper.distributed_applications.imaging.reports_generation.compare_runs_report.compare_runs_report

    Notes
    -----
    The largest error of a plane is the largest one that is no peak of the noise at its place:
    at the edge of the primary beam the noise of a corrected image can be larger than each
    error. Runs of the same data with the same restoring beam have one noise for this, the
    smallest one of theirs: the errors of a run add to the noise that is measured in its own
    residual. The runs are compared in the same places: in the channels that have data in all
    of them, in 64 of these if there are more, and at the pixels that each of them has.

    The images of the runs are read one after the other. The time grows with the number of
    the runs, and hardly the memory. For a channel of 5400 x 5400 pixels with four Stokes
    planes the comparison of two runs with the true sky took 3.0 GB and 100 s with four
    threads, that of three runs 2.9 GB and 170 s.

    Examples
    --------
    >>> from astroviper.distributed_applications.imaging.image_cube_single_field import (
    ...     compare_runs,
    ... )
    >>> path = compare_runs(
    ...     [corrected, not_corrected],
    ...     ["w term corrected", "w term not corrected"],
    ...     known_sky_image="sky.img.zarr",
    ... )  # doctest: +SKIP
    """
    # Imported here: only this report needs it.
    from astroviper.distributed_applications.imaging.reports_generation.compare_runs_report import (
        compare_runs_report,
    )

    return compare_runs_report(
        return_dicts,
        names,
        known_sky_image,
        report,
        path,
        figure_formats,
        figure_channel,
    )


def _kept_image_variables(
    image_data_variables_keep,
    restore,
    restoration_output,
    restoring_beam,
    report,
    find_continuum_first_round,
    max_point_sources,
):
    """The image variables the cube driver keeps: those asked for, and those
    that its restore, its report and find_continuum's first round need, and the
    list of point sources of the sky model.

    Parameters
    ----------
    image_data_variables_keep : list of str
        The variables asked for; not modified.
    restore : bool
        Whether the run restores.
    restoration_output : {"apparent", "primary_beam_corrected", "both"}
        The restored images of a restore.
    restoring_beam : list of float or None
        The restoring beam of a restore.
    report : str or None
        The report of the run.
    find_continuum_first_round : bool
        Whether the run makes find_continuum's first round.
    max_point_sources : int
        Length of the list of point sources of the sky model, 0 for none.

    Returns
    -------
    list of str
        ``image_data_variables_keep`` itself when no variable is added and
        ``find_continuum_first_round`` is false; otherwise a new list of its
        variables followed by the added ones.
    """
    # When restoring, the restored sky must be created on disk and written, so
    # ensure it is in the keep list (without mutating the caller's list).
    if (
        restore
        and restoration_output in ("apparent", "both")
        and "sky_restored" not in image_data_variables_keep
    ):
        image_data_variables_keep = list(image_data_variables_keep) + ["sky_restored"]
    if restore and restoration_output in ("primary_beam_corrected", "both"):
        if "sky_restored_primary_beam_corrected" not in image_data_variables_keep:
            image_data_variables_keep = list(image_data_variables_keep) + [
                "sky_restored_primary_beam_corrected"
            ]
    # A restore records the beams it applied.
    if restore and "beam_fit_params_sky_restored" not in image_data_variables_keep:
        image_data_variables_keep = list(image_data_variables_keep) + [
            "beam_fit_params_sky_restored"
        ]
    # The report draws the point spread function with its fitted Gaussian, and
    # the PSF beam of every channel against a restoring beam. Kept only for it:
    # the zero beam of a flagged channel stops xradio's export to CASA.
    if (
        report is not None
        and (
            "point_spread_function" in image_data_variables_keep
            or (restore and restoring_beam is not None)
        )
        and "beam_fit_params_point_spread_function" not in image_data_variables_keep
    ):
        image_data_variables_keep = list(image_data_variables_keep) + [
            "beam_fit_params_point_spread_function"
        ]
    # find_continuum reads these variables of the cube (of the point spread
    # function only its beams).
    if find_continuum_first_round:
        image_data_variables_keep = list(image_data_variables_keep) + [
            variable
            for variable in (
                "sky_residual",
                "primary_beam",
                "beam_fit_params_point_spread_function",
            )
            if variable not in image_data_variables_keep
        ]
    # The pixels of the sky model are only a part of it.
    if max_point_sources:
        image_data_variables_keep = list(image_data_variables_keep) + [
            variable
            for variable in ("point_source_flux", "point_source_ra_dec")
            if variable not in image_data_variables_keep
        ]
    return image_data_variables_keep


def _give_sky_components_to_tasks(
    node_task_data_mapping, sky_components, img_xds, correlations
):
    """Check the known sources and give each task those of its image channels.

    Parameters
    ----------
    node_task_data_mapping : dict
        The node tasks by task ID. Changed in place: each task gets the key
        ``"sky_components"``.
    sky_components : list of dict
        The known sources of the run.
    img_xds : xarray.Dataset
        The image of the run.
    correlations : list of str
        Correlations of the data, for the Stokes parameters of a source.
    """
    from astroviper.processing_functions.simulation.sky_components import (
        normalize_sky_components,
        polarization_basis_of,
        slice_sky_components,
    )
    from astroviper.processing_functions.visibility_prediction.image_point_sources import (
        image_reference_direction,
    )

    _, frame = image_reference_direction(img_xds)
    components = normalize_sky_components(
        sky_components,
        1,
        img_xds.sizes["frequency"],
        frame,
        polarization_basis_of(correlations),
    )
    for task in node_task_data_mapping.values():
        task["sky_components"] = slice_sky_components(
            components, slice(None), task["task_coords"]["frequency"]["slice"]
        )


def _definitions_of_wide_field_images(img_xds, single_precision_image):
    """The definitions of the stored image variables of a run with beam models.

    The images have the attributes ``type`` and ``units`` of XRADIO's image schema. Each
    image of the sky also has the attribute ``sky_convention`` that the imager gives it, and
    the places of the listed point sources have the ``frame`` of the image ``img_xds``.
    """
    from astroviper.processing_functions.visibility_prediction.image_point_sources import (
        image_reference_direction,
    )
    from astroviper.utils.io.image_store import (
        SKY_CONVENTIONS,
        imaging_data_variables_and_dims_double_precision,
        imaging_data_variables_and_dims_single_precision,
    )

    definitions = (
        imaging_data_variables_and_dims_single_precision
        if single_precision_image
        else imaging_data_variables_and_dims_double_precision
    )
    attributes = {
        key: {
            "type": "sky",
            "units": "Jy/pixel" if key == "sky_model" else "Jy/beam",
            "sky_convention": convention,
        }
        for key, convention in SKY_CONVENTIONS.items()
    }
    for key in ("point_spread_function", "primary_beam", "mask"):
        attributes[key] = {"type": key}
    _, frame = image_reference_direction(img_xds)
    attributes["point_source_ra_dec"] = {"frame": frame}
    return definitions | {
        key: {**definitions[key], "attrs": {**definitions[key].get("attrs", {}), **new}}
        for key, new in attributes.items()
    }


def _create_empty_fits_images(
    image_store,
    img_xds,
    image_data_variables_keep,
    single_precision_image,
    ps_xdt,
    overwrite,
    restoring_beam,
):
    """Create the empty FITS files of the kept image variables, with the
    telescope of the first measurement set of the processing set.

    Parameters
    ----------
    image_store : str
        The directory of the FITS files.
    img_xds : xarray.Dataset
        The empty image dataset of the cube.
    image_data_variables_keep : list of str
        The kept image variables.
    single_precision_image : bool
        Whether the image is written in single precision.
    ps_xdt : xarray.DataTree
        The processing set.
    overwrite : bool
        Whether an existing ``image_store`` is replaced.
    restoring_beam : list of float or None
        The restoring beam of a restore.
    """
    from astroviper.utils.io.chunk_io import create_empty_fits_images
    from astroviper.utils.io.image_store import (
        imaging_data_variables_and_dims_double_precision,
        imaging_data_variables_and_dims_single_precision,
    )

    first_ms = next(iter(ps_xdt.values()))
    telescope_name = (
        first_ms.dataset.attrs.get("observation_info", {}).get("telescope_name")
        or "UNKNOWN"
    )
    create_empty_fits_images(
        image_store,
        img_xds,
        image_data_variables_keep,
        double_precision=not single_precision_image,
        telescope_name=telescope_name,
        overwrite=overwrite,
        data_variable_definitions=(
            imaging_data_variables_and_dims_single_precision
            if single_precision_image
            else imaging_data_variables_and_dims_double_precision
        ),
        restoring_beam=restoring_beam,
    )


def _shard_task_priorities(
    image_store, image_data_variables_keep, node_task_data_mapping, first_round_params
):
    """The priorities that dispatch the node tasks in waves over the shards of
    the image, one spectral window at a time with find_continuum's moments.

    Parameters
    ----------
    image_store : str
        The image store, its variables created.
    image_data_variables_keep : list of str
        The kept image variables; the shards of the first are read.
    node_task_data_mapping : dict
        The node tasks by task ID.
    first_round_params : dict or None
        The node tasks' ``find_continuum_first_round_params``.

    Returns
    -------
    dict or None
        The priority of each task ID, or ``None`` for unsharded variables.
    """
    from astroviper.utils.io.chunk_io import compute_shard_task_priorities

    task_priorities = compute_shard_task_priorities(
        image_store, image_data_variables_keep[0], node_task_data_mapping
    )
    if (
        task_priorities is not None
        and first_round_params is not None
        and first_round_params["run_id"] is not None
    ):
        from astroviper.distributed_applications.imaging.find_continuum_first_round import (
            find_continuum_first_round_task_priorities,
        )

        task_priorities = find_continuum_first_round_task_priorities(
            task_priorities, node_task_data_mapping, first_round_params["windows"]
        )
    return task_priorities


def _log_parallelism_and_layout(
    parallel_coords, output_image_format, image_sharding, image_chunking
):
    """Log the node tasks of the cube and the layout of its output image.

    Parameters
    ----------
    parallel_coords : dict
        The parallel coordinates of the node tasks.
    output_image_format : str
        ``"zarr"`` or ``"fits"``.
    image_sharding : dict or None
        The shard shape of the Zarr arrays.
    image_chunking : dict or None
        The chunk shape of the Zarr arrays.
    """
    import toolviper.utils.logger as logger

    n_map_tasks = len(parallel_coords["frequency"]["data_chunks"])
    channels_per_task = len(parallel_coords["frequency"]["data_chunks"][0])
    layout_lines = [
        "Parallelism and output-image layout:",
        f"  mapping parallelism (n_mapping_parallelism): {n_map_tasks} node "
        f"tasks, one per frequency chunk of ~{channels_per_task} channel(s). "
        "For cube imaging the mapping parallelism is always on frequency.",
    ]
    if output_image_format == "fits":
        layout_lines.append(
            "  output format: FITS (one file per kept image variable); each "
            "node task pwrites its channel block directly. Zarr sharding and "
            "chunking parameters (image_sharding, image_chunking) do not apply "
            "to FITS."
        )
    else:
        if image_sharding:
            layout_lines.append(
                f"  sharding (image_sharding): Zarr v3 sharded arrays with shard "
                f"shape {image_sharding} (unlisted dimensions: one shard per "
                "node task chunk on frequency, the full axis elsewhere); node "
                "tasks write their chunk(s) into shared, pre-created shard "
                "files at disjoint offsets."
            )
        else:
            layout_lines.append(
                "  sharding (image_sharding): none; one file per written Zarr chunk."
            )
        if image_chunking:
            layout_lines.append(
                f"  chunking (image_chunking): {image_chunking}; each node task "
                "writes every finished on-disk frequency chunk as soon as its "
                "channels are imaged, split along the listed dimensions "
                "(unlisted dimensions stay unchunked)."
            )
        else:
            layout_lines.append(
                "  chunking (image_chunking): none; each node task writes its "
                "whole image chunk as one on-disk chunk per variable (full l/m "
                "extent)."
            )
    logger.info("\n".join(layout_lines))


def _compute_cube_graph(
    viper_graph,
    compute_backend,
    mpi_cluster_setup,
    vizualize_graph,
    processing_function_threads,
    first_round_params,
    timing,
):
    """Record what the graph runs on, then compute it with Dask or MPI.

    Parameters
    ----------
    viper_graph : dict
        The map/reduce graph of the cube.
    compute_backend : {"dask", "mpi"}
        The engine that computes the graph.
    mpi_cluster_setup : dict or None
        The options of the MPI pool.
    vizualize_graph : bool
        Whether to draw the Dask graph.
    processing_function_threads : int
        The threads of each node task's processing functions.
    first_round_params : dict or None
        The node tasks' ``find_continuum_first_round_params``, whose moments
        a failed compute clears.
    timing : dict
        The driver's timing; the compute's entries are added in place.

    Returns
    -------
    imaging_dict : dict
        The result of the graph.
    compute_resources : dict
        What the graph runs on, from
        :func:`~astroviper.utils.data_partitioning.get_compute_resources`.
    """
    import time

    import dask
    import toolviper.utils.logger as logger
    from graphviper.graph_tools import generate_dask_workflow, processes_with_mpi

    from astroviper.utils.data_partitioning import get_compute_resources

    start = time.time()
    compute_resources = get_compute_resources(
        compute_backend, processing_function_threads
    )
    timing["T_get_compute_resources"] = time.time() - start
    if compute_backend == "mpi":
        if vizualize_graph:
            logger.warning(
                "vizualize_graph is ignored for compute_backend='mpi' (no "
                "dask.delayed graph is built)."
            )
        timing["T_generate_dask_graph"] = 0.0
        start = time.time()
        with _first_round_cleared_on_failure(first_round_params):
            imaging_dict = processes_with_mpi(viper_graph, mpi_cluster_setup)
        end = time.time()
        timing["T_compute_dask_graph"] = end - start
        # ABSOLUTE anchors of the compute call, saved with the overall row so
        # the task-stream analysis can place the compute window on the same
        # wall clock as the per-task start_unixtime values (exposing the
        # pre-first-task cold-start gap directly instead of reconstructing it
        # from creation_date).
        timing["compute_start_unixtime"] = start
        timing["compute_end_unixtime"] = end
    elif compute_backend == "dask":
        start = time.time()
        dask_graph = generate_dask_workflow(viper_graph)
        timing["T_generate_dask_graph"] = time.time() - start

        if vizualize_graph:
            dask.visualize(dask_graph, filename="cube_imaging.png")

        start = time.time()
        with _first_round_cleared_on_failure(first_round_params):
            imaging_dict = dask.compute(dask_graph)[0]
        end = time.time()
        timing["T_compute_dask_graph"] = end - start
        # Same absolute compute-call anchors as the MPI branch (see above).
        timing["compute_start_unixtime"] = start
        timing["compute_end_unixtime"] = end
    return imaging_dict, compute_resources


def _log_uv_grid_coverage(timing_node_tasks):
    """Warn when samples lie beyond the uv grid, from the counts of the node
    tasks of a run with a report (their ``uv_grid_*`` columns)."""
    import toolviper.utils.logger as logger

    columns = [
        "uv_grid_samples",
        "uv_grid_samples_outside",
        "uv_grid_weight",
        "uv_grid_weight_outside",
    ]
    if not set(columns) <= set(timing_node_tasks.columns):
        return
    samples, outside, weight, weight_outside = (
        timing_node_tasks[columns].sum().to_numpy(dtype=float)
    )
    if outside > 0:
        logger.warning(
            f"{int(outside)} of {int(samples)} samples ({outside / samples:.3%}), "
            f"{weight_outside / weight:.3%} of the imaging weight, lie beyond the "
            "uv grid and were left out of the image and the point spread "
            "function: a smaller cell keeps them (see the report)."
        )


@contextlib.contextmanager
def _first_round_cleared_on_failure(first_round_params):
    """When the imaging compute raises, no worker keeps the moments of the run
    and its slots are removed."""
    try:
        yield
    except BaseException:
        if first_round_params is not None:
            from astroviper.distributed_applications.imaging.find_continuum_first_round import (
                clear_first_round_moments,
            )

            clear_first_round_moments(
                first_round_params["run_id"], first_round_params["first_round_store"]
            )
        raise


def combine_return_data_frames(input_data, input_params):
    """Reduce per-chunk ``{"timing_node_tasks", "deconvolution"}`` results into one dict.

    Each node task returns a single dict with a ``"timing_node_tasks"`` one-row
    :class:`pandas.DataFrame`, a ``"deconvolution"`` ``imaging_dict``
    (:mod:`~astroviper.processing_functions.imaging.utils.imaging_dict`,
    already remapped to global channel numbers) and an ``"image_statistics"``
    ``{image_variable_key: xarray.Dataset}`` of per-plane statistics for its
    channel chunk. This reducer concatenates the timing frames (one row per
    chunk), merges the per-chunk deconvolution dicts with
    :func:`~astroviper.processing_functions.imaging.utils.cycle_control.merge_imaging_dicts`
    and concatenates the per-chunk statistics along ``frequency``
    (:func:`~astroviper.processing_functions.image_analysis.plane_statistics.concatenate_plane_statistics`).
    Because every chunk covers a disjoint global channel range, the merges
    never collide. The rows of find_continuum's first round are concatenated
    and their ``write_failed`` or-ed.

    Returns the same ``{"timing_node_tasks", "deconvolution",
    "image_statistics"}`` shape so it composes under tree-mode reduction (its
    own output becomes an input at the next level).

    Parameters
    ----------
    input_data : list of dict
        Per-chunk (or partially reduced) results, each with
        ``"timing_node_tasks"``, ``"deconvolution"`` and (optionally)
        ``"image_statistics"`` and ``"find_continuum_first_round"`` keys.
    input_params : dict
        Unused; present for the GraphVIPER reduce signature.

    Returns
    -------
    dict
        ``{"timing_node_tasks": pandas.DataFrame, "deconvolution": dict,
        "image_statistics": dict, "timing_reduce_nodes": list}``, and
        ``"find_continuum_first_round"`` when an input has it.
    """
    import time

    from astroviper.processing_functions.image_analysis.plane_statistics import (
        concatenate_plane_statistics,
    )
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        merge_imaging_dicts,
    )
    from astroviper.utils.task_records import gather_timing, reduce_record

    t_start = time.time()
    # Each input is one node task's result or an already reduced one; the records
    # of the reduce nodes travel with them, so the last result holds one record
    # per reduce node of the tree on any backend.
    combined_timing, reduce_records = gather_timing(input_data)
    merged_deconvolve = merge_imaging_dicts(
        [result["deconvolution"] for result in input_data]
    )
    merged_statistics = concatenate_plane_statistics(
        [result.get("image_statistics", {}) for result in input_data]
    )
    first_rounds = [
        result["find_continuum_first_round"]
        for result in input_data
        if "find_continuum_first_round" in result
    ]
    reduce_records.append(reduce_record(t_start, input_data, combined_timing))
    combined = {
        "timing_node_tasks": combined_timing,
        "deconvolution": merged_deconvolve,
        "image_statistics": merged_statistics,
        "timing_reduce_nodes": reduce_records,
    }
    if first_rounds:
        import numpy as np

        combined["find_continuum_first_round"] = {
            **{
                key: np.concatenate([rows[key] for rows in first_rounds])
                for key in first_rounds[0]
                if key != "write_failed"
            },
            "write_failed": any(rows["write_failed"] for rows in first_rounds),
        }
    return combined


def validate_n_mapping_parallelism(n_mapping_parallelism):
    """Validate the cube-imaging ``n_mapping_parallelism`` dict.

    Cube imaging always maps over ``frequency``, so the dict must have exactly
    the key ``"frequency"``; its value is the number of frequency chunks (a
    positive int), or ``None`` to auto-determine the count.

    Parameters
    ----------
    n_mapping_parallelism : dict or None
        Mapping parallelism of a cube-imaging application,
        ``{"frequency": n_chunks}``; ``None`` passes.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If ``n_mapping_parallelism`` is not a mapping, its keys are not exactly
        ``"frequency"``, or its chunk count is neither ``None`` nor an integer
        (not a bool) of at least 1.
    """
    from astroviper.processing_functions.imaging.config_check import (
        CUBE_SINGLE_FIELD,
        check_driver_workflow,
    )

    try:
        check_driver_workflow(
            {"n_mapping_parallelism": n_mapping_parallelism}, mode=CUBE_SINGLE_FIELD
        )
    except TypeError as error:
        raise ValueError(str(error)) from error


def calculate_mapping_parallelism_for_cube_imaging(
    img_xds,
    single_precision_image,
    n_frequency_chunks,
    thread_info,
    exact_psf_subtraction=False,
    fft_padding=None,
    gridder="anti_alias",
    bytes_beside_images=None,
    deconvolver_bytes=0,
    degridder_bytes=0,
):
    """Determine the mapping parallelism (number of frequency chunks) for cube
    imaging.

    Computes the memory required per single-frequency chunk and delegates to
    :func:`~astroviper.utils.data_partitioning.calculate_frequency_chunking` to
    find a chunk count that satisfies both memory and parallelism constraints.
    The tasks that a worker has at a time share its memory: with fewer channels than
    threads a task can use more than the memory of a thread
    (:func:`~astroviper.utils.data_partitioning.share_memory_of_workers`).
    If ``n_frequency_chunks`` is already provided it is returned unchanged.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Empty image dataset whose ``sizes`` attribute provides the grid dimensions.
    single_precision_image : bool
        If ``True``, use single-precision (complex64 / float32) memory estimates
        for the image-domain arrays; otherwise double-precision
        (complex128 / float64).
    n_frequency_chunks : int or None
        The requested frequency chunk count (the ``"frequency"`` entry of the
        driver's ``n_mapping_parallelism`` dict). If not ``None``, this value
        is returned directly without any computation.
    thread_info : dict or None
        Thread information as returned by
        :func:`~astroviper.utils.data_partitioning.get_thread_info`.
        If ``None``, thread information is queried automatically.
    exact_psf_subtraction : bool, optional
        ``cycle_control_params["exact_psf_subtraction"]``: a channel also
        holds the PSF of twice the image size and, while it is made, the uv
        grid of every polarization and four FFT planes on its padded grid.
        Default ``False``.
    fft_padding : float, optional
        The ``fft_padding`` of ``image_params``, which sizes that grid. Needed
        with ``exact_psf_subtraction`` and with a gridder that has a kernel and
        accumulates images.
    gridder : str, optional
        The gridder's name. One that has a kernel and accumulates images
        (``"w_projection"``) also holds a double precision plane of the padded
        grid. Default ``"anti_alias"``.
    bytes_beside_images : dict, optional
        What a task needs beside its images, ``{name: (for each of its channels,
        once)}``
        (:func:`~astroviper.distributed_applications.imaging.task_memory.memory_beside_images`).
        ``None`` (default): not counted.
    deconvolver_bytes : int, optional
        What its model update needs at most, once, with an automatic mask and the fit of the
        point sources, which are ready before the deconvolver starts. The size of the clean
        mask sets the true value. Default 0.
    degridder_bytes : int, optional
        What the degridder for the faint pixels of a sky model needs at most, once. It is
        used only if the sky model gets many pixels. Default 0. The deconvolver and the
        degridder never work at the same time, so the larger one counts. If only this does
        not fit into the memory of a task, that is a warning and no error, and each task
        gets one channel.

    Returns
    -------
    int
        Number of frequency chunks (node tasks) to use for the parallel
        imaging graph.

    Raises
    ------
    AssertionError
        If a worker does not have the memory for its tasks with one channel each.
    """
    import toolviper.utils.logger as logger

    if n_frequency_chunks is None:
        # Calculate the mapping parallelism from memory + thread constraints.
        from astroviper.processing_functions.imaging.gridders.gridder_registry import (
            GRIDDERS,
        )
        from astroviper.processing_functions.imaging.utils.fft_sizing import (
            padded_grid_size,
        )
        from astroviper.utils.data_partitioning import bytes_in_dtype

        ## Determine the amount of memory required by the node task if all dimensions that chunking will occur on are singleton.
        ## For example cube_imaging does chunking only only frequency, so memory_singleton_chunk should be the amount of memory requered by _feather when there is a single frequency channel.

        n_pixels_single_frequency = (
            img_xds.sizes["l"]
            * img_xds.sizes["m"]
            * img_xds.sizes["polarization"]
            * img_xds.sizes["time"]
        )
        # The images need no more with beam models: with four polarizations in single
        # precision a channel takes 126 bytes per image pixel with them and 119
        # without them (measured), of 173.
        fudge_factor = 1.2
        if single_precision_image:
            memory_singleton_chunk = fudge_factor * (
                3 * n_pixels_single_frequency * bytes_in_dtype["complex64"] / (1024**3)
                + 3 * n_pixels_single_frequency * bytes_in_dtype["float32"] / (1024**3)
            )
        else:
            memory_singleton_chunk = fudge_factor * (
                3 * n_pixels_single_frequency * bytes_in_dtype["complex128"] / (1024**3)
                + 3 * n_pixels_single_frequency * bytes_in_dtype["float64"] / (1024**3)
            )
        gridder_class = GRIDDERS[gridder]
        if gridder_class.gcf_terms and "sky" in gridder_class.grid_roles:
            # The images and one padded plane. A gridder with a beam needs it for the point
            # spread function; its other planes are in bytes_beside_images. Without this
            # plane the estimate for two polarizations in single precision is 86 bytes
            # per image pixel; a channel of w_projection takes 79, 91 and 120 at
            # fft_padding 1.2, 1.5 and 2 (measured).
            n_u, n_v = padded_grid_size(
                [img_xds.sizes["l"], img_xds.sizes["m"]], fft_padding
            )
            memory_singleton_chunk += (
                fudge_factor
                * int(n_u)
                * int(n_v)
                * bytes_in_dtype["complex128"]
                / (1024**3)
            )
        if exact_psf_subtraction:
            float_bytes, complex_bytes = (
                (bytes_in_dtype["float32"], bytes_in_dtype["complex64"])
                if single_precision_image
                else (bytes_in_dtype["float64"], bytes_in_dtype["complex128"])
            )
            n_u, n_v = padded_grid_size(
                [2 * img_xds.sizes["l"], 2 * img_xds.sizes["m"]], fft_padding
            )
            n_grid = int(n_u) * int(n_v) * img_xds.sizes["time"]
            subtraction_bytes = (
                4 * n_pixels_single_frequency * float_bytes
                + n_grid * (img_xds.sizes["polarization"] + 4) * complex_bytes
            )
            memory_singleton_chunk += fudge_factor * subtraction_bytes / (1024**3)
        parts = {"images": memory_singleton_chunk}
        constant_memory = 0.0
        for name, (each, once) in (bytes_beside_images or {}).items():
            memory_singleton_chunk += each / 1024**3
            constant_memory += once / 1024**3
            parts[name] = (each + once) / 1024**3
        steps = {
            "model update": (
                deconvolver_bytes / 1024**3,
                "the clean mask grows to the whole image",
                "With fewer processing_function_threads Asp cleans fewer polarizations at "
                "a time and needs less.",
            ),
            "degridder": (
                degridder_bytes / 1024**3,
                "the sky model gets more pixels than n_dft_pixels of "
                "visibility_prediction_params",
                "predict='dft' never uses the degridder.",
            ),
        }
        step = max(steps, key=lambda name: steps[name][0])
        step_memory, condition, advice = steps[step]
        logger.info(
            "Memory required for a single frequency channel: "
            + str(memory_singleton_chunk + constant_memory)
            + " GiB"
            + (f", and up to {step_memory} GiB for the {step}" if step_memory else "")
        )

        chunking_dims_sizes = {
            "frequency": img_xds.sizes["frequency"]
        }  # Need to know how many frequency channels there are.
        from astroviper.utils.data_partitioning import (
            calculate_frequency_chunking,
            get_thread_info,
            share_memory_of_workers,
        )

        if thread_info is None:
            thread_info = get_thread_info()
        thread_info = share_memory_of_workers(thread_info, img_xds.sizes["frequency"])
        if step_memory:
            memory_left = (
                thread_info["memory_per_thread"]
                - memory_singleton_chunk
                - constant_memory
            )
            if 0 <= memory_left < step_memory:
                logger.warning(
                    f"The {step} needs up to {step_memory:.3g} GiB, if {condition}, and a "
                    f"task has {memory_left:.3g} GiB left for it. Each task gets one "
                    f"channel. {advice}"
                )
                return img_xds.sizes["frequency"]
            if memory_left > 0:
                constant_memory += step_memory

        try:
            n_frequency_chunks = calculate_frequency_chunking(
                img_xds.sizes["frequency"],
                memory_singleton_chunk,
                constant_memory=constant_memory,
                n_chunks=None,
                thread_info=thread_info,
                tasks_per_thread=4,
            )
        except AssertionError as error:
            largest_first = sorted(parts.items(), key=lambda part: -part[1])
            raise AssertionError(
                f"{error} A task with one image channel needs "
                + ", ".join(
                    f"{size:.2g} GiB for {name}" for name, size in largest_first
                )
                + ". n_mapping_parallelism={'frequency': <number of tasks>} starts the "
                "tasks without this estimate."
            ) from error
        logger.info(
            "Auto-determined mapping parallelism (number of frequency "
            "chunks): "
            + str(n_frequency_chunks)
            + " frequency channels: "
            + str(chunking_dims_sizes)
        )
    return n_frequency_chunks
