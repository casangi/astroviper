"""Distributed application for a cube of several pointings in one image."""

from __future__ import annotations

from typing import Any

import toolviper.utils.parameter

from astroviper.distributed_applications.imaging.image_cube_single_field import (
    _PARAM_CONFIG_DIR,
    _apply_parameters_file,
    run_cube_imaging,
)
from astroviper.utils.param_docs import shares_param_docs


@shares_param_docs
@_apply_parameters_file
@toolviper.utils.parameter.validate(config_dir=_PARAM_CONFIG_DIR)
def image_cube_mosaic(
    ps_store: str,
    image_store: str,
    image_params: dict[str, Any],
    imaging_weights_params: dict[str, Any],
    cycle_control_params: dict[str, Any],
    gridder="aw_projection",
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
    beam_models: list,
    beam_model_map: list | dict | None = None,
    beam_params: dict | None = None,
    visibility_prediction_params: dict | None = None,
    pointing: str = "pointing_table",
    parallactic_angle_site: str | None = None,
    data_effects: list[str] | None = None,
    sky_components: list | None = None,
):  # -> Tuple[xr.Dataset, dict]:
    """Create a spectral cube of many pointings.

    All fields of the input go into one image, whatever their dates are: select the data
    before the call, or with ``scan_intents``. Two pointings that see the same source with
    different beams help each other. The sky model is the sky itself times one primary beam,
    that of the whole mosaic, and its visibilities are exact for each antenna, pointing and
    parallactic angle. So the fluxes and the polarization of sources on the pixels are right
    everywhere in the image, and the noise is that of the best weights. A point source
    between the pixels can lose 0.7 % of its flux with 3 pixels in the narrow axis of the
    restoring beam, 0.3 % with 4 and 0.1 % with 6.

    ``image_params["phase_direction"]`` is the centre of the image. The integrations whose
    beams do not reach the image at the frequency of a channel are left out there. An
    observation can scan the sky: each integration has its own pointing, from the pointing
    table of the data.

    A source outside of the image is not cleaned. If it is strong, give it in
    ``sky_components``, or make the image larger. A small residual does not show such a
    source, because false components of the sky model take up its side lobes. The record
    ``"deconvolution"`` of the answer shows it: ``chi_squared`` is far above twice
    ``n_valid`` (with weights of 1 / sigma**2), and ``model_flux_positive`` and
    ``model_flux_negative`` are much larger than their sum.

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
        ``phase_direction`` is the centre of the image. It is the tangent point of all
        pointings, too, and can be any place among them. ``direction_reference``, its frame
        and that of the image, is ``"fk5"`` or ``"icrs"``. The application takes that of the
        phase centres of the data by default, its node task needs it, and the processing
        functions take ``"fk5"`` without it. The image has one time plane. ``fft_padding``,
        at least 1.05, is required. It pads the grid of the point spread function; the
        gridder chooses the size of its own grid from the beams. ``cell_size`` is in radians.
        A restored image and an automatic mask need square pixels.
    imaging_weights_params : dict
        Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
        ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
        explicit finite real ``robust`` in ``[-2, 2]``. All but natural weights need
        the density of the weights in the uv plane, which each channel of the image has
        for itself. ``per_field_weighting`` tells how the pointings share it:

        - ``False`` (default): one density for all pointings. Take it for a survey with
          a short look at each of many pointings.
        - ``True``: one for each phase centre, in all Measurement Sets together. Take it
          for some pointings with a long track each, or with different uv coverages.

        The cells of the density are the inverse of the field of one pointing, the part
        of the sky where its power beam is above 0.2, or of the image if this is
        smaller. So a ``robust`` means the same for a mosaic of any size as for an image
        of one pointing out to this limit. ``weighting_scope`` must be ``"local"``, the
        default.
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
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`),
        one that applies the beam of each pointing (its constant ``applies_beam``):
        ``"aw_projection"`` (the default), which also has the ``w`` term, or
        ``"a_projection"`` without it, for data in which that term is small. The imager
        refuses it if the phase that it leaves out is above 0.16 turns, and warns above
        0.07 turns.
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
        Must be ``None``: all fields of the input go into one image. To image some of
        them, write a processing set that has only these first.
        ``ps_xdt.xr_ps.query(field_name=...)`` selects the Measurement Sets that have a
        field.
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
        Parameters of the gridder; ``None`` is all defaults. ``mueller_selection`` is the
        beam that it gives to the data: ``None`` (default) for one round beam of all antennas
        and correlations, or the numbers 0 to 15 of the elements of the Mueller matrix, for
        the Jones matrices of ``beam_models``. Both give the right fluxes, as this beam is
        only a weight. With the Jones matrices the noise is the lowest that is possible, also
        where the beams are not round or have leakage, but an image of the VLASS takes 5 to 7
        times as long, their table needs up to 0.07 GB for each channel and ordered pair of
        beam models, and the gridder holds up to four uv grids in place of one. Dishes of two
        sizes need them if a ``primary_beam_limit`` below 0.05 lets in sources near the first
        null of the large dishes: with the round beam the cycles stop there, with a few 1e-3
        of the brightest source left. All 16 elements always work. A part of them needs
        circular receptors, the elements 0, 5, 10 and 15, and with an element ``(ab, cd)``
        also ``(ba, dc)``. ``n_w_layers``, only for ``"aw_projection"``, is the number of w
        layers: it changes the time and the memory, not the images. ``None`` (default)
        chooses it from the data. ``type``, ``support``, ``oversampling`` and
        ``interpolation`` belong to the kernel that grids the point spread function, as in
        :func:`~astroviper.processing_functions.imaging.image_cube_single_field.image_cube_single_field`.
    primary_beam_params : dict, optional
        Must be ``None``: the primary beam is that of ``beam_models``.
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
        :func:`~astroviper.distributed_applications.imaging.image_cube_mosaic.make_report`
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
        Must be ``False``: the first round is not implemented for a mosaic.
    parameters_file : str, optional
        JSON file whose ``"image_cube_mosaic"`` block gives the arguments.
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

    beam_models : list of str, dict or xarray.Dataset
        Beams of the antennas, as ``simulate_processing_set`` takes them
        (:mod:`~astroviper.processing_functions.antenna_beams.beam_models`): analytic
        dicts, beam polynomial datasets and aperture (Zernike) models, which have a
        full Jones matrix. Every pixel of the sky model is a point source, and its
        visibilities are the exact sum: through the Jones matrices of the two
        antennas, each with its own pointing and parallactic angle, with the ``w``
        term about the phase centre of the time. If there are many pixels, a degridder
        predicts the faint ones (``visibility_prediction_params``). The time of the sum
        is proportional to the visibilities times the pixels that it takes.
        A model update can change the sky model too much, most of all where the
        emission is extended. Of such a change only the best part stays
        (:func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_model_step`).
        If the residual visibilities of a channel grow all the same, in two model
        updates one after the other, the channel gets the sky model back that fits the
        data best. It goes on with one level of the cleaning if it had two
        (``refinement_fraction``), else it stops. A channel that ends without reaching
        its ``threshold``, for example by ``max_cycles``, has the best one, too
        (:func:`~astroviper.processing_functions.imaging.residual_update.chi_squared.return_to_best_model`).
        ``PRIMARY_BEAM`` is the effective primary beam of all pointings
        (:mod:`~astroviper.processing_functions.imaging.normalization.weight_matrix`),
        the same in all Stokes planes. Q and U of the images refer to north at each
        pixel. During the imaging cycles they refer to the axis ``m`` of the image,
        which is north at its centre: so do the thresholds, the automatic masks and the
        record of the cycles in these two planes.
        The visibilities must be corrected for the parallactic angle of each antenna
        at the phase centre of the time. A sample counts as flagged if its weight is not
        positive in one correlation, or if it is beyond the uv grid because the cells of
        the image are too large. A channel without a sample on the grid is refused.
        The attribute ``measurement_equation`` of the image tells what was assumed, how
        far the beams were used, how many integrations do not reach the image
        (:func:`~astroviper.processing_functions.imaging.config_check.wide_field.check_wide_field_data`),
        and the size (``psf_region_size``, rad) and the number (``n_psf_region``) of the
        regions that have a PSF.
        The distributed application and the node task also take an aperture model as its
        path: ``<name>.arm.zarr`` for the default model of a store, or
        ``<name>.arm.zarr/<model>``. Give paths where you can: a dataset goes to every task
        through the graph, and a path is opened there.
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
        As from
        :func:`~astroviper.distributed_applications.imaging.image_cube_single_field.image_cube_single_field`,
        with ``"measurement_equation"`` and without ``"find_continuum_first_round"``. A
        mosaic also has

        * ``"phase_centers"``: an :class:`xarray.Dataset` with the phase centres that the
          image uses, their mean pointings, their first and last times, and how many of
          their integrations each image channel uses, from
          :func:`~astroviper.processing_functions.imaging.config_check.mosaic.describe_phase_centers`.

    Raises
    ------
    ValueError
        If no beam reaches the image in one of its channels, if the data have no pointing
        table and ``pointing`` is not ``"phase_center"``, and for parameters that a mosaic
        cannot have. Nothing is written then.
    NotImplementedError
        For uniform or Briggs weights with ``weighting_scope="global"``, and for
        ``find_continuum_first_round``.

    Notes
    -----
    The sky model, the residual and the apparent restored image are the sky times
    ``PRIMARY_BEAM``. Their noise is the same everywhere. The primary beam corrected image is
    the sky, and its noise is that of the residual divided by ``PRIMARY_BEAM``.

    Each source of a mosaic has its own point spread function, because other pointings see
    it. So the image is divided into regions, squares of half the width of the beam at the
    highest frequency of the cube (``psf_region_size`` of ``cycle_control_params``). Each has
    the point spread function of a source in it, and a model update cleans one region after
    the other. The next residual update corrects what differs within a region.
    ``"measurement_equation"`` tells the size and the number of the regions. The stored
    ``POINT_SPREAD_FUNCTION``, which gives the restoring beam, is one for the whole image:
    that of all weights, with side lobes that end where no beam sees both places.

    With ``psf_region_size=None`` the model updates take this one for all sources, which
    needs less memory. That of a source at the edge of the mosaic or among uneven pointings
    differs from it, and with few antennas by more than the largest side lobe. An update that
    goes deeper than this difference leaves false components and wrong fluxes, although the
    residual becomes small: with ten antennas and an update down to 0.8 times the largest
    side lobe a source of 1 Jy had 0.94 Jy, with a residual of 0.5 mJy. So take a
    ``psf_sidelobe_factor`` of at least 1.5 then, or keep the default ``min_psf_fraction`` of
    0.5.

    The other notes of
    :func:`~astroviper.distributed_applications.imaging.image_cube_single_field.image_cube_single_field`,
    on the report, the output and a Measurement Set v2, apply here, too.
    """
    return run_cube_imaging(
        "cube_mosaic",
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


@shares_param_docs
@toolviper.utils.parameter.validate(config_dir=_PARAM_CONFIG_DIR)
def make_report(
    return_dict: dict,
    report: str = "html",
    known_sky_image: str | None = None,
    figure_formats: tuple[str, ...] = ("png",),
) -> str | None:
    """Make the report of an ``image_cube_mosaic`` run from its return dict.

    To choose the channel shown in the figures, use
    :func:`~astroviper.distributed_applications.imaging.image_cube_single_field.compare_runs`
    with two or more runs.

    As :func:`astroviper.distributed_applications.imaging.image_cube_single_field.make_report`,
    whose Notes tell what a run without ``report`` leaves out.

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
        The path of the report, ``<name>_report.html`` or ``<name>_report.pdf`` next to the
        image store; ``None`` for ``"notebook"``.
    """
    # Imported here: only a report needs it.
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
        application_name="image_cube_mosaic",
        **arguments,
    )
