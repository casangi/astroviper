from astroviper.utils.param_docs import shares_param_docs


@shares_param_docs
def imaging_cycle(
    imager,
    ps_xdt,
    img_xds,
    image_params,
    imaging_weights_params,
    cycle_control_params,
    processing_set_data_group_name="corrected",
    deconvolver="hogbom",
    instrument_polarization_basis="linear",
    single_precision_image=True,
    processing_function_threads=1,
    fft_backend="scipy",
    image_data_variables_keep=None,
    restore=False,
    restoration_output="apparent",
    restoring_beam=None,
    psf_fitting_method="astroviper",
    gridding_kernel_params=None,
    primary_beam_params=None,
    clean_mask=None,
    auto_mask_params=None,
    task_id=0,
    *,
    n_planes_at_once: int | None = None,
    kernels: str | dict | None = None,
    input_checked: bool = False,
    gridder="anti_alias",
    beam_models=None,
    beam_params=None,
    visibility_prediction_params=None,
    data_effects=None,
    log_warnings=True,
):
    """Run the imaging cycle loop of one chunk of a cube image.

    The loop of
    :func:`~astroviper.processing_functions.imaging.image_cube_single_field.image_cube_single_field`
    and
    :func:`~astroviper.processing_functions.imaging.image_cube_mosaic.image_cube_mosaic`,
    which check their configuration and call this function. Performs the
    once-per-chunk setup (imaging weights, PSF, primary beam), then iterates
    imaging cycles (a residual update followed by a model update) under cycle
    control until convergence. The stop test is made after every residual
    update, the first included, on the residual that update has just made; the
    loop ends only there, so ``N`` model updates take ``N + 1`` residual
    updates and the residual written is that of the last one. Every processing
    function is timed; the totals are returned as a one-row timing frame.

    With ``beam_models`` the residual image after a model update tells how much
    of the change of the sky model was useful, and a change that was too long is
    shortened before the stop test
    (:func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_model_step`).
    If this was the last change, one more residual update follows. So the
    residual image and the residual visibilities always belong to the sky model.

    Operates on the full ``(time, frequency, polarization, l, m)`` cube it is
    given: every plane is controlled independently, unless
    ``polarization_threshold_fraction`` couples the polarization planes, and the
    loop runs until all planes have stopped.

    Parameters
    ----------
    imager : str
        Registry name of the imager (a key of
        :data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`)
        whose methods run the stages: ``"cube_single_field"`` or
        ``"cube_mosaic"``, for several pointings in one image.
    ps_xdt : xarray.DataTree
        Visibility data for this chunk. Changed in place: the data group gets the
        imaging weights and, after a model update, each Measurement Set the residual
        visibilities of the last residual update, in the data group ``cycle_residual``.
        The model visibilities are not kept.
    img_xds : xarray.Dataset
        Empty image dataset for this chunk. Changed in place: it ends with the
        final residual image, sky model, PSF and primary beam (in the Stokes
        basis), and -- when ``restore`` is ``True`` -- the restored image. The PSF
        and the primary beam can be one plane that a read-only array shows for all
        polarizations; ``img_xds.copy(deep=True)`` has planes that can be changed.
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
    processing_set_data_group_name : str, optional
        Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
    deconvolver : str, optional
        Deconvolution algorithm for the model update. One of ``"hogbom"`` (C++, threaded across planes), ``"hogbom_many_threads"``
        (C++, threaded across *and* within planes -- faster when there are
        few planes, e.g. single-channel imaging) or ``"asp"``. The regions of a
        mosaic (``psf_region_size``) are cleaned one plane after the other, where
        ``"hogbom"`` has one thread only.
    instrument_polarization_basis : str, optional
        Correlation (instrument) polarization basis the gridding is performed in:
        ``"linear"`` or ``"circular"``. The residual update grids and degrids the
        correlations of this basis and the model update deconvolves in the
        Stokes basis, in which the image is written. The Stokes planes requested
        in ``image_params["polarization_coords"]`` fix the correlations that are
        loaded and gridded: the two parallel hands give ``I, Q`` (linear) or
        ``I, V`` (circular), all four correlations give ``I, Q, U, V``. A sample
        is used only if none of its loaded correlations is flagged.
    single_precision_image : bool, optional
        If ``True`` the image-domain arrays (gridded uv grids and sky/PSF/model
        images) are single precision (``complex64`` / ``float32``) and the model
        update runs in single precision. If ``False`` they are double precision.
        The visibilities that a gridder predicts always have double precision.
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
    fft_backend : str, optional
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    image_data_variables_keep : list of str, optional
        Logical image-variable keys to retain on disk (e.g. ``"sky_residual"``,
        ``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``, ``"mask"``).
        The distributed cube writer does not publish UV grids; standalone
        processing functions may retain their working grids in memory. If the sky
        model can have a list of point sources (``max_point_sources``), the
        distributed applications add ``"point_source_flux"`` and
        ``"point_source_ra_dec"``: the pixels of the model do not hold them.
    restore : bool, optional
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
    clean_mask : numpy.ndarray or None, optional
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
    task_id : int, optional
        Identifier of the parallel chunk being processed.
    n_planes_at_once : int or None, optional
        The most image planes (one for each time, frequency and polarization)
        that a model update cleans at the same time, at least 1. ``None``
        (default) cleans as many as ``processing_function_threads``. The images
        do not depend on it. With ``asp`` every plane that is being cleaned has
        work arrays of its own, so fewer planes at once need less memory; the
        threads that are left go to the FFTs of these planes. With ``asp=gpu`` in
        ``kernels`` it is also the largest number of planes on the device.
        ``hogbom`` has no such arrays, and fewer planes at once only take longer.
        ``hogbom_many_threads`` cleans all planes together, and a mosaic with the
        PSFs of its regions (``psf_region_size``) one after the other; they do not
        use it. Nor does ``mtmfs``, which cleans the Stokes planes one after the
        other. In a continuum image with regions and one Taylor term these are the
        Stokes planes that are cleaned at the same time in one region.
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
    gridder : str, optional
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
    beam_models : list of dict or xarray.Dataset, or None, optional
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
        A mosaic needs beam models and a gridder that applies a beam
        (:class:`~astroviper.processing_functions.imaging.imager_cube_mosaic.ImagerCubeMosaic`).
        Each time of the data has its own phase centre there.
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
    log_warnings : bool, optional
        Whether an image with ``beam_models`` logs its warnings on the data and on the
        images. Default ``True``. ``False`` is for a caller with a part of the
        channels: it gets their record, from which the warnings of the whole run
        come
        (:mod:`~astroviper.processing_functions.imaging.utils.wide_field_record`).

    Returns
    -------
    timing_df : pandas.DataFrame
        One-row frame with a ``T_*`` column per processing function plus
        ``task_id``, ``n_channels`` and ``n_cycles`` (the model updates).
        With ``exact_psf_subtraction`` (and ``max_iter > 0``) it also holds
        ``T_prep_subtraction_psf``, the time of the PSF of twice the image
        size, which ``T_prep`` includes. With ``beam_models`` it also holds
        ``T_prep_wide_field_products``, which ``T_prep`` includes; ``T_flat_noise``,
        ``T_chi_squared`` and the parts of ``T_degrid`` (``T_direct_sum``,
        ``T_degridder_table``, ``T_degridder`` and ``T_degridder_error``, the
        measurement of its error), which ``T_residual_update`` includes;
        ``T_model_step``; and ``T_polarization_to_north``, the turn of Q and U after
        the last cycle. A sky model with a list of point sources has
        ``T_fit_point_sources``, which ``T_model_update`` includes, and
        ``T_point_sources``, their part of the restored images.
    combined_imaging_dict : dict
        Per-plane convergence statistics for this chunk: one entry per model
        update and a closing entry from the stop test that ended the loop
        (``iter_done`` 0, ``peakres`` the peak of the last residual inside the
        clean mask).  Channel labels are chunk-local (0-based); the node
        task remaps them to global channel numbers before the reduce.  Every
        entry holds the statistics of the residual
        (:data:`~astroviper.processing_functions.image_analysis.image_statistics.RESIDUAL_STATISTICS`),
        its ``entropy``, ``residual_snr`` and the seconds of the residual
        update it follows (``t_residual_update``); an entry of a model update
        also those of the residual it started from (prefixed ``start_``), the
        seconds of the model update (``t_model_update``), its
        ``threshold_per_cycle``, the positive and negative model flux after it
        (``model_flux_positive``, ``model_flux_negative``) and the components
        it subtracted (``n_point_components``, ``n_scale_components``, and the
        Asp counts). With ``record_iteration_history`` every plane holds, per
        entry, the iteration history of its model update (one value per
        component; empty for the closing entry);
        with ``max_cycles="auto"`` it holds ``max_cycles_auto``, the limit
        predicted for the plane (the channel's limit is the largest of its
        planes'). If the sky model has a list of point sources (``max_point_sources``),
        an entry of a model update also holds ``n_listed_point_sources``, how many
        sources are in the list after it; ``n_fitted_point_sources``, how many of them
        it has changed in the plane; and ``t_fit_point_sources``, the seconds of their
        fit, which ``t_model_update`` includes. The model flux then counts the listed
        sources, too, times the primary beam, and ``threshold_per_cycle`` is higher
        than the level of cycle control where the fit has left false peaks.
        With ``beam_models`` it has the fields of
        :func:`~astroviper.processing_functions.imaging.utils.wide_field_record.add_wide_field_record`,
        and every entry has ``model_step``, the part of its last change that the sky
        model of the plane has kept: 1 for the whole change and before the first one,
        and 0 if no part of it was useful. This stops the plane as diverged (stop
        code 5), with a list of point sources after the second time in a row.
        Every entry holds the ``gridded_model_flux`` of the residual update, and once
        the degridder was used, the plane holds its ``gridded_prediction_error``
        (``visibility_prediction_params``).
        With ``beam_models`` every entry also tells how well the sky model fits
        the data of the channel, with the same numbers for all its planes:
        ``chi_squared``, the sum of ``WEIGHT`` times the squared residual
        visibility after the residual update; ``n_valid``, the samples in this
        sum; and ``chi_squared_kept``, the sum for the part of the change that
        the sky model has kept. After a shortened change this is an estimate from
        the images, which is good only if the imaging weights are nearly natural.
        Noise alone gives 2 ``n_valid`` if ``WEIGHT`` is 1 / sigma^2. A sum that
        stays far above this means that the beams, the calibration or the sky
        model do not fit the data; the largest residual alone does not show it.
        If the same sum with the imaging weights grows in two model updates one
        after the other, the channel gets its best sky model back. If its model
        updates had two levels (``refinement_fraction``) it goes on with one, and
        ``one_level_after`` tells after how many of them; else it stops as
        diverged. A channel that ends without reaching its ``threshold`` gets the
        best one back, too, if the last one is worse, but keeps its stop code.
        ``n_model_updates_kept`` then tells after how many model updates the
        channel had this sky model.
    """
    from astroviper.processing_functions.imaging.config_check import check_config
    from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
        check_imager,
        check_model_products,
    )
    from astroviper.processing_functions.imaging.imager_registry import (
        IMAGERS,
        imaging_mode,
    )

    if not input_checked:
        check_imager(imager, imaging_kind="cube")
        check_config(locals(), mode=imaging_mode(imager))
    mode = imaging_mode(imager)

    import copy
    import time

    import numpy as np
    import pandas as pd
    import toolviper.utils.logger as logger

    from astroviper.processing_functions.imaging.residual_update.calculate_residual_visibilities import (
        drop_visibilities,
    )
    from astroviper.processing_functions.imaging.residual_update.chi_squared import (
        chi_squared_excess,
        record_best_model,
        remember_best_model,
        return_to_best_model,
    )
    from astroviper.processing_functions.imaging.residual_update.take_model_step import (
        find_changed_planes,
        remember_model_step,
        take_model_step,
    )
    from astroviper.processing_functions.imaging.utils import (
        accumulate_timing,
        can_have_point_sources,
        check_convergence,
        complete_cycle_control_params,
        copy_residual_statistics,
        ensure_planes,
        get_per_cycle_limits,
        make_cycle_control_state_from_params,
        merge_imaging_dicts,
        record_cycle_time,
        record_gridded_prediction,
        record_model_step,
        record_model_update,
        record_peaks_without_mask,
        refinement_threshold_per_cycle,
        resolve_auto_max_cycles,
        update_counts,
    )
    from astroviper.processing_functions.imaging.utils.clean_mask import (
        install_clean_mask,
    )
    from astroviper.processing_functions.visibility_prediction.point_source_list import (
        has_point_source_list,
    )

    if image_data_variables_keep is None:
        image_data_variables_keep = []

    # All once-only work -- cycle control setup, imaging weights, PSF and primary
    # beam creation -- happens before the imaging cycle loop. The dirty image and
    # the first model update are the first iteration of the loop below.
    logger.debug("Processing chunk " + str(task_id))

    cycle_control_params = complete_cycle_control_params(
        cycle_control_params,
        wide_field=beam_models is not None,
        deconvolver=deconvolver,
        has_point_sources=can_have_point_sources(image_params),
    )
    cycle_control_state = make_cycle_control_state_from_params(cycle_control_params)
    smallest_primary_beam = None
    if beam_models is not None:
        from astroviper.processing_functions.image_analysis.make_auto_mask import (
            complete_auto_mask_params,
        )
        from astroviper.processing_functions.imaging.config_check.wide_field import (
            SMALLEST_PRIMARY_BEAM_LIMIT,
            check_wide_field_data,
        )
        from astroviper.processing_functions.imaging.utils.wide_field_record import (
            add_wide_field_record,
            strongest_residuals_below,
            wide_field_warnings,
        )

        if auto_mask_params is not None:
            auto_mask_params = complete_auto_mask_params(
                auto_mask_params, wide_field=True
            )
        img_xds.attrs["measurement_equation"] = check_wide_field_data(
            ps_xdt, img_xds, locals(), log_warnings=log_warnings, mode=mode
        )
        smallest_primary_beam = SMALLEST_PRIMARY_BEAM_LIMIT
    combined_imaging_dict = {}

    start = time.time()
    setup_return_df, setup_products = IMAGERS[imager].imaging_setup(
        ps_xdt,
        img_xds,
        image_params,
        imaging_weights_params,
        cycle_control_params,
        processing_set_data_group_name=processing_set_data_group_name,
        single_precision_image=single_precision_image,
        processing_function_threads=processing_function_threads,
        fft_backend=fft_backend,
        image_data_variables_keep=image_data_variables_keep,
        psf_fitting_method=psf_fitting_method,
        gridding_kernel_params=gridding_kernel_params,
        primary_beam_params=primary_beam_params,
        kernels=kernels,
        input_checked=True,
        gridder=gridder,
        beam_models=beam_models,
        beam_params=beam_params,
    )
    T_setup = time.time() - start

    # Per-chunk timing accumulator, grouped by pipeline phase. The preparation
    # (setup) sub-timings are namespaced (``T_prep_*``) because several of them
    # (``T_transform_pol``, ``T_fft_norm``, ``T_gcf``, ...) share names with the
    # residual update and would otherwise be summed into one indistinguishable
    # number. Phase totals: T_prep, T_residual_update, T_stop_test,
    # T_model_update, T_restore.
    timing = {"T_prep": T_setup}
    accumulate_timing(timing, setup_return_df, phase="prep")

    # Phase totals plus the two model-phase leaves measured here: cycle
    # control and the convergence/merge bookkeeping run in this loop (not inside
    # a processing function), so they are timed inline.
    timing["T_residual_update"] = 0.0
    timing["T_auto_mask"] = 0.0
    timing["T_stop_test"] = 0.0
    timing["T_model_update"] = 0.0
    timing["T_cycle_control"] = 0.0
    timing["T_convergence"] = 0.0
    if beam_models is not None:
        timing["T_model_step"] = 0.0

    auto_mask_planes_stopped = None
    threshold_per_cycle = None
    model_exists = False
    n_cycles = 0
    # With beam_models a change of the sky model can be too long. The images from before the
    # model update, the part of its last change that each plane has kept, whether the
    # visibilities of each channel are those of its sky model and not of a longer change, and
    # its best sky model by chi squared of the visibilities.
    before_model_update = None
    is_exact = np.ones(1, dtype=bool)
    best_models = {}
    # The model updates of a mosaic with regions clean one plane after the other, so they can
    # work on copies of the planes and leave the residual image to take_model_step.
    keeps_residual = (
        beam_models is not None
        and "region_psf_xds" in setup_products["deconvolve_params"]
    )
    if beam_models is not None:
        model_step = np.ones(
            [img_xds.sizes[name] for name in ("time", "frequency", "polarization")]
        )
    while True:
        # ---- Residual-update phase ----
        start = time.time()
        residual_return_df = IMAGERS[imager].residual_update(
            ps_xdt,
            img_xds,
            image_params,
            model_exists,
            processing_set_data_group_name=processing_set_data_group_name,
            instrument_polarization_basis=instrument_polarization_basis,
            single_precision_image=single_precision_image,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            image_data_variables_keep=image_data_variables_keep,
            gridding_kernel_params=gridding_kernel_params,
            kernels=kernels,
            input_checked=True,
            gridder=gridder,
            setup_products=setup_products,
            visibility_prediction_params=visibility_prediction_params,
        )
        t_residual_update = time.time() - start
        timing["T_residual_update"] += t_residual_update
        accumulate_timing(timing, residual_return_df)
        if beam_models is not None:
            start = time.time()
            is_exact = np.ones(model_step.shape[:2], dtype=bool)
            excess_imaging, excess = np.zeros((2, *is_exact.shape))
            # The sky model of now, as the residual update has found it. The functions below
            # change it together with the image of the sky model.
            model_pixels = setup_products.get("model_pixels", {})
            if before_model_update is not None:
                part, slopes = take_model_step(
                    img_xds,
                    before_model_update,
                    model_pixels,
                    processing_function_threads,
                )
                is_exact = np.all(part == 1.0, axis=2)
                excess_imaging, excess = chi_squared_excess(
                    img_xds,
                    best_models,
                    part,
                    slopes,
                    setup_products["normalization_xds"],
                )
                # The model update did not change the planes that had stopped before it.
                is_running = cycle_control_state["stop_code_imaging"] == 0
                model_step = np.where(is_running, part, model_step)
            remember_best_model(
                img_xds,
                best_models,
                n_cycles,
                excess_imaging,
                model_pixels,
                before_model_update,
            )
            before_model_update = None
            has_two_levels = cycle_control_state["refinement_fraction"] is not None
            has_returned = return_to_best_model(
                img_xds, best_models, model_pixels, has_two_levels=has_two_levels
            )
            timing["T_model_step"] += time.time() - start
            if has_returned:
                # The residual image of the best sky model comes first.
                continue
        if not model_exists:
            install_clean_mask(
                img_xds, clean_mask, smallest_primary_beam=smallest_primary_beam
            )
            if beam_models is not None:
                first_residuals = strongest_residuals_below(
                    img_xds, cycle_control_params["primary_beam_limit"]
                )
        if auto_mask_params is not None:
            start = time.time()
            threshold_reached = None
            if threshold_per_cycle is not None:
                threshold = np.asarray(cycle_control_params["threshold"], dtype=float)
                threshold_reached = (threshold > 0) & (threshold_per_cycle <= threshold)
            planes_without_model = None
            if cycle_control_state["polarization_threshold_fraction"] > 0:
                planes_without_model = _planes_without_model(img_xds, model_exists)
            auto_mask_planes_stopped = IMAGERS[imager].auto_mask(
                img_xds,
                auto_mask_params,
                primary_beam_limit=cycle_control_params.get("primary_beam_limit", 0.0),
                planes_stopped=auto_mask_planes_stopped,
                threshold_reached=threshold_reached,
                processing_function_threads=processing_function_threads,
                fft_backend=fft_backend,
                planes_without_model=planes_without_model,
                input_checked=True,
            )
            timing["T_auto_mask"] += time.time() - start

        product_diagnostics = check_model_products(
            img_xds,
            {
                "deconvolver": deconvolver,
                "cycle_control_params": cycle_control_params,
                "single_precision_image": single_precision_image,
            },
            mode=mode,
        )
        img_xds.attrs.setdefault("input_validation", {})["model_products"] = (
            product_diagnostics
        )

        # ---- Stop-test phase ----
        # Cycle control: the stop test on the residual this residual update
        # has just made, never on the residual a model update ends with. The
        # loop ends only here, so every model update is followed by a
        # residual update and the residual written is the one tested last.
        start = time.time()
        residual_imaging_dict = IMAGERS[imager].residual_imaging_dict(
            img_xds,
            image_data_group_in_name="residual",
            cycle_control_params=cycle_control_params,
            processing_function_threads=processing_function_threads,
        )
        record_cycle_time(residual_imaging_dict, "t_residual_update", t_residual_update)
        record_gridded_prediction(residual_imaging_dict, setup_products)
        if beam_models is not None:
            record_model_step(
                cycle_control_state,
                residual_imaging_dict,
                model_step,
                excess,
                has_point_sources=has_point_source_list(img_xds),
            )
            record_best_model(cycle_control_state, residual_imaging_dict, best_models)
            record_peaks_without_mask(
                residual_imaging_dict,
                img_xds,
                "residual",
                cycle_control_params["primary_beam_limit"],
            )
        # max_cycles="auto" becomes a number from the dirty image, the
        # residual of the first cycle, and for a plane with threshold 0 from
        # the sensitivity of the imaging weights (a no-op afterwards, and for
        # a number).
        resolve_auto_max_cycles(
            cycle_control_state,
            residual_imaging_dict,
            ps_xdt,
            img_xds,
            cycle_control_params,
            processing_set_data_group_name=processing_set_data_group_name,
            normalization_xds=setup_products.get("normalization_xds"),
        )
        if beam_models is not None:
            # The residual image of a shortened change is a mixture, and the visibilities are
            # those of the whole change. A run does not end with them, nor with a sky model
            # that is worse than an earlier one. If the stop test would end it here, it is
            # made after one more residual update. The trial takes a copy of the state, so
            # that no residual counts twice.
            trial_state = copy.deepcopy(cycle_control_state)
            trial, _ = check_convergence(trial_state, residual_imaging_dict)
            if trial.imaging != 0 and (
                not np.all(is_exact)
                or return_to_best_model(
                    img_xds, best_models, model_pixels, trial_state["stop_code_imaging"]
                )
            ):
                timing["T_stop_test"] += time.time() - start
                drop_visibilities(ps_xdt, "cycle_residual")
                continue
        stopcode, stopdesc = check_convergence(
            cycle_control_state, residual_imaging_dict
        )
        timing["T_stop_test"] += time.time() - start

        if beam_models is not None and stopcode.imaging == 0:
            start = time.time()
            before_model_update = remember_model_step(
                img_xds, model_pixels, not keeps_residual, processing_function_threads
            )
            timing["T_model_step"] += time.time() - start

        # ---- Model-update phase (cycle control + deconvolve + convergence) ----
        model_phase_start = time.time()
        if stopcode.imaging == 0:
            logger.debug("Doing model update")
            # The next residual update makes new ones. The last ones stay in the data.
            drop_visibilities(ps_xdt, "cycle_residual")
            # Size the per-plane state to this cube so cycle
            # control (max_iter and threshold) is tracked independently for every
            # (time, frequency, polarization) plane before the deconvolver runs.
            start = time.time()
            ensure_planes(
                cycle_control_state,
                img_xds.sizes["time"],
                img_xds.sizes["frequency"],
                img_xds.sizes["polarization"],
            )
            max_iter_per_cycle_updated, threshold_per_cycle = get_per_cycle_limits(
                cycle_control_state, residual_imaging_dict
            )
            timing["T_cycle_control"] += time.time() - start

            # Per-cycle deconvolution parameters as a fresh dict (the shared
            # cycle_control_params is never mutated). ``threshold`` stays
            # the absolute user stopping threshold (the floor) and
            # ``max_iter_per_cycle`` the user's cap; the per-plane
            # ``max_iter_per_cycle_updated`` (min(max_iter_per_cycle,
            # max_iter_remaining) for every plane) and ``threshold_per_cycle``
            # arrays drive the deconvolver. Without the per-cycle cap one model
            # update would be handed the whole remaining budget and, with
            # threshold_per_cycle 0, spend all of max_iter at once, collapsing
            # the run to one cycle.
            deconvolve_params = {
                **cycle_control_params,
                "max_iter_per_cycle_updated": max_iter_per_cycle_updated,
                "threshold_per_cycle": threshold_per_cycle,
                "keep_residual": keeps_residual,
                **setup_products["deconvolve_params"],
            }
            refinement_threshold = refinement_threshold_per_cycle(
                cycle_control_state, residual_imaging_dict, threshold_per_cycle
            )
            if refinement_threshold is not None:
                deconvolve_params["refinement_threshold_per_cycle"] = (
                    refinement_threshold
                )

            start = time.time()
            (
                imaging_dict,
                model_update_return_df,
            ) = IMAGERS[imager].model_update(
                img_xds,
                deconvolver,
                deconvolve_params,
                processing_function_threads=processing_function_threads,
                image_data_group_in_name="residual",
                image_data_group_out_name="model",
                n_planes_at_once=n_planes_at_once,
                kernels=kernels,
                input_checked=True,
            )
            record_cycle_time(imaging_dict, "t_model_update", time.time() - start)
            accumulate_timing(timing, model_update_return_df)
            # The statistics of the residual this model update started from.
            copy_residual_statistics(imaging_dict, residual_imaging_dict)
            model_exists = True
            n_cycles += 1

            # The model update decides nothing: its iterations, its stop code
            # and the no progress and divergence runs are booked for the stop
            # test after the next residual update.
            start = time.time()
            update_counts(cycle_control_state, imaging_dict)
            has_changed = None
            if beam_models is not None:
                has_changed = find_changed_planes(
                    img_xds, before_model_update, processing_function_threads
                )
            record_model_update(
                cycle_control_state, imaging_dict, has_changed=has_changed
            )
        else:
            # The record ends with the stop test that ended the loop.
            start = time.time()
            imaging_dict = residual_imaging_dict
        combined_imaging_dict = merge_imaging_dicts(
            [combined_imaging_dict, imaging_dict]
        )
        timing["T_convergence"] += time.time() - start

        # Model-update phase total: cycle control + deconvolve +
        # convergence (everything done after each stop test).
        timing["T_model_update"] += time.time() - model_phase_start

        if stopcode.imaging != 0:
            logger.debug(f"  *** CONVERGED: {stopdesc} ***")
            break

    if beam_models is not None:
        add_wide_field_record(
            combined_imaging_dict,
            img_xds,
            setup_products["normalization_xds"],
            clean_mask,
            cycle_control_params,
            first_residuals,
        )
        if log_warnings:
            for message in wide_field_warnings(
                combined_imaging_dict,
                cycle_control_params["primary_beam_limit"],
                img_xds.frequency.values,
            ):
                logger.warning(message)

    # The PSF of twice the image size is freed before the restore.
    setup_products = deconvolve_params = None

    # Conclude: the imager makes a zero model when no model update ran, then
    # restores (the model convolved with the clean beam plus the residual), then
    # turns Q and U to north when there are beam models.
    # restore_image self-times and returns a one-row timing frame
    # (``T_restore``) folded in like the other steps.
    timing["T_restore"] = 0.0
    # The primary beam corrected restored image is made in the same pass as
    # the restored image: the model is divided by the primary beam before its
    # convolution with the clean beam, which needs the model plane before the
    # restore may overwrite it. The deconvolver's primary_beam_limit is the
    # blanking cutoff when set, else the CASA pblimit default of 0.2.
    timing["T_correct_sky_by_primary_beam"] = 0.0
    restore_return_df = IMAGERS[imager].imaging_conclude(
        img_xds,
        cycle_control_params,
        model_exists,
        restore,
        restoration_output,
        restoring_beam,
        image_data_variables_keep,
        processing_function_threads,
        fft_backend,
        input_checked=True,
    )
    accumulate_timing(timing, restore_return_df)

    timing["task_id"] = task_id
    timing["n_channels"] = img_xds.sizes["frequency"]
    timing["n_cycles"] = n_cycles

    timing_df = pd.DataFrame({key: [value] for key, value in timing.items()})

    return timing_df, combined_imaging_dict


def _planes_without_model(img_xds, model_exists):
    """The planes ``(time, frequency, polarization)`` whose sky model is still zero, in its
    pixels and in its listed point sources."""
    import numpy as np

    data_groups = img_xds.attrs["data_groups"]
    if not model_exists:
        return np.ones(img_xds[data_groups["residual"]["sky"]].shape[:3], dtype=bool)
    with_flux = img_xds[data_groups["model"]["sky"]].values.any(axis=(-2, -1))
    if "point_source_flux" in data_groups["model"]:
        # An unused place of the list is NaN.
        flux = np.nan_to_num(img_xds[data_groups["model"]["point_source_flux"]].values)
        with_flux |= flux.any(axis=-1)
    return ~with_flux
