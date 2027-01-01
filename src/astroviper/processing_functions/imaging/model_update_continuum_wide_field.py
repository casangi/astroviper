"""The decision after a residual update of a continuum image with beam models, and its model update.

The steps are those of a cube with beam models
(:func:`~astroviper.processing_functions.imaging.imaging_cycle.imaging_cycle`). A caller makes a
residual update and calls :func:`model_update_continuum_wide_field`, again and again, until the
``outcome`` is ``"converged"``:

1. Of the last change of the sky model only the best part stays, if it was too long
   (:func:`~astroviper.processing_functions.imaging.residual_update.take_model_step.take_taylor_model_step`).
2. If chi squared has grown in two model updates one after the other, the best sky model comes
   back (:mod:`~astroviper.processing_functions.imaging.residual_update.chi_squared`).
3. The automatic mask and the statistics of the residual.
4. The stop test.
5. The model update, if a plane goes on.

A run does not end with a shortened change, because its residual image is a mixture of two. Nor
does it end with a sky model that fits the data worse than an earlier one, if a limit ends it.
The ``outcome`` is ``"repeat"`` then: the residual update of the sky model that comes back is
still missing. This one is not a new imaging cycle.
"""

from astroviper.utils.param_docs import shares_param_docs


@shares_param_docs
def model_update_continuum_wide_field(
    img_xds,
    setup_products,
    sky_xds,
    cycle_control_params,
    cycle_control_state=None,
    imaging_dict=None,
    deconvolver="mtmfs",
    auto_mask_params=None,
    auto_mask_state=None,
    imager="continuum_mvc_wide_field",
    image_data_group_in_name="residual",
    processing_function_threads=1,
    fft_backend="scipy",
    *,
    model_history,
    read_previous_residual,
    write_previous_residual,
    n_planes_at_once: int | None = None,
    kernels: str | dict | None = None,
    input_checked: bool = False,
):
    """Test whether the imaging cycles go on, and clean the residual if they do.

    The steps are those of the module docstring. Only ``img_xds`` changes in place. So a task
    that failed can read the image again and run with the same other arguments.

    With ``regions_xds`` in ``setup_products`` the clean knows the point spread functions of
    each region of the image. Without them it takes those of a source at the centre for the
    whole image, which are wrong where the primary beam is below about 0.7.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Continuum image after
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.turn_taylor_residual`
        to orthonormal terms, with the images and the beam fit of the setup. Changed in
        place: a model update subtracts its components from the residual, and with
        ``auto_mask_params`` the data group gets a new ``mask``. A mask of the user is the
        ``mask`` of the data group.
    setup_products : dict
        For an imager with beam models: what stays the same in all imaging cycles.
        ``"antenna_responses"``, which only the residual update reads, has the beams of
        the antennas for the data of the call. It is in the second return value of the
        setup of the same data, or, for a part of their channels, from
        :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_antenna_responses`.
        ``"gcf_xds"``, also for the residual update, has the tables of a gridder with a beam. It is
        in the second return value of the setup of all data of the image channel. A part of these
        data needs the same tables, and its Measurement Sets need
        :func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_tangent_plane_geometry`.
        In a mosaic they need, before it,
        :func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_mosaic_data_group`
        for the integrations that ``LARGEST_POINTING_DISTANCE`` of the tables tells
        (:func:`~astroviper.processing_functions.imaging.config_check.mosaic.find_times_that_reach_image`).
        ``"taylor_normalization_xds"`` is for the whole band. It is from
        :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`,
        which makes it of the sums of all setups.
        ``"regions_xds"`` and ``"read_region"``, which only the model update reads, are for an
        image with regions (``psf_region_size``): the regions, from
        :func:`~astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions.make_regions`,
        and a function ``read_region(region)`` that returns what
        :func:`~astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions.make_taylor_region_functions`
        makes for a region. The model update asks for one region after the other, for some of
        them more than once. Without these two entries the whole image has the point spread
        functions of its centre.
    sky_xds : xarray.Dataset or None
        For an imager with beam models: the sky model, as its model update returns it.
        It is a list of the pixels with a component: ``SKY`` ``(pixel, taylor_term,
        polarization)`` has the Taylor terms of the sky without the primary beam, in
        Jy, with Q and U relative to the axis ``m`` of the image, and ``L_INDEX`` and
        ``M_INDEX`` ``(pixel)`` have the numbers of the pixel. ``None``: there is no
        model yet. The other imagers have their model in an image.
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
    cycle_control_state : dict, optional
        What this function returned after the preceding residual update; ``None`` for the
        first.
    imaging_dict : dict, optional
        The record of the preceding imaging cycles.
    deconvolver : str, optional
        Deconvolution algorithm for the model update. ``"mtmfs"`` (C++, multi-term
        multi-frequency synthesis) cleans two to four Taylor terms together.
        ``"hogbom"`` (C++, threaded across planes) and ``"asp"`` (C++, adaptive scale
        pixel) clean an image of one term. Another combination is refused.
    auto_mask_params : dict, optional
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
    auto_mask_state : dict, optional
        What this function returned after the preceding residual update; ``None`` for the
        first.
    imager : str, optional
        Registry name of an imager with beam models (a key of
        :data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`)
        whose methods run the stage: ``"continuum_mvc_wide_field"`` (default), or
        ``"continuum_mvc_mosaic"`` for several pointings in one image, which needs a
        gridder that applies a beam and natural weights.
    image_data_group_in_name : str, optional
        Key in the image's ``data_groups`` whose ``"sky"`` (and, optionally,
        ``"mask"``) roles name the input data variables.  Datasets without
        data groups fall back to the conventional ``"SKY"`` variable.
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
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
        ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
        kernels' FFTs do not use it.
    model_history : dict or None
        What this function returned after the preceding residual update, with the best sky
        model until then; ``None`` after the first one.
    read_previous_residual : callable
        Takes a slice of rows and returns there what ``write_previous_residual`` got in the
        call of the last model update, ``[n_time, n_taylor_terms, n_polarization, n_rows,
        n_m]``. It is called only after a model update.
    write_previous_residual : callable
        Takes ``SKY_RESIDUAL_ORTHONORMAL``, ``[n_time, n_taylor_terms, n_polarization, n_l,
        n_m]``, before the model update changes this array in place, and keeps the values, in
        memory or in a file. A file must not take the place of the one that
        ``read_previous_residual`` reads: a task that failed runs again.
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

    Returns
    -------
    dict
        - ``outcome`` : ``"continue"``, a model update has run; ``"repeat"``, none has run, and
          the residual image is not that of ``sky_xds``; ``"converged"``, the imaging cycles
          have ended, and it is that of ``sky_xds``. After the first two the caller makes
          the residual update of ``sky_xds`` and calls this function again.
        - ``stopcode``, ``stopdesc`` : why the imaging cycles have ended, and 0 as
          ``stopcode.imaging`` before that.
        - ``sky_xds`` : the sky model. The argument has not changed. After a model update it
          also has what
          :func:`~astroviper.processing_functions.imaging.model_update.update_taylor_sky.update_taylor_sky`
          adds for the next call, which the residual update does not need.
        - ``cycle_control_state``, ``auto_mask_state``, ``model_history`` : for the next call.
        - ``imaging_dict`` : the record with this model update and the statistics of the
          residual before it.
        - ``residual_statistics`` : the statistics of the residual before the model update, ``{}``
          if the best sky model came back before they were made. ``model_step`` is the part of
          its last change that a plane has kept: 0 stops it as diverged. ``chi_squared``, the
          sum of ``WEIGHT`` times the squared residual visibility, and ``n_valid``, the
          number of samples in it, have a value for each image channel, and noise alone gives
          2 ``n_valid`` if ``WEIGHT`` is 1 / sigma^2. ``chi_squared_kept`` is the sum over
          the channels for the part of the change that stays. After a shortened change this is
          an estimate from the images, which is good only if the imaging weights are nearly
          natural. ``one_level_after`` is the number of model updates after which this sum,
          with the imaging weights, had grown and the second level (``refinement_fraction``)
          was left out.
          ``n_model_updates_kept`` is the number of those in the sky model that came back at
          the end.
        - ``timing_model_update`` : pandas.DataFrame, one row. ``T_model_step`` has both rules
          for a sky model that gets worse, and the call of ``write_previous_residual``.
    """
    import copy
    import time

    import numpy as np
    import pandas as pd

    from astroviper.processing_functions.imaging.imager_registry import IMAGERS
    from astroviper.processing_functions.imaging.residual_update.chi_squared import (
        chi_squared_excess,
        record_best_model,
        remember_best_taylor_sky,
        return_to_best_taylor_sky,
    )
    from astroviper.processing_functions.imaging.residual_update.take_model_step import (
        find_changed_taylor_planes,
        take_taylor_model_step,
    )
    from astroviper.processing_functions.imaging.utils import (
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
        resolve_max_cycles,
        update_counts,
    )
    from astroviper.processing_functions.imaging.utils.wide_field_record import (
        continuum_beam_record,
    )

    cycle_control_params = complete_cycle_control_params(
        cycle_control_params,
        wide_field=True,
        deconvolver=deconvolver,
        has_point_sources=False,
    )
    if not input_checked:
        _check(
            imager,
            cycle_control_params,
            deconvolver,
            auto_mask_params,
            img_xds,
            setup_products,
            fft_backend,
            kernels,
        )

    imager = IMAGERS[imager]
    taylor_normalization_xds = setup_products["taylor_normalization_xds"]
    planes = (img_xds.sizes["time"], 1, img_xds.sizes["polarization"])
    sensitivity = np.broadcast_to(
        taylor_normalization_xds.SENSITIVITY.isel(taylor_term=0).values, planes
    )
    # The caller keeps the record and the states of before.
    imaging_dict = {
        plane: dict(fields) for plane, fields in (imaging_dict or {}).items()
    }
    cycle_control_state = (
        make_cycle_control_state_from_params(cycle_control_params)
        if cycle_control_state is None
        else copy.deepcopy(cycle_control_state)
    )
    ensure_planes(cycle_control_state, *planes)
    model_step, best_models = np.ones(planes), {}
    if model_history is not None:
        model_step = model_history["model_step"]
        best_models = {
            channel: dict(kept)
            for channel, kept in model_history["best_models"].items()
        }
    timing = dict.fromkeys(["T_model_step", "T_auto_mask", "T_cycle_control"], 0.0)

    start = time.time()
    part, has_changed = np.ones(planes), False
    excess_imaging, excess = np.zeros((2, *planes[:2]))
    if sky_xds is not None and "ORTHONORMAL_STEP" in sky_xds:
        changed_planes = find_changed_taylor_planes(sky_xds)
        sky_xds, part, slopes = take_taylor_model_step(
            img_xds,
            sky_xds,
            read_previous_residual,
            image_data_group_in_name,
            processing_function_threads,
        )
        excess_imaging, excess = chi_squared_excess(
            img_xds,
            best_models,
            part,
            slopes,
            taylor_normalization_xds,
            image_data_group_in_name,
        )
        has_changed = bool(np.any(changed_planes & (part > 0.0)))
        # The model update did not change the planes that had stopped before it.
        is_running = cycle_control_state["stop_code_imaging"] == 0
        model_step = np.where(is_running, part, model_step)
    remember_best_taylor_sky(
        img_xds,
        sky_xds,
        best_models,
        cycle_control_state["cycles_done"],
        excess_imaging.item(),
        has_changed,
        image_data_group_in_name,
    )
    sky_xds, has_returned = return_to_best_taylor_sky(
        sky_xds,
        best_models,
        has_two_levels=cycle_control_state["refinement_fraction"] is not None,
    )
    timing["T_model_step"] = time.time() - start

    outcome, residual_statistics = "repeat", {}
    if not has_returned:
        start = time.time()
        if auto_mask_params is not None:
            threshold_per_cycle = np.full(planes, np.inf)
            for key, fields in imaging_dict.items():
                threshold_per_cycle[key.time, key.chan, key.pol] = fields[
                    "threshold_per_cycle"
                ][-1]
            threshold = np.asarray(cycle_control_params["threshold"], dtype=float)
            planes_without_model = None
            if cycle_control_state["polarization_threshold_fraction"] > 0:
                planes_without_model = np.ones(planes, dtype=bool)
                if sky_xds is not None:
                    planes_without_model &= (
                        ~(sky_xds.SKY != 0).any(("pixel", "taylor_term")).values
                    )
            auto_mask_state = imager.auto_mask(
                img_xds,
                auto_mask_params,
                auto_mask_state=auto_mask_state,
                primary_beam_limit=cycle_control_params["primary_beam_limit"],
                threshold_reached=(threshold > 0) & (threshold_per_cycle <= threshold),
                processing_function_threads=processing_function_threads,
                image_data_group_in_name=image_data_group_in_name,
                image_data_group_out_name=image_data_group_in_name,
                fft_backend=fft_backend,
                planes_without_model=planes_without_model,
                input_checked=True,
            )
        timing["T_auto_mask"] = time.time() - start

        start = time.time()
        residual_statistics = imager.residual_imaging_dict(
            img_xds, image_data_group_in_name, cycle_control_params
        )
        record_gridded_prediction(residual_statistics, setup_products)
        record_model_step(cycle_control_state, residual_statistics, model_step, excess)
        record_best_model(cycle_control_state, residual_statistics, best_models)
        record_peaks_without_mask(
            residual_statistics,
            img_xds,
            image_data_group_in_name,
            cycle_control_params["primary_beam_limit"],
        )
        resolve_max_cycles(
            cycle_control_state,
            residual_statistics,
            sensitivity=sensitivity,
            noise_is_threshold=imager.noise_is_threshold,
        )
        # A run does not end here with a mixture of two residual images, nor with a sky model
        # that is worse than an earlier one. So the stop test gets a copy of the state: no
        # residual counts twice.
        next_state = copy.deepcopy(cycle_control_state)
        stopcode, _ = check_convergence(next_state, residual_statistics)
        if stopcode.imaging == 0:
            outcome = "continue"
        elif np.all(part == 1.0):
            sky_xds, has_returned = return_to_best_taylor_sky(
                sky_xds, best_models, next_state["stop_code_imaging"]
            )
            outcome = "repeat" if has_returned else "converged"
        if outcome != "repeat":
            cycle_control_state = next_state
        timing["T_cycle_control"] = time.time() - start

    first = (model_history or {}).get("first_residual")
    if outcome == "converged" or (model_history is None and outcome == "continue"):
        first = continuum_beam_record(
            img_xds,
            image_data_group_in_name,
            taylor_normalization_xds,
            cycle_control_params,
            auto_mask_params is not None,
            first,
            residual_statistics if outcome == "converged" else None,
        )
    if outcome == "continue":
        start = time.time()
        residual = img_xds[
            img_xds.attrs["data_groups"][image_data_group_in_name]["sky"]
        ]
        dims = ("time", "taylor_term", "polarization", "l", "m")
        write_previous_residual(residual.transpose(*dims).values)
        timing["T_model_step"] += time.time() - start
        max_iter_per_cycle_updated, threshold_per_cycle = get_per_cycle_limits(
            cycle_control_state, residual_statistics
        )
        deconvolve_params = {
            **cycle_control_params,
            "max_iter_per_cycle_updated": max_iter_per_cycle_updated,
            "threshold_per_cycle": threshold_per_cycle,
        }
        refinement_threshold = refinement_threshold_per_cycle(
            cycle_control_state, residual_statistics, threshold_per_cycle
        )
        if refinement_threshold is not None:
            deconvolve_params["refinement_threshold_per_cycle"] = refinement_threshold
        start = time.time()
        update_dict, update_timing, sky_xds = imager.model_update(
            img_xds,
            deconvolver,
            deconvolve_params,
            processing_function_threads=processing_function_threads,
            image_data_group_in_name=image_data_group_in_name,
            n_planes_at_once=n_planes_at_once,
            kernels=kernels,
            input_checked=True,
            setup_products=setup_products,
            sky_xds=sky_xds,
        )
        timing["T_model_update"] = time.time() - start
        timing.update(update_timing.iloc[0].to_dict())
        copy_residual_statistics(update_dict, residual_statistics)
        record_cycle_time(update_dict, "t_model_update", timing["T_model_update"])
        update_counts(cycle_control_state, update_dict)
        record_model_update(
            cycle_control_state,
            update_dict,
            has_changed=find_changed_taylor_planes(sky_xds),
        )
        imaging_dict = merge_imaging_dicts([imaging_dict, update_dict])

    return {
        "outcome": outcome,
        "stopcode": cycle_control_state["stopcode"],
        "stopdesc": cycle_control_state["stopdescription"],
        "sky_xds": sky_xds,
        "cycle_control_state": cycle_control_state,
        "auto_mask_state": auto_mask_state,
        "model_history": {
            "model_step": model_step,
            "best_models": best_models,
            "first_residual": first,
        },
        "imaging_dict": imaging_dict,
        "residual_statistics": residual_statistics,
        "timing_model_update": pd.DataFrame([timing]),
    }


def _check(
    imager,
    cycle_control_params,
    deconvolver,
    auto_mask_params,
    img_xds,
    setup_products,
    fft_backend,
    kernels,
):
    """The checks of the configuration."""
    from astroviper.processing_functions import fft
    from astroviper.processing_functions.imaging.config_check import check_model_update
    from astroviper.processing_functions.imaging.config_check.common import (
        continuum_imaging_mode,
    )
    from astroviper.processing_functions.imaging.imager_registry import IMAGERS

    if imager in IMAGERS and not IMAGERS[imager].uses_beam_models:
        raise ValueError(
            f"The imager {imager!r} has no beam models: its model update is "
            "model_update_continuum_single_field."
        )
    fft.check_fft_backend(fft_backend)
    config = {
        "imager": imager,
        "cycle_control_params": cycle_control_params,
        "deconvolver": deconvolver,
        "image_params": {"n_taylor_terms": img_xds.sizes["taylor_term"]},
        "setup_products": setup_products,
        "kernels": kernels,
    }
    if auto_mask_params is not None:
        config["auto_mask_params"] = auto_mask_params
    check_model_update(
        config, mode=continuum_imaging_mode(imager), require_complete=True
    )
