# Imaging

Read [`WORKED_EXAMPLE.md`](../../../../WORKED_EXAMPLE.md) first: it follows one
cube image through the code.

## Structure

| Place | Contents |
| --- | --- |
| `imager_*.py`, `imager_registry.py` | The imagers: the sequence of steps of each mode |
| `imaging_setup/` | Imaging weights, PSF, primary beam, fit of the beam, geometry of a mosaic, PSFs of the regions of an image |
| `residual_update/` | Model visibilities, residual visibilities, gridding |
| `model_update/` | Clean mask, fit of the listed point sources, deconvolution, regions of an image, continuum model |
| `imaging_conclude/` | Restore, primary beam correction, spectral index, Q and U relative to north |
| `gridders/`, `model_update/deconvolvers/` | The gridders and the deconvolvers |
| `normalization/` | uv to image and image to uv, with the grid correction; the weight matrix, which takes the beams of the antennas out of an image (`weight_matrix.py`), and its form for Taylor terms (`taylor_normalization.py`) |
| `config_check/` | All checks of the parameters |
| `utils/` | Cycle control, frequency and plane maps, Taylor terms, polarization |
| `imaging_cycle.py` | The imaging cycles of a cube channel |

**An imager owns the mode.** A mode is a kind (cube or continuum) and a field
layout. The method of an imager holds the steps of one stage in their order.
The stage packages hold functions that do not know the mode. Only these entries
select an imager from the parameters: the applications, the cube PSF node task,
`restore_continuum_image` and the configuration checks. Other code gets the
registry name.

The stage packages exist because the imagers share their functions. A step that
only one imager has and that is more than a call is a function in the stage
package too, so that you can test it alone.

## Add an implementation

- **Imager:** derive from `ImagerCube` or `ImagerContinuum`, implement each
  method, set the constants, add the class to `imager_registry.py`. The
  constants tell what is different (for example `caches`, `own_params`,
  `images_channels`); do not test the name of the imager in other code.
- **Gridder:** derive from `Gridder` and add it to `gridder_registry.py`. It
  gives the layout of its grid, its kernel table and its roles in the data
  group. `grid`, `grid_uv_sampling` and `degrid` get a map for time, frequency
  and polarization that gives the image plane of each sample, and the FFT
  library (`fft_backend`) for a gridder that makes its FFTs there. A gridder
  does not know the imaging mode. One that multiplies the images by a beam has
  the constant `applies_beam`; the section on several pointings tells what it
  gets. One that makes its FFTs for layers in w derives from `LayeredGridder`:
  two more methods take several Measurement Sets, which then share the FFTs.
  An imager calls `grid_measurement_sets` and `degrid_measurement_sets` of
  `gridders/measurement_sets.py` with all Measurement Sets of its image, for any
  gridder: only there is it known which of them take the sets together.
- **Deconvolver:** see
  [`deconvolvers/AGENTS.md`](model_update/deconvolvers/AGENTS.md).

`test_interface_contracts.py` runs for each class of a registry.

## Ownership

- `ps_xdt` and `img_xds` belong to the caller. A stage adds variables and data
  groups to them in place and returns only times, statistics or new objects.
- The PSF, the primary beam and the mask do not change after the setup. They
  can be read-only views, equal for all planes. Do not write into them; assign
  a new variable.
- `imager_params` holds the parameters of one imager only, named in its
  constant `own_params`.

## Data groups

The names of the parameters are the same in all functions:

| Parameter | Meaning |
| --- | --- |
| `ms_data_group_in_name`, `ms_data_group_out_name` | Group of a Measurement Set that is read, written |
| `image_data_group_in_name`, `image_data_group_out_name` | Group of the image that is read, written |
| `..._out_modified` | The roles that have a new variable in the output group |
| `processing_set_data_group_name` | The group that is read in each Measurement Set of a processing set |

A function with two groups of the same side adds the role at the end:
`ms_data_group_in_observed`, `ms_data_group_in_model`. The groups of the image
are `residual`, `model` and `restored`.

## Polarization

The gridders work with correlations. The deconvolvers work with Stokes
parameters. `transform_polarization_basis` converts between the two.

- `image_params["polarization_coords"]` is `["I", "Q"]` (linear feeds),
  `["I", "V"]` (circular feeds), both from the two parallel hands, or
  `["I", "Q", "U", "V"]`, from all four correlations. Only the necessary
  correlations are read.
- A sample with a flag in one of its correlations is not used in any of them.
  All planes thus have the same uv coverage and the same PSF.
- The image of a cross hand is complex. Stokes images are real.

## Taylor terms

- `utils/taylor_planes.py::taylor_variable` is the only definition of the variable
  `x` of the Taylor terms. Call it; do not write the formula again.
- The image channels of a continuum image are groups of the channels of the data,
  and `utils/frequency_mapping.py::make_frequency_groups` makes them. A prediction
  gives each channel of the data its own flux, not that of its group.
- With beam models `normalization/taylor_normalization.py` has all equations between
  the images of the channels and the Taylor terms. `x` of an image channel belongs to
  the mean frequency of its data, not to its centre: take `TAYLOR_VARIABLE` and
  `CHANNEL_BEAM` from there.
- A residual image has one of two names: `SKY_RESIDUAL` always has the moments, as they
  are made and stored, `SKY_RESIDUAL_ORTHONORMAL` always the orthonormal terms, which
  are cleaned. `turn_taylor_residual` turns one into the other in the same memory. With
  natural weights all orthonormal terms have the same noise and are not correlated; for
  other weights take `LARGEST_ORTHONORMAL_NOISE`. The model has Taylor terms:
  `orthonormal_to_taylor_terms` makes them from what the clean finds.
- Far from the pointing only the lowest channels see the sky. There a term that the
  data do not determine is left out of the cycles, and `count_taylor_terms` tells which
  terms are good enough for the flat sky images. A term counts in whole areas, and an area
  needs a place where the noise of the term is small, as each pointing has one. So the ring
  in which only the first sidelobe of the high channels sees the sky does not count.
  `limit_terms_at_beam_ends` lowers this number where beam models end inside the image:
  only the primary beam has their ends.
- The terms of a source whose spectrum is no polynomial are not those of the expansion
  about the reference frequency. They are the polynomial that fits the spectrum best with
  the weights of the image channels, which change over the image. Compare a restored image
  with `taylor_terms_of_sky.py`, which finds these terms for a known sky. It needs the sums
  of the setup (`WEIGHT_SUMS`), which `combine` drops: keep them before.
- For the same reason the ratio of the first two terms is not the spectral index.
  `spectral_index.py` finds the power law whose terms in this image are nearest to the
  restored ones, and the error of its index from the noise of all terms. A pixel without a
  good index has NaN: an image of pure noise has no index anywhere.
- A `restoring_beam` larger than the PSF lowers a source in the residual more in the high
  channels than in the low ones, so `L` does not give its Taylor terms any more.
  `normalization_at_restoring_beam` has the matrices for them and for their noise, from the
  values that the PSFs of the image have at their centre after the same convolution
  (`peaks_at_restoring_beam`). Without this the index of a source that is only in the
  residual is wrong by -0.4 for 1.1 times the beam and by -1.7 for 2.2 times. It needs all
  Taylor orders of these PSFs, of which the setup of an image with regions makes only the
  first if it gets no `restoring_beam`.

## The exact PSF subtraction

`exact_psf_subtraction` (cube, Hogbom) subtracts a PSF of twice the image size.
This PSF is not in `img_xds`, because its coordinates are different. It goes to
the deconvolver as `deconvolve_params["subtraction_psf_cube"]`. The fit of the
beam and the restore use the PSF of the image size.

## Primary beams

- Cube and continuum imaging use the exact Airy disk of the antenna by default,
  as the power beam (`ipower=2`). The two are the same beam.
- `casa_airy` is the beam of CASA, which is wrong. It is only for comparisons
  with CASA, and a user must ask for it.
- The diameters of the dish and the blockage that a user does not give come from
  one lookup, `antenna_beams/beam_models.py::airy_disk_diameters`, by telescope
  and physical dish. A driver adds them once, for all tasks
  (`complete_primary_beam_params`, `resolve_continuum_primary_beam`). An antenna
  that is not in the table, or an array with more than one kind, is an error.
  With `beam_models` nobody looks them up: the next section has the primary beam.
- The corrected image is `(M / P) * B + R / P`: divide the model `M` and the
  residual `R` by the primary beam `P`, then convolve the model with the clean
  beam `B`. For Taylor terms the division is that of polynomials. CASA divides
  after the convolution, which is wrong beside each source
  (`test_primary_beam_corrected_restore.py`).

## Beam models of the antennas

With `beam_models` each antenna has its own beam, with its own pointing and
parallactic angle. A cube and a continuum image (`ImagerContinuumMvcWideField`, which
`imager_name` selects) do the following in the same way.

- The setup makes the response of the antennas and the weight matrix once
  (`wide_field_products.py`). They go to the residual update in `setup_products`.
- `make_weight_sums` can work on parts of a band, whose sums are then added. Give each
  part the axis of all image channels and the highest frequency of the band
  (`raster_frequency`), so that all have the same raster.
- The model visibilities are the exact sum over the pixels of the model
  (`predict_sky_model.py`). If there are more than `n_dft_pixels`, a degridder
  predicts the faint ones (`degrid_sky_model.py`), whatever gridder makes the
  images. The gridder makes only images. It needs no beam and its errors do not
  stay in the result, because the residual goes to zero. For the same reason a
  small residual does not show a wrong weight matrix.
- The errors of the predicted visibilities stay in the model, and the residual does
  not show them. So the degridder has tables of the beams of its own, at the
  frequencies of the data, and each prediction measures its error with the exact
  sum: `gridded_prediction_error` in the record of the deconvolution. Most of it
  comes from the mean pointing and the mean parallactic angle that the degridder
  takes for two antennas.
- These tables are large. They are made, used and dropped for one channel of the
  image after the other, and at most 2 GiB of them are in the memory, unless one
  alone has more (`groups_of_tables`).
- `predict_taylor_sky.py` predicts a sky with Taylor terms, a list of pixels in the
  place of an image cube, with the flux densities of each channel of the data. Its
  degridder (`degrid_taylor_sky.py`) predicts some channels at once, which share the images
  of the Taylor terms and their FFTs: the visibilities of a channel are the sum of those of
  the terms, each times `x^t`. The images are lists of pixels (`PixelImages`), and the
  visibilities have the memory that full images would need. Do not make the image of each
  channel: with 1000 channels of the data the FFTs then take more time than the samples.
  The degridder has tables at some frequencies only, and a channel takes the two beside it
  with the weights of a linear interpolation. The beams themselves give these
  frequencies (`groups_of_tables(..., is_interpolated=True)`): with a fixed distance the
  error is larger than the tolerance where a beam model has a bend, which is at each of
  its own frequencies. The two tables of a channel have at most 2 GiB together.
- The degridder leaves out the mean over a wide channel or a long integration. With these
  effects the direct sum of a sky with Taylor terms gets the pixels of the largest error, the
  brightness times `error_of_pixels`. A galaxy of 33000 pixels with sources up to 35 arcmin
  away, seen by the A and B configurations of the VLA, needs four times fewer pixels in the
  sum for the same accuracy.
- The default of `n_dft_pixels` depends on the visibilities of a whole channel
  (`resolve_visibility_prediction_params`). So the check of the application finds it, and
  all tasks get the same number.
- Strong sources outside of the image are subtracted from the data before the
  cycles (`simulation/subtract_sky_components.py`): the model has only the pixels
  of the image, and their sidelobes would stop the cycles.
- A source between two pixels needs many components of both signs, and the cycles
  repair their errors slowly. So the sky model can have a list of point sources beside
  its pixels, at any places and for each channel
  (`visibility_prediction/point_source_list.py`). Its flux densities are those of the
  sky itself, not times `PRIMARY_BEAM`, with Q and U relative to north, also during the
  cycles. The exact sum predicts all listed sources, at any distance from the centre of
  the image. A shortened change of the model shortens the change of the list, and the
  best model has the list of its cycle. `imaging_conclude/add_point_sources.py` puts the
  sources into the restored images, with `PRIMARY_BEAM` at their exact places. The restore
  and the primary beam correction call it, so an image that is restored again keeps them.
- With `max_point_sources` above 0, the default with `beam_models`, each model update first
  fits all sources of the list to the residual image and looks for new ones
  (`model_update/fit_point_sources.py`). The deconvolver cleans what is left. The fit uses
  the PSF of the image or of a region and splines between the pixels. What it does wrong is
  in the next residual image. So an error of the fit costs a part of a model update, and it
  does not stay in the images. A new source takes over the components on the pixels beside
  it, so no flux is counted twice.
- Where the PSF of a source is not that of the fit, the fit leaves false peaks all over the
  image. The deconvolver must not clean them, because false components beside a source hold
  up its fit. So the fit returns the level for the deconvolver, also for the regions of a
  mosaic, which can be above `threshold_per_cycle` of cycle control.
- A test about components on pixels needs `max_point_sources: 0`: with the default the
  sources of the tests are in the list, also those on pixels.
- The residual, the model and the apparent restored image are the sky times
  `PRIMARY_BEAM`, with flat noise. The attribute `sky_convention` of an image of
  the sky is `flat_noise`, or `flat_sky` after the primary beam correction.
- `PRIMARY_BEAM` is 0 where the beams of the antennas have ended. The residual
  does not tell anything about the sky there, so no component may be there: the
  masks and the prediction leave these pixels out.
- During the cycles Q and U refer to the axis `m` of the image, carried from its
  centre to the pixel. A source then has one angle in all sidelobes of its image,
  as a model update subtracts it. `imaging_conclude` restores in this frame, too,
  and turns all images to north at the pixel once at the end
  (`polarization_to_north.py`). Until then they have the attribute
  `linear_polarization_axis`.
- Each source has its own PSF. A model update that cleans below the difference
  adds false components, so cycle control has other defaults
  (`WIDE_FIELD_CYCLE_CONTROL`). So has the automatic mask (`WIDE_FIELD_AUTO_MASK`):
  it starts at 2 times the largest sidelobe, because a model update does not look for new
  sources deeper, and always takes the strongest unresolved source. It also takes the
  negative sources of Q, U and V. With the levels of `tclean` it is empty where the largest
  sidelobe is above 0.25, as in a snapshot.
- So each model update leaves half of every source, and a field with many sources would
  need many updates. `model_update/model_update_levels.py` cleans the point sources that
  the sky model has already deeper (`refinement_fraction`), and looks for new ones in
  small steps. A component in extended emission is no point source: cleaned deeper, it
  would get the flux of the pixels beside it. So would one beside a source that lies
  between the pixels. The slope of the residual shows how far away the source is. The fit
  of the list tells point sources with the same function (`look_for_point_sources`). The
  deconvolver gets each step as a mask and a level, so its kernels know nothing of this.
  Only for deconvolvers that clean single pixels: Asp gives a source components of another
  size in each update.
- The beams turn a part of Stokes I into Q, U and V, so no plane is cleaned below a part of
  the highest level of its channel (`polarization_threshold_fraction`). Where this level does
  not fall any more, waiting does not help: the part gets smaller (`_follow_levels` in
  `cycle_control.py`).
- Because each source has its own PSF, a change of the model can be too long, most of all
  where the emission is extended: then the residual grows from cycle to cycle. `imaging_cycle`
  calls `remember_model_step` before each model update and `take_model_step` after the
  residual update that follows it. The two residual images tell the best part of the
  change, for each plane alone. A shortened plane has a residual image that is mixed
  from the two, and the visibilities of the whole change. So a run that ends with a
  shortened change makes one more residual update. The places of the listed sources come
  from Stokes I. So a plane of Q, U or V whose pixels did not change keeps the same part of
  the change as Stokes I. A change without a useful part ends the cycles of a plane. With
  a list only the second one after the other does, because the first can be a single wrong
  source.
- Old sky models and the one of now are lists of the pixels with flux
  (`residual_update/sky_model_pixels.py`), and so is the sky model while a residual image is
  made. The old residual image is needed as a whole. So the model update of a mosaic with
  regions leaves it as it is and works on copies of its planes (`keep_residual`), of the
  large ones one after the other. With listed point sources all planes are copied: their fit
  needs them at once.
- With beams that turn fast on the sky the images do not see that a change is wrong.
  So each residual update writes chi squared of the visibilities into the image, for
  each channel, once with their weights (`CHI_SQUARED`, for the record) and once with the
  imaging weights (`CHI_SQUARED_IMAGING`), because a model update makes this one smaller. A
  channel in which it grows in two model updates one after the other gets the best model
  back that it had (`return_to_best_model` in `chi_squared.py`). Two levels of a model
  update go deeper than one, so a channel that has them goes on with one; else it stops.
  After a shortened change it is chi squared of the whole change; that of the part that is
  left is estimated from it, from the one before, and from the two residual images
  (`squares_after_part`). A run that ends without reaching its threshold also gives the best
  model back.
- `config_check/wide_field.py` compares the data with the image, the beam models
  and the gridder before anything changes. The attribute `measurement_equation`
  of the image has its result: what was assumed and how far the beams were used.
  After the cycles `utils/wide_field_record.py` adds to the convergence record what
  they could not do: a channel without a valid sample, a strong source below
  `primary_beam_limit`. A run logs each of these warnings once, for all its channels.
- `data_effects` names the effects of measured data that the prediction has. The caller,
  in a run of the application its node task, gives the data what they need before the
  cycles (`add_data_effects`). `check_wide_field_data` compares the two. The exact
  prediction has all effects, of the sky model, of the known sources and in the PSFs of
  the regions of a mosaic. The gridders and the degridder have only the scale of the
  baselines, and the weight matrix the apparent beams, but not the means over a channel
  and an integration, or the smoothing of channels. So the PSF of a field and the primary
  beam are not exactly those of the data: the cycles correct it, as other errors of the
  images. For a report `utils/data_effect_rows.py` tells how much each effect changes the
  image of a source if it is not corrected.
- A small residual does not prove that the model is right. Tests compare the
  model and the restored image with the true sky (`exact_small_field.py`,
  `exact_small_continuum.py`, and `exact_small_mosaic.py` for several pointings).

## Continuum images with beam models

`ImagerContinuumMvcWideField` makes the images of one group of channels after the other
and adds them to sums:

- `taylor_setup_sums.py` has the sums of the setup, and makes the PSFs, the matrices and
  `PRIMARY_BEAM` from them; `taylor_sky_sums.py` has those of a residual update. The
  sums of two tasks are added. Whatever one factor for the whole band changes is applied
  after that: a task does not know the band. The attribute `taylor_terms` of the sums of
  the setup has the arguments of `make_taylor_normalization`, which refuses others.
- `TAYLOR_SKY_SUM` has the moments of the residual times the weights, without a division
  by the beam. The images of Taylor terms are made from it once, after the sum.
- A gridder that applies the beams (`aw_projection`, `a_projection`) gets its tables once
  for each image channel, from all data of it (`make_gridder_tables`), with the size of the
  uv grid (`keep_uv_grid`). Each residual update of these data, or of a part of them, takes
  these (`setup_products["gcf_xds"]`). Then the sums of the parts are those of all data to
  1e-7. With tables from its own data a half of them differs by 2.5e-6: another mean of the
  antennas gives another round beam, and another grid other errors of the interpolation. The
  images have this beam already, so the sums over the channels are without it
  (`applies_beam` of `make_taylor_setup_sums`).
- The round beams of all image channels end where that of the lowest frequency has its first
  minimum (`lowest_frequency` of `make_round_beam`). At the edge of the image only the low
  channels have a source in their main beam, but the data of the high ones have it in their
  sidelobes. With beams that end at their own first minima the images say nothing about the
  high channels there: the terms of the source take values that fit the low ones only, and
  the wrong visibilities of the high ones disturb the other sources. With three terms the
  cycles then diverge for sources at a primary beam below 0.08. The Jones matrices of the
  tables with `mueller_selection` reach far enough. Which integrations a channel uses is
  still decided by the first minimum at its own frequency: data that are left out disturb
  nothing.
- `CHI_SQUARED`, `CHI_SQUARED_IMAGING` and `N_VALID` count the samples that the gridder
  uses, of all correlations, for each image channel. For the right sky model and right
  weights the first one is twice the number.
- A sample that one correlation cannot use is left out in all of them, before the
  weighting (`leave_out_unusable_samples`): the matrices of the weights need one set of
  baselines for all correlations.
- One mask holds for all Taylor terms of a plane. `make_auto_mask_taylor_terms` makes it
  from the first term in Stokes I and from all in Q, U and V: with a rotation measure
  their mean over the band can be 0. The sidelobe level comes from the largest term.
- A Stokes plane is cleaned where, and as long as, the size of all orthonormal terms
  together (`size_of_terms`) is above its level. The steps of `model_update_levels` see all
  of them at once, too, and the flux of the components in the same terms.
- `update_taylor_sky.py` cleans each region of the image with the PSFs of a source in it
  (`clean_terms_by_regions`) if the products of the setup have `regions_xds` and `read_region`.
  Without them it takes those of a source at the centre for the whole image. The PSFs of other
  places differ from them the more the farther out they are, by 0.05 of the peak at 0.76 of the
  primary beam and by 0.3 at 0.1. The next residual updates take away most of what this leaves,
  but a source far out can get false components around it. More updates do not remove them, and
  the residual does not show them: tests count the pixels of the model. In a test ten fields
  with 20 sources, three terms, no noise and 3.4 pixels in the major axis of the clean beam
  ended at 1e-8 to 6e-8 of the brightest source after 16 updates with boxes about the sources.
  With half of the integrations nine of them ended below 1e-6 and one at 4e-5, with 30 false
  components. With regions of half the width of the beam all 20 ended at 1e-9 to 4e-8, with one
  component pixel for each source. With boxes, ten fields with 6.7 pixels ended at 3e-9 to 4e-8
  and four with 10 pixels at 4e-9 to 6e-8, and nine of these with the automatic mask at 3e-11
  to 5e-10.
- Such fine pixels need `merge_components.py`. The sidelobes of other sources move the peak of
  a faint one, and its first component can be a pixel beside it. What that leaves puts the next
  ones on the other side, and the deep level leaves such pixels out. So a model update with two
  levels first gathers the components around a point source at its pixel. Without that four of
  the ten fields with 6.7 pixels and all with 10 ended above 1e-6, with up to 523 component
  pixels. So did four with a beam of 9 x 4 pixels, as fields low above the horizon have it, and
  with it they ended at 9e-9 to 5e-8. More than four component pixels within one clean beam
  count as extended emission, so two sources in one clean beam can keep false components. An
  image cube does not have this step.
- Each region drops the components beside it and has one turn for a level, so extended emission
  goes down more slowly in the first updates than with one set of PSFs. More turns help only
  these updates. Near the centre, where one set is right, it stays as good or better: a
  Gaussian of 9 x 6 pixels at 0.96 of the primary beam, cleaned with two terms and scales, had
  2e-4 to 3e-4 of its brightest pixel left after 14 updates, and 1e-4 without regions. At 0.8
  of the primary beam it had 3e-4 left with regions, and 2e-3 without, with errors of 3e-3 and
  2e-3 in the first restored term. A Gaussian of 20 x 14 pixels, which covers most of the beam,
  converges only with regions. Allow ten updates for 1e-3 of the peak of the image.
- `taylor_region_functions.py` makes the PSFs of a region, one for each order of the Taylor
  Hessian, without visibilities: from the weights of all image channels
  (`make_region_weights`, one number for each integration, baseline and part of a channel,
  about 0.1 GB for a large observation) and from what the beams leave of them at the place of
  the region (`TAYLOR_FIT_WEIGHT`). At a source they are 1, 0 and 1 for the orders 0, 1 and 2.
  The factor beside them turns the orthonormal terms of the residual into the moments that a
  deconvolver takes.
- All Stokes planes clean the regions in one order, and only the PSFs of one region are in
  memory. `read_region(region)` gives them. The caller makes this function, so no processing
  function knows where the PSFs are kept.
- The PSFs of a small continuum image are whole, up to 2.5 GB for all regions. For one
  channel the window follows the cube limit of 32 MB. In a larger image the PSFs are
  three regions wide, but reach at least eight clean beams to each side. With few channels and
  integrations the sidelobes are strong farther away, too, and what bright sources leave there
  can become false components. `make_regions` measures them in the PSF of the image, and warns.
- A point source is wider than the clean beam where the antennas see it at the low
  frequencies only, or if its spectrum falls. What tells it from other components needs this
  width (`point_source_width`).
- The sky model is `sky_xds`, a list of pixels with the Taylor terms of the true sky.
  `update_taylor_sky.py` adds to it, `predict_taylor_sky.py` predicts from it, and
  `install_taylor_sky` makes an image from it at the end. After a model update it also has
  what the next call needs to judge the change: the change in the terms of the residual,
  and the sky model of before.
- `model_update_continuum_wide_field` has all that follows a residual update: how much of
  the last change stays, whether the best sky model comes back, mask, statistics, stop
  test, model update. The two rules for a sky model that gets worse are those of a cube
  (`take_taylor_model_step`, `return_to_best_taylor_sky`). All image channels have one sky
  model, so here they are one channel, and all Taylor terms of a Stokes plane keep the
  same part of a change.
- Each imaging cycle is a graph of its own. So this function cannot make a residual update
  once more, as `imaging_cycle` does. It returns the `outcome` `"repeat"`, and its caller
  makes it. The caller also keeps the residual image of before: this one is as large as the
  image, while the states that go from call to call are small.
- It changes only the image and leaves the states of its caller as they were, so that a task
  that failed can run again.
- `imaging_conclude_continuum_wide_field` makes all images after the last residual update:
  that of the sky model, then the restored Taylor terms and the spectral index
  (`restore_taylor_sky.py`), at the end the moments of the residual, and Q and U of all of
  them relative to north. Call it once: only here are Q and U turned. For I, V, and Q with U
  one after the other it needs half of the memory, and every bit is the same.
  `restore_continuum_image` refuses these images.
- The imagers without beam models refuse the products of those with them
  (`refuse_beam_model_products`), and take any other argument as before.
- `ImagerContinuumMvcMosaic` has the same stages for several pointings: see the next section.
  The functions of a continuum image take the mode from the imager
  (`config_check/common.py::continuum_imaging_mode`).

## Several pointings in one image

All pointings of a mosaic share the tangent plane of the image, so one uv grid
is enough. A gridder that applies the beams (`applies_beam`) multiplies the image
of each visibility by the beam at its pointing. These are `aw_projection` and,
without the w term, `a_projection`. They share the functions of
`gridders/aw_projection/aw_projection_image.py`: for each w layer the kernel, the
FFTs and the factor of the layer.

- `image_cube_mosaic` runs the imaging cycles of one field with `ImagerCubeMosaic`. The
  caller, in a run of the application its node task, prepares the data in this order:
  `add_observation_geometry`, `add_data_effects` (the motion of the antennas comes from
  neighbouring integrations), `find_times_that_reach_image`, `drop_times_outside_image`,
  `subtract_sky_components`, `join_measurement_sets`.
- `join_measurement_sets` is there because a mosaic often has a Measurement Set for each
  field, and each of them takes its own time in every stage: the small mosaic of the tests
  needs four times as long with one for each of its 27 times. The images are the same
  without it.
- `config_check/mosaic.py::find_times_that_reach_image` decides, and nothing else, which
  integrations a channel uses: those whose beams reach the image at its frequency. In the
  setup of `ImagerCubeMosaic` the others lose their weight in this channel (NaN). So the
  PSF, the weight matrix, the noise and the gridder count the same samples. The node task
  also takes them out of the data of a channel before it is imaged: the images are the
  same to the last bit for each division into tasks.
- `ImagerCubeMosaic` runs the stages of one field and has three methods of its own. Its
  setup first makes the data group `tangent_plane`, from the group of the user, and its
  residual updates grid this group. So the data group of the user keeps its variables.
  Its setup also makes the PSFs of the regions, and its model updates clean with them.
- `ImagerContinuumMvcMosaic` makes a continuum image of all pointings, with one
  `PRIMARY_BEAM` for the whole band. Its setup and its residual updates also make the data
  group first, with the same function (`add_mosaic_data_group`), and then run those of one
  field. The parts of the data that a graph gives to its tasks can lack a Measurement Set,
  and then a beam. So the setup, which has all data of an image channel, finds the radius of
  the beams that decides which integrations reach the image (`LARGEST_POINTING_DISTANCE` in
  the tables of the gridder), and every residual update takes it (`beam_radius` of
  `find_times_that_reach_image`). A part of which nothing reaches the image is left out.
- The PSFs of the regions of a continuum mosaic come from the weights, as those of one
  field. A gridder with a beam multiplies the image of each pointing by its beam at the
  pixels. With one phase centre the normalization takes this factor out again. With several
  it stays in the side lobes: `make_taylor_region_functions` gets the round beams of all
  image channels for it (`join_round_beams`).
- The prediction needs the baselines about the phase centre of each time. The group
  `tangent_plane` has them under the role `uvw_phase_center`.
- The prediction holds the direction of each pixel from each phase centre, except in
  single precision with `vis=fast` or `vis=gpu`: these calculate it themselves
  (`kernel_makes_direction_offsets`).
  `image_point_sources` gets the number of phase centres (`n_phase_center`) and makes
  its blocks of pixels small enough: 32 MB for each.
- With the GPU kernels the steps over all pixels of the image take most of the time of a
  residual update: the normalization, `transform_polarization_basis`,
  `apply_flat_noise_matrix`. They run in `processing_function_threads`. Do not read the
  whole image for each Measurement Set: the prediction searches the model once and gives
  `image_point_sources` the pixels with flux (`selection`).
- The PSF of a mosaic is that of the weights times the overlap of two round beams
  (`mosaic_beam.py::apply_beam_overlap`): the side lobes of a source end where no
  pointing sees both places. The setup does this before it fits the restoring beam. It
  is the PSF of the middle of an even mosaic. With one phase centre the PSF is that of
  the weights, as in the imager of one field.
- Each source of a mosaic has its own PSF. In the small mosaic of the tests they differ
  by up to 0.14 of the peak, more than the largest side lobe of the PSF of the image
  (0.11). With this PSF for all sources the cycles diverge there if a model update cleans
  down to the side lobes. So the image has regions, squares of half the width of the beam
  (`psf_region_size`). `config_check/mosaic.py::psf_region_size` gives the default from the
  highest frequency of the image. A run in parts calls it once, for the whole cube: each
  channel alone would have regions of another size.
- The PSF of a region is the image of a source in it
  (`make_region_point_spread_functions.py`): predicted like the sky model, and gridded by
  `make_residual_image`, as in a residual update. So it has what the residual image has.
  Only the cross-hands are left out: they double the time, and all that they bring back into
  Stokes I is the square of the leakage. The source is at the mean place of the pixels that
  a beam reaches. Its window is three regions wide, so the PSFs of a channel take about the
  memory of nine image planes. A wider one saved no cycle for point sources and for extended
  emission inside the image, with levels of at least half of the peak. What a source leaves
  farther away waits for the next residual update. With half of the flux in extended emission
  beside the image and levels down to 0.05 of the peak, windows diverged in 6 of 19 tests, and
  with four regions or more in none. A mosaic whose whole PSFs need at most 32 MB for a channel
  keeps them whole. In a test with six antennas and three integrations the side lobes far from a
  source had 0.9 of the peak: with windows of three regions the first model update made chi
  squared larger, with whole PSFs four times smaller.
- `model_update_by_regions.py` cleans the regions one after the other, each in a window
  that is half a region larger on each side. A continuum image with beam models takes the
  same turns (`clean_terms_by_regions`). Three rules keep the errors small, and the
  tests at the corner of four regions need them. The deconvolver cleans the whole window,
  but only the components inside the region stay. All regions of a plane have one level,
  from the largest side lobe of all their PSFs (`MAX_SIDELOBE_ALL_REGIONS`). And the
  response of what stays is subtracted from the whole image (`subtract_response.py`: a few
  components as shifted PSFs, many by FFTs, with `fft=gpu` on the graphics card).
  Only cycle control reads this side lobe: the automatic mask, which takes that of the PSF
  of the image, would leave out sources.
- Asp takes a PSF with as many pixels as its image. So its window has a border outside
  the mask and is twice as long on each axis, 16 regions in all, with about 55 bytes of
  memory for each pixel in single precision and 80 in double. Without the border the side
  lobes of a component at one end of the window stay at the other end. Asp cleans them as
  sources, and the model update can diverge.
- A window that diverges is cleaned again up to its smallest residual. If its components
  were all dropped, the next model update would do the same. If they were all kept, the
  whole image could diverge. The record has the number of these windows
  (`n_diverged_windows`), without those of a step at the known point sources: its few
  pixels tell nothing about the depth of the model update. `max_cycles_divergence` counts
  such a model update only if the residual of the plane did not get smaller.
- The PSF of a region is moved to each source of the region, so it is made for places
  beside the image, too. The weight sums get a `margin` for them. The image itself keeps
  the normalization without the margin: `PRIMARY_BEAM` does not depend on the regions.
- `make_wide_field_products` makes what `grid` reads beside the data, from
  `beam_models`: `tangent_plane_geometry_xds` in each Measurement Set, and
  `gcf_xds` in the products. That is the dataset of the gridder's own
  `make_gcf_xds` with the round beam at the channels of the image
  (`ROUND_BEAM`) and the table of `make_aw_term`. The weight matrix gets the same
  beam. Without these products the gridder does not work, so
  `config_check/gridding.py::check_beam_of_gridder` refuses it in functions that
  have no `beam_models`.
- The gridder must do what the weight matrix assumes. It takes the beam at the
  mean pointing of the two antennas, looks it up for the frequency of the data,
  and gives all correlations of a sample one weight. Its normalization is the sum
  of the weights without the beam. Test the product of both, not the residual:
  the image of a source is its flux times `PRIMARY_BEAM`
  (`test_wide_field_products.py`).
- `add_tangent_plane_data_group` makes the data group `tangent_plane`, with the
  baselines for this plane. `add_tangent_plane_geometry` keeps the phase
  centres, the pointings and the axes of the antennas in the sub-dataset
  `tangent_plane_geometry_xds`. All directions there are in the axes `l` and `m`
  of the tangent point.
- North has another direction at each pointing. So this gridder turns Q and U
  into the axes of the tangent plane before it adds the pointings.
- `make_weight_sums` needs the beam that the gridder applies: `round_beam`, or
  `gridding_mueller_selection` for the Jones matrices. The beam only sets the
  weight of each pointing: the normalization takes it out again. So one round
  beam for all antennas (`mosaic_beam.py::mean_round_beam`) makes the image less
  sensitive, but not wrong. Each antenna counts with the weights of its data, so
  the image does not depend on how the data are divided into Measurement Sets. The
  beam must end without a slope: `make_normalization` interpolates its square with
  splines, which swing below zero behind a kink.
- The beams of a gridder go on beyond the ends of the beam models, as those of
  the weight matrix (`antenna_response_without_ends`). `cut_primary_beam` puts the
  ends into `PRIMARY_BEAM` at the pixels. It gets the same beam of the gridder as
  `make_weight_sums`, which weights the baselines. A gridder's beam that ends where
  the antennas have power lets the splines swing, and the cycles diverge.
- Give the weight matrix exactly the beam of the table (`beam_models_of_table`),
  not the best beam. The table has one frequency for each channel of the image,
  and the data beside it get this beam, scaled with the wavelength. With the
  beams at the frequencies of the data the fluxes were wrong by 5e-3.
- `beam_grid_size` gives the size of the uv grid. Leave out the times whose
  beams do not reach the image first. A beam can reach the image in the lower of
  two channels only: the higher one does not grid this pointing.
- `make_aw_term` makes the convolution function: the round beam, or the Jones
  matrices of each pair of beam models that a baseline has, together with the rest
  of the w term in a w layer. One table serves all pointings, parallactic angles
  and uv grids.
- The predictions need the ends of the beams. A beam that ends with an edge, as an
  Airy disk with `max_rad_1GHz`, or with a kink, as a beam polynomial, has a wide
  transform. `make_aw_term` tests the steps and the support of a table before it
  makes it, and refuses a table that would need more than 2 GiB (`MAX_TABLE_SIZE`)
  for its tolerance. The prediction then takes the exact sum. Never cut a table to
  make it fit: an image shows nothing of the error.
- An application needs the memory of a task before it reads the data
  (`distributed_applications/imaging/task_memory.py`). `aw_projection_sizes` gives the
  size of the uv grid, for `gridder_bytes`, and that of the tables; `degridder_bytes`
  all that the degridder needs. `region_psf_bytes` and `model_update_by_regions_bytes`
  are for the regions of a mosaic. For those of a continuum image the first one needs
  `n_taylor_terms`, and `clean_terms_by_regions_bytes` takes the place of the second.
  `deconvolver_bytes` is for another model update, `fit_point_sources_bytes` for the fit of the
  listed point sources, and `auto_mask_bytes` for an automatic
  mask. When one of these steps gets a new array, count it there, too: the tests compare the
  numbers with measured peaks.
- `aw_projection_grid` and `aw_projection_degrid` call the kernel `aw` of `kernels`:
  the C++ reference, or its fast version, which is 3 to 7 times as fast.
  `aw_projection_grid_numpy` and `aw_projection_degrid_numpy` are the oracle of the C++ one:
  change both together. The docstring of their module has the equations and the
  factors that belong to the image of a w layer.
- The loops over the w layers are functions of arrays: `aw_projection_image` and
  `aw_projection_predict` for the beams, `w_projection_image` and
  `w_projection_predict` for the gridding kernel. They take any number of
  Measurement Sets, and a factor for each image and channel, for Taylor terms. The
  methods of the gridders read and write the Measurement Sets, and call them.
- These functions are also the kernels `aw_image` and `w_image` of `kernels`, with a
  version for the GPU each (`_kernels/gpu/aw_image.py`, `w_image.py`). A change of the
  layers or of the factors of the pixels belongs into both, and in `cuda/layers.cu`.
- `gridder_bytes` counts the main memory of these methods from the sizes of the image, the
  uv plane and the data. Count a new array of one of these sizes there, too: the test
  compares the numbers with the resident memory (`test_gridder_bytes.py`).
- The FFTs of the layers have no shifts, which take longer than a large FFT in threads:
  `centred_image=False` of `ifft_uv_to_lm` and `fft_lm_to_uv`. They also leave out the
  rows without pixels and the columns without samples. `utils/image_blocks.py` gives the
  places of the pixels, and runs a function for blocks of them in threads. The signs
  that replace the shifts belong into the factor of the pixels.
- The reference of the gridders is `GridderPointingImages` in `tests/`, a direct
  sum. It is checked against a calculation with vectors.
- Compare a gridder and its degridder with an independent calculation, each for
  itself. The adjoint test does not see two exchanged antennas or a wrong turn
  of Q and U.

## Configuration checks

`config_check/` has all checks of imaging parameters. Its
[README](config_check/README.md) describes them.

- `check_residual_update`, `check_model_update` and `check_driver_workflow` do
  not call each other. `check_config` calls the three.
- A check does not change the configuration and does not add defaults.
- Each public function checks its parameters if `input_checked=False`. After
  its own check, a function passes `input_checked=True` to the functions that
  it calls. Pass it only with parameters that did not change.
- `input_checked` is for the configuration only. Checks of data, shapes and
  results always run.
- A mosaic needs `beam_models`, for a cube and for a continuum image. Its rules are in
  `config_check/mosaic.py`.

## Names in the loop

**Cycle control** (`utils/cycle_control.py`) decides between the residual update
and the model update if an image needs another cycle. **Iteration control** is
the stop test in the deconvolver. `threshold_per_cycle` and
`max_iter_per_cycle_updated` are the limits that cycle control gives to the
deconvolver.
