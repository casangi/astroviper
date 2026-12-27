# Image quality metrics

AstroVIPER computes the image quality metrics behind the CASA pipeline's
imaging quality assessment: measurements made on the images while they exist.
References are to the CASA pipeline at commit 0091d599c with CASA 6.7.6, with
paths relative to the pipeline repository root.

The metrics are telescope neutral. A number that defines how something is
measured, such as the primary beam levels of the annulus or the continuum
channels, is passed in by the caller and has no telescope default. AstroVIPER
computes no scores: turning metrics into scores, thresholds and messages is the
caller's job.

## Metrics

| AstroVIPER | Pipeline | Pipeline code |
| --- | --- | --- |
| `primary_beam_annulus_limits` | `pblimit_image`, `pblimit_cleanmask` (`pblimits`) | `pipeline/hif/heuristics/imageparams_base.py:1533-1569`, called at `pipeline/hif/tasks/tclean/tclean.py:1204-1206` |
| `calculate_primary_beam_annulus_statistics` | the per channel `ia.statistics` of the image without primary beam correction in the annulus | `pipeline/hif/heuristics/cleanbox.py:219-332` |
| `summarize_primary_beam_annulus_rms` | `image_rms`, `image_rms_min`, `image_rms_max` and the per Stokes `image_rms_iquv` | `cleanbox.py:339-375`; the ALMA image score divides `image_rms` (Stokes I images) or `image_rms_iquv[0]` (other images) by `dr_corrected_sensitivity` (`pipeline/hif/tasks/tclean/qa.py:113-120`), the VLA continuum score is a linear score of the maximum of the corrected image over `image_rms` (`qa.py:77-79`), and VLASS images and VLA cubes score 1.0 (`qa.py:64-75`) |
| `chauvenet_sample` | casacore `ChauvenetCriterionStatistics` with `zscore=-1` and `maxiter=5` | casacore 3.6 `scimath/StatsFramework/ChauvenetCriterionStatistics.tcc:99-130`, `ZScoreCalculator.cc:38-117` |

The first three functions are in
`src/astroviper/processing_functions/image_analysis/primary_beam_annulus_statistics.py`,
the last in `src/astroviper/processing_functions/image_analysis/statistics/chauvenet.py`,
which the automatic mask and the continuum finders share.

Four modules in the same folder have no counterpart in the pipeline.
`known_sky_comparison.py` compares the restored image of simulated data with the sky
that was simulated, `noise_peaks.py` tells how high the peaks of the noise of an image
are, `bright_sources.py` finds the sources of an image and what the model and the
residual hold of them, and `taylor_terms.py` gives the noise of a continuum image and of
its spectral index. The reports of the imaging applications use them.

## Definitions

### Annulus levels

`primary_beam_annulus_limits(img_xds, nominal_annulus_limits)` reads the
primary beam at time 0, frequency index `n_f // 2`, polarization 0 and `l`
index `n_l // 2`, along `m` from index 0. XRADIO orders pixels as CASA does
(the `l` index is CASA's x, and `m` index 0 is CASA's y = 0), so this is the
pipeline's sample `pb[nx // 2, i, 0, nf // 2]`. When the value at `m` index 0
is above the nominal lower level, compared in double precision, the levels are
the values `n_m // 20` and `2 * (n_m // 20)` pixels from the edge (the
pipeline's `int(0.05 * ny)`); otherwise they are the nominal levels. The
pipeline passes `(0.2, 0.3)` and tests the edge against 0.2. When the edge is
above the lower level, an image with fewer than 20 pixels along `m` gets equal
levels, an empty annulus, as in the pipeline.

The pipeline also keeps its nominal levels when the edge pixel is masked, and
otherwise walks past zero pixels to the first nonzero one. `tclean` masks and
zeroes the primary beam at and below `|pblimit|`, which is at most 0.2 in every
pipeline imaging mode, so neither branch changes the result; here a zero or NaN
edge keeps the nominal levels. Some VLASS modes replace the lower level by a
constant (`pipeline/hif/heuristics/imageparams_vlass_single_epoch_continuum.py:305-312`),
which is the caller's choice.

The function reads the middle channel of the dataset it is given. A block of
channels has its own middle channel, so callers pass the whole cube or its
middle channel.

### Annulus statistics

`calculate_primary_beam_annulus_statistics(img_xds, annulus_limits, mask_union)`
measures every `(time, frequency, polarization)` plane of the image of the data
group (default `restored`) in the pixels where the plane's own primary beam
lies strictly between the two levels, compared in double precision as in
CASA's mask expressions, and where the image is finite. The pipeline measures
the restored image of its last `tclean` run without primary beam correction
(`.image`, or `.image.tt0` for multi-term imaging; `cleanbox.py:33-36, 155-162`).

In memory, the cube imager's `restored` group names that image, its primary
beam and its mask, unless `restoration_output="primary_beam_corrected"`, which
keeps only the corrected image. In an image store the `restored` group names
only the restored image, the primary beam is in the `residual` group, and the
mask is written only when `image_data_variables_keep` asks for it; to measure a
stored image, a caller adds a data group that names the restored image, the
primary beam and the mask.

The selected pixels are clipped with Chauvenet's criterion and reduced to
CASA's statistics: `n_pixels` [`npts`]; `rms`, the square root of the mean
square [`rms`]; `standard_deviation` with `n - 1` degrees of freedom [`sigma`];
`median`; and `median_absolute_deviation`, the unscaled median of
`|x - median|` [`medabsdevmed`]. The pipeline's robust RMS is
`1.4826 * medabsdevmed` (`cleanbox.py:355-356`).

Each plane is measured twice: in the whole annulus, and outside the clean mask
(suffix `_outside_mask`). With `mask_union=False` each plane excludes its own
mask, which is what a node task holding a block of channels can compute. With
`mask_union=True` every plane excludes the union of the masks of all planes:
the pipeline's clean mask collapsed with `max` over Stokes and channels
(`cleanbox.py:222-237`), outside where it is below 0.1. Without a mask both
variants are those of the whole annulus, which the pipeline then measures
(`cleanbox.py:312-317`). A plane without kept pixels has `n_pixels` 0 and NaN
statistics.

The mask must be a clean mask. Without a user or automatic clean mask the cube
imager's `mask` role names a primary beam mask, true wherever the primary beam
is at least `primary_beam_limit` and not 0, while the pipeline measures the
whole annulus of an image cleaned without a clean mask (`cleanmask` `''` or
`'pb'`); callers leave the role out for such an image.

### Summary over channels

`summarize_primary_beam_annulus_rms(annulus_statistics, channel_indices)` takes,
for each time and polarization, the RMS outside the clean mask, or that of the
whole annulus when the median over all channels of the pixels kept outside the
mask is below 10, as when no channel keeps one (PIPE-541,
`cleanbox.py:297-310`). As in the pipeline, statistics without a mask never
switch (`full_annulus` is `False`). It returns the median, minimum and maximum of that RMS
over the channels of `channel_indices` (`cleanbox.py:339-362`). A repeated index
counts repeatedly, as the pipeline's `np.hstack` of its channel ranges keeps
repeats. A channel without kept pixels counts as an RMS of 0, as CASA reports
it, and the result is NaN when no channel keeps a pixel even in the whole
annulus. To reproduce the pipeline on a cube, the statistics of every channel
are computed with `mask_union=True`.

The caller maps the pipeline's continuum frequency ranges to channel indices
(`pipeline/infrastructure/utils/imaging.py:111-170`, used at
`cleanbox.py:339-353`), and passes every channel when the ranges are `ALL`,
`ALLCONT` or `NONE` and for a continuum image, which has one channel.

### Chauvenet's criterion

`chauvenet_sample(values)` makes up to six passes (`maxiter=5`). Each removes
the values farther from the mean than `z` standard deviations (`n - 1` degrees
of freedom), where `n * erfc(z / sqrt(2)) = 0.5` for the `n` values the pass
starts from. The passes stop when one removes nothing or fewer than two values
are left. The arithmetic is done in the dtype of the values; the annulus
statistics pass float64.

### Error against a known sky

`compare_with_known_sky` brings the known sky `S` (Jy/pixel) to the form of the
restored image `R` (Jy/beam). With the restoring beam `B` and the primary beam
`P` it is `T = S * B` for an image that is corrected for the primary beam, and
`T = (S P) * B` for an apparent one. An imager with beam models restores Q and U relative
to the axis `m` of the image and then turns them to north at each pixel; with
`turned_to_north` `T` gets the beam in the same way. The error of each pixel is

    F = (R - T) / peak

`peak` is the largest `|T|` of the channel in Stokes I, or in all planes of an
image without I: one peak for all Stokes planes, so that a false Q is a part of
the total intensity. Only pixels where `P` is not below the limit of the run, and
that the known sky has, are compared; not those at most one restoring beam away
from a pixel of the known sky that is not finite, whose flux nobody knows. If the
known sky goes beyond the edge of the image, what the restoring beam brings in from
there counts, too. A channel is compared with the mean of the planes of the known sky
inside of it, or with the nearest plane. The error of the model `M` alone is
`(M - S P) * B / peak`, and `(M / P - S) * B / peak` for a corrected image. It
tells how well the deconvolution found the sky, without the noise of the residual.

A point source lies between the pixels, and the pixel with its flux is up to half a
cell beside it along each axis. With a beam of 5 cells even an exact image is then up
to a third of the brightness of the source away from `S * B`. The sky image that
`simulate_processing_set` writes therefore lists its point sources with their exact
places (`visibility_prediction/point_source_list.py`). `known_point_sources` finds
those on the image, `add_to_pixels` takes them out of their pixels, and
`compare_with_known_sky` adds the restoring beam at their places, times `P` there for an
apparent image. A sky image without a list is compared as its pixels are. The sky model of
a run can list point sources beside its pixels, too (`max_point_sources`): `M * B` then
has them at their exact places (`model_point_sources`).

The other pixels of this sky image hold the integral of the brightness of extended
components over the pixel (the attribute `pixels_hold_integrals` of `SKY`). Such an image is
the sky smoothed by a pixel, its transform that of the sky times `sinc(u dl) sinc(v dm)`:
for a source as wide as a beam of 4 pixels `T` would be 1.4 % too faint. The transform of
`B` is therefore divided by that of a pixel. For a beam of 4 pixels the error of `T` is then
below 1e-5 of its peak for a Gaussian component of at least 2 pixels, 0.8 % for one of 1
pixel, and 0.2 to 0.6 % for a component with sharp edges such as a disk or an annulus; the
pixels do not tell the place of a component that is narrower than them (up to 25 %). The
pixels of a sky image without this attribute, for example of one from which data were
simulated, are point sources at their centres.

- `known_sky_error_statistics`: the peaks and the rms of `F` of each plane, the rms
  error that the noise alone gives, and two errors with their places. The largest error
  is the largest `|F|` among those that are no peaks of the noise at their place, above
  the limit of the next section. Without such an error it is the clearest one, that with
  the largest multiple of the noise at its place. The largest `|F|` of all pixels tells
  little: in an image that is corrected for the primary beam it is nearly always a peak of
  the noise at the edge of the beam. For the linear polarization `|F|` is the length of the
  difference of the two vectors `(Q, U)`, divided by the same peak. The numbers are taken
  from some rows of the planes at a time, without copies of the planes.
- `polarization_angle_error`: the rms error of the angle of the linear
  polarization, `arctan2(U, Q) / 2`, where the known linear polarization is above
  10 times the noise.
- `comparison_of_region`: the same comparison for a part of the image, with the
  peak of this part. An image with many sources needs it: the error at a faint
  source is small as a part of the brightest one.
- `rms_at_angular_scales`: what the structures of each angular scale add to the rms
  of a plane, from its Fourier transform in rings of the uv plane; the scale is one
  over the distance from the centre of this plane in wavelengths. That of `R - T`
  divided by that of `T` is the error of each scale, and that of the residual
  divided by that of `T` the part of it that is noise. Missing short baselines give
  errors at the large scales only.
- `brightest_compact_sources`: the places at which the flux of a compact source is
  compared, `R` and `T` at its brightest pixel, or with `values_at_places` at the exact
  place of a listed point source. A value between the pixels comes from a spline through
  them, which finds less than the brightness of a source with a narrow beam: 0.3 % less for
  one of 3 pixels, 5 % less for one of 2. The flux is therefore divided by what the spline
  finds for a source of 1 Jy at this place. A source is compact if at least half
  of its brightness in `T` comes from a square of 3 by 3 pixels that stands out of
  its surroundings, and is compared if it is above 10 times the noise at its place.
- `without_compact_sources` and `brightest_extended_source`: the region of the
  extended source with the most flux, found in the sky without its compact sources,
  so that a group of point sources is no extended source and a halo about a point
  source is one.
- `invented_flux`: the flux of the model in sources that the known sky does not have,
  where `M * B` is above 5 times the noise and `T` below the noise. For a plane with such a
  source also all its flux where the sky is empty, with `T` below a fifth of the noise:
  around a false source a model often has much more, of both signs.
- The report of a run compares each point source that its sky model lists with the
  brightest true one at most half a beam away: the flux in each Stokes plane, and the place
  (`compare_listed_sources` in `reports_generation/point_source_report.py`). The listed flux
  is only what was subtracted from the data. What the residual still has at this place is an
  error of it, but not of the restored image.

The two images need the same cells at the same places, to a thousandth of a cell
(`check_known_sky_grid`); the number of pixels may differ.

The report of a cube compares all its channels, or 64 of them if it has more: evenly
spread over the band, and always with the channel of the known sky that has the most flux.
The report tells it. Each chunk of the files is read once, and its channels are compared
one after the other.

The errors of an image are multiples of the smaller one of two noises: that measured in the
residual, and that which the weights of the visibilities give (`RunImages.noise_of_errors`).
Errors that are left in the residual make the measured noise larger, and would hide
themselves. The errors of simulated data without noise are given in per cent alone
(`RunImages.is_without_noise`): the noise measured in each of their residuals is below 0.3 of
that which the weights give. If the run did not record the latter, a residual that is 0 at
every pixel of one Stokes plane, but not of the others, tells such data.

### Noise, or more than noise

An error, or a source, is told as such only above a multiple of the noise that noise alone
hardly reaches. This multiple depends on how many independent places the image has. The noise
at two places has the correlation of the beam `B` at their distance, `exp(-4 ln 2 d^2 /
w^2)` for a Gaussian of the width `w`. The number of its peaks above `u` times the rms in
`n` pixels is for large `u` (Adler 1981; Worsley 1994)

    2 (n / w^2) 8 ln 2 (2 pi)^(-3/2) u exp(-u^2 / 2)       of the absolute value of a plane
    (n / w^2) (8 ln 2 / 2 pi) (u^2 - 1) exp(-u^2 / 2)      of the length of the vector (Q, U)

with `w` in pixels. A narrow beam has fewer peaks in its pixels: never more than pixels above
`u`.

- `limit_of_noise`: the `u` above which one peak is expected in a hundred such images,
  rounded up to a tenth in the reports, and at least 5. With a beam of 5 pixels it is 5.2 for
  a plane of 256 x 256 pixels, 6.3 for one of 5400 x 5400 and 6.6 for 64 planes of 2048 x
  2048. The number of pixels is that of the planes and channels that are compared together.
- `typical_noise_of_a_block`: a figure shows a block of pixels as its value that is farthest
  from 0. For noise alone this is a multiple of the rms that grows with the block, and the
  scales of colors begin above it.

### Several runs of the same data

`compare_runs` compares the images of several runs with the known sky, or with the image
of the first run: `compare_with_image` takes this image as `T`. The runs can have
other primary beams, for example one with the beams of the antennas and one with an Airy
disk. Therefore the brightness on the sky is compared, not the apparent one: each image is
corrected for the primary beam of its own run. The runs are compared in the same places: in
the channels that have data in all of them, and at the pixels where each of them has a value
and a primary beam that is not below the largest one of their limits. The errors over the
channels are those of the channels in which the known sky is bright enough in every run.

Runs that read the same data and have the same restoring beam, to 5 %, have one noise: the
smallest one of theirs. The errors of a run make the noise that is measured in its own
residual larger, and would then look smaller. The difference of two runs that read other
data has the noise of both, the root of the sum of the squares.

A run that kept only the apparent image gets its corrected one from `correct_restored_image`:
`(M / P) * B + (R - M * B) / P`, as the imager makes it. `R / P` is not the same, because
`P` changes across the restoring beam. At half of the primary beam of a 25 m antenna at 3
GHz and with a beam of 3 arcsec, `R / P` of a point source is wrong by up to 0.3 % of its
brightness. That would hide smaller errors of the runs.

### Sources of an image

- `brightest_sources` works on the image with the same noise everywhere, that is not
  corrected for the primary beam. Each pixel above 5 times the noise belongs to the
  local maximum that is reached by going to the brightest neighbour again and again.
  Two maxima above 10 times the noise are two sources if the brightness on the best
  way between them falls below half of the fainter one, else one. A faint source
  beside a bright one is found, and the wings of the bright one are not part of it.
- `place_of_maximum`: the maximum between the pixels, from the parabola through the
  logarithms of 9 pixels. It is exact for a Gaussian.
- `pixels_of_sources` and `flux_of_sources`: the flux of a source is the sum over its
  pixels and those within one beam of them that are not pixels of another source. A
  sum over the pixels above a multiple of the noise alone leaves out the faint edge.
- `model_flux_in_sources`: the flux of the model, and the part of it that lies within
  one beam of a pixel of the restored image above 5 times the noise. The rest is
  cleaned noise, or emission that is fainter than the noise of one beam.

### Taylor terms

A continuum image describes the spectrum of a pixel by `sum_t I_t x**t` with `x = (nu -
nu_0) / nu_0`. The spectral index of a source is the slope of this polynomial over the band:
that of the straight line through the logarithm of the brightness against that of the
frequency at the channels of the image. The image `ALPHA` of a run is `I_1 / I_0`, the slope
at `nu_0` alone. There the polynomial with the least error over the band is farther from a
power law: three terms for an index of -0.7 between 2 and 4 GHz have `I_1 / I_0` = -0.74, and
the slope over the band is -0.70.

- `known_sky_taylor_terms`: the terms that a perfect image has. They are the weighted
  least-squares fit to the spectrum at the frequencies of the channels, with the
  weights of the imager (those of MVC and MFS differ), not the derivatives at `nu_0`.
- `taylor_noise_covariance`: the covariance of the noise of the terms, from the
  weights and the noise of the channels. `covariance_after_beam_division` gives that of
  terms which were divided by the polynomial of the primary beam.
- `spectral_index_of_terms` and `error_of_the_spectral_index`: the slope over the band and
  its noise.

## Departures from the pipeline

- **z-score.** `chauvenet_sample` uses the root `z(n)`. casacore finds `z` by
  bisection from a table and caches it for the whole process, so its `z` is a
  value in `[z(n), z(n + 1))`, which reaches 0.087 above `z(n)` for 5 values,
  0.040 for 10 and 0.0016 for 185 (for 10 values casacore uses 2.0, where
  `z(10) = 1.960`). A value between the two ranges is removed here and kept by
  CASA, and the later passes then start from a different mean and standard
  deviation. On 1200 CASA planes of Student t noise, 877 of them with 1 to 830
  annulus pixels, 5 planes, all of at most 84 pixels, keep 1 to 5 pixels fewer
  than CASA, and their RMS differs by 4 to 85 percent. In random samples of 1000
  values the kept values differ by at most one and the RMS by less than 1
  percent. Fewer pixels kept outside the mask can bring their median count
  below 10, so that the summary takes the whole annulus where the pipeline
  does not.
- **Nested passes.** Each pass filters the values the previous one kept, where
  casacore applies each range to all values. The two differ only when a later
  range reaches a value an earlier one removed; no difference occurs in 200000
  skewed random samples of 6 to 44 values.
- **Polarizations pooled.** For an image with several Stokes planes, the
  pipeline's `image_rms` and its switch to the whole annulus come from
  statistics pooled over all Stokes planes of a channel (`axes=[0, 1, 2]`,
  `cleanbox.py:294`). AstroVIPER measures each plane on its own, which is the
  same for an image with one polarization, and the summary makes the switch for
  each polarization. The per Stokes values the score uses for such images,
  `image_rms_iquv`, are per plane in the pipeline as well (`axes=[0, 1]`,
  `cleanbox.py:296`), but the pipeline switches them with the pooled count
  (`cleanbox.py:297-304, 330-332`), about `n_pol` times a plane's count. For
  I, Q, U, V images the summary therefore takes the whole annulus at median
  plane counts of about 3 to 9, where the pipeline does not.
- **Single Stokes images other than I.** For such a cube the pipeline's
  `image_rms_iquv[0]`, which the score uses, is the RMS of channel 0
  (`cleanbox.py:347-350, 364-373`); the summary gives the median over the
  channels.
- **Rounded levels.** The pipeline writes the levels into its mask expressions
  with `%f`, so it uses them rounded to six decimals. The functions use the
  levels as given, and callers pass `round(level, 6)` to reproduce the
  pipeline. For levels read from the primary beam the rounding moves the pixels
  at the sampled radii into or out of the annulus (16 pixels of the middle
  channel of the small image of the CASA fixture).
- **Empty planes.** CASA reports 0 for every statistic of a plane without
  pixels inside a cube; the per plane statistics are NaN, and the summary counts
  such a channel as 0, as the pipeline does.
- **No pixel in any channel.** When no channel keeps a pixel even in the whole
  annulus, the pipeline's fallback to -999 raises a TypeError
  (`cleanbox.py:388-401`); the summary returns NaN.
- **Masked pixels.** CASA leaves out the pixels the image's own pixel mask
  masks but keeps unmasked non-finite pixels. One such pixel in a plane's
  annulus gives that plane `npts` 0 and statistics 0, which the pipeline's
  summary counts as an RMS of 0. AstroVIPER leaves out non-finite pixels and
  measures the rest, so only planes whose annulus is partly non-finite differ.
  In both, only the values of the primary beam and of the clean mask count,
  not their pixel masks.
- **Clean mask.** The pipeline's clean mask is a float image, outside where it
  is below 0.1; AstroVIPER's is bool, `True` inside.
- **Continuum images.** The functions take the image and its primary beam on
  `frequency`. The continuum imager puts its restored planes on `taylor_term`,
  also for one term, and its primary beam on one `frequency` plane, so a
  continuum image is measured from a dataset that puts its first term on that
  `frequency` plane.

## Validation

`tests/component/test_primary_beam_annulus_statistics_casa.py` compares the
three annulus functions with CASA without importing CASA. Its reference,
`tests/component/data/casa_primary_beam_annulus_reference.npz` (159 KiB), is
made by hand with `tests/component/data/generate_casa_primary_beam_annulus_reference.py`
and casatools 6.7.6-14, which runs the pipeline's mask expressions and
`ia.statistics` calls in CASA and reproduces its `pblimits` and its median over
the continuum channels after the switch to the whole annulus. It holds three
images:

- a Stokes I cube of 48 x 48 pixels and 8 channels with the nominal levels, a
  channel whose primary beam is 0, a masked region of the annulus in one
  channel only, and a primary beam pixel of `float32(0.2)`, which the double
  precision comparison keeps;
- an I, Q, U, V cube of 32 x 32 pixels and 3 channels whose clean masks differ
  between polarizations (I and Q share one) and, for U and V, between channels;
- a 24 x 24 image of 3 channels whose levels come from its primary beam and
  whose union of clean masks leaves 5 annulus pixels per channel, so that the
  summary switches to the whole annulus.

Every Chauvenet pass of the generator's data keeps the same pixels for any `z`
in `[z(n), z(n + 1)]`, so the reference does not depend on the `z` CASA finds,
and the generator checks that its NumPy copy of casacore's clipping keeps as
many pixels as CASA.

Tolerances: the levels and the numbers of kept pixels are equal; the RMS,
standard deviation, median, median absolute deviation and summary values agree
to a relative 1e-12. The largest difference is 7e-16, and medians are equal.
The unit tests are in
`tests/unit/processing_functions/image_analysis/test_primary_beam_annulus_statistics.py`
and `test_chauvenet.py`.

`test_known_sky_comparison.py` in the same folder compares the numbers of the known
sky with sums over sources whose restored images are known functions: the known sky
with the beam agrees to 2e-15 Jy/beam for peaks of 1 to 1.5 Jy/beam, and the errors
that the test puts into an image to a relative 1e-11 (in float32 to 1e-6 of the
peak). An exact image of listed point sources between the pixels has errors below
1e-11 of the peak (in float32 below 1e-7), and of 24 to 31 % if only their pixels are
known. That of an extended source whose integrals over the pixels are known has errors
below 1e-8 of the peak, and of 1 to 2 % if these pixels are taken for point sources.

`test_noise_peaks.py` compares the expected number of peaks with that in images of noise
with the correlation of the beam. Above 3.3 times the rms the expected number is 0 to 1 % above
the counted one for a beam of 12 pixels, 12 to 16 % for one of 6 pixels, and 47 to 57 % for
one of 3 pixels, whose noise has fewer peaks on the grid of the pixels: the limit then is too
high by less than 0.1.

Performance: on a 2048 x 2048 Stokes I cube of 32 channels with about 445000
annulus pixels per channel, `calculate_primary_beam_annulus_statistics` measures
both variants of every channel in 1.3 s on one thread of an Apple M3 Pro, with
the cube in memory. CASA 6.7.6 `ia.statistics` with the pipeline's arguments
takes 3.5 to 3.6 s for both variants, with its images in the file cache, also
on one thread: the casatools build for macOS has no OpenMP. The numbers of kept
pixels are equal in every channel and the RMS agrees to a relative 9e-14.

## Planned metrics

- **Sensitivity and dirty maximum from the imagers.** Both imagers return
  `SENSITIVITY` (`processing_functions/imaging/weight_statistics.py`), compared
  with CASA `apparentsens` and the pipeline's sensitivity
  (`imageparams_base.py:2009-2361`), and the signed Stokes I maximum of the
  first residual where the primary beam is above the lower level, behind the
  dirty dynamic range (`tclean.py:1296-1305`, `cleanbox.py:101-122`).
- **Fused statistics in the cube imager.** The imaging node task computes both
  annulus variants of the planes of its block of channels while they are in
  memory, the reduce forms the union of the clean masks, and the imager returns
  the metrics and writes them next to the image. Clipped statistics do not
  merge, so the statistics outside the union need every plane's annulus pixels
  after the reduce: the node task keeps each plane's annulus values and mask
  flags, or a second pass reads the annulus of the restored cube. The levels
  come from the primary beam of the middle channel of the whole cube, which a
  node task holding another block gets from the driver.
- **Image extrema.** Minimum and maximum where the primary beam is above the
  upper level, of the restored image and of the restored image divided by the
  primary beam, which is CASA's corrected image `(M * B + R) / P`; AstroVIPER's
  corrected restore is `(M / P) * B + R / P` (`cleanbox.py:153-217`). For an
  image whose intent is not TARGET the pipeline also restricts them to the box
  from `0.375 N - 1` to `0.625 N - 1` pixels on both axes, `N = max(nx, ny)`
  (PIPE-611, `cleanbox.py:177-191`), which the caller passes.
- **Continuum channel moments and residual line metrics.** Moments 0, 8 and 10
  of the restored cube over the continuum channels, accumulated while imaging,
  then the peak signal to noise of moment 8 against the per channel Chauvenet
  scaled MAD of the cube in `f * lower < PB < upper` outside the clean mask,
  with `f = min(1.05, round_down(1 + (upper / lower - 1) / 2, 2))`
  (`tclean.py:1745, 1781-1787`), its largest connected segment in beams and its
  histogram asymmetry (`tclean.py:1630-1905`).
- **Beam outliers.** The channels whose PSF beam is an outlier, as
  `check_psf` and `find_good_commonbeam` find them
  (`imageparams_base.py:2644-2824`).
- **Gaussian fit metrics.** The offset of a check source in beams and its peak
  over integrated flux (`pipeline/qa/checksource.py:10-153`), and the I, Q and U
  fits of polarization calibrators (`qa.py:250-332`).
