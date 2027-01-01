# Continuum software test coverage

These tests protect the continuum implementation during development and PR
review. Generated known-truth point sources check continuum flux, spectral-index
and primary-beam recovery. Scientific equivalence to CASA, QA2 acceptance, and
deployment-cluster performance are outside the repository test suite's scope.

## Coverage map

Paths below are relative to `tests/`.

| Area | Existing coverage | Added coverage |
| --- | --- | --- |
| Processing mathematics | MFS gridding and prediction; MVC Taylor equations and PB cutoff; model accumulation; restoration/PB correction | Independent scalar moment calculations for 1–3 Taylor terms, float32/64, multiple times and polarizations; invalid/empty weights; coordinate alignment; residual-only updates; invalid final PB products |
| Persistent state | Initial/later model state; observed grids; static products; weight and PB caches | Complex subtraction with independent array/metadata ownership; mismatched cache rejection; Zarr v2/v3 PB round trips at both precisions; reordered, disjoint channel writes; missing-cache failures |
| Distributed reduction | MFS/MVC reduction; static PB consistency; global weight preparation; timing aggregation | Flat/tree associativity with read-only inputs; incompatible Taylor metadata, dimensions, shapes and coordinates; task-local observed-grid preservation and duplicate ownership rejection |
| Complete continuum workflow | TW Hydra imaging, partition changes, natural/uniform/Briggs paths, Taylor orders, precision, restoration, PB correction, later-cycle prediction | All eight MFS/MVC × local/global × native/CASA weighting configurations, each with masked cleaning and restored output; recomputed grids/tree reduction compared with disk caches/single-node reduction |
| Memory and scheduling | Individual cache-mode comparisons; process-worker result transfer; direct I/O and sharding | Simultaneous disk-backed weights, observed grids and MVC PBs; reopened output compared with returned arrays; temporary channel products excluded from public output |
| Stopping | Dirty-only imaging; iteration/cycle controls; refreshed-residual verification before restoration | Complete runs enforce two imaging cycles, nonzero model, matching iteration totals across cache/reduction variants, and model support inside the supplied mask |
| Shared imaging functions | Weighting, FFTs, deconvolver, PSF fitting, ALMA/VLA PB prescriptions | Reused by the continuum tests; existing shared tests remain necessary |

## New test modules

- `unit/processing_functions/imaging/imaging_setup/test_mfs_beam_streaming.py`: dense-sum
  equivalence for both Airy prescriptions, float32/64 beams, 1–4 Taylor terms,
  multiple times/polarizations, and zero-weight channels. It checks exact beam
  samples and that each channel allocation is released before the next one.
- `unit/processing_functions/imaging/test_continuum_contracts.py`: numerical
  oracles and model/cache/PB input contracts.
- `unit/node_tasks/imaging/test_continuum_cache_contracts.py`: real Zarr cache
  operations and channel ownership.
- `unit/distributed_applications/imaging/test_continuum_reduction_contracts.py`:
  reducer consistency, validation and task-local cache ownership.
- `component/test_continuum_configurations.py`: eight configuration regressions
  using the five-channel TW Hydra fixture obtained through ToolVIPER's managed
  data service. No CASA installation is needed. Each case extracts its own
  writable Processing Set.
- `component/test_continuum_known_truth.py`: compact generated phase-centre
  spectral-index and single-field off-axis point-source cases. MFS and MVC must
  recover the two Taylor coefficients and the primary-beam-corrected one-Jy
  flux without CASA or stored visibility data. MVC additionally verifies that
  the default `local_beam_moments` recovers the off-axis spectral index; the
  processing-level regression contrasts this with the documented optional
  `channel_psf`/CASA bias at the same realistic Taylor-zero stopping threshold.
- `component/test_single_channel_imaging_consistency.py`: MFS with one Taylor
  term against the cube imager on one generated channel with four
  correlations (the 7 m array field of RADPS Memo 13a), with the one model
  update of each run leaving the true model. With the direct Fourier transform
  both give the same imaging weights, PSF, mask, dirty image and fitted beam,
  the dirty image and the PSF are those of a NumPy direct Fourier transform,
  and the residual of the true model is at the rounding of the input; with the
  default kernel its floors (less the direct Fourier transform's residual) are
  pinned and at most 1e-5 of the brightest flux. A third test deconvolves
  instead (Hogbom, the image-sized PSF, to 1e-4 of every plane's brightest
  flux): every plane stops on its threshold, both imagers take the same
  iterations and agree in model, residual and restored image to 1e-12, and
  the errors against the truth stay within margins of their measured values.

- `unit/processing_functions/imaging/residual_update/test_predict_taylor_sky.py`:
  the visibilities of 20 pixels with three Taylor terms in I, Q, U and V, seen
  through different beams, against an interferometer that shares no code with
  AstroVIPER, for two Measurement Sets with different channels, circular and
  linear receptors, and the pole in the image.
- `unit/processing_functions/imaging/residual_update/test_degrid_taylor_sky.py`: 4000 pixels
  with three Taylor terms in I, Q, U and V through the degridder, against the direct sum. Each
  channel of the data has the sky at its own frequency, and takes its beams from the tables
  at the two frequencies beside it. The error that the images record is that of these
  visibilities. The brightest pixels, which the direct sum gets, are the same for each part
  of the data. Channels that are predicted at once have the visibilities of one channel after
  the other. `gridding_convolution_functions/test_aw_term.py` has the frequencies of the
  tables for a beam model that changes its slope between two channels.

  A large sky was measured once: a radio galaxy of 5 arcmin (100,000 pixels), compact sources
  and a halo of two million faint pixels, for a scan with the beams of the VLA at 3 GHz and
  the default tolerance of 1e-4. With 10,000, 100,000 and 1,000,000 pixels in the direct sum
  the visibilities of the whole sky were right to 8e-7, 8e-9 and 3e-9, and those of the pixels
  in the degridder alone to 3e-5, for baselines of any length. The error that the images record
  was 3e-4, because none of the five integrations that it is measured with points at the galaxy.
  With all integrations it was 3e-5, too.
- `unit/processing_functions/imaging/normalization/test_taylor_normalization.py`:
  the Taylor terms in I, Q, U and V of a source, from sums over the channels,
  against the solution of the equations of all terms and Stokes parameters at
  each node; with beams that have leakage and squint, steps on the exact
  residual end at the source; the noise of the terms against draws of the noise
  of the visibilities. One channel with one term is the image of a cube.
- `unit/processing_functions/imaging/test_residual_update_continuum_wide_field.py` and
  `.../imaging_setup/test_taylor_setup_sums.py`: a whole residual update and the setup
  of the imager with beam models, against direct sums of exact residual visibilities
  (`exact_small_continuum.py`), for flags on one side of an image channel, two tasks,
  an image channel without data, three gridders. The primary beam of the band is the
  part of a source that its first residual shows, and that of a cube for one image
  channel. For the true sky chi squared is the number of the values.
- `unit/processing_functions/imaging/imaging_conclude/test_restore_taylor_sky.py`: the
  restored images of a known sky against its convolution with the clean beam, and which
  images and pixels have a spectral index.
- `unit/processing_functions/imaging/imaging_conclude/test_spectral_index.py`: the index
  and the curvature from the exact Taylor terms of power laws, from the centre to 15
  arcmin, also for data on one side of each image channel. With one frequency in each image
  channel both are exact. The error of the index against draws of the noise of the terms.
  Pure noise gives no index in any pixel.
- `unit/processing_functions/imaging/normalization/test_taylor_terms_of_sky.py`: the
  Taylor terms of any spectrum against the solution of the equations of all terms and
  Stokes parameters. A polynomial has its own terms.
- `unit/processing_functions/imaging/test_imaging_conclude_continuum_wide_field.py`: the
  images at the end of whole imaging cycles against the known sky, with Q and U relative
  to north and the pole in the image. Spectra of three terms are right to 1e-6 of the
  brightest source in term 0, 1e-5 in term 1 and 3e-5 in term 2. Power laws end at the
  Taylor terms of `taylor_terms_of_sky.py` to 1e-3, 6e-3 and 3e-2, where a term counts.
  What three terms cannot describe of a spectrum stays in the residual image, and its
  sidelobes are most of this error: a sky model that has the true terms has the same one.
  A source with a rotation measure was measured once, 10 per cent polarized, from 2 to 4 GHz
  with three terms. For 30 and 100 rad/m**2 the residual images of Q and U keep 0.17 and 1.4
  per cent of the polarized flux. The first term of Stokes I changes at the source by 5e-7
  and 2e-5 of it, and elsewhere by 5e-6 and 5e-5 where the primary beam is above one half.
  Noise alone gives restored terms with the noise that the normalization says, also after
  the convolution to a larger beam. There a source that is only in the residual keeps its
  terms to 2e-3 and its spectral index to 0.005, for a spiral of nine antennas and for
  three arms like those of the VLA. This beam is small against the primary beam: the error
  grows with the square of their ratio, and at half power it is 0.1 in the index for a
  beam of a fifth of the primary beam. With the fitted beam as `restoring_beam` no value
  changes.
- `unit/processing_functions/imaging/model_update/test_update_taylor_sky.py`: one model
  update of the imager with beam models. The residual that it leaves is that of before
  without its components through the point spread functions, and the sky model has these
  components as Taylor terms of the true sky. Components beside a source go to its pixel.
- `unit/processing_functions/imaging/model_update/test_merge_components.py`: which components
  belong to one point source and which stay, on sources that are drawn by hand.
- `unit/processing_functions/imaging/imaging_setup/test_taylor_region_functions.py`: the
  point spread functions of a region against the image of a source at its place and 2 arcmin
  beside it, from exact visibilities, for one field and for several pointings. Those of a
  small image are whole.
- `unit/processing_functions/imaging/test_imager_continuum_mvc_mosaic.py`: the imager of a
  mosaic of 3 x 3 phase centres. Five sources with three terms in I, Q, U and V end below
  1e-7 of the brightest one after twelve updates, for both gridder beams (round, and the
  Jones matrices) and both variables of the Taylor terms, with one component pixel for each
  source. One image channel with one term is the image of `image_cube_mosaic`, one phase
  centre that of the imager of one field, and four Measurement Sets that of one. In a scan
  the antennas move by a third of the way to the next field in each integration. With all
  effects of such data in the prediction (`data_effects`) the true sky leaves 5e-5 of the
  brightest source in the residual, and at least 1.7e-4 without any one of them. A wrong
  third term of a source at a primary beam of 0.06 leaves its largest residual at the source:
  the high channels have it only in their sidelobes, and the gridder sees them there.

  Other skies with three terms were measured once with this gridder. With 20 sources: ten in
  this mosaic, ten in an image that is 1.4 times as wide, with sources out to the edge of the
  mosaic, and ten in one field, both down to a primary beam of 0.055. And pairs of 3 and 0.1
  Jy that are 2.5 arcmin apart on two sides of a border between regions. With boxes about the
  sources all of them ended below 1e-6 after 7 to 14 updates, with one component pixel for
  each source at that time, and so did those that were repeated with the automatic mask. The
  clean beam had 3.4 x 2.6 pixels. Two of the skies with 20 sources ended there with 5.4 x
  4.1 pixels, too.
- `unit/processing_functions/imaging/model_update/test_clean_terms_by_regions.py`: the turns
  of the regions. A source gets the functions of its own region, also beside a border. All
  Stokes planes have one order and one read of a region in each turn, and any number of
  planes at once gives the same bits. A clean in windows finds what one of the whole image
  finds.
- `unit/processing_functions/imaging/test_model_update_continuum_wide_field.py`: whole
  imaging cycles for five sources from the centre down to 0.08 of the primary beam, with
  spectra of three terms in I, Q, U and V, and for ten sources in regions with point spread
  functions of their own: whole ones, ones that end at a window, and with pixels half as wide,
  where the first components of some sources are beside them. The residual ends below 1e-6 of
  the brightest source, with one component pixel for each source and the restored terms of the
  known sky.

  These skies stand for others that were measured once. About 90 had 3.4 pixels in the clean
  beam: 2 to 20 sources, one to four terms, both Taylor variables and both kinds of feeds,
  cleaned with MT-MFS or Hogbom. With the point spread functions of the regions all of them
  ended below 1e-7 of the brightest source, after 16 updates with boxes about the sources and
  after 20 with the automatic mask. Two of them, both with four terms, had components in one
  or two pixels beside a source, together at most 3e-5 of the brightest source in one term.
  With the functions of the centre alone 19 of 20 skies with 20 sources ended at 1e-8 to 8e-7,
  and one at 4e-5 with 30 component pixels too many. Another 60 with 20 sources had 4.6 to
  14.5 pixels in the major axis of the clean beam, ten of them from two integrations of the
  VLA. All but one ended below 2e-7, two of them (automatic mask) with one and six component
  pixels too many. The other one ended at 2e-4: two of its sources are only one clean beam
  apart.

  A change made
  2 to 40 times too long is shortened to the best length of the change itself, in each
  Stokes plane alone, and chi squared of what is left is estimated to 5 per cent. A step in
  the wrong direction is taken back and stops only its plane. Changes that stay too long
  end with the sky model that had the smallest chi squared. Runs with Briggs weights and
  long changes go on to their end.
- `unit/processing_functions/imaging/residual_update/test_take_model_step.py` and
  `.../test_chi_squared.py`: these two rules on numbers made by hand, for a cube and for
  Taylor terms. The residual comes from a random matrix, so the best part of each change is
  known.
- `unit/node_tasks/imaging/test_image_continuum_wide_field.py`: the nodes of the graphs of this
  imager. The sums of a residual update do not depend on the tasks. With the direct Fourier
  transform they do not depend on the data blocks either, to 1e-6 in single and 1e-12 in
  double precision. `anti_alias` divides the grid of each block by a sum of its kernel, so
  the blocks differ by a part of the error of this kernel. The same for the gridders with a
  beam, for one field and for a mosaic, in which a block can have no data that reach the
  image. An array that moves, with visibilities that are averages over 10 MHz and 30 s,
  against the exact interferometer.
- `unit/distributed_applications/imaging/test_image_continuum_single_field_beam_models.py`: the
  application for five sources, two beam models and dishes of two sizes, against the
  processing functions called one after the other, and what is in the image and in the
  returned dictionary.
- `unit/distributed_applications/imaging/test_image_continuum_mosaic.py`: the application for
  3 x 3 phase centres in two Measurement Sets, with other channels and another order of the
  pointings in the second one, and with integrations 3 degrees away whose visibilities are 100
  Jy. The residual ends below 1e-6 of the brightest source, and the restored terms are those
  of the known sky. The images are those of the processing functions called one after the
  other. The returned dictionary tells which integrations were used. Visibilities of an array
  that moves, averaged over 10 MHz and 30 s, end below 1e-5. The degridder for the faint
  pixels of the sky model changes the images by less than a tenth of its tolerance, and beam
  models whose tables would be too large for it lead to the direct sum and one warning.
- `unit/distributed_applications/imaging/test_continuum_wide_field_cycles.py`: the graphs for
  one source of known flux density: each outcome of a model update, the caches, which are gone
  also after an error in the middle of a run, known sources, weights of the whole band, FITS
  files, and calls that are refused before anything is written.
- `unit/distributed_applications/imaging/test_continuum_task_memory.py`: the estimates of the
  memory of each stage, against peaks that were measured once in a process like that of a Dask
  worker, for images with 1024 to 4096 pixels, two and three Taylor terms and four gridders,
  with and without regions, for one field and for a mosaic. An estimate is never below the
  peak and at most 1.3 times above it. With tables of Jones matrices, or of the degridder, it
  is an upper limit. The numbers of tasks, blocks and planes that follow from them, and a
  worker that is too small.

The component comparisons are within each algorithm configuration. They do
**not** require MFS and MVC, local and global weighting, or native and CASA
weighting to produce identical images. They protect equivalence of execution
and storage choices. Independent numerical unit-test oracles complement these
comparisons, which alone could miss a defect shared by both execution paths.

### Taylor-coefficient convention

The MFS and MVC tests intentionally use different primary-beam conventions.
MFS fits the apparent sky, `A_nu * I_nu`, so `SKY_MODEL` `tt1 / tt0` contains
the intrinsic source spectral index plus the primary-beam spectral index. MVC
fits the intrinsic spectrum under its common-beam convention by predicting
`M_nu * A_nu / Abar`, so its `tt1 / tt0` excludes the primary-beam spectral
index. This matches CASA's standard-gridder MT-MFS and MVC behavior. Tests that
compare recovered Taylor coefficients must therefore use the expected
convention for the selected mode rather than requiring off-axis MFS and MVC
coefficients to be equal.

The component matrix uses 64×64 images, three frequency tasks, one kernel
thread and two imaging cycles. The controller's iteration total sums the two
polarization planes; `max_iter` is a per-plane budget. Product comparisons use
`rtol=1e-6` with a peak-scaled `1e-8` absolute floor (minimum `1e-14`) to allow
floating-point reduction order changes near zero. Reopened products must also
match the in-memory return. The restored reference-frequency image is a single
`(time, polarization, l, m)` product without a Taylor axis: higher Taylor terms
describe spectral coefficients, not additional restored images. Its values are
checked against the Taylor-zero model convolved with the fitted clean beam plus
the Taylor-zero residual. PB correction uses the model-first convention
`convolve(model / PB, clean_beam) + residual / PB`. Unit tests verify these
values; component tests verify that pixels below the PB cutoff are NaN.

## Additional boundary coverage

The three `test_continuum_edge_cases.py` modules (processing functions,
node tasks and distributed applications) cover:

- Reference-frequency precedence and fallback; scalar, empty, nonfinite and
  nonpositive inputs; invalid Taylor orders and incomplete model registrations.
- Empty Processing Sets and partially available weights.
- MVC grid allocation and reuse at complex64/128; malformed visibility arrays,
  missing axes, incompatible preallocated buffers and invalid execution options.
  These wrapper tests replace only the compiled gridding call with a small
  accumulator; native numerical gridding remains covered by the existing kernel
  and end-to-end tests.
- Direct and wrapped append inputs; explicit precision/thread/backend controls;
  task-local beam ownership and cached-weight shape validation.
- Invalid or duplicate distributed weighting results; empty, nonfinite and
  duplicate density-grid frequency coordinates.
- Watchdog diagnostics on writable and unavailable paths: logging failure must
  not replace the original task failure.

## Exception contracts without stored test data

The three `test_continuum_exceptions.py` modules use only small in-memory
NumPy/xarray objects. They create no files, add no fixture archives and require
no downloads. Each case checks the exception type and an informative part of
its message.

- Processing functions: incomplete restoration/model/PSF registrations,
  missing Taylor dimensions and empty axes, unsupported deconvolution,
  malformed per-plane controls, invalid prediction models/frequencies,
  incompatible PB dimensions/coordinates, missing accumulation state and
  malformed MVC normal-equation inputs.
- Node tasks: absent observed-grid caches or output-store parameters, missing
  static/model state at finalization, malformed model-update envelopes,
  incompatible clean masks and unreduced reference-PB state.
- Distributed layer: incomplete map results, invalid cache mappings, duplicate
  weight/PB task ownership, and absent or ambiguous partition frequencies.

Restoration, model-update and cached-MFS rejection tests also verify that the
input image remains unchanged on those early failure paths. The tests use
ordinary xarray objects; they do not fabricate impossible dimension states to
force otherwise unreachable guards. Existing complete imaging regressions use
the same managed TW Hydra fixture, unchanged.

## Execution variants and lifecycle regressions

Additional modules cover execution variants and lifecycle contracts:

| Module | Contracts |
| --- | --- |
| `unit/processing_functions/imaging/test_continuum_variants.py` | PSF and beam layouts through the real restoration backend; missing backend output; invalid layouts; exact PB cutoffs; zero/extreme weights and single-channel/single-Taylor inputs |
| `unit/node_tasks/imaging/test_continuum_lifecycle.py` | Direct versus already-prepared finalization, exactly-once restoration, immutable accumulated model, cache replacement and repeated cleanup in Zarr v2/v3 |
| `unit/distributed_applications/imaging/test_continuum_variants.py` | Uneven frequency partitions, reordered inputs, unbalanced trees, zero-contribution leaves, corrupt upstream graph results, remaining geometry/metadata exceptions |

`tests/utils/continuum_images.py` generates the small images in memory. Disk
cache cases use only pytest temporary directories. No stored data fixtures or downloads
were added. Finalization unit tests stub image preparation to count its calls,
but execute real restoration and PB correction; full imaging graphs remain
covered by the component matrix. Upstream-failure tests substitute graph
results intentionally to check that the driver reports the specific failure.

### Storage defects found and repaired

The lifecycle tests exposed two defects with xarray 2026.7.0 and Zarr 3.3.0.
Their four former expected-failure cases now run as ordinary regression tests.

1. **MFS cache format preservation (two precision cases).** The writer now
   passes the existing root's Zarr format explicitly to `Dataset.to_zarr`.
   Creating or replacing a cache subgroup therefore cannot introduce v3 root
   metadata into a v2 store and hide existing public arrays. The tests check
   the root format and public array after each write, then repeat cleanup.
2. **Imaging-weight cache metadata (fresh/interrupted-run cases).** Cache
   creation, writing, activation and removal open each processing-set child
   directly with consolidation disabled, avoiding stale child metadata even
   when root consolidation is disabled. The driver refreshes child metadata
   before root metadata after each structural or registration change. Workers
   only write disjoint array regions; they do not consolidate metadata.
   Tests verify cache replacement, activation, repeated cleanup and preserved
   input weights through both direct and consolidated root/child reads, in
   Zarr v2 and v3.

The changes are confined to continuum cache I/O. They do not change imaging
mathematics or the cube workflow, and require no new stored data or downloads.

## Running the tests

Run from the repository root using an environment containing this checkout:

```bash
python -m pytest tests/unit/processing_functions/imaging/test_continuum*.py \
  tests/unit/processing_functions/imaging/imaging_setup/imaging_weighting/test_continuum_weight_density_products.py \
  tests/unit/node_tasks/imaging/test_continuum*.py \
  tests/unit/node_tasks/imaging/test_image_continuum*.py \
  tests/unit/distributed_applications/imaging/test_continuum*.py \
  tests/unit/distributed_applications/imaging/test_image_continuum*.py \
  tests/unit/utils/io/test_continuum_cache.py \
  tests/component/test_continuum_configurations.py -q

python -m pytest tests/unit tests/component/test_continuum_configurations.py \
  --cov=astroviper --cov-branch --cov-report=term-missing
```

The new files follow existing pytest discovery conventions; Linux CI already
runs `tests/`, so no separate workflow is required. Existing cube references
are unchanged.

## Scope and limits

Coverage is not exhaustive. The eight-case matrix uses linear parallel hands,
double precision and the current Högbom continuum path. Existing tests cover
additional precision and scheduling paths separately; this is not the full
Cartesian product of telescope, polarization, precision, cache mode, scheduler,
weighting and Taylor order. No distributed multi-host or MPI guarantee follows
from local Dask tests. New supported functionality should add focused tests
rather than merely increasing the number of equivalent configurations.

## Coverage reporting

The coverage command above measures the current Python statement and branch
coverage for the continuum suites. Native C++ kernels and scientific
equivalence to external imaging packages require separate validation; Python
coverage alone is not evidence of scientific correctness.

## External input and primary-beam references

TW Hydra is downloaded once per session by `tw_hydra_source_store` through
ToolVIPER's managed data manifest and Cloudflare-backed data service. Continuum
tests create separate writable directory copies of the unpacked processing set.
The shared download is deleted at session teardown, and copied fixture inputs
are deleted at their test/module teardown, including on failures. The cube
component tests use the same ToolVIPER download path. Generated test outputs
remain subject to pytest's normal temporary-directory retention.

Primary-beam tests embed small tables of independent CASA output values;
no PB data downloads are required.
Large-data image-level comparisons are outside the repository test suite.

## MFS primary-beam working memory

MFS now accumulates primary-beam Taylor numerators channel by channel, reusing
one float64 weighted spatial plane. Spatial working memory scales with the
number of Taylor terms rather than the number of channels in a task. Physical
Airy calls retain the task-wide interpolation-table frequency bound; changing
that bound per channel would change beam samples and perturb spectral fits.
The small frequency/polarization moment arrays retain their existing reduction.

A local comparison against `e4858391`, at 1024 × 1024 pixels, two correlations,
two Taylor terms, and physical Airy float32 beams, gave the following results.
Peak allocations are measured with `tracemalloc` inside the contribution helper,
including its outputs, and are not the whole worker's resident memory. Runtime
is the median of three warm runs; peak memory is the maximum of those runs.

| Channels per task | Batched peak | Streamed peak | Batched time | Streamed time |
| --- | --- | --- | --- | --- |
| 4 | 160.0 MiB | 64.3 MiB | 0.186 s | 0.181 s |
| 16 | 592.0 MiB | 64.3 MiB | 0.612 s | 0.600 s |

Taylor numerators, spectral moments, and the reference beam matched the previous
calculation within floating-point rounding. These are local helper measurements,
not deployment-cluster performance guarantees.

## Final-only continuum state

First-cycle MFS map tasks stream their frequency channels into additive Taylor
numerators and spectral moments. The reducer sums these products, and the first
append node fits the beam polynomial, parallel to MVC. The fitted polynomial is
held as restoration-only state and stays outside later iterative graphs and the
static cache.

The driver holds restoration-only state outside the imaging-cycle graphs.
`static_xds` returns from the first append only. A separate finalization graph
runs after residual verification and records its own task timing, without an
extra residual update or model update. Tests cover a stop in the first cycle
and after multiple model updates, with restoration enabled and disabled.

MVC channel counts stay integer and additive through all reduce levels. The
global append then stores `MVC_RESIDUAL_BEAM_SUPPORTED = count >= n_taylor_terms`
as a Boolean array. Later cycles retain the exact same support, scalar fallback,
and primary-beam exclusions while using one byte per pixel instead of eight.
Dense/streamed beam-fit comparisons cover 2–4 Taylor terms, both Airy models,
both precisions, multiple times/polarizations, and different frequency partitions.
