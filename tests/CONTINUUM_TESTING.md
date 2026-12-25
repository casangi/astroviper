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

## Tests by module

- `unit/processing_functions/imaging/imaging_setup/test_mfs_beam_streaming.py`: dense-sum
  equivalence for the ALMA Airy, explicit CASA Airy and VLA EVLA prescriptions, float32/64 beams, 1–4 Taylor terms,
  multiple times/polarizations, and zero-weight channels. It checks exact beam
  samples and that each channel allocation is released before the next one.
- `unit/processing_functions/imaging/test_continuum_contracts.py`: numerical
  oracles and model/cache/PB input contracts.
- `unit/distributed_applications/imaging/test_continuum_cache_contracts.py`: real Zarr cache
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
  The test compares the internal primary beams at model update and the public
  beams on their common support. Visibility comparisons convert the published
  flat-sky model and residual back to apparent sky.

The component comparisons hold the algorithm configuration fixed while varying execution and storage. Independent numerical oracles check the expected result for each mode.

### Internal imaging state and public image products

The registry selects `ImagerContinuumSingleField` for MFS and `ImagerContinuumMvcSingleField` for MVC. MFS grids Taylor-weighted visibilities and solves for the apparent sky. MVC combines channel images at a common primary beam. Tests of these intermediate stages use their respective internal bases. Finalization divides MFS coefficients by the physical beam polynomial and MVC coefficients by the common beam. Both imagers publish flat-sky model and residual coefficients, even with `restore=False`.

| Public variable | Continuum axis | What the tests check |
| --- | --- | --- |
| `SKY_MODEL`, `SKY_RESIDUAL` | `frequency_polynomial` | Intrinsic model and coefficient-space residual. Outside beam support the model is zero and the residual is NaN. |
| `PRIMARY_BEAM` | `frequency_polynomial` | Physical beam coefficients. The internal `PRIMARY_BEAM_TAYLOR` name stays out of the saved image. |
| `POINT_SPREAD_FUNCTION` | `frequency_polynomial_moment` | A two-term model has three PSF moments. |
| `VISIBILITY_NORMALIZATION` (MFS) | `frequency_polynomial_moment` | For `n` Taylor terms, the saved image contains the `2n-1` signed moments of the gridded imaging weights in the output Stokes basis. |
| `UV_SAMPLING_NORMALIZATION` (MFS) | `frequency` | All Taylor PSFs use the same zeroth-order weight sum. Requesting this product saves one plane at the reference frequency across imaging cycles. |
| `SKY_PRIMARY_BEAM_CORRECTED_RESTORED` | `frequency_polynomial` | Default restored product. Each term equals the reported model convolved with the clean beam plus the reported residual. Term zero is the reference-frequency image. |
| `SKY_RESTORED` | `frequency_polynomial` | Flat-noise apparent restoration requested by `restoration_output="apparent"` or `"both"`. |

`unit/processing_functions/imaging/test_public_image_conventions.py` checks the algebra and schema. `unit/distributed_applications/imaging/test_public_image_workflow.py` checks the public products through the driver. The configuration tests reopen the written images and explicitly call `spectral_products` to check `ALPHA` and `ALPHA_ERROR`.

The component matrix uses 64×64 images, two Taylor terms, three frequency tasks, one kernel thread and two imaging cycles. The cycle-control state sums iterations over the two polarization planes, while `max_iter` applies per plane. Execution variants are compared with `rtol=1e-6` and a peak-scaled absolute tolerance of `1e-8` (minimum `1e-14`).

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
| `unit/distributed_applications/imaging/test_continuum_lifecycle.py` | Direct versus already-prepared finalization, exactly-once restoration, immutable accumulated model, cache replacement and repeated cleanup in Zarr v2/v3 |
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
2. **Imaging-weight storage.** The `in_place` mode uses a disposable cache and `in_memory` holds temporary weights in RAM. Retained `in_processing_set` weights use XRADIO’s staged Processing Set API. The workflow tests exercise activation and cleanup when that API is available and check the unsupported request when it is unavailable.

## Running the tests

Run from the repository root using an environment containing this checkout:

```bash
python -m pytest tests/unit/processing_functions/imaging/test_continuum*.py \
  tests/unit/processing_functions/imaging/imaging_setup/imaging_weighting/test_continuum_weight_density_products.py \
  tests/unit/node_tasks/imaging/test_continuum*.py \
  tests/unit/distributed_applications/imaging/test_continuum*.py \
  tests/unit/utils/io/test_continuum_cache.py \
  tests/unit/processing_functions/imaging/test_public_image_conventions.py \
  tests/unit/distributed_applications/imaging/test_public_image_workflow.py \
  tests/unit/processing_functions/imaging/imaging_setup/test_mfs_beam_streaming.py \
  tests/component/test_continuum_configurations.py \
  tests/component/test_continuum_known_truth.py \
  tests/component/test_single_channel_imaging_consistency.py -q

python -m pytest tests/unit tests/component/test_continuum_configurations.py \
  --cov=astroviper --cov-branch --cov-report=term-missing
```

The new files follow existing pytest discovery conventions; Linux CI already
runs `tests/`, so no separate workflow is required. Existing cube references
are unchanged.

## Scope and limits

Coverage is not exhaustive. The eight-case matrix uses linear parallel hands,
double precision and the two-term MT-MFS deconvolver. Existing tests cover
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
held for finalization and stays outside later iterative graphs and the
static cache.

The driver keeps the fitted beam outside subsequent imaging-cycle graphs and passes it to finalization, including when restoration is disabled.
`static_xds` returns from the first append only. A separate finalization graph
runs after residual verification and records its own task timing, without an
extra residual update or model update. Tests cover a stop in the first cycle
and after multiple model updates, with restoration enabled and disabled.

MVC channel counts stay integer and additive through all reduce levels. The
global append then stores `MVC_RESIDUAL_BEAM_SUPPORTED = count >= n_taylor_terms`
as a Boolean array. Later cycles retain the exact same support, scalar fallback,
and primary-beam exclusions while using one byte per pixel instead of eight.
Dense/streamed tests of MFS beam moments cover 1–4 Taylor terms, the ALMA Airy, CASA Airy and EVLA prescriptions,
both precisions, multiple times/polarizations, and different frequency partitions.
