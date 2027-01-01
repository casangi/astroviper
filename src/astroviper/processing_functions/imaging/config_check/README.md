# Imaging configuration validation

Three independent validators own residual-update, model-update, and workflow
checks. `check_config` calls all three with the same configuration and mode.
A validator returns `None` on success and raises at the first invalid setting.
Checks are grouped and described in their owning `param_check_*` module.

Shared imaging rules live in `predicates.py`: primary-beam cutoffs, Briggs
robustness, positive integer Taylor counts, the restoration selector and the
restoring beam. The three parameter-check modules
call these utilities independently. `common.py` retains the basic type/numerical
checks and imaging-mode definitions.

`spectral.py` validates selected spectral arrays, identifies positive-weight
channels, and builds the common weighted Taylor design. Spectral SVD and
approximate Hessian diagnostics retain their numerical acceptance tests and
error context in their owning checkers. Neither utility imports a parameter-check
module, inserts defaults, or modifies supplied configuration or arrays.

| Imaging kind | Field layout | Status |
| --- | --- | --- |
| `cube` | `single_field` | Supported |
| `continuum` | `single_field` | Supported |
| `cube` | `mosaic` | Supported, with `beam_models` |
| `continuum` | `mosaic` | Supported, with `beam_models` |

Every validator takes `ImagingMode(imaging_kind, field_layout)`. Continuum
`mvc`/`mfs` specifies how continuum products are formed, independently of these
axes. The default of the continuum entry points is `mvc`. The checks have no
default: a configuration without `continuum_mode` and `imager`, as that of a
function that both modes use, gets no check of a mode. The functions of a continuum image
with `beam_models` take the mode from the imager (`continuum_imaging_mode`). What a mosaic
needs is checked by the validator that owns the parameter, after a look at
`mode.field_layout`.

## Configuration boundaries

Public distributed, node, and processing entry points accept keyword-only
`input_checked=False`. Direct calls import and run their applicable validators
inside `if not input_checked`. Checked callers pass `input_checked=True` down
the stack; graph nodes also receive it through `input_params`. Only reuse that
flag with unchanged configuration in the same imaging mode.

Continuum append preparation honors either the keyword flag or the dictionary
flag, without inserting a flag into the caller's mapping. For unchecked calls,
the append entry checks model/workflow settings and preparation checks residual
settings once; checks on actual reduced products always remain active.

Distributed drivers use `require_complete=True` to require image coordinates
and cycle controls before I/O, output creation, or graph construction. Lower
entry points validate the subset of settings their interfaces receive. Validation
does not insert defaults, rewrite aliases, clamp values, sort scales, or select
a different algorithm. Only settings declared optional use their documented
defaults without modifying the caller's dictionary. Explicit invalid
values, including `None` thresholds, raise.

`reference_frequency`, in Hz, is used consistently in configuration and continuum
metadata. `nterms` is a rejected configuration alias. Högbom continuum requires
exactly one Taylor term; MT-MFS
requires two to four. Cube planes are independent single-term images.

JSON schemas check basic structure, dtypes, and allowed strings. Python owns
numerical bounds and conditional relationships, including checks on direct
node/processing calls. Shared allowed-value rules intentionally also protect
Python entry points that have no schema decorator. These non-mutating checks
use `require_*` predicates. The three validators cover geometry, frequencies,
weighting, algorithm compatibility, scales, gain, stopping controls, memory
policies, backend capabilities, restoration, and output compatibility.
Unsupported requested features raise, including
continuum MPI, continuum graph visualization, and cube global
weighting. The cube Dask graph visualization and cube MPI setup remain supported.
`field_name` is retained as a string or `None` in all driver interfaces. Delphi
uses it to determine the phase centre; the standard cube and continuum drivers
reserve it for future field selection, and their input must already be single-field.
A mosaic images all fields of its input and refuses a name.
`mpi_cluster_setup` is retained on all drivers and ignored outside the cube MPI
backend. `primary_beam_limit` accepts the inclusive interval `[0.0, 1.0]`.

A gridder that applies a beam to the data (`applies_beam`: `aw_projection`,
`a_projection`) needs `beam_models`. A function without this parameter, such as that
of the PSF alone, refuses it. `check_wide_field_params` compares the
`mueller_selection` of its `gridding_kernel_params` with the receptors: linear
ones need all 16 elements. `check_wide_field_data` refuses Jones matrices that
depend on the elevation, a selection without the elements that take each
correlation of the image to itself, and beams whose table would need more than
2 GiB: such beam models work with the round beam (`None`) only.
`residual_update` takes the products of the setup in their place, and only those
that were made for such a gridder; the other gridders refuse them.

Cube and continuum restoration use the same `restoration_output` selector:

| Selector | Cube product | Continuum product |
| --- | --- | --- |
| `apparent` | `SKY_RESTORED` | `SKY_RESTORED_FLAT_NOISE` |
| `primary_beam_corrected` | `SKY_RESTORED_PRIMARY_BEAM_CORRECTED` | `SKY_RESTORED_FLAT_SKY` |
| `both` | Both cube products | Both Taylor stacks |

Cube workflows and direct restoration default to apparent output; the
continuum distributed driver defaults to corrected output. Imaging workflows
compute restoration products only when `restore=True`; the selector is still
validated when restoration is disabled. Neither workflow accepts the retired
`primary_beam_correction` Boolean. Cube correction divides model and residual
by the channel primary beam before convolution. MFS divides their Taylor
polynomials, while MVC uses its common beam. Corrected-only output does not
allocate an apparent restored cube. The selector controls intensity products;
the separate spectral-product convention is described by the restoration API.

`restoring_beam` is `None` (each plane keeps its own PSF fit) or a target
`[major, minor, pa]` in radians with `major >= minor > 0` and `|pa| <= pi` (a
larger position angle is in degrees). A string, tclean's `'common'` among them,
is refused: at the drivers by their `param.json` schema, which names the
accepted types, and below them by `check_restoring_beam`, with a pointer to
`common_beam`. A target
requires `restore=True`, and its major axis must be smaller than the image,
`min(image_size) * min(|cell_size|)`: a larger one is arcseconds or degrees
given as radians, or a common beam inflated by a failed PSF fit. The drivers
check it against `image_params`, and direct calls of `restore_image` and
`restore_continuum_image` against the image they restore. With primary-beam
correction a target needs a restore cutoff of at least `1e-3`: the restore
divides the residual by the primary beam before taking it to the target, and
below that cutoff the float32 rounding of the large quotients near the nulls
of the primary beam spreads over the corrected image. The cutoff is
`primary_beam_limit` for continuum imaging and direct restore calls; cube
imaging restores at `cycle_control_params['primary_beam_limit']`, or at 0.2
for 0.
A restore and an automatic mask need square pixels, because their beam has one
size of a pixel: `require_square_pixels` refuses other ones in the drivers and
where the beam is made.
`beam_fit_params_sky_restored` can be kept only with `restore=True`. Whether
the target contains a plane's PSF beam, and whether that plane has a PSF fit,
is known only after the PSF fit: the cube restore keeps the residual of such a
plane unscaled and warns, and the continuum append node refuses the target
right after its PSF fit.

Output requests must match the selected workflow and restoration products.
Restored images and spectral products require `restore=True`; alpha products
need at least two Taylor terms and beta at least three. `n_taylor_terms` is a
product of the setup with `beam_models`: it needs these, but no restoration.
Continuum-only keys are refused by cube imaging, and a continuum keep list
cannot override `restoration_output`. All these relationships are checked before
graph or output creation without changing the supplied configuration.

Numerical spectral and Hessian diagnostics use warning-level ToolVIPER log
messages, so worker diagnostics follow the software stack's logging controls.

The workflow checker also logs the MVC/Asp significance warning when significance
is enabled without a clean mask or an automatic mask. The diagnostic runs at the
unchecked entry boundary; checked downstream calls do not repeat it. Actual noise estimation
remains part of deconvolution.

The model-update checker owns `auto_mask_params`: known keys, values in range, and
no `clean_mask` beside it. Keys left out take the defaults of `make_auto_mask`
(`complete_auto_mask_params`), without a change of the caller's dictionary. With
`beam_models`, those of `WIDE_FIELD_AUTO_MASK` come first: the level of the mask follows from the
sidelobes of the sources that the mask takes, and Q, U and V have sources of both signs. A
`sidelobe_threshold` of `None` is refused without `beam_models`.

A deconvolver without the control `refinement_fraction` (Asp) refuses it, also `None`. An
imager whose model updates have one level (`uses_refinement_fraction = False`) refuses a
number. It may be above `min_psf_fraction`: the lower level is then `threshold_per_cycle`
itself.

`max_point_sources` above 0 needs a cube, `beam_models`, Stokes I, one image time and a Zarr
image (`check_max_point_sources`). Only a number that the caller gives is refused. The default is
100 where a list is possible and 0 elsewhere (`complete_cycle_control_params`,
`can_have_point_sources`).

Regions with their own PSFs (`psf_region_size`, at least one pixel and at most pi rad) are
for a mosaic and for a continuum image with `beam_models`. The applications make them there
if the key is absent. A processing function of the continuum has no such default: it gets the
size, or the regions themselves in `setup_products`, where `regions_xds` and `read_region` need
each other. A model update cleans them one after the other, so `clean_box` and
`record_iteration_history` need `psf_region_size=None`. In another image all sources have the
same PSF: it refuses a size.

## Beam models of the antennas

`wide_field.py` has the checks for `beam_models`, those of the parameters and those of
the data:

- `check_wide_field_params` belongs to `check_residual_update`. `beam_params`, `beam_model_map`, `pointing`, `parallactic_angle_site`,
  `data_effects`, `sky_components` and `visibility_prediction_params` need
  `beam_models`. An unknown name in `data_effects` is refused, and `"channel_width"`
  together with `"hanning_smoothing"`.
  `primary_beam_params` cannot stand beside them, `primary_beam_limit` must be at
  least 0.005 (0.006 with a gridder that applies a beam), and `mueller_selection`
  must have the elements that take each correlation of the image to itself. A node
  task needs `direction_reference`, because it makes its image before it loads the
  data. The image must not be larger than the sky, which finds a `cell_size` in
  degrees.
- `check_wide_field_continuum_params` adds what only a continuum image has. The imager
  must fit: `configured_imager` takes `imager` if it is there, else `continuum_mode`
  and whether there are `beam_models`. `image_params['taylor_variable']` can be other
  than `'frequency'` only with beam models. What has no use with them must have its
  default: the model update approximation and the memory modes of MVC, the cache, the
  acceleration, the keys of the round primary beam in `image_params`.
- `check_wide_field_data` compares the data with the image, before anything
  changes. It needs one phase centre, at the centre of the image to 0.01 cell. A
  gridder with `applies_w_term = False` is refused if it leaves out more than 0.16
  turns, with a warning above 0.07. The other warnings are about what is often a
  mistake: a beam model that is used beyond its valid radius, that ends before a
  known source, that is for another dish than that of its antennas, or that has
  leakage from Stokes parameters that the image does not have, antennas that do not
  point at the field, and integrations in which the motion of the antennas is not
  known or too long. It is refused if `data_effects` are not those of the geometry.
  Before the first write the application calls `check_data_effects`, which refuses an
  effect for which the data have no metadata. The check returns the attribute
  `measurement_equation` of the image, which tells how the image was made.
- `check_image_channel_width` refuses an image channel of a continuum image whose data
  cover more than 6.5 % of its frequency: the matrices of the weights have the beams of
  one frequency for each image channel. The application makes these image channels itself
  (`make_frequency_groups`). `check_spectral_sampling` counts them, not the channels of the
  data: those with data before the first write, and those with weights after the setup. Then
  a `restoring_beam` that does not contain the clean beam is refused, too, because this beam
  is not known before. The other checks come before the first write, also the one of the
  memory (`continuum_task_memory.py` of the application).

`check_wide_field_params` and `check_wide_field_data` call
`resolve_visibility_prediction_params`, which has the defaults of the prediction of the
sky model. The degridder needs a table of the Jones matrices, as a
gridder with `mueller_selection`: `predict="gridded"` is refused where there can be
none, and `None` takes the exact sum there. The check of the data also computes how large
the table would be, with the beams at the lowest frequency of the image. If the model
can have more than `n_dft_pixels` (`most_model_pixels`) and there can be no table, a
warning says why. The record says which prediction it is (`prediction`), and with how many
pixels in the exact sum (`n_dft_pixels`). The default of this number depends on the
visibilities of a whole channel, which only this check knows: `prediction_params_of_tasks`
takes it from the record for all tasks. A continuum image needs two tables at a time, at the
frequency of each of its channels. If one channel can have none, the whole run takes the
exact sum.

A mosaic (`mosaic.py`, called from these two checks) has other rules:

- `beam_models` must be given, the gridder must apply a beam and the weighting must
  be natural. `exact_psf_subtraction` is refused, because each source has its own PSF,
  and so is `find_continuum_first_round`.
- The phase centres can be anywhere. But in each channel the beam of at least one
  pointing must reach the image, or `phase_direction` is wrong.
  `find_times_that_reach_image` finds the integrations that a channel uses. Those that
  no channel uses are only counted: they are not a part of the check.
- The w term is that of the baselines about the tangent point, at the distance from a
  phase centre.
- In a graph of a continuum image a task can have a part of the data, without a beam that
  others have. `find_times_that_reach_image` then takes the `beam_radius` that the setup has
  found with all data of the image channel. A part of which nothing reaches the image is no
  error.

`check_input_storage` refuses to switch off the pointing table of a Measurement Set v2
(`msv2_open_options`) that is to be used.

`imaging_cycle` calls `check_wide_field_data` for its data. For the stored data of a
run, `preflight_wide_field_inputs` of the node tasks makes the geometry of the
observation, runs the checks of the beam models that the simulator has, and reads
`uvw` for it. The errors always come. A run has each warning once: the preflight logs
those of the data, and the application those of the finished images, from their record
(`utils/wide_field_record.py`). So the node task, which images each channel by itself,
calls the processing function with `log_warnings=False`.

For a mosaic, `preflight_wide_field_inputs` reads `uvw` only of the integrations that a
channel uses. It also returns what `describe_phase_centers` finds: the place, the mean
pointing, the times, the number of integrations that each channel uses and the number of
those that are left out, for each phase centre that the image uses. And it returns which
integrations each channel uses, so that a task loads no others.

## Units and numerical policies

Pass plain numerical values in the API's units: frequencies in Hz; cell sizes
and phase direction in radians; UVW in meters; times in the XRADIO time
coordinate convention; image sizes, CLEAN boxes, and scales in pixels. Flux
thresholds and absolute-Briggs noise use Jy, matching the imaging kernels.
Quantity objects are rejected instead of implicitly converting units. Stored
frequency units, when supplied, must be Hz.

Fixed gain must satisfy `0 < gain <= 1`. Adaptive gain is available only through
the separately documented native MT-MFS API, whose safety checks are preserved.
Scales must start at zero, increase strictly at native float32 scale precision,
and fit within half the smallest image axis. No scale is dropped. Both `briggs`
and `briggs_abs` require `imaging_weights_params["robust"]` explicitly, as a finite
real number in `[-2, 2]`. An omitted value raises `KeyError`; no robustness value
is inferred or inserted into the caller's mapping. Absolute-Briggs noise must
be positive. `uniform` remains an
unchanged public weighting value and uses its production kernel recipe.

The density scope of `uniform` and `briggs` weights is `local` by default: each
image channel has its own density. `global` shares one density between all
channels of a continuum image.

Natural weighting is independent of density scope and always uses the local
execution path. The scope resolver returns `local` for natural weighting even
when the supplied scope is `global`; it does not rewrite the caller's mapping.
Supplied scope values still undergo enum validation. No global weight-density
or Briggs-factor graph is constructed for natural weighting.

`clean_box=(xmin, xmax, ymin, ymax)` uses half-open pixel bounds, with x along
`m` and y along `l`. For `image_size=[n_l, n_m]`, require
`0 <= xmin < xmax <= n_m` and `0 <= ymin < ymax <= n_l`. Bounds must be integers;
invalid rectangles are rejected rather than clipped. `None` or the integer
tuple `(-1, -1, -1, -1)` selects the whole image.

## Coordinate-only spectral preflight

Polarization coordinates must be a nonempty one-dimensional vector of supported
Stokes labels. Lists and NumPy arrays are accepted; an xarray DataArray must
have exactly `dims=("polarization",)`. Cube and continuum apply this contract
at the shared configuration boundary before opening input data or creating
output. The checker neither renames dimensions nor changes caller coordinates.

After opening input metadata and making channel partitions, both distributed
imaging drivers check partition exclusivity, selected-channel coverage, and a
common Taylor basis. The node-layer metadata helper inspects coordinates,
attributes, shapes, and dtypes. It does not load visibility, statistical-weight,
flag, time-centroid, or UVW arrays, calculate imaging weights, or construct PSFs.

The node tasks get one role-to-variable mapping for all Measurement Sets, so
`check_data_groups_agree` requires the data groups of the sets with selected
channels to name the same variables for the roles imaging reads. Other entries of
a data group may differ. `point_spread_function_cube_single_field` runs
`check_point_spread_function_input` instead of the full preflight: the roles its
node tasks read, the same agreement, and data for every image channel.

Preflight approximates every selected frequency sample with `q_nu = 1`. For
`x_nu = (frequency_nu - reference_frequency) / reference_frequency`, the Taylor
design is `A_nu,k = x_nu**k`. Its support is nominal: an available coordinate is
not evidence of usable data after flags and weighting. Diagnostics record
`weight_assumption="equal"` and
`support_assumption="selected_frequency_coordinates"` explicitly.

At least `n_taylor_terms` distinct selected frequencies are required. Rank is
assessed after combining repeated frequencies and scaling every design column
to unit Euclidean norm. With `D_kk = norm(A[:, k])` and `B = A D^-1`, the systems
`A c = b` and `B z = b`, `z = D c`, have the same exact rank. Normalization tests
column independence without treating a small high-order Taylor column as noise.
A zero column cannot constrain its coefficient and is rejected.

The SVD of `B` is computed in float64. Its numerical-rank threshold is
`max(M, n_taylor_terms) * eps64 * largest_singular_value(B)`, with `M` distinct
frequencies. The smallest singular value is the spectral-norm distance to loss
of full column rank. The threshold is a conventional approximation to SVD
roundoff resolution, not an uncertainty bound for the imaging pipeline, and is
independent of image storage precision. Repeated observations add weight but no
independent constraints: combining proportional rows preserves `A.T @ A` and
makes duplication of an entire input leave this rank decision unchanged.

`check_spectral_sampling` also accepts caller-supplied weights when those are
already available; it performs no I/O or weight preparation. Its original-basis
singular values and condition number describe physical Taylor coefficients and
are diagnostic, not rejection thresholds. Rank singular values, normalization,
float64 precision, and tolerance are recorded separately. Error context includes
field, spectral window, selected channels, polarization, Taylor order, and
reference frequency. Cube preflight checks nominal source-coordinate coverage
for each requested output channel using the production nearest-channel mapping.
Neither cube nor continuum metadata preflight determines positive-weight support.

### Order-zero spectral noise estimate

For independent equal-variance channel noise, let `h` be the first row of the
pseudoinverse of `A`. Under equal weights, the order-zero variance is
`sigma**2 * sum(h**2)`; a constant-only average has variance `sigma**2 / N`.
Their standard-deviation ratio is `G0 = sqrt(N) * norm(h)`.

More generally, for supplied `q = weight / max(weight)` and `W = sum(q)`, the
same independent unweighted-channel noise assumption gives
`G0 = W * sqrt(sum(q * h**2)) / sqrt(sum(q**2))`. Every original sample is
retained for this propagation; grouping frequencies for rank does not alter
the independent-noise model. With `A = B D`, use `A^+ = D^-1 B^+` to recover
`h` from a column-normalized SVD without forming normal equations.

Absolute flux and noise cancel. `G0 > 3` produces a warning, not a rejection.
Three is an explicit noise-amplification policy motivated by a three-sigma
residual target; it does not predict the final residual or CLEAN stopping depth.
With preflight unit weights, this is an equal-weight estimate only. Actual
weighting, flags, unequal noise, correlations, spectral model bias, and spatial
imaging effects are outside that early estimate. A reference outside the selected
frequency range also warns.

### Hessian diagnostics from supplied arrays

`check_taylor_hessian_approximation` is a standalone diagnostic for callers that
already have spectral weights and projected-baseline estimates. The distributed
coordinate-only preflight does not invoke it or collect those arrays. It checks
the column-equilibrated spectral Gram matrix and Gaussian spatial blocks using
its supplied inputs. Its local pivot/eigenvalue thresholds use the requested
working precision; noise amplification assumes covariance proportional to the
approximate Hessian. These are different assumptions from spectral `G0`.

Actual-product validation checks the measured PSF-derived Hessians once the
imaging tasks have formed them. Neither the coordinate rank test nor an optional
Gaussian diagnostic certifies those later products.

### Shared spatial-block Hessian diagnostic

For delta-component amplitudes, keep the spatially coupled operator
`H_(k,a),(l,b) = P_(k+l)(theta_a-theta_b)`. Its Taylor blocks are entire PSF
convolutions, not their central pixels. Under a periodic, shift-invariant boundary
model, the Fourier transform diagonalizes the spatial convolutions. The small
matrix at each spatial frequency is `H_kl(u) = Fourier(P_(k+l))(u)`.
`spatial_hessian.py` applies the same diagnostic to both representations:

- **Gaussian preflight:** for channel `i`, take a peak-one circular Gaussian with
  `FWHM_i = c / (frequency_i * Bmax_i)` radians. `Bmax_i` is the longest projected
  baseline in metres with positive effective weight after flags and correlation
  selection. The caller supplies this information from already available data;
  obtaining it is outside coordinate-only preflight. Convert FWHM to `sigma_i`, and form
  the Taylor Fourier PSFs from
  `sum_i q_i * x_i**order * sigma_i**2 * exp(-2*pi**2*sigma_i**2*|u|**2)`.
  Each channel contributes only where `|u| <= Bmax_i * frequency_i / c`,
  including the boundary. Gaussian tails beyond that channel's longest
  baseline cannot represent measured information and are excluded before
  forming the Taylor moments. Modes outside all channel envelopes are
  unsupported, not conditioning failures. Within the combined envelope, a
  mode supported by too few channels can still have deficient Taylor rank.
  This circular outer envelope does not model UV holes or directional coverage.
  The Gaussian area factor is retained; only a common normalization cancels.
  No Gaussian cleaning components are introduced. Evaluate at most 33 by 33
  coordinates sampled from the image's half-Fourier grid. This is a coarse
  spatial approximation and may miss problems between sampled modes.
- **Actual PSFs:** remove index zero along each even spatial axis, leaving
  paired negative/positive lags about the peak at `size // 2`. Odd axes are
  retained unchanged. Center-to-origin shift and transform every Taylor PSF, then
  examine every stored half-Fourier mode for each time/polarization plane.
  This uses the retained PSF structure, including interactions between different
  delta-component positions. It assumes periodic convolution and does not model
  a restricted CLEAN mask or the exact finite-boundary subtraction operator.
  The imaging PSF is unchanged; only the diagnostic uses the paired-lag patch.

The common checks are:

1. **Spatial support.** Modes with `abs(H00(u)) <= nterms * eps * max(abs(H00))`
   are reported as unsupported and are not inverted. This is a numerical
   working-precision floor, not a measured sensitivity/noise threshold. Missing
   spatial modes are expected; the full pixel-space Hessian need not be
   invertible. Negative order-zero transfers above this floor remain visible
   to the curvature checks rather than being hidden as missing support.
2. **Self-adjointness.** Supported modes whose Taylor transfers have significant
   imaginary parts are reported as non-Hermitian. For actual PSFs, the absolute
   allowance per order is `eps * max(1, ceil(log2(N_pixels))) * sum(abs(PSF_order))`
   on the retained patch. The FFT has logarithmically many stages, and the
   unnormalized transform obeys `abs(FFT(E)) <= sum(abs(E))`. This gives an
   absolute scale even at Fourier cancellations; it is a roundoff estimate,
   not a rigorous bound on upstream gridding errors. Use the larger epsilon
   of the input and working precisions. Analytic transfers retain
   `nterms * eps * max(abs(transfer_order))`. Support and Taylor-rank thresholds
   remain independent. PSFs are not silently
   symmetrized; these modes are excluded from the symmetric-eigenvalue analysis.
3. **Taylor curvature/rank within supported modes.** Equilibrate each real block
   by its diagonal, then distinguish negative curvature from eigenvalues
   unresolved at `nterms * eps * largest_absolute_eigenvalue`. Record supported
   modes with deficient Taylor constraints separately from unsupported modes.
4. **Order-zero amplification.** On positive, full-rank blocks, assume
   `C_R(u) = tau**2 * H(u)` and calculate
   `G0(u) = sqrt(H00(u) * inverse(H(u))00)` from the equilibrated eigensystem.
   Record modes above three and the maximum with its spatial frequency and
   reciprocal spatial wavelength. This is an assumption-based per-mode noise
   ratio, not a prediction of integrated image noise or CLEAN stopping depth.

Spatial issues produce a diagnostic warning, not configuration rejection or
changes to the model/PSFs. This avoids treating the global pixel-space inverse
as the CLEAN algorithm. The local native inversion guards still reject unsafe
component updates independently. Gaussian models can be optimistic about missing
short spacings and sidelobes; actual PSFs can differ substantially.
The longest-baseline recipe is a resolution approximation, not a fitted restoring
beam: circular Gaussians omit beam ellipticity and weighting-dependent broadening.
The analytic Gaussian Fourier model also omits pixel-sampling alias corrections.

Preflight stores the result under
`spectral_design.taylor_hessian_approximation.spatial_blocks`. Actual-PSF results
are under `model_products.taylor_hessian_spatial_blocks`, with time/polarization
identifiers. Summaries contain counts, at most four example locations per issue,
and the worst amplification; no full spatial Hessian is stored. Frequencies are
in cycles per radian when angular cells are known, otherwise explicitly in
cycles per pixel. The zero-frequency mode has no finite reciprocal wavelength.

The actual check requires one real FFT per Taylor PSF, stores a half-Fourier
stack, and assesses at most 4096 small Taylor blocks at once. It never allocates
the square matrix over all image pixels and Taylor terms. Existing native
deconvolution kernels and the local cleaning update are unchanged.

## Product checks and diagnostics

New products are checked before first use even when `input_checked=True`, and
before a stopping decision can bypass CLEAN. Residual/model Taylor counts are
exactly `nterms`; PSF counts are `2*nterms-1`. Geometry, coordinates, masks, working
precision, and derived per-plane controls must agree. Every time/polarization
plane's per-scale Taylor Hessians are checked before any model plane is changed.
They must be positive definite and numerically invertible at working precision;
order-zero noise amplification above three warns. Native array and Hessian
boundary guards remain active.

### Three local Hessian checks

1. **Native inversion safety.** MT-MFS solves `H * delta_c = R` on every scale.
   The same native setup used by CLEAN attempts Cholesky factorization before
   any model plane changes. It rejects pivots at or below `100 * eps * H_ii`,
   relative to each original diagonal so small higher-order moments do not fail
   solely because of their magnitude. The factor 100 is the existing native
   round-off safety margin, not a scientific accuracy target. An unsafe inverse
   is unacceptable even if order zero would otherwise be well constrained.
2. **Positive definiteness and numerical rank.** With `D = diag(H)`, check the
   eigenvalues of `D**(-1/2) H D**(-1/2)`. This congruence preserves positive
   definiteness while removing differences in Taylor coefficient scales. Every
   coefficient direction must have positive curvature; eigenvalues at or below
   `nterms * eps * largest_absolute_eigenvalue` reject the full Taylor solve.
   This threshold is a dimension-scaled round-off heuristic on the equilibrated
   matrix, not an accuracy guarantee for the unscaled native solve.
3. **Order-zero noise amplification.** A large full-Hessian condition number can
   reflect higher Taylor terms with little effect on reference intensity. For
   residual noise covariance `C`, the order-zero variance is
   `(H**(-1) C H**(-T))_00`. A constant-only update has variance
   `C_00 / H_00**2`. Under the explicit assumption `C = tau**2 * H`, their
   standard-deviation ratio simplifies to `G_H0 = sqrt(H_00 * (H**(-1))_00)`.
   Both entries are already available: no extra image pass or inversion is
   needed. Warn when `G_H0 > 3`. As in spectral preflight, three is a permitted
   noise-amplification factor motivated by a three-sigma residual target, not
   an equivalence to CLEAN stopping depth or a prediction of final residuals.
   The covariance proportionality is assumed, not measured: arbitrary imaging
   weights and scale filtering need not satisfy it. The metadata and warning
   identify this assumption explicitly.

Workflow results and persisted image metadata retain `input_validation`:

- `spectral_design` records SVD rank, singular values, precision, usable selection,
  `spectral_design_condition_number` (2-norm), and
  `spectral_design_reciprocal_condition_number`, together with
  `taylor_zero_noise_amplification` and its
  `taylor_zero_noise_amplification_limit` (3.0).
- `model_products` records the actual geometry, precision, reference, effective
  scales, controls, and `taylor_hessian_condition_number` per plane and scale
  (the native infinity-norm estimate, retained for inspection). Warnings now use
  `taylor_hessian_order_zero_noise_amplification`, which records per-scale
  `G_H0`, its limit (3.0), and `covariance_assumption=proportional_to_hessian`.

These metrics describe different matrices and norms. They are deliberately
stored under separate names. Derived controller limits, dataset selections, and
automatically evaluated beam recipes remain runtime state. Caller configuration
is preserved, and shared configuration is checked for consistency across stages.

Sparse XRADIO padding is excluded only when the absent time-centroid, all-NaN
UVW, and all-NaN weights agree. Real rows with invalid weights still raise.
Channel matching uses a sorted private lookup with linear memory, and cube
sampling diagnostics retain only each channel's own selection.


## Configuration checks and runtime guards

Static configuration predicates have one implementation in this package.
Imaging entry points validate direct calls and propagate `input_checked=True`
after validation. Legacy controller, beam, and gridding helpers delegate to the
same predicates rather than keeping independent copies. The standalone
controller retains its documented acceptance of integral float cycle counts;
distributed configuration still requires integers.

Output-layout validation uses the shared generic implementation in `utils.io.image_store`,
which also serves direct writers without introducing an upward layer dependency.
Before mapping, it checks known image extents and explicit chunks; after mapping,
it additionally checks task alignment and inferred chunk sizes. FITS direct
calls enforce the same representable-coordinate policy as preflight: irregular
channels are rejected rather than approximated.

Checks of actual products are still required: source roles and units, cache
contents, residual/model/PSF geometry and precision, normalization arrays,
spatial Hessians, and native memory layout. A valid configuration cannot prove
that these runtime objects satisfy their contracts. Metadata-driven beam
inference and the cached numerical kernel-edge test are single shared
implementations called during preflight, not duplicate configuration predicates.

## Feather

Feather has a separate validation entry point, without a cube/continuum mode.
`check_feather_config` checks input paths and output policy before image access;
`check_feather_inputs` checks the shapes and dtypes of opened `SKY` products
without loading pixels. The driver retains file access, existence checks, and
chunking. A missing overwrite key is read as `False` without changing `outim`.
`check_feather_combination` checks `sdfactor`, `axes` and `fft_backend`, and
`check_feather_output` the output format against the I/O engine. The
application, the node task and `feather_core` run the combination check unless
`input_checked`; the node task also runs the output check unless
`input_checked`, and the application always runs it.

Output layout is checked from supplied coordinates at entry and again with the
constructed image dimensions and task boundaries when these become available.
Both stages use the same layout validator. The functions that add the diameters
of the antennas to the beam parameters (`complete_primary_beam_params`,
`resolve_continuum_primary_beam`) check their result and return a copy, which
all tasks and cycles use.

## find_continuum

`check_find_continuum_config` checks the channel binning, the primary beam
limit and the frequency chunking before the image is opened.
`check_find_continuum_channel_range` returns the `[start, stop)` channels that
findContinuum sees and refuses a range whose frequencies are not linear,
listing the linear channel ranges of the cube. It also runs without a range,
so a cube of several spectral windows is refused instead of being analysed on
a wrong frequency axis. `check_find_continuum_inputs` checks the data group
roles (the sky, the primary beam and the beams of the point spread function,
whose cube findContinuum does not read), the single time, the Stokes I plane
and the length of the atmospheric spectra on the opened image without loading
pixels. The driver keeps the work-directory check: findContinuum reuses the
products of an earlier run that it finds there.

`check_find_continuum_ultra_config` checks the configuration of
`find_continuum_ultra` before the image is opened: `n_bin`, the spectral
dynamic range bandwidth, the telescope, `single_continuum`, a primary beam
limit in (0, 1), the first-round store path, the frequency chunking,
`thread_info`, the memory budget and the monitor interval.
`check_find_continuum_ultra_inputs` checks the opened cube without loading a
plane and returns the `[start, stop)` of its spectral window: the data group
roles, the sky and primary beam on the image dimensions, one time, Stokes I,
the channel range of `check_find_continuum_channel_range` with at least 8
channels of increasing frequency, atmospheric spectra of one finite, non-zero
value per channel, finite positive beam axes of Stokes I in every channel, the
rest frequency and two pixels along `l` and `m`. The driver of
`find_continuum_ultra` refuses a run directory that exists instead of reusing
the products in it.
`check_find_continuum_ultra_task_config` checks the planes per batch, the
Stokes I index and the channel range of a `find_continuum_ultra` frequency
task called without `input_checked`.

`check_find_continuum_first_round` requires the Stokes I plane and a Zarr
output (FITS is refused) when `image_cube_single_field` makes the first round.
`check_find_continuum_first_round_store` refuses a first-round store that is
missing, incomplete or of another version, that was made with another primary
beam limit, Stokes I index, tile shape or data variables than the call's, that
holds no spectral window with every channel of the call's `channel_range`, or
whose binding (the
modification time of the cube's `zarr.json`, the digests of its coordinates
and its shape) differs from the cube's: a rewritten cube needs a new first
round.
`check_find_continuum_ultra_task_memory` refuses a planned
`find_continuum_ultra` node task that does not fit the memory of a thread with
one requested reduction (or the first round) at one plane per batch; a task
over its budget but within a thread runs, with a warning.
`check_find_continuum_cluster_threads` refuses the threads of a cluster with no
worker or no memory limit, when `find_continuum_ultra` takes `thread_info` from
the cluster.

## Runtime Taylor-Hessian reuse

The model-update processing function checks current products once per update.
The append node checks products itself when convergence skips that update.
Dimension/basis/precision, model, mask and derived-control checks always run;
`input_checked` never skips these runtime checks.

Expensive PSF/Hessian diagnostics may reuse an explicit workflow-owned
`hessian_cache`. A content digest and coordinate labels identify the actual PSF;
Taylor count, precision, image geometry, reference frequency, scales, scale bias,
cell sampling and the FFT library of the spatial diagnostics (`fft_backend`) also
participate in the key. Changed inputs force fresh
checks, including in-place PSF edits and replacement products after worker
transfer. A linear PSF read avoids repeating scale convolutions and spatial
Fourier diagnostics. Only successful checks populate the cache. Cached
statistics are copied into output diagnostics; the cache remains separate from
image metadata, and native cleaner safety checks remain active on every update.
Direct calls without a cache recompute all diagnostics.

After configuration validation, cube and continuum drivers check destination
existence before opening the input or running metadata preflight. This read-only
filesystem check lives in `utils.io.image_store`, follows XRADIO's actual Zarr naming policy,
and checks the cube FITS output directory as supplied. It leaves existing files
untouched, including when overwrite is enabled. Writers retain their final
existence checks to catch destinations created after preflight.

Distributed single-field drivers require explicit FFT padding and exactly one
image time coordinate. The default designed kernel needs padding >= 1.05;
CASA's fixed kernel also permits 1.0. These checks precede input I/O. Standalone
processing functions retain their supported multi-time array contracts.
MFS can publish its Taylor UV grids; an explicitly requested sampling grid
remains in the static cache for final publication after cleaning. Ordinary runs
retain no extra grid buffers. Cube and MVC reject UV-grid disk requests before
creating output. MVC does not silently omit requested channel grids.
An imager without a list of point sources in its sky model (`max_point_sources` is 0, or
there are no `beam_models`) refuses to keep `point_source_flux` and `point_source_ra_dec`.
With a list the distributed applications keep both, also if the caller does not ask for them.

Continuum automatic cycle limits are resolved from the first dirty Taylor-zero
image before convergence is checked. Positive thresholds require no extra
weight-statistic work. For zero thresholds, first-cycle map tasks accumulate
small additive correlation-weight sums from their loaded weights and flags.
After global reduction, the existing sensitivity formula supplies the reference
noise: correlation variance is sum(W**2/w)/sum(W)**2 and Stokes variances follow
the instrument-to-Stokes transform. Combining sums before the ratio makes the
result independent of frequency partitioning. No visibility/UVW reads or driver
sample scan are added; later cycles reuse the resolved controller limit.

`continuum_finalize_node` validates supplied model and workflow settings on
direct calls, including the deconvolver, restoration selector and preparation
switch. Unprepared images receive residual-configuration checks during actual
preparation. A checked caller may supply the keyword or dictionary trust flag;
finalization forwards it without changing the caller's mapping. Accumulated
model/static-state checks and restoration's actual-product checks always run,
including when the configuration was already validated.

## Kernel implementations

`kernels` selects the implementations of the compute kernels (see
`astroviper._kernels`). `check_kernels` in `common.py` imports what it
validates, as `check_fft_backend` does. `None`, the default, returns at once and
imports nothing. A string or dict is parsed strictly, every implementation it
selects must be built, a `gpu` implementation must find CuPy, NVRTC and the
CUDA headers (`fft=gpu` also cuFFT, `asp=gpu` its host module
`_aspclean_dev_ext`, `dft_image=gpu` the fast imager `_dft_image_fast_ext`
built in this build's small-angle mode, and `vis=gpu` the module of `vis=fast`,
`_vis_fast_ext`) without touching the device, and a
`trace` directory must be writable (it is made when it is missing). The
residual-update and model-update validators each call it when `kernels` is
supplied and not `None`; feather, simulate, delphi and the four deconvolution
entry points (`deconvolve`, `hogbom_clean`, `hogbom_clean_many_threads`,
`asp_clean`) call it themselves, before they change their inputs. The value is
never rewritten. Each kernel call site validates it again, so a bad value is
refused with `input_checked=True` and on direct calls.
