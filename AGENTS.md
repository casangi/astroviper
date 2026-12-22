# AGENTS.md — AstroVIPER

> A guide for developers and AI agents for developing code in AstroVIPER.

---

## 1. Project Overview

**AstroVIPER** (Astro **V**isibility and **I**mage **P**arallel **E**xecution
**R**eduction) is part of the VIPER ecosystem that does radio astronomy data processing.

| Package | Role | Repo |
| --- | --- | --- |
| **ToolVIPER** | Logging, parameter checking, and Dask cluster tools | https://github.com/casangi/toolviper |
| **XRADIO** | I/O + data model: Processing Sets (MS v4), image datasets, calibration datasets, schema, accessors | https://github.com/casangi/xradio |
| **GraphVIPER** | Concurrency: builds & runs Dask MapReduce graphs | https://github.com/casangi/graphviper |
| **AstroVIPER** (this repo) | Science: flagging, calibration, imaging, image analysis, visibility manipulation, simulation | https://github.com/casangi/astroviper |
| **FlowVIPER** | Data-processing workflows built from AstroVIPER's distributed applications | https://github.com/casangi/flowviper |

Note that all the packages are still under development and functionality is not complete.

- **Language**: Python (supported versions: `requires-python` in
  [`pyproject.toml`](pyproject.toml)), with performance-critical kernels in C++
  (standard & compiler floor: [`cmake/AstroviperPybind.cmake`](cmake/AstroviperPybind.cmake)).
- **Data model**: everything is `xarray` (`DataArray` / `Dataset` /`DataTree`).

## 2. Setup, Build & Test Commands

This package ships **compiled C++ extensions**, so it is **not** pure Python —
the build system is `scikit-build-core` + `pybind11` + CMake.

### Install (developer)
See [README.md](README.md) for instructions.

### C++ build configuration (documented at the source — not duplicated here)
- **Compiler flags, C++ standard, toolchain floor, per-module build**: all
  shared compiler settings for every kernel live in one file,
  [`cmake/AstroviperPybind.cmake`](cmake/AstroviperPybind.cmake), and its
  comments are the authoritative documentation (the `astroviper_cpp_flags`
  target, the `astroviper_add_pybind_module(...)` helper, the standalone
  single-kernel build, and the **`-ffp-contract=off`** reproducibility flag —
  see [the memory contract](#6-the-python--c-memory-contract); do not remove
  it). To change a flag for every kernel, edit that file — and only that file.
- **Shared C++ code**: headers that several kernels use live in
  `src/astroviper/processing_functions/include/`, which every module has on
  its include path; `fft.hpp` there is the FFT wrapper of the deconvolvers,
  and `cos_sin_of_turns.hpp` the phase function of the direct Fourier
  transform and the simulator's visibility kernel.
  The divergence test shared by the deconvolvers stays in
  `deconvolvers/include/plane_stop_test.hpp`. pocketfft has one configuration
  for every kernel, set in `cmake/AstroviperPybind.cmake` (the one-definition
  rule): `fft.hpp` refuses a build without threads or with another cache
  size, and no source defines a pocketfft macro except
  `_kernels/fast/aspclean/include/asp_fft.hpp`, a kept copy whose guarded
  cache size the build's definition leaves unused.
- **Build type (Release / Debug / …)**: set solely via `build-type` in
  `[tool.scikit-build.cmake]` of [`pyproject.toml`](pyproject.toml). The
  comment block above that key is the authoritative documentation: the flags
  each build type implies, how to override for a single build without editing
  the file, and the stale-cache fix. Optimization level / `-fPIC` are left to
  CMake's build type; don't hand-roll `-O3` in cmake.

### Tests (pytest)
```bash
pytest tests/unit             # unit tests (fast; mirror src/ layout)
pytest tests/component        # end-to-end science validation (slower, downloads data)
pytest tests                  # everything
pytest --cov=astroviper tests # with coverage
```
- Test layout **mirrors the source tree**: a function in
  `src/astroviper/processing_functions/imaging/foo.py` is tested under
  `tests/unit/processing_functions/imaging/`.
- Shared fixtures live in `tests/utils/conftest.py` (auto-discovered, no import
  needed). A canonical example/template is `tests/utils/__template__.py`.
- Data is fetched with `toolviper.utils.data.download(...)`.
- **Add or update tests for any code you change**, even if not asked.
- The kernel suite: `pytest tests/unit/kernels` (options `--kernels-isa=generic`,
  `--kernels-build-dir=DIR`, `--kernels-expect-fast`). A whole suite under a
  kernel selection: `pytest -p tests.kernels_plugin --kernels=hogbom=fast,...`
  (see `tests/kernels_plugin.py`).

### Formatting / pre-commit (required before committing)
- **Ruff** is the formatter (`ruff format`, black-compatible) and the linter
  (`ruff check --fix`): import sorting plus pyflakes (undefined names, unused
  imports/variables), pycodestyle errors, bugbear, and pyupgrade rules — the
  authoritative rule list lives in `[tool.ruff.lint]` of
  [`pyproject.toml`](pyproject.toml). CI fails on unformatted code and lint
  errors. `pyupgrade` (py311+) and `absolufy-imports` also run.
- `nbstripout` strips notebook outputs (keeps diffs small, repo light).
- If pre-commit rewrites files, **re-stage** them and commit again.

### Documentation notebooks (`docs/`)
Tutorials live under `docs/`, organised to **mirror the source module tree** —
put a new notebook in the folder matching the layer + subdomain of the function
it demonstrates:
- `distributed_applications_tutorials/{imaging,image_analysis,model,simulation}/`
- `processing_functions_tutorials/{imaging,image_analysis,visibility_manipulation,simulation}/`

Notebooks must stay **output-stripped** (`nbstripout`) and
**headless-executable** — they are run non-interactively (`nbconvert` /
`nbclient`, and the CI "run ipynb" job). To keep them from hanging a headless run:
- **Never activate an interactive Matplotlib backend** — no `%matplotlib widget`,
  `%matplotlib notebook`, or `ipympl`. Those open a Jupyter *comm* to a browser
  frontend that never answers under `nbclient`, so the cell blocks until the
  execution timeout — a hard hang in CI. Use **`%matplotlib inline`**. (A
  *commented* `# %matplotlib widget` hint for interactive users is fine.)
- **ipywidgets is OK headless.** `interact(...)`, `interactive(...)` and
  `display(widget)` all execute fine under `nbclient` (the widget just renders no
  live output) — keep them for human readers. Don't design a cell so its result
  *depends on* live widget interaction; compute the result eagerly and let the
  widget only re-render it. When a cell is purely an interactive explorer, a
  static fallback (e.g. a small multi-panel montage) is the most robust choice for
  the executed copy — see
  `processing_functions_tutorials/imaging/demo_anti_alias_grid.ipynb`.
- Always execute notebooks with a **per-cell timeout** so a genuinely stuck cell
  fails loudly instead of hanging the whole run.
- **Heavy notebooks are slow, not hung.** Run the notebook suite **sequentially**
  (or with a small concurrency cap): launching many gridding/imaging notebooks at
  once oversubscribes CPU/RAM and can make an ordinary cell look like a deadlock.

---

## 3. Architecture: the Four Layers

AstroVIPER is organized into four layers. **Calls only ever go downward or horizontally**
(distributed_applications → node_tasks → processing_functions → utils); never call upward. Note that
a layer can call any layer lower than itself for example distributed_applications can call processing_functions
and a layer can call horizontally for example a processing_function can call another processing_function.

```
src/astroviper/
├── distributed_applications/
│                         (1) Build + compute Dask graphs (GraphVIPER map/reduce).
│                             Nodes are node_tasks. NO science here. Several graphs and compute calls can be done.
├── node_tasks/           (2) The functions that run as graph nodes.
│                             Do I/O (load_processing_set, write Zarr) + call processing_functions.
├── processing_functions/ (3) The science. Pure Python / C++(pybind11).
│                             Python owns all large-array memory. NO graph/Dask code. Xarray can still be used without Dask arrays and native lazy Xarray's arrays are also allowed
└── utils/                (4) Helpers: data_group_tools, io, data_partitioning, check_params, …
```

Each of layers 1–3 is further split by **subdomain**, mirrored across the
layers where implemented (not every subdomain exists in every layer yet):
`imaging`, `image_analysis`, `flagging`, `visibility_manipulation`,
`calibration`, `model`, `simulation`. Additional **subdomains** can be added in
the future. `processing_functions/fft.py` sits beside the subdomains, as `include/`
does: it holds Python FFTs in the library that `fft_backend` names (`"numpy"`,
`"scipy"` or `"pyfftw"`).

### Layer responsibilities & boundaries
1. **`distributed_applications/`** — Constructs `parallel_coords`, maps a `node_task`
   over data chunks via `graphviper...map`, reduces results
   (`graphviper...reduce`), then `generate_dask_workflow` + `dask.compute`. This
   owns Dask execution, chunking, and clusters. The centralized imaging
   validation module is the explicit exception described below. This layer
   also creates the (empty) on-disk output structures that node tasks write into.
2. **`node_tasks/`** — The functions that get delayed in `distributed_applications/`.
   They may load chunks of input data, write chunks of output data, and call
   `processing_functions`. The structures they write into are created by
   `distributed_applications/`. The continuum imager keeps its imaging
   weights, observed visibility grids and MVC wideband primary beam where
   `weight_memory_mode`, `visibility_memory_mode` and
   `wideband_primary_beam_memory_mode` say: `"in_place"` in a group of
   the output image store that the driver creates and removes (and copies
   into the input processing set when `write_imaging_weights_to_ps` is set)
   and node tasks write and read, `"in_memory"` at the driver, which receives
   them in the graph results and passes them to the node tasks of the next
   graphs, and `"recompute"` (not for the weights) nowhere;
   each continuum imager names the caches it keeps (`caches`), and
   `utils/continuum_cache.py` holds the caches' names, the policy
   `kept_caches` that says which a run keeps, the store functions of their
   groups and the routing functions of those held per task in memory.
3. **`processing_functions/`** — Stateless science functions operating on
   in-memory `xarray`/NumPy objects. **No I/O on the input or output data.**
   This is where gridders, weighting, FFT normalization, primary beams, and
   deconvolvers live. C++ kernels live in sub-packages here.
   **Full-dimensionality rule:** a processing function must handle the full
   dimensionality of the XRADIO-defined data structure it works on. A
   function operating on an image always expects and processes
   `(time, frequency, polarization, l, m)`; one operating on a measurement
   set `(time, baseline_id, frequency, polarization)` — even when a caller
   only hands it a single-channel slice. Looping over a dimension is the
   node task's job (e.g. `node_tasks/imaging/image_cube_single_field.py`
   images one frequency channel at a time so every channel runs its own
   imaging cycle loop); never write a processing function that assumes a
   single time, channel or polarization plane.
   Temporary and cache data on disk (for example a cache of gridding
   convolution functions) are read and written by node tasks, never from
   this layer.
4. **`utils/`** — Cross-cutting helpers. Most important:
   `utils/data_group_tools.py` (data-group bookkeeping — read it before touching
   data groups) and `utils/io.py` (Zarr variable definitions + chunk writers).
   The io.py will eventually move to XRADIO.

**Configuration-validation exception:**
`processing_functions/imaging/config_check/` deliberately serves all layers.
It may validate backend and MPI options, append-node arguments, task mappings,
and channel-partition coverage, and import GraphVIPER helpers needed to apply
the workflow's coordinate-selection rules. These checks stay centralized here
even though they understand graph configuration and structure. This exception
permits validation only: graph construction, scheduling, and execution remain
in `distributed_applications/`; input/output data I/O remains outside the
validation module. Other processing functions retain the normal layer rules.

**`parked/` package:**
`src/astroviper/parked/` keeps old code for reference instead of deleting it;
its README lists each parked module and where it came from (path and commit).
Code that nothing uses any more is moved there unchanged rather than deleted;
an unused wrapper of code that stays is removed.
The package is outside the four layers and is not tested or maintained:
nothing outside it may import from it, and coverage leaves it out
(`[tool.coverage.run]` in [`pyproject.toml`](pyproject.toml)).

**Layer-rule test:**
`tests/unit/test_layer_rule.py` checks every import statement of
`src/astroviper`, parsed with `ast` without importing the package, and fails
on an import from a higher layer and on an import from `parked/` by a module
outside it. The top-level packages `calibration/`, `data/` and `_kernels/` are
outside the layers, as `parked/` is: the layer order does not apply to imports
from or into them. The only upward imports it accepts are four existing ones inside
functions of `utils/`, which it lists; do not add another.

### Public API surface
Each layer/subdomain re-exports its entry points via `__init__.py`. The imaging
entry point is exposed at all three layers as `image_cube_single_field`, the
simulation entry point as `simulate_processing_set`:
```python
import astroviper.distributed_applications as distributed_applications

distributed_applications.imaging.image_cube_single_field(...)
distributed_applications.simulation.simulate_processing_set(...)
```

### Reports of the distributed applications
A distributed application takes `report=None | "html" | "pdf" | "notebook"` and,
once its output is written, makes a report through `utils.report.make_report`
(a failing report is logged and never costs the run its results). Every report
starts with the common processing section (`utils.report.add_processing_section`:
performance measures, timing, task stream, task times, the resources of the cluster,
of the worker slots and of the tasks); the application's results section lives
in `<application>_report.py`, built with `utils.report.Report` and the
pyplot-free figures of `utils/report_plots.py`: next to the application or, for
the applications at the top of `distributed_applications/imaging/`, in its
`reports_generation/` package. `image_cube_single_field` and
`find_continuum_ultra` return, with or without `report`,
`return_dict["report_arguments"]`: copies (not the caller's objects) of the
keyword arguments of their report function but `return_dict`, `report` and
`thread_info`. Their module's `make_report(return_dict, report="html", ...)` passes
them to the report function; it is validated by the `"make_report"` block of the
module's schema and has no configuration validator, so no `input_checked`. The
application hands it to `utils.report.make_report`; a user calls it to make the
report of a finished run later (a direct call raises). A new argument of such a
report function goes into `report_arguments`. Import `make_report` with
`from <module> import make_report`: the package `distributed_applications.imaging`
binds each application function over its module's name, so
`import <module> as name` gives the function. For the task stream and the
resource monitor, a node task records `start_unixtime` and its execution identity
(`hostname`, `process_pid`, `thread_native_id`, `worker_name`) and returns a dict.
Right before its first compute the application records what its graphs run on
(`utils.data_partitioning.get_compute_resources`, the driver step
`T_get_compute_resources`) under `return_dict["compute_resources"]`, which the
performance measures and the plots of `utils/resource_plots.py` read.

### The `simulation` subdomain (port of SIRIUS)
`simulate_processing_set` is a **pure generator**: there is no input processing
set; the node task is mapped over `parallel_coords = {"time", "frequency"}` and
each task writes its block into an MSv4 skeleton the driver created.

### Image quality metrics (port of the CASA pipeline's imaging QA metrics)
The telescope-neutral metrics of `image_analysis` (pipeline mapping, departures, tolerances) are documented in `IMAGE_QUALITY_METRICS.md` at the repo root; keep it current when a metric changes.

### Imaging implementation notes
The cube imager's primary beam (`ipower=2`, the CASA power-pattern definition) and
the simulator's analytic and beam-polynomial antenna beams are evaluated by one
function, `processing_functions/simulation/antenna_beams.py::symmetric_beam_response`
(the C++ visibility kernel reproduces it; the cube imager interpolates the
textbook Airy disk from a radial table, within 1e-9 of it): the obscured Airy disks of
`processing_functions/imaging/primary_beam/airy_disk.py` (textbook by default,
CASA's `PBMath1DAiry` with `func="casa_airy"`) and the EVLA beam polynomial,
zero beyond `max_rad_1GHz` when the model has one. The continuum imager evaluates
its prescriptions in `processing_functions/imaging/primary_beam/continuum_primary_beam.py`:
CASA's `PBMath1DAiry` with the rounding of CASA's single-precision beam image, and the
textbook Airy disk of `make_pb_symmetric.airy_disk_rorder_v2`. The Adaptive Scale Pixel
deconvolver (`processing_functions/imaging/model_update/deconvolvers/aspclean/`, a port of
CASA's `AspMatrixCleaner`) does its FFTs through
`processing_functions/include/fft.hpp`, as MTMFS does, over the vendored
pocketfft (`pocketfft_hdronly.h` beside it, the BSD-3 header-only FFT behind
NumPy/SciPy, kept verbatim with its licence block); its per-Aspen L-BFGS
(`include/asp_lbfgs.hpp`) reproduces ALGLIB's `minlbfgs` as CASA and LibRA
call it (unpreconditioned, the scale only in the stopping tests, More-Thuente
line search; written independently, as ALGLIB is GPL) and is exposed for
tests as `aspclean.lbfgs_minimize`. Documented departures from CASA live in
`src/asp_clean.cpp`: exact linear convolutions in the residual update and the
Aspen fit (CASA's circular ones wrap the response of a component near an edge
around to the opposite edge), separable spectra with real (half spectrum)
transforms, no transform for point components, no end of the model
update after a Hogbom run (CASA's, kept as
`cycle_control_params["asp_stop_after_hogbom_run"]`), no "diverging" guard
(`AspMatrixCleaner` "5. Diverging" of CASA and LibRA), and Gaussian components
held on the mask by their share of flux (`asp_min_mask_coverage`), where CASA
tests `mask (*) scale` with scales that do not sum to 1. Beyond CASA, the
imager's Asp starts each model update with components shaped by the residual
(Ma, Zhang & Zhang 2026) and cleans smoothed residual that is significant at
its scale below the threshold (`asp_residual_components`,
`asp_scale_significance`, on by default; the kernel options are `AspOptions`
in `include/asp_clean.hpp`, off by default there).
Like Hogbom and MTMFS it takes the divergence test shared by the
deconvolvers (`deconvolvers/include/plane_stop_test.hpp`); `asp_clean()`
gives it the RMS limit at `(1 + gain)` times the lowest RMS and no peak
limit, as Asp's least-squares components can raise the peak of a healthy
residual. Compare Asp with LibRA's copy (ARDG-NRAO/LibRA); its pixel shift
fix is not needed, because these convolutions are centred on odd and even
axes. The
PSF beam fit is switchable
(`psf_fitting_method="astroviper" | "casa"`); `"casa"` is a C++ port of CASA's
`StokesImageUtil::FitGaussianPSF` (CAS-13022,
`processing_functions/image_analysis/psf_gaussian_fit_cpp/`) that reproduces
`tclean`'s restoring beam exactly on the same PSF.

**FFTs in Python.** Every FFT done in Python (the gridder normalization, the
restore, the automatic mask, the MT-MFS spatial-Hessian check, the Zernike beams
and the fringe fit) goes through `processing_functions/fft.py`, in the library
`fft_backend` names: `"numpy"`, `"scipy"` or `"pyfftw"`; the three round
differently. The shifts (and their fold into sign checkerboards on even axes),
the frequencies and `next_fast_len`, which also sizes the gridders' grids
(`processing_functions/imaging/utils/fft_sizing.py`), do not depend on it. No
other module imports `numpy.fft`, `scipy.fft`, `scipy.fftpack` or pyFFTW, or a
scipy.signal or astropy function that transforms inside (the list is in
`tests/unit/test_fft_module_rule.py`); `check_fft_backend` imports the library
by name to check that it is installed. The deconvolvers' C++ kernels transform
with pocketfft through `processing_functions/include/fft.hpp`.

**PSF of twice the image size.** The PSF that `exact_psf_subtraction`
subtracts (cube Hogbom only; Asp and continuum imaging refuse the option)
has twice the `l` and `m` extents of `img_xds`, so it cannot share its
coordinates and is kept outside `img_xds` and its data groups, as a NumPy
cube `(nt, nf, np, 2 n_l, 2 n_m)`.
`make_subtraction_point_spread_function_single_field` makes it once per
channel, in the correlation basis, from the `WEIGHT_IMAGING` of the setup (not
recomputed: Briggs weights depend on the uv cell, which the larger grid
halves); with imaging weights equal in every correlation, as the imager's
are, it is made once, for the first correlation on one uv grid, and copied to
the others. It reaches `deconvolve` as
`deconvolve_params["subtraction_psf_cube"]`. It is used only for the
subtraction: the beam fit, `max_psf_sidelobe` and the restore keep the
image-sized PSF.

**Polarization.** The residual update grids and degrids in the instrument
(correlation) basis and the model update deconvolves in the Stokes basis;
`transform_polarization_basis` converts the image dataset at the boundary
between the two, except the cube's model, as a round trip to the correlations
and back rounds: its uv grid is made from its Stokes planes, combined into the
correlations as they are padded (`fft_norm_img_xds`'s
`new_polarization_basis`). Two modes are supported, fixed by
`image_params["polarization_coords"]`
(`processing_functions/imaging/utils/imaging_polarization.py`): the two parallel
hands give `["I", "Q"]` (linear feeds) or `["I", "V"]` (circular feeds), and
all four correlations give `["I", "Q", "U", "V"]`; any other request is
refused. Only the correlations a request needs are loaded (the driver adds
their index positions to every task's data selection). In a four-correlation
basis the sky images are complex, because a cross hand is not conjugate
symmetric on its own (`XY = U + iV`, `YX = U - iV`; `RL = Q + iU`,
`LR = Q - iU`): `ifft_norm_img_xds` keeps them complex and the transform to
Stokes takes the real part, so Stokes images are always real and the two-hand
path is untouched. A sample with any loaded correlation flagged is dropped for
all of them (no pseudo Stokes I), which gives every plane the same uv coverage
and hence the same PSF.

**Measurement Set v2 input.** `image_cube_single_field` also
images a Measurement Set v2 directly, with either I/O engine
(`utils/measurement_set_v2.py::is_measurement_set_v2` detects it; guards in
the driver refuse a missing engine, the write-back flags,
an empty `scan_intents` selection and an MSv4 without the data group (or one
of its four roles; `check_data_group_msv2`) before anything is
written). AstroVIPER has no MSv2 reader of its own: the driver opens the MS
lazily with XRADIO's `xradio_msv2` engine (`open_msv2`,
`array_backend="xarray"`, `partition_cache="read"` unless
`XRADIO_MSV2_PARTITION_CACHE` is set, so with the default options the input
is never written), builds the graph
mapping exactly as for a Zarr processing set, and `add_lazy_input_data`
gives every task, under the mapping key `lazy_input_data`, the lazily indexed
data-group variables of its selection (baseline names as integer codes into a
name table, to keep the graph payload small). The node task reads them with
`load_processing_set_msv2`
(`utils/measurement_set_v2_input.py`); an `MSv2ChangedError` aborts
the run instead of skipping the chunk. Every value comes from the engine, so
the images equal those of the MS converted with
`convert_msv2_to_processing_set` (same `partition_scheme`). python-casacore
holds the GIL: deploy with processes (Dask `threads_per_worker=1`, or MPI),
not threads.

---

## 4. Core Domain Concepts (from XRADIO)

You must understand these data structures; they appear in nearly every function.

- **Processing Set** (`ps_xdt`): an `xarray.DataTree` whose child nodes are
  individual **Measurement Sets**. Iterate as `for ms_name, ms_xdt in
  ps_xdt.items(): ...`.
- **Measurement Set v4** (`ms_xdt` / `ms_xds`): self-describing correlated data
  for a single observation/SPW/pol-setup. The main dataset holds `VISIBILITY`
  (interferometer) or `SPECTRUM` (single dish), plus `UVW`, `WEIGHT`, `FLAG`,
  with sub-datasets (`antenna_xds`, `field_and_source_*`, `weather_xds`, …) in
  attributes. Dimensions: `time × baseline_id × frequency × polarization` for Visibility correlated datasets (interferometers) and `time × antenna_name × frequency × polarization` for Spectrum correlated datasets (single dish).
- **Image dataset** (`img_xds`): Two coordinate spaces:
  - **image domain** dims `(time, frequency, polarization, l, m)`
  - **uv / grid domain** dims `(time, frequency, polarization, u, v)`
  Created via `xradio.image.make_empty_sky_image(...)`.

### Lazy vs. eager (naming tells you which)
- `open_*` → **lazy**: loads only metadata; data variables are Dask arrays.
  (`open_processing_set`). Used in the distributed_applications layer.
- `load_*` → **eager**: loads everything into memory now.
  (`load_processing_set`). Used in node_tasks layer.

### XRADIO accessors (used heavily — prefer these over hand-rolled logic)
- Processing set: `ps_xdt.xr_ps.summary()`, `.get_freq_axis()`,
  `.get_combined_field_and_source_xds()`, `.get_combined_antenna_xds()`,
  `.sizes`: https://xradio.readthedocs.io/en/latest/measurement_set/api.html#processingsetxdt-api
- Measurement set: `ms_xds.xr_ms.sel(data_group_name='imaging')`,
  `.get_field_and_source_xds()`, `.get_partition_info()`: https://xradio.readthedocs.io/en/latest/measurement_set/api.html#measurementsetxdt-api
- Image: `img_xds.xr_img.add_data_group(...)`, `.delete_data_variables(...)`,
  `.get_lm_cell_size()`

---

## 5. Data Groups: the core bookkeeping concept

> Authoritative refs: XRADIO §Data Groups
> <https://xradio.readthedocs.io/en/latest/measurement_set/overview.html#data-groups>
> and `src/astroviper/utils/data_group_tools.py`.

A **data group** lets one dataset hold **multiple versions of the same logical
variable** (e.g. raw vs. corrected vs. residual visibilities) without
overwriting. It is a dict stored at `xds.attrs["data_groups"]` and here is an MSv4 example:

```python
ms_xds.attrs["data_groups"] = {
    "base": {
        "correlated_data": "VISIBILITY",
        "flag": "FLAG",
        "weight": "WEIGHT",
        "uvw": "UVW",
    },
    "imaging": {
        "correlated_data": "VISIBILITY_CORRECTED",
        "flag": "FLAG",
        "weight": "WEIGHT_IMAGING",
        "uvw": "UVW",
    },
    "model": {"correlated_data": "VISIBILITY_MODEL", "uvw": "UVW"},
    "calibrated": {
        "correlated_data": "VISIBILITY_CORRECTED",
        "flag": "FLAG_CORRECTED",
        "weight": "WEIGHT_CORRECTED",
        "uvw": "UVW",
    },
}
```

Here is an image example (image-side roles):
```python
img_xds.attrs["data_groups"] = {
    "residual": {
        "sky": "SKY_RESIDUAL",
        "point_spread_function": "POINT_SPREAD_FUNCTION",
        "primary_beam": "PRIMARY_BEAM",
        "mask": "MASK",
        "beam_fit_params_point_spread_function": "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
    },
    "model": {"sky": "SKY_MODEL", "mask": "MASK"},
    "restored": {
        "sky": "SKY_RESTORED",
        "point_spread_function": "POINT_SPREAD_FUNCTION",
        "primary_beam": "PRIMARY_BEAM",
        "mask": "MASK",
        "beam_fit_params_point_spread_function": "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
    },
}
```

- **Keys = logical roles examples** (lowercase): `correlated_data`, `flag`, `weight`,
  `uvw`; `sky`, `visibility`, `point_spread_function`,
  `primary_beam`, `mask`, `uv_sampling`, … (image side). Plus metadata keys
  `date` and `description`.
- **Values = data-variable names** (UPPERCASE). Groups may share variables
  (above, `base` and `imaging` share `FLAG`/`UVW`).
- A new version of a variable is the standard name + `_` + a descriptor, e.g.
  `VISIBILITY` → `VISIBILITY_PHASE_SHIFTED`, `VISIBILITY_MODEL`,
  `VISIBILITY_RESIDUAL`; `SKY` → `SKY_RESIDUAL`, `SKY_MODEL`.

Not all keys need to be present for a given data group, and additional keys can be added as needed, but must be added to the schema in XRADIO. For example, the MSv4 data group model  does not have the key weight.

### Always use the tooling in `utils/data_group_tools.py`
Do **not** mutate `attrs["data_groups"]` by hand. The standard two-step pattern
used everywhere in imaging:

```python
from astroviper.utils.data_group_tools import (
    create_data_groups_in_and_out,
    modify_data_groups_xds,
)

# 1) Resolve in/out groups (validates input exists; guards against accidental
#    overwrite unless overwrite=True). out = {**in, **out_modified}.
data_group_in, data_group_out = create_data_groups_in_and_out(
    img_xds,
    data_group_in_name="residual",
    data_group_out_name="model",
    data_group_out_modified={"sky": "SKY_MODEL"},
    overwrite=False,
)

# 2) ... compute and write the new data variable(s) into the dataset ...

# 3) Register the new group (in place) + stamp date/description audit trail.
modify_data_groups_xds(
    img_xds,
    data_group_out_name="model",
    data_group_out=data_group_out,
    description="Deconvolved model image.",
)
```
- For **processing-set-wide** changes use the `*_ps_xdt` variants
  (`create_ps_xdt_data_groups_in_and_out`, `modify_data_groups_ps_xdt`) — they
  iterate all MSes and **assert the layout is identical across MSes** (ignoring
  `date`/`description`).
- `date`/`description` are an append-only audit trail (`"; "`-joined). Write a
  meaningful `description` for every new group.
- Conventional group names in the imaging loop: `base` → `corrected` →
  (`residual`, `model`).

### Data-group parameter naming (imaging processing functions)
Every imaging processing function names its data-group parameters from a fixed
vocabulary so call sites read consistently:

| Parameter | Side | Role |
| --- | --- | --- |
| `ms_data_group_in_name` / `ms_data_group_out_name` | measurement set | input / output group name |
| `image_data_group_in_name` / `image_data_group_out_name` | image dataset | input / output group name |
| `ms_data_group_out_modified` / `image_data_group_out_modified` | — | dict of role → new data-variable name for the output group |
| `processing_set_data_group_name` | processing set | the (input) group name applied across **every** MS in a processing set — used by the node tasks that operate on a whole `ps_xdt` |

- Use `image_data_group_*`; use the explicit `_in_`/`_out_` split
  (not a single bare `..._data_group_name`).
- **Not all four are needed** — a function uses only the ones it touches (e.g. a
  gridder reads an MS and writes an image, so it has `ms_data_group_in_name` +
  `image_data_group_in_name`/`image_data_group_out_name`).
- When a function genuinely consumes/produces **more than one group of the same
  side+direction**, append the role to the canonical name rather than inventing
  a new prefix. Example —
  `calculate_residual_visibilities` forms `residual = observed − model` from two
  MS inputs and one MS output: `ms_data_group_in_observed`,
  `ms_data_group_in_model`, `ms_data_group_out_residual`.

---

## 6. The Python ↔ C++ Memory Contract

> **This is the most important performance/correctness rule in the repo.** It
> applies to all pybind11 kernels (gridder, degridder, imaging weights, Hogbom,
> ASP).

**Python always owns and controls large-array memory. C++ is given pointers to
read/write Python-owned NumPy buffers in place. No unnecessary copies are ever
made.** Concretely, the bindings (`.../python/bindings.cpp`) follow these rules —
match them in any new kernel:

1. **Arrays: explicit zero-copy validation.** Read-only inputs may use
   `py::array_t<T, py::array::c_style>` when the corresponding argument is
   declared with `.noconvert()`. Writable arrays use untyped `py::array` plus
   explicit dtype, layout and writeability checks, preventing pybind11 from
   silently allocating a converted temporary. **Never add `forcecast` to a
   large array.**
2. **Explicit checks before compute**: verify `ndim`/shape, require
   C-contiguity (`require_c_contiguous(...)` of
   `processing_functions/include/array_contiguity.hpp` — tells the caller to
   use `np.ascontiguousarray()` if needed), and for outputs require writeability
   (raise if `info.readonly` / `!arr.writeable()` — message: "modified in
   place"). The MT-MFS residual is the documented exception: its spatial
   planes must be contiguous, but its outer Taylor-term stride may exceed one
   plane so a polarization slice can still be updated in place.
   Alignment is independent of contiguity. Compare dtype values with `.equal()`,
   never descriptor identity or buffer-format strings. External buffers may be
   unaligned after Dask spilling or process transfer: use the scalar byte-safe
   loads/stores in `processing_functions/include/scalar_buffer.hpp` rather than
   dereferencing typed pointers. These fixed-size accesses never allocate an
   array copy. Imaging-weight kernels retain their separately dispatched aligned
   fast path. Concurrent gridding retains aligned atomics and uses striped locks
   for unaligned destinations. FFT inputs that require aligned storage use at
   most one row of scratch, never an image-sized realignment buffer. The gridder
   normalization's FFTs go through `processing_functions/fft.py`. On even axes it
   transforms an aligned plane in place under `"numpy"` and `"scipy"`; under
   `"pyfftw"` pyFFTW's interface copies the plane twice and allocates the result
   when it plans (3 planes, then 1; a cached plan keeps its arrays 0.1-0.2 s). On
   even axes an unaligned plane goes through one aligned row under `"numpy"` and
   `"pyfftw"`; scipy copies it (1 plane). Under `"scipy"` the forward transform
   of an aligned plane is stored back into the plane through a plane-sized
   temporary, as scipy returns another array over the plane's memory. On an odd
   axis the shifts are rolls, a copy of the plane each, and the transform writes
   one new plane under `"numpy"` and `"scipy"` (2 planes with the roll) and takes
   the interface's under `"pyfftw"` (4 planes with the roll when it plans, then
   3). numpy computes single-precision forward transforms in double precision and
   copies the lines of each call to double and back: 32 rows of a plane for a
   block of 8 lines of an aligned plane, 4 per line of an unaligned one. The
   restore's forward transforms write a new half spectrum, and its inverse works
   in place along the first axis and writes the output plane: its convolution
   keeps the spectrum and the output (2 planes) besides the plane under every
   option, pyFFTW's through direct `pyfftw.FFTW` plans, numpy's with its
   double-precision copies of a block of 8 lines in single precision. Under
   `"scipy"` an unaligned plane is copied whole before its forward transform (1
   plane, as at the gridder normalization; 3 planes in a restore to a target
   beam, which sums the model and residual spectra before one inverse); numpy
   and pyFFTW read it through one aligned row. The automatic mask's padded
   transforms take three padded planes under every option, pyFFTW's through
   direct plans. Under `"pyfftw"` the Zernike beams and the fringe search go
   through pyFFTW's interface: 4 and 3 output planes when it plans, 3 and 2
   after, against 2 under `"numpy"` and `"scipy"`. The MT-MFS spatial-Hessian
   check takes scipy's peak under every option, plus numpy's double-precision
   copies of a block of 8 lines in single precision.
3. **In-place output.** Accumulators (`grid`, `normalization`) and CLEAN buffers
   (residual/model cubes) are written through `mutable_data()` pointers; they
   are *not* returned. Repeated calls accumulate (e.g. summing over MSes). The
   Python functions follow the same rule (§8, *One name per object*).
4. **Release the GIL during compute**: capture raw pointers, then
   `py::gil_scoped_release release;` around the heavy loop. The NumPy buffers
   stay valid because Python owns them.
5. **No implicit complex narrowing.** The gridder's `grid`/`normalization` and
   the degridder's `grid`/`vis_data` are taken as untyped `py::array` precisely
   so pybind11 cannot safe-cast a `complex64` buffer into a `complex128`
   temporary (which would silently drop the caller's writes). The bindings
   inspect each array's dtype and dispatch to the templated kernel: the gridder
   accumulates into a `complex64` *or* `complex128` grid (templated on the grid
   float type; visibilities stay `complex128`), and the degridder reads a
   `complex64`/`complex128` grid and writes `complex64`/`complex128`
   visibilities in place — all four combinations are explicitly instantiated.
6. **Threading inside the kernel** is via a `processing_function_threads` argument →
   `std::thread` workers; a count below 1 runs one thread, as `1` does (serial),
   never `std::thread::hardware_concurrency()`. The kernels run their parallel loops
   with `processing_functions/include/parallel_for.hpp` (`thread_count`, `run_threads`,
   `parallel_for`), except the many-threads Hogbom, whose persistent `RowThreadPool`
   keeps its threads across the iterations of a model update and takes its count from
   `thread_count`. A task's `processing_function_threads`
   is the most threads its processing functions compute with at once: a kernel that
   runs FFTs inside a parallel loop shares the count between them and never
   multiplies it (Asp gives each running plane `max(1, count / active)` FFT threads,
   `FftThreads` in `aspclean/src/asp_clean.cpp`). The results do not depend on the
   count, except the anti-alias gridders', whose atomic adds into shared cells sum in
   the threads' order, and those of the Python FFTs, whose libraries may round
   differently with another count at some sizes. The Python FFTs (`fourier_transform`,
   the restore, `primary_beam_correction`, feather, `make_auto_mask`) pass the count to
   scipy.fft and pyfftw as it is: their scipy interfaces refuse `0` and read a
   negative `n` (down to `-os.cpu_count()`) as `os.cpu_count() + 1 + n`, and
   `pyfftw.FFTW`, which `processing_functions/fft.py` uses for unaligned complex
   buffers under `"pyfftw"`, takes it as an unsigned int (a negative count raises
   `OverflowError`);
   the direct `pyfftw.FFTW` plans of the restore and the automatic mask read it as
   scipy.fft does; numpy.fft takes no count: under `"numpy"` the Python FFTs run one
   thread. The MT-MFS spatial-Hessian check, the Zernike beams and the fringe fit,
   which have no count, run one thread. Outside the count are the
   BLAS and OpenMP threads of NumPy and SciPy, and the I/O threads of the chunk
   reads, which read up to the count of arrays at once, each with its own pool of up
   to `_READ_CONCURRENCY` threads (`utils/chunk_io/zarr_chunks.py`). Concurrent
   writes to shared grid cells use lock-free `std::atomic_ref<double>` adds (C++20) —
   `complex<double>` is added as two `double` lanes.

---

## 7. Parallelism Model (GraphVIPER)

> Ref: <https://graphviper.readthedocs.io/en/latest/graph_building_tutorial.html>

GraphVIPER is a Dask MapReduce layer. The flow used by AstroVIPER:

1. **`parallel_coords`** — dict keyed by the dimension(s) to parallelize over
   (for cube imaging: `frequency`). Build with
   `make_parallel_coord(coord=..., n_chunks=...)`. Chunks may overlap.
2. **`node_task_data_mapping`** — from
   `interpolate_data_coords_onto_parallel_coords(parallel_coords, ps_xdt)`.
   Maps each graph node → `{chunk_indices, parallel_dims, data_selection,
   task_coords}`.
3. **`map(input_data, node_task_data_mapping, node_task, input_params, ...)`** —
   builds the map stage.
4. **`reduce(viper_graph, reduce_fn, input_params,
   mode="tree"|"single_node"|"tree_n")`** — `reduce_fn(input_data,
   input_params)`. `"tree"` is a binary tree, `"single_node"` reduces
   everything in one task, and `"tree_n"` is the variable-arity tree
   (`n_batch` inputs per reduce task).
5. `generate_dask_workflow(viper_graph)` → `dask.compute(...)`.

When applicable multiple instances of map-reduce can be done in a single distributed_application.

### Two levels of parallelism (don't conflate them)
- **GraphVIPER Map-Reduce**: Distributed parallelism using Dask or MPI
- **Within a task**: `processing_function_threads`, passed down unchanged from
  distributed_applications to the C++ kernels (the same parameter name at every layer of the
  stack). A distributed application first resolves `0` (auto), once, with
  `utils/data_partitioning.py::resolve_processing_function_threads`: the CPUs per Dask worker
  thread of the host with the fewest (`dask.system.cpu_count()` where the tasks run, over the
  host's worker threads), at least 1, and 1 where these are not known (MPI, a scheduler not
  recognised). When a host's worker threads times the count exceed its CPUs, it logs one warning
  that lists every such host; it never refuses a count. An application that calls other
  applications (Delphi, the simulator's report) calls them inside
  `processing_function_threads_resolved` with the count it resolved, so that they neither query
  the workers nor warn again.
  `tests/unit/distributed_applications/test_processing_function_threads.py` runs each
  application that takes the count and tests that the count reaches each C++ kernel and
  Python FFT that takes one and that its runs call (every C++ kernel with a count but
  Asp's plane `clean`, which no application calls), and that `0` is resolved; it tests that one
  call of the PSF application, of Delphi and of the simulator with its report warns once. List a new extension module there, and a new binding that
  takes the count, with a run that reaches it.
  `tests/unit/processing_functions/test_kernel_thread_counts.py` fails on a kernel source
  under `processing_functions/` or `_kernels/`, other than the vendored pocketfft, that
  names `hardware_concurrency` outside the alternative kernels' `available_cpus()`, their
  cap of a count at the process's CPUs.

### Why this design (do not regress it)
GraphVIPER deliberately **loads data inside compute nodes** rather than as
separate Dask array nodes. This (a) fixes Dask "memory backpressure" for large
in-memory image cubes Dask can't see, and (b) keeps the graph small (Xarray-
backed Dask datasets create a node per data variable — fatal for MS-style data
with many variables). Keep I/O inside node tasks; don't expand the graph with
per-variable nodes.

---

## 8. Coding Conventions

> AstroVIPER follows XRADIO's conventions:
> <https://xradio.readthedocs.io/en/latest/development.html#coding-conventions>

- **Naming — the critical rule** (mismatches break schema checks and data-group
  lookups):
  - **Coordinates**: lowercase `snake_case`, eagerly loaded — e.g. `frequency`,
    `time`, `polarization`, `antenna_name`, `baseline_id`, `l`, `m`, `u`, `v`.
  - **Data variables**: UPPERCASE `SNAKE_CASE`, lazily loaded — e.g.
    `VISIBILITY`, `WEIGHT`, `UVW`, `FLAG`, `SKY_RESIDUAL`,
    `POINT_SPREAD_FUNCTION`, `PRIMARY_BEAM`, `WEIGHT_IMAGING`.
  - **New versions**: `STANDARD_NAME` + `_` + descriptor (`VISIBILITY_MODEL`,
    `SKY_MODEL`).
  - **Functions / variables**: `snake_case`, **descriptive** (`image_size`, not
    `imsize`).
  - **Classes**: `CamelCase` (`Interface`).
  - **Consistency**: Parameter names should be consistent throughout the stack.
    One name per parameter and one spelling per value: no aliases, no case
    folding. An unsupported value or combination is refused, never coerced or
    replaced (e.g. by another deconvolver).
  - **CLEAN terminology**: an **imaging cycle** (or simply *cycle*) is one
    **residual update** followed by one **model update**; use exactly these
    three terms in code, docstrings, docs and notebooks, matching the
    imagers' `residual_update` / `model_update` and the `max_cycles` /
    `max_iter_per_cycle` / `threshold_per_cycle` parameters. Never call
    anything a major or minor cycle (major/minor axis
    of a Gaussian beam is fine). CASA parameter names may be cited in brackets
    for orientation, e.g. `max_cycles` [CASA `nmajor`]. **Cycle control** is
    the stop test between the residual update and the model update (the
    functions of `processing_functions/imaging/utils/cycle_control.py`,
    which work on the dictionary
    `cycle_control_state`); **iteration control** is the stop test inside the
    model update (the deconvolver kernels). A quantity keeps one name from
    cycle control down to the kernel arguments.
- **One name per object: an argument changed in place is not returned.** A
  function either changes an argument in place or returns a new object for
  it, never both, as Python's `list.sort()` (changes the list, returns `None`)
  and `sorted()` (returns a new list). A function that adds, replaces or
  removes variables, coordinates or attributes of a dataset it was given,
  writes into an array it was given, or updates a dict or list it was given
  (accumulators and merges included) returns nothing for that argument; the
  caller keeps using its own name. What a function returns is new: timings,
  statistics, records, or objects it made. A flag that chooses between the two
  follows the rule in each branch: `transform_polarization_basis(...,
  overwrite=True)` changes its input and returns `None`; with
  `overwrite=False` it returns a new dataset. The Parameters entry of an
  argument that is changed says so ("Changed in place: ..."), and the Returns
  section lists only new objects. A function that returns a new object does
  not change its argument: metadata (`attrs`, data groups) that a shallow copy
  shares with the argument is copied before it is changed. Never add an
  image-sized copy to avoid a change in place (the memory budgets of the tests
  do not grow). Two kinds are exempt: decorators, which return the function
  they decorate, and functions given an output buffer, which fill and return
  it: an `out=` argument (NumPy style), or SciPy's `overwrite_x`, which lets
  a transform put its result in the memory of its input (the transforms of
  `processing_functions/fft.py`, and the `overwrite_input` of the
  normalization's transforms, built on them); callers use the returned
  array, not the input.
- **Interface classes**: a class exists only where several implementations
  share an interface (imagers, gridders, deconvolvers, solvers). Where the
  implementations of an interface form families whose methods take different
  arguments, each family has its own base class that declares its signatures,
  also while it has one member. An interface class has the metaclass
  `astroviper.utils.interface.Interface`, which enforces the first two rules:
  - static methods only: no `__init__`, instances, class methods or
    properties;
  - class attributes are constants that declare the implementation (its
    `name`, what it supports) and are never reassigned;
  - a base class defines the interface and the shared helpers, and a subclass
    calls a helper through the base-class name (no dispatch through `cls` or
    `self`);
  - a registry (`make_registry`) maps the user's string to a class; every
    public function takes the registry name (a `str` such as `"anti_alias"`),
    and the class is looked up in the registry where its methods are called;
    drivers never name an implementation. The cube entries pass the imager's
    registry name to `imaging_cycle`; the continuum application finds its
    imager once, with `imager_name` from its imaging mode and the user's
    `continuum_mode`, and passes the registry name (`imager`) to its graph
    nodes and to the map task's step `residual_update_continuum_single_field`;
    `restore_continuum_image`, the entry for a stored image, finds it from the
    image's metadata; strings, never classes, travel through the public
    functions;
  - a method receives all its inputs as arguments, and state lives in the
    datasets it is given (`ps_xdt`, `img_xds`, `gcf_xds`), never in the class;
  - an imager's stage methods (`imaging_setup`, `residual_update`, `combine`,
    `model_update`, `imaging_conclude` and the members its family's base
    adds) hold the sequence of their stage; the stage packages
    (`imaging_setup/`, `residual_update/`, `model_update/`,
    `imaging_conclude/`) hold only code that knows no mode, which the imagers
    and other stage functions call. Outside the imager classes nothing tests
    the mode or resolves an imager from it, but the entries that resolve
    their imager (the continuum application from its `continuum_mode`, the
    cube PSF node task from its imaging mode, `restore_continuum_image` from
    a stored image's metadata) and the configuration checks, which apply
    each mode's rules; graph nodes read the registry by the name they are
    given. What differs between the imagers of a family (the caches a
    continuum imager keeps, the model its map tasks predict from) is a
    constant of the class.
- **Formatting**: **Ruff** (enforced by CI + pre-commit). Don't hand-format.
- **Imports**: prefer **absolute** imports (`from
  astroviper.processing_functions.imaging.residual_update.residual_update import ...`). Relative
  imports appear only as short re-exports in `__init__.py` files. Heavy/optional
  deps (dask, zarr, matplotlib, the C++ ext, even numpy in some hot node-task
  paths) are frequently imported **inside functions** to keep worker import time
  and graph-serialization cost low — follow the local pattern in the file you're
  editing. No * imports.
- **Docstrings**: **NumPy-style** for all functions/classes (see
  `data_group_tools.py` and `make_visibility_grid.py` for exemplars — Parameters,
  Returns, Raises, See Also).
- **Shared parameter docs (`astroviper.utils.param_docs`) — the rule for
  repeated APIs**: when the same parameter is spelled out in more than one
  public function (the common case: the distributed applications, node task, and processing
  function of one feature all declaring `image_params`,
  `processing_function_threads`, …), its description must **not** be
  hand-copied between docstrings. Instead:
  1. Put the canonical description in the subdomain's registry — for imaging,
     `processing_functions/imaging/_param_docs.py` (`IMAGING_PARAM_DOCS`,
     `{param_name: description}`).
  2. Decorate every function that shares it with `@shares_param_docs`
     (`from astroviper.utils.param_docs import shares_param_docs`) and make
     sure the file is listed in `_target_files()` in `utils/param_docs.py`.
  3. Run `python -m astroviper.utils.param_docs sync` to rewrite the source
     docstrings, then re-run `ruff format`. `... param_docs check` runs in
     pre-commit and CI and fails on drift.
  Only the *description* is shared — each function keeps its own
  `name : type, default ...` line, so defaults may differ per layer. This
  applies to **all future work with a repeated API**, not just imaging: a new
  subdomain gets its own `_param_docs.py` registry following the same pattern.
  See [WORKED_EXAMPLE.md](WORKED_EXAMPLE.md) for the worked imaging example.
- **Logging**: use the **toolviper** logger, not `print`:
  ```python
  import toolviper.utils.logger as logger

  logger.info(...)
  logger.debug(...)
  ```
  The log level in node_tasks and processing_functions should always be debug or higher because there will be many instances of these functions.
- **Performance**: vectorize with NumPy; if not feasible, use C++; verify with timing.
  Large arrays are timed via `T_*` keys collected into per-chunk `DataFrame`s —
  keep that bookkeeping when adding stages.
- **Parameter validation**: the user-facing distributed-graph entry points use
  **toolviper's schema validation** — decorate the function with
  `@toolviper.utils.parameter.validate(config_dir=_PARAM_CONFIG_DIR)`, which
  reads `<config_dir>/<module_name>.param.json` (`<module_name>`: the last part
  of the function's `__module__`); the file holds one block per validated
  function of the module, keyed by the function name. **Rule: the schema file
  lives in the package of the module it validates** (not in a central
  `config/` directory): for the applications at the top of
  `distributed_applications/imaging/` in its `parameter_json/` folder
  (`os.path.join(os.path.dirname(os.path.abspath(__file__)), "parameter_json")`),
  for every other application (`imaging/find_continuum/` included) next to its
  module (`os.path.dirname(os.path.abspath(__file__))`). A `config_dir` without
  the file does not fail: toolviper warns and searches the whole package, so
  `tests/unit/distributed_applications/imaging/test_parameter_json.py` pins the
  imaging folder. JSON schemas check basic structure, types, and allowed
  strings; numerical bounds and conditional relationships belong in Python.
  A schema runs only at the function it decorates (a distributed application, or
  the `make_report` of its module); the validators of
  `processing_functions/imaging/config_check/` can also run below it (next
  bullet), so an allowed-value list may be in both: change both together (the
  report formats also in `utils.report.REPORT_FORMATS`).
  - **Validate where the settings are used:** distributed applications and
    processing functions validate direct calls by default. The imagers are the
    entry to the stage packages (`imaging_setup/`, `residual_update/`,
    `model_update/`, `imaging_conclude/`): an imager method checks its stage's
    settings, itself or through the stage function it hands its
    `input_checked`, and the stage functions it calls after its own check take
    `input_checked=True`. A node task checks its workflow and I/O settings
    (`check_driver_workflow`) and the settings it uses itself (the continuum's
    cycle control in its append and model-update nodes), and hands its
    `input_checked` to the imager method or processing-function entry that
    checks the rest. Node tasks and distributed applications import from the
    stage packages only the operations that are no stage of an imager, and the
    public API exports from them only functions meant for direct calls, which
    keep their checks (`test_layer_rule.py` lists both). Imaging entry points
    use keyword-only `input_checked=False`. Import and call the applicable
    configuration validators inside `if not input_checked`.
  - **Skip repeated configuration validation:** after successful validation, an
    upper layer passes `input_checked=True` down the stack; graph nodes also
    carry it through `input_params`. This applies to distributed entry points
    called from another validated workflow as well. Reuse the flag only for
    unchanged configuration in the same imaging mode. Newly derived or changed
    settings require their applicable checks before being marked checked.
  - **Keep validation centralized and non-mutating:** imaging configuration
    rules live in `processing_functions/imaging/config_check/`. The independent
    residual-update, model-update, and driver-workflow validators share utility
    predicates; they do not call one another. `check_config` orchestrates all
    three. Drivers require complete configuration before I/O, output creation,
    or graph construction; lower entry points check the settings they receive.
    Raise on malformed configuration without inserting defaults, coercing
    values, or substituting another configuration. Documented optional defaults
    must not modify the caller's mapping. Do not add inline rules or
    use the legacy default-inserting `check_params` helper for these checks.
  - **Keep runtime validation active:** `input_checked` skips configuration
    checks only. Checks on newly loaded data, derived products, numerical
    results, and native array contracts remain active in their owning modules.
    Metadata preflight must stay cheap: inspect coordinates, attributes, shapes,
    and dtypes without reading bulk sample arrays or doing imaging work.
  - **Design for all imaging modes:** each imaging validator distinguishes cube
    and continuum, and single-field and mosaic layouts. Mosaic execution
    is currently unsupported, but its rules belong in the same validation
    architecture. Keep checks in clear logical blocks, with a description of
    each check and motivation for numerical acceptance criteria.

---

## 9. Do / Don't (gotchas)

**Do**
- Look for an existing implementation before writing a new one, in AstroVIPER
  (for C++, `processing_functions/include/`), XRADIO, ToolVIPER and GraphVIPER,
  and use it instead of writing another.
- Mirror existing patterns in `processing_functions/imaging/` for any new
  science function (data-group in/out resolution → compute in place → register
  group → return stats/timings).
- Keep new C++ kernels consistent with the §6 memory contract and with the
  binding patterns of the existing kernels.
- Pass `processing_function_threads` through unchanged from distributed applications (after
  they resolve `0`) to processing function kernels — the same parameter name is used at every
  layer.
- Pass `kernels` the same way: every function on the way from a distributed
  application to a kernel call site takes it keyword-only (default `None`) and
  forwards `kernels=kernels` to the next one
  (`tests/unit/kernels/test_kernels_threading.py` checks this, a new caller
  included). A call site resolves its entry only inside `if kernels is not None:`
  with `astroviper._kernels.resolve`, so the default calls the reference entry
  directly and imports nothing new.
- Keep the layering: graph code in `distributed_applications/`, I/O in `node_tasks/`,
  science in `processing_functions/`.
- Write processing functions for the full dimensionality of the XRADIO data
  structure (image: `time, frequency, polarization, l, m`); put any loop over
  a dimension (the per-channel imaging cycle loop) in the node task.
- Run `ruff format`, `pytest`, and rebuild after C++ edits before finishing.

**Don't**
- ❌ Add `forcecast` to (or otherwise allow silent copies / dtype conversions of)
  large arrays crossing the Python↔C++ boundary.
- ❌ Mutate `xds.attrs["data_groups"]` directly — use `data_group_tools`.
- ❌ Lowercase a data-variable name or uppercase a coordinate name.
- ❌ Put Dask/graph logic into `processing_functions/`, or science into
  `distributed_applications/`.
- ❌ Write a processing function that only works on a single channel, time
  or polarization plane (see the full-dimensionality rule in §3).
- ❌ Commit notebook outputs (pre-commit's `nbstripout` enforces this) or
  unformatted code.
- ❌ Introduce relative imports outside `__init__.py` re-exports.

## 10. Definition of Done for New Features
- Tests written with at least 80% coverage.
- Example notebook created (start from `docs/notebook_template.ipynb`).
- NumPy-style docstrings on all public functions.
- Initial performance testing done using larger datasets and relevant timing comparison with CASA.

---

## 11. Reference Links
- AstroVIPER repo: <https://github.com/casangi/astroviper>
- XRADIO docs: <https://xradio.readthedocs.io/en/latest/>
  - Data groups: <https://xradio.readthedocs.io/en/latest/measurement_set/overview.html#data-groups>
  - Coding conventions: <https://xradio.readthedocs.io/en/latest/development.html#coding-conventions>
  - Lazy vs eager (`open_`/`load_`): <https://xradio.readthedocs.io/en/latest/development.html#lazy-and-eager-functions>
- GraphVIPER docs: <https://graphviper.readthedocs.io/en/latest/>
  - Graph building tutorial (map/reduce, `parallel_coords`): <https://graphviper.readthedocs.io/en/latest/graph_building_tutorial.html>
- pybind11: <https://pybind11.readthedocs.io/> · scikit-build-core: <https://scikit-build-core.readthedocs.io/>

---
