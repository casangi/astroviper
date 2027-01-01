# Worked example: one cube image through the layers

The cube single-field imager shows how the four layers fit together. Each of
the three upper layers has a function `image_cube_single_field`. A typical user-facing
call (see the tutorial notebook
`docs/distributed_applications_tutorials/imaging/single_field_cube.ipynb` for a
runnable end-to-end version):

```python
from astroviper.distributed_applications.imaging import image_cube_single_field

return_dict = image_cube_single_field(
    ps_store="twhya_selfcal_lsrk_5chans.ps.zarr",  # input processing set (Zarr)
    image_store="twhya_clean.img.zarr",  # output image dataset (Zarr)
    image_params=image_params,  # image geometry + output coords
    imaging_weights_params={"weighting": "briggs", "robust": 0.5},
    cycle_control_params={
        "max_iter": 300,
        "max_cycles": 3,
        "threshold": 0.001,
        "gain": 0.1,
        "psf_sidelobe_factor": 1.5,
        "max_iter_per_cycle": -1,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
    },
    gridder="anti_alias",
    deconvolver="hogbom_many_threads",
    image_data_variables_keep=[
        "sky_residual",
        "sky_model",
        "mask",
        "point_spread_function",
        "primary_beam",
        "beam_fit_params_point_spread_function",
    ],
    processing_set_data_group_name="base",
    single_precision_image=True,
    processing_function_threads=1,
    n_mapping_parallelism={"frequency": 5},
    restore=True,
    overwrite=True,
)
```

The rest of this section walks down the layers behind that call:

### 1 Driver — `distributed_applications/imaging/image_cube_single_field.py`
The user-facing function hands all its arguments to
`run_cube_imaging("cube_single_field", ...)` in the same file. This body takes
the imaging mode and the name of the application from the registry name of the
imager. It checks the configuration, plans the run in
memory, checks the input against the plan, and only then creates the output,
so a configuration or an input that a check refuses leaves no image behind.
(`make_empty_image_xds`, `make_frequency_parallel_coords`,
`map_tasks_to_input`, `select_correlations` and `check_task_inputs` are in
`distributed_applications/imaging/driver_steps.py`.) Sequence:
1. **Configuration checks.** `resolve_processing_function_threads` (resolves
   `0`), `check_config(..., require_complete=True)` (unless `input_checked`),
   `check_image_output_destination` (an existing store needs `overwrite`),
   `check_input_storage` and, for a Measurement Set v2
   (`is_measurement_set_v2`), `require_msv2_engine`; then `load_clean_mask`,
   `_kept_image_variables` (adds the variables that the restore, the report
   and find_continuum's first round need to `image_data_variables_keep`) and
   `correlations_for_stokes` (the correlations the Stokes planes need).
2. **Plan, in memory.** The input is opened lazily: a processing set with
   `open_processing_set`, a Measurement Set v2 with `open_processing_set_msv2`,
   which also checks its data group (`check_data_group_msv2`). An empty
   selection is refused. `complete_primary_beam_params` looks up the dish and
   blockage diameters of the antennas, unless `primary_beam_params` gives a
   beam, so all tasks use the same beam. `make_empty_image_xds` makes the
   empty image (XRADIO's `make_empty_sky_image`, with the data groups of the
   kept variables); `calculate_mapping_parallelism_for_cube_imaging` decides the
   number of frequency chunks (one node task each) from a per-channel memory
   estimate and the available threads (`memory_beside_images` in
   `imaging/task_memory.py` gives what a task needs beside its images: the model
   update and, with `beam_models`, also the visibilities, the tables of the beams
   and the uv planes); `make_frequency_parallel_coords` makes
   `parallel_coords` (imaging is **parallelized over frequency** for cubes);
   `check_output_layout` checks `image_chunking`/`image_sharding` against
   the tasks. The node tasks' `input_params` carry `input_checked=True`.
   `map_tasks_to_input` (`interpolate_data_coords_onto_parallel_coords` plus
   each task's frequency boundaries) gives `node_task_data_mapping`;
   `select_correlations` adds the needed correlations to every task's data
   selection; for a Measurement Set v2, `add_lazy_input_data` gives every
   task the lazily indexed variables of its selection.
3. **Input preflight.** `check_task_inputs` checks the channel partitions of
   the tasks (`check_channel_partitions`), then runs `preflight_imaging_inputs`
   (`node_tasks/imaging/config_check.py`) on the metadata of the lazy input,
   timed as `T_input_preflight`; its spectral diagnostics are kept in
   `img_xds.attrs["input_validation"]` and in the returned dict. The
   measurement sets that are read must name the same variables: the node tasks'
   chunk reader gets one data group for all of them (`get_data_group_of_tasks`).
4. **Output creation**, the first write.
   `astroviper.utils.io.image_store.write_zarr_image_store(...)` (XRADIO's
   `write_image(..., out_format="zarr")`: creates the image store with
   correct coords/dims and returns its path, which newer XRADIO versions give
   the `.img.zarr` extension; every later step uses that path), then
   `create_empty_data_variables_on_disk(...)`: pre-allocated Zarr arrays
   (NaN-filled) for the variables in `image_data_variables_keep`, so map
   tasks can **lazily write their own slice**. FITS output gets its empty
   files from `_create_empty_fits_images`; with `find_continuum_first_round`
   the first round's store is created too (`create_find_continuum_first_round`).
5. **Graph.** `map(input_data=ps_xdt,
   node_task=node_tasks.imaging.image_cube_single_field, ...)` →
   `reduce(..., combine_return_data_frames, mode=reduce_mode)` →
   `_compute_cube_graph`: `generate_dask_workflow` → `dask.compute`, or
   `processes_with_mpi` with `compute_backend="mpi"`.
6. **Finish.** The beams of the planes without a fit, `release_data_tree`
   (the processing set), `zarr.consolidate_metadata`, the timing summaries,
   `return_dict["report_arguments"]` and, with `report`, the report
   (`distributed_applications.reports.report.make_report`).


### 2 Node task — `node_tasks/imaging/image_cube_single_field.py`
The node task has a **fully explicit, NumPy-documented, standalone-callable
signature** (`image_cube_single_field(image_params, imaging_weights_params, ...,
task_coords, data_selection, image_store, input_data_store, ..., graph_mode=True)`).
Its body is `run_cube_imaging_task("cube_single_field", ...)` in the same file:
it checks its workflow and I/O settings (`check_driver_workflow`) unless
`input_checked`; the processing function that it calls checks the rest.
1. Make the empty `img_xds` of the chunk in the correlations
   (`make_task_image` of `node_tasks/imaging/task_input.py`).
2. Get the data (`load_task_visibilities`, same module): `input_data` if
   GraphVIPER loaded it, else
   `astroviper.node_tasks.load_data.load_processing_set(io_engine, ...)` (eager)
   for this chunk's `data_selection`: the chunk engine or XRADIO's loader
   reads a processing set, and `load_processing_set_msv2` reads the task's
   `lazy_input_data` of a Measurement Set v2.
3. Call `pf.imaging.image_cube_single_field(ps_xdt, img_xds, image_params, ...)`
   with explicit keyword arguments, **once per frequency channel** (the
   visibility channels mapping onto that image channel as zero-copy views plus
   a one-channel slice of the empty image), so every channel runs its own
   imaging cycle loop and `max_cycles` counts per channel; the per-channel
   results are assembled into the chunk image and the timing frames and
   imaging dicts are combined. The processing function itself handles full
   cubes (processing_functions/AGENTS.md).
4. Write every finished on-disk frequency chunk (`image_chunking["frequency"]`
   channels; by default the whole task) as soon as its channels are imaged, via
   `astroviper.utils.io.image_store.write_result_chunk(...)`
   (`write_result_chunk_to_disk_using_zarr` for `io_engine="xradio"`, the
   chunk, sharded or FITS writer of `utils/io/chunk_io` for `"chunk"`), taking
   its plane statistics first. At
   most one chunk is held next to the channel being imaged, and a one-channel
   chunk is written without any copy. `image_sharding` (a `{dimension: size}`
   dict, any dimension) selects the sharded writer.

### 3 Science — `processing_functions/imaging/image_cube_single_field.py`
Paths in 3 and 4 are relative to `processing_functions/imaging/`; those
that start with another subdomain (`image_analysis/`, `simulation/`) are
relative to `processing_functions/`.

#### 3.1 Entry
`image_cube_single_field` checks its configuration (`check_config`, unless
`input_checked`) and calls `imaging_cycle("cube_single_field", ...,
input_checked=True)` (`imaging_cycle.py`), which runs the CLEAN loop of
**imaging cycles**, each one **residual update** followed by one **model
update** (the CASA names in brackets are for orientation only: `max_cycles`
[CASA `nmajor`], `max_iter` [CASA `niter`]), via the cycle control functions
on `cycle_control_state`. `"cube_single_field"` is the registry name of the
cube imager (`IMAGERS` in `imager_registry.py`; the class
`ImagerCubeSingleField` in `imager_cube_single_field.py`), and
`imaging_cycle` reaches every stage through a method of it,
`IMAGERS[imager].<method>`. `image_cube_mosaic` is the same entry for
several pointings, with the imager `"cube_mosaic"`.

#### 3.2 The call path, stage by stage

| Stage | When | Imager method | Stage function |
| --- | --- | --- | --- |
| Setup | once, before the loop | `imaging_setup` | `imaging_setup/imaging_setup.py::imaging_setup_single_field` |
| Residual update | every cycle | `residual_update` | none: the method runs the operations of `residual_update/` and the gridder |
| Masks and checks | every cycle | `auto_mask`, with `auto_mask_params` | `image_analysis/make_auto_mask.py::make_auto_mask` |
| Stop test | every cycle | `residual_imaging_dict` | `utils/cycle_control.py::build_residual_imaging_dict` |
| Model update | while a plane continues | `model_update` | `model_update/model_update.py::model_update_cube_single_field` |
| Conclude | once, after the loop | `imaging_conclude` | `imaging_conclude/restore.py::restore_image`, with `restore` |

- **Setup** — `imaging_setup_single_field`: the imaging weights
  (`calculate_imaging_weights`), the PSF (`make_point_spread_function_single_field`:
  the UV-sampling grid and its transform), the primary beam
  (`make_primary_beam_single_field`), the transform to the Stokes basis and
  the PSF beam fit (`point_spread_function_gaussian_fit`). With
  `exact_psf_subtraction` and `max_iter > 0` the imager's `imaging_setup`
  then makes the PSF of twice the image size
  (`make_subtraction_point_spread_function_single_field`), which every model
  update receives in its `deconvolve_params`. Before the loop
  `imaging_cycle` also makes `cycle_control_state`
  (`make_cycle_control_state_from_params`).
- **Residual update** — the imager's `residual_update` is the sequence
  itself: the gridding kernel (`make_gridding_kernel`); once a model
  exists, its visibilities (`predict_model_visibilities_single_field`:
  the gridder's `image_to_uv`, the turn to the correlation basis, then
  `make_visibility_model_single_field`) and the residual visibilities
  (`calculate_residual_visibilities`); then `make_residual_image` grids the
  visibilities (`make_undeconvolved_image_single_field`), transforms the grid
  to the residual image (the gridder's `uv_to_image`), in the correlation
  basis, and turns the image back to Stokes (`transform_polarization_basis`).
- **Masks and checks**, in `imaging_cycle`: after the first residual update
  `install_clean_mask` (`astroviper.processing_functions.imaging.utils.clean_mask`) puts `clean_mask` on
  the residual; with `auto_mask_params` the imager's `auto_mask` makes the
  automatic mask; `check_model_products` checks the products the model
  update reads.
- **Stop test** (cycle control), in `imaging_cycle`: the imager's
  `residual_imaging_dict` gives the statistics of the residual,
  `resolve_auto_max_cycles` turns `max_cycles="auto"` into a number and
  `check_convergence` decides. After every residual update, the first
  included, the stop test checks the residual that update has just made; a
  plane that continues gets another model update. The loop ends only at the
  stop test, so the last residual update produces the written residual image.
- **Model update** — `ensure_planes` and `get_per_cycle_limits` (in
  `imaging_cycle`) give every plane its limits for this model update;
  `model_update_cube_single_field` makes the primary-beam mask (`make_mask`)
  when the residual group has none and calls `deconvolve`
  (`model_update/deconvolve.py`), which runs
  `DECONVOLVERS[deconvolver].deconvolve` (Hogbom or Asp CLEAN in C++).
  `update_counts` and `record_model_update` book the model update for the
  next stop test, and per-plane stats accumulate into an `imaging_dict`
  (`merge_imaging_dicts`).
- **Conclude** — the imager's `imaging_conclude`: when no model update ran,
  a zero model (and, when one could have run, the primary-beam mask it would
  have made); when `restore=True` (off by default), `restore_image`
  convolves the model with the clean beam (by default the per-frequency
  Gaussian fit to the PSF, in the `residual` data group) and adds the
  residual, writing `SKY_RESTORED`. The distributed application adds the
  restored variables to `image_data_variables_keep`
  (`_kept_image_variables`) so they are created and written.

#### 3.3 Where the behaviour lives
- **`imaging_cycle.py`** — the loop: cycle control, the per-cycle limits,
  the masks and checks between the residual update and the stop test, and
  the timing and `imaging_dict` bookkeeping. It calls the imager only as
  `IMAGERS[imager].<method>` and imports no stage function. Only the cube
  runs it; the continuum driver
  (`distributed_applications/imaging/image_continuum_single_field.py`) and
  its node tasks call the methods of the continuum imagers directly.
- **Imager methods** — `imager_cube_single_field.py`,
  `imager_cube_mosaic.py` (several pointings in one image),
  `imager_continuum_single_field.py` (MFS) and
  `imager_continuum_mvc_single_field.py` (MVC): static methods of an
  interface class, without state (AGENTS.md). The base class of each family
  declares its methods, with their signatures and return structures:
  `ImagerCube` in `imager_cube_base.py` and `ImagerContinuum` in
  `imager_continuum_base.py`, both derived from `Imager` in
  `imager_base.py`, which holds the constants of every imager. Each method
  calls the stage function of its mode and holds the glue of its mode; for
  the cube, `imaging_setup` adds the PSF of twice the image size,
  `residual_update` sequences the stage itself, and `imaging_conclude` makes
  the zero model and calls the restore. Only the continuum imagers have
  methods that combine the images of the tasks. A method changes the image
  in place and returns only its other results (AGENTS.md, one name per
  object).
- **Stage functions** — in the stage directories `imaging_setup/`,
  `residual_update/`, `model_update/` and `imaging_conclude/`: the science
  of each stage. Those of the setup, the model update and the restore, and
  the cube imager's `residual_update`, are public and callable alone
  (they check their configuration unless `input_checked`) and share their
  parameter descriptions (`@shares_param_docs`, 6; those of
  `residual_update` are at `ImagerCube`). The operations of
  `residual_update/` that it calls know nothing of the imaging mode.
- **Functions of one mode only** — the imager modules hold only the classes. A
  step that only MFS or only MVC has is a function in the package of its stage,
  for example `residual_update/mvc_taylor_normal_equations.py` and
  `imaging_conclude/restore_primary_beam_corrected.py`.
- **Gridders and deconvolvers** — interface classes looked up by the user's
  string where their methods are called: `GRIDDERS[gridder]`
  (`gridders/gridder_registry.py`; the interface `Gridder` in
  `gridders/gridder_base.py`) and `DECONVOLVERS[deconvolver]`
  (`model_update/deconvolvers/deconvolver_registry.py`; the interface
  `Deconvolver` and its two family bases, which declare `deconvolve`, in
  `model_update/deconvolvers/deconvolver_base.py`: `DeconvolverPixels` takes
  NumPy cubes, `DeconvolverTaylorTerms` the continuum image dataset).
- **Cycle control and bookkeeping helpers** (not science kernels) — the
  `utils/` subpackage: `cycle_control.py` (the cycle control functions, stop
  codes, `merge_imaging_dicts`, `get_per_cycle_limits`, the
  `get_*_from_imaging_dict` extractors, `format_/print_imaging_dict`),
  `imaging_dict.py` (`Key`, `add_to_imaging_dict`,
  `select_from_imaging_dict`), `timing.py` (`accumulate_timing`), and
  `visibility.py` (`drop_auto_correlations` — the shared cross-correlation
  filter used by the PSF and undeconvolved-image gridders; do not re-inline
  it). Import them from `astroviper.processing_functions.imaging.utils`,
  which re-exports every public function and class of these modules but
  `calculate_per_cycle_limits`, `per_plane_threshold_per_cycle`,
  `update_parameters`, `reset`, `reset_stopcode`, `get_state`,
  `plot_convergence_history`, `matches` and `ends_with_stop_test`; import
  those from their modules.

#### 3.4 With `beam_models`
The layers, the stages and the cycles are the same. What is different:

- **Driver** — no Airy disk is looked up. The image has the frame of the data
  (`phase_center_frame`). After the input preflight
  `preflight_wide_field_inputs` (`node_tasks/imaging/config_check.py`) compares
  the data with the image and the beam models; its result becomes the attribute
  `measurement_equation` of the image. The warnings on the finished images
  (`wide_field_warnings`) come after the graph.
- **Node task** — `_prepare_wide_field`, once before the loop over the
  channels: it opens the beam models, gives the data the geometry of the
  observation (`coordinates/observation_geometry.py::add_observation_geometry`)
  and takes the known sources out of them
  (`simulation/subtract_sky_components.py`).
- **Setup** — `imaging_setup/wide_field_products.py::make_wide_field_products`
  makes the responses of the antennas, the weight matrix and from it the
  primary beam, in the place of `make_primary_beam_single_field`. The residual
  updates get them in `setup_products`.
- **Residual update** — `residual_update/predict_sky_model.py::predict_sky_model_visibilities`
  sums over the pixels of the model and over its listed point sources, which are
  between the pixels, in the place of `predict_model_visibilities_single_field`:
  there is no FFT and no degridding. After the turn back to Stokes
  `normalization/weight_matrix.py::apply_flat_noise_matrix` takes the beams out
  of the residual image and leaves it with flat noise.
- **Model update** — it begins with `model_update/fit_point_sources.py::fit_point_sources`,
  which fits the listed point sources to the residual image and looks for new ones. The
  deconvolver cleans what is left. The list is `POINT_SOURCE_FLUX` and
  `POINT_SOURCE_RA_DEC`, the flux densities of the sky itself: `SKY_MODEL` does not hold
  these sources.
- **Conclude** — the restore also puts the listed point sources into the restored images
  (`imaging_conclude/add_point_sources.py`). Then
  `imaging_conclude/polarization_to_north.py` turns Q and U of all images to north.
- **After the loop** — `utils/wide_field_record.py::add_wide_field_record` adds
  to the convergence record what the cycles could not clean.

### 4 Key processing functions & gridders
> Naming convention: single-field imaging functions put the `single_field`
> qualifier **at the end** (`make_point_spread_function_single_field`,
> `make_primary_beam_single_field`, `make_undeconvolved_image_single_field`,
> `imaging_setup_single_field`, …).

- **Loop and imagers**: `imaging_cycle.py` (`imaging_cycle`);
  `imager_registry.py` (`IMAGERS`, `imager_name`); `imager_base.py`
  (`Imager`), `imager_cube_base.py` (`ImagerCube`),
  `imager_cube_single_field.py`, `imager_cube_mosaic.py`,
  `imager_continuum_base.py` (`ImagerContinuum`),
  `imager_continuum_single_field.py`, `imager_continuum_mvc_single_field.py`.
- **Setup**:
  - Weighting: `imaging_setup/imaging_weighting/calculate_imaging_weights.py`
    (`"natural"`, `"uniform"`, `"briggs"`, `"briggs_abs"`).
  - PSF / UV-sampling grid: `imaging_setup/make_point_spread_function.py`
    (`make_point_spread_function_single_field`, which grids the imaging weights
    with `add_grid_single_field` of `residual_update/make_visibility_grid.py`: this
    *is* the first step of forming the PSF;
    `make_subtraction_point_spread_function_single_field` for
    `exact_psf_subtraction`).
  - PSFs of the regions of a mosaic:
    `imaging_setup/make_region_point_spread_functions.py`.
  - Primary beam: `primary_beam/make_primary_beam.py`
    (`make_primary_beam_single_field`, evaluated with
    `antenna_beams/symmetric_beams.py::symmetric_beam_response`).
  - PSF fit: `image_analysis/point_spread_function_gaussian_fit.py`.
- **Residual update**:
  - Prediction (model image → vis): `residual_update/make_visibility_model.py`
    (`predict_model_visibilities_single_field`).
  - Degridding (model uv grid → vis): `residual_update/make_visibility_model.py`
    (`make_visibility_model_single_field`) →
    `residual_update/make_visibility_grid.py` (`degrid_single_field`).
  - Prediction with `beam_models`: `residual_update/predict_sky_model.py`
    (`predict_sky_model_visibilities`: the exact sum over the brightest pixels of the
    model) and `residual_update/degrid_sky_model.py` (`Degridder`: the others).
    The list of its point sources between the pixels:
    `visibility_prediction/point_source_list.py`.
  - Residual visibilities: `residual_update/calculate_residual_visibilities.py`
    (`calculate_residual_visibilities`).
  - Gridding (vis → uv grid): `residual_update/make_visibility_grid.py`
    (`add_grid_single_field`).
  - Residual image (gridding, FFT, Stokes): `residual_update/make_residual_image.py`
    (`make_residual_image`).
  - Undeconvolved (dirty/residual) image gridding: `residual_update/make_undeconvolved_image.py`
    (`make_undeconvolved_image_single_field`).
- **Used by the setup and the residual update**:
  - Gridders: `gridders/gridder_registry.py` (`GRIDDERS`: `"anti_alias"`,
    `"w_projection"`, `"direct_fourier_transform"`, and, for data with
    `beam_models`, `"aw_projection"` and `"a_projection"`).
    `make_point_spread_function_single_field`,
    `make_undeconvolved_image_single_field` and
    `make_visibility_model_single_field` pass the image plane of each time,
    channel and correlation of a measurement set (`utils/plane_mapping.py`,
    `utils/frequency_mapping.py::get_frequency_map`) to the gridding and
    degridding functions above. These call the gridder with all measurement sets of
    the image (`gridders/measurement_sets.py`).
  - FFT + normalization: `normalization/fourier_transform.py` and
    `normalization/normalize_image.py` (`ifft_norm_img_xds`, `fft_norm_img_xds`:
    the anti-alias gridder's `uv_to_image` and `image_to_uv`).
  - Polarization: `image_analysis/transform_polarization_basis.py`
    (Stokes ↔ linear or circular correlations).
  - The anti-aliasing gridder is implemented in C++
    (`gridders/anti_alias/anti_alias_grid_cpp`); `gridding_kernel_params` selects its
    kernel. The default is the `least_misfit` kernel of support 9,
    oversampling 300 and linear lookup (RADPS Memo 13a);
    `prolate_spheroidal_casa` is the kernel of CASA's standard gridder, and that
    type alone takes CASA's sampling (`CASA_GRIDDING_KERNEL_PARAMS`). Pure-Python
    reference copies used as test oracles live in
    `tests/unit/processing_functions/imaging/gridders/reference_gridders.py`.
    **Keep the references in sync** if you change the gridding math.
    The w-projection gridder calls the same C++ gridder and degridder for each of
    its layers in w (`gridders/w_projection/gridder_w_projection.py`). The
    gridders with the beams of the antennas have their own C++ kernel
    (`gridders/aw_projection/aw_projection_grid_cpp`).
- **Model update**:
  - Masks: `image_analysis/make_mask.py` (`make_mask`),
    `image_analysis/make_auto_mask.py` (`make_auto_mask`).
  - Point sources between the pixels: `model_update/fit_point_sources.py`
    (`fit_point_sources`), called by `deconvolve` before the deconvolver.
  - Deconvolvers: `model_update/deconvolve.py` (`deconvolve`) →
    `model_update/deconvolvers/deconvolver_registry.py` (`DECONVOLVERS`) →
    `model_update/deconvolvers/hogbom` (C++),
    `model_update/deconvolvers/aspclean` (C++), and for continuum imaging
    `model_update/deconvolvers/mtmfs` (C++).
  - Regions of a mosaic, each with its own PSF:
    `model_update/model_update_by_regions.py`, called by `deconvolve`.
- **Conclude**:
  - Restore: `imaging_conclude/restore.py` (`restore_image`) — clean-beam-convolved model plus
    residual (FFT convolution, clean beam built from the residual group's
    `beam_fit_params_point_spread_function`).

### 5 Imaging I/O conventions — `utils/io/image_store.py`
- `imaging_data_variables_and_dims_double_precision` /
  `..._single_precision` map each logical role → `{"dims", "dtype", "name"}`.
  This is the single source of truth for image variable names, dims, and dtypes.
- Standard dim tuples: `full_dims_lm = ["time","frequency","polarization","l","m"]`,
  `full_dims_uv = [...,"u","v"]`, `norm_dims = ["time","frequency","polarization"]`.
- `create_empty_data_variables_on_disk(...)` writes NaN-filled (or
  fill-as-appropriate) Zarr arrays chunked along the parallel dim; handles Zarr
  v2 and v3 (`to_zarr_v3_codec`).
- `write_result_chunk_to_disk_using_zarr(...)` writes each kept variable's slice
  using the `task_coords` slices.

#### Precision model (`single_precision_image`)
The distributed application `single_precision_image` (default `True`) controls **image-domain**
precision only:

| Stage | `single_precision_image=True` | `=False` |
| --- | --- | --- |
| Observed **visibilities** and weights | as stored | as stored |
| Model and residual **visibilities** | `complex128` | `complex128` |
| Gridded UV / UV-sampling grid | `complex64` | `complex128` |
| Grid **normalization** accumulator | `float64` (always) | `float64` |
| Sky / PSF / model **images** | `float32` | `float64` |
| Fluxes and places of the listed **point sources** | `float64` (always) | `float64` |
| Model→vis **uv grid** (`fft_norm_img_xds`) | `complex64` | `complex128` |
| Model update **deconvolution** | `float32` | `float64` |

Casting happens **after gridding, before the FFT**: the C++ gridder accumulates
directly into a `complex64` grid (no extra full-resolution copy), the iFFT/FFT
run at the grid precision, and the resulting images are `float32`. (The
w-projection gridder keeps the padded plane of a layer in `complex128` in both
cases.) The degridder widens each (possibly `complex64`) model-grid cell to `complex128` and
writes `complex128` model visibilities, so `residual = observed − model` is
formed in double precision. With `beam_models` the sum over the pixels is made in
double precision too, but with `single_precision_image` the model visibilities are
then rounded to `complex64`, by 6e-8 of their value.
Threading the precision: the distributed application sets
`input_params["single_precision_image"]`. The setup (`imaging_setup_single_field`)
derives `complex_dtype`/`float_dtype` from it and forwards `complex_dtype` to
the PSF builder (`make_point_spread_function_single_field`:
`add_grid_single_field` and the gridder's `uv_to_image`) and
`float_dtype` to the primary beam; every residual update
(`ImagerCubeSingleField.residual_update`) derives `complex_dtype` and
forwards it to the gridder's `image_to_uv` and to `make_residual_image`, for
`make_undeconvolved_image_single_field` (`add_grid_single_field`) and the
gridder's `uv_to_image`; for the anti-alias gridder the two transforms are
`fft_norm_img_xds` and `ifft_norm_img_xds`. The cube imager's `imaging_setup`
derives it for the PSF of twice the image size. On-disk Zarr
dtypes follow via `create_empty_data_variables_on_disk(double_precision=not
single_precision_image)`.

### 6 Layer interfaces & parameter-doc codegen
Every imaging layer (distributed applications, node task, processing functions) exposes a
**fully explicit, NumPy-documented, standalone-callable** signature — none of
them take an opaque `input_params` dict. Two pieces of infrastructure keep that
clean:

- **Explicit node tasks (auto-adapted by graphviper)** — graphviper's `map`
  invokes each node task with a single `input_params` dict (into which it injects
  per-node keys: `task_id`, `task_coords`, `data_selection`, `input_data`, ...).
  A node task may instead have a **fully explicit signature**: `map` adapts it
  automatically via `graphviper.graph_tools.map.make_graph_node_task`, which
  returns a thin `<name>_wrap(input_params)` adapter that expands the dict into
  the function's declared keyword arguments, **forwarding only the keys it
  declares** (extra keys the distributed_applications/graphviper add are dropped). Node
  tasks that take a single `input_params` dict are passed through unchanged. So
  the distributed application passes the explicit `node_tasks.imaging.image_cube_single_field`
  straight to `map` — **no astroviper-side wrapper** — and the node task stays a
  real, documented, directly-callable function. The adapter lives in
  **graphviper**, not astroviper, so astroviper users never see this detail.

- **Parameter-doc codegen (`astroviper.utils.param_docs`)** — a parameter such as
  `image_params` is spelled out in all three layers. Its canonical description
  lives in **one** place, the registry of its subdomain,
  `processing_functions/<subdomain>/_param_docs.py` (`IMAGING_PARAM_DOCS`,
  `IMAGE_ANALYSIS_PARAM_DOCS`, `SIMULATION_PARAM_DOCS` and
  `VISIBILITY_MANIPULATION_PARAM_DOCS`, each `{param_name: description}`).
  The codegen merges the four and refuses a name that two of them define. A
  `"<function name>.<parameter name>"` key gives the functions of that name
  their own description of the parameter. The application and the node task
  `image_cube_mosaic` copy a description that no registry has from those of
  `image_cube_single_field`, and `image_continuum_mosaic` from `image_continuum_single_field`
  (`_TEXTS_FROM`). Functions that share these descriptions are
  marked with `@shares_param_docs`
  (`from astroviper.utils.param_docs import shares_param_docs`). The codegen
  rewrites the matching `Parameters` *descriptions* in the source files —
  preserving each function's own `name : type` line (so functions can give a
  parameter different defaults) and every other docstring section.

  **Workflow:** edit a description in `_param_docs.py`, then
  ```bash
  python -m astroviper.utils.param_docs sync     # rewrite the source docstrings
  python -m astroviper.utils.param_docs check    # verify in sync (CI / pre-commit)
  ```
  (`python src/astroviper/utils/param_docs.py sync|check` works too — the tool is
  standalone and needs only `libcst`, no package build.) The
  [`imaging-param-docs` pre-commit hook](.pre-commit-config.yaml) and the
  [`param-docs` CI workflow](.github/workflows/param-docs.yml) run `check`. After
  running `sync`, re-run **ruff format** and commit. To bring a **new** function into
  the system: decorate it `@shares_param_docs`, add its file to `_target_files()`
  in `utils/param_docs.py` (if not already listed), and run `sync`.
