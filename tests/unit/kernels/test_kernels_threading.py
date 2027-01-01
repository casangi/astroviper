"""``kernels`` reaches every kernel call site: the plumbing, read statically.

An ``ast`` walk over ``src/astroviper`` (nothing is imported). ``CHAIN``
lists every function on the way from a distributed application to a kernel
call site (the table below), the static methods of the interface classes as
``Class.method``. Names are resolved through the imports of each function and
module, and through the packages' re-exports, so a call by name, by attribute
(``pf.imaging.image_cube_single_field``, ``GridderAntiAlias.image_to_uv``) or
by an import alias is the same function; a method read on a registry
(``GRIDDERS[gridder].grid``, or ``imager.imaging_setup`` after
``imager = IMAGERS[...]``) is that method of every class the registry holds
(of the classes ``REACHES`` lists for its call site).
The tests check that:

- every keyword ``CHAIN`` function takes ``kernels`` keyword-only with default
  ``None`` and documents it (the synced registry text where the function
  shares the parameter docs, else the pointer entry), or names the function
  whose entry does (an implementation its interface method, a shared body the
  function it is the body of);
- every call from a ``CHAIN`` function to a ``CHAIN`` function passes the
  selection on: ``kernels=kernels``, a dict holding it, or, from a dict node,
  ``kernels=input_params.get("kernels")`` (or ``config["kernels"]``); a
  ``CHAIN`` function read into a name (``grid_method = ...``) is only called;
- a ``CHAIN`` function handed to a graph (``map(node_task=...)``), to the
  report or to ``partial`` goes with a dict, or a ``kernels`` argument, that
  carries the value;
- every function anywhere in ``src`` that calls or hands on a ``CHAIN``
  function is itself in ``CHAIN``, so a new caller cannot silently run the
  reference;
- every class a registry holds implements the interface methods in ``CHAIN``,
  and no function calls an interface method itself; each call site of
  ``REACHES`` reads its method on a registry that holds the classes it lists;
- every kernel entry outside ``astroviper._kernels`` is called through a call
  site template (no direct ``hogbom.clean_cube(``, ``ifft_uv_to_lm(``, ...),
  a shared body's ``getattr`` of its entry included, whose calls name entries
  of its kernel;
- only the ``CHAIN`` files and ``config_check/common.py`` import
  ``astroviper._kernels``, each only inside ``if kernels is not None:`` or
  after ``check_kernels``'s ``None`` return.

Mutants of the source (a dropped forward, a new caller, a direct entry call,
an import on the default path) show that each check finds what it is for.
"""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3] / "src"
DA = "distributed_applications"
NT = "node_tasks"
IM = "processing_functions/imaging"
SIM = "processing_functions/simulation"
VP = "processing_functions/visibility_prediction"
GR = f"{IM}/gridders"
DC = f"{IM}/model_update/deconvolvers"

KEYWORD = ("keyword", ())
CLOSURE = ("closure", ())


def _dict(*carriers):
    return ("dict", carriers)


#: (file under src/astroviper, qualified name) -> (kind, carriers). "keyword":
#: takes ``kernels`` keyword-only; "closure": a nested function that reads its
#: enclosing function's ``kernels``; "dict": gets the selection inside the
#: dicts named (its carriers) and passes them on or reads them.
CHAIN = {
    # distributed applications and their graph builders
    (f"{DA}/imaging/image_cube_single_field.py", "image_cube_single_field"): KEYWORD,
    (f"{DA}/imaging/image_cube_single_field.py", "run_cube_imaging"): KEYWORD,
    (f"{DA}/imaging/image_cube_mosaic.py", "image_cube_mosaic"): KEYWORD,
    # the memory of a task, for the number of tasks
    (f"{DA}/imaging/task_memory.py", "memory_beside_images"): _dict("config"),
    (f"{DA}/imaging/task_memory.py", "_model_update_bytes"): _dict("config"),
    (f"{DA}/imaging/task_memory.py", "wide_field_bytes"): _dict("config"),
    (f"{DA}/imaging/task_memory.py", "_beam_bytes"): _dict("config"),
    (f"{DA}/imaging/task_memory.py", "_region_bytes"): _dict("config"),
    (f"{DA}/imaging/continuum_task_memory.py", "_process_bytes"): _dict("config"),
    (
        f"{DA}/imaging/continuum_task_memory.py",
        "divide_continuum_work",
    ): _dict("config"),
    (
        f"{DA}/imaging/continuum_task_memory.py",
        "continuum_stage_bytes",
    ): _dict("config"),
    (f"{DA}/imaging/continuum_task_memory.py", "_gridding_bytes"): _dict("config"),
    (f"{DA}/imaging/continuum_task_memory.py", "_degridding_bytes"): _dict("config"),
    (f"{DA}/imaging/continuum_task_memory.py", "_model_update_bytes"): _dict("config"),
    (
        f"{DA}/imaging/image_continuum_single_field.py",
        "image_continuum_single_field",
    ): KEYWORD,
    (f"{DA}/imaging/image_continuum_mosaic.py", "image_continuum_mosaic"): KEYWORD,
    (f"{DA}/imaging/image_continuum_single_field.py", "run_continuum_imaging"): KEYWORD,
    (
        f"{DA}/imaging/continuum_wide_field_cycles.py",
        "run_wide_field_imaging",
    ): _dict("config", "params"),
    (
        f"{DA}/imaging/continuum_wide_field_cycles.py",
        "_prepare_run",
    ): _dict("config"),
    (
        f"{DA}/imaging/continuum_wide_field_cycles.py",
        "run_wide_field_cycles",
    ): _dict("params"),
    (
        f"{DA}/imaging/continuum_wide_field_cycles.py",
        "_compute_graph",
    ): _dict("map_params", "append_params"),
    (
        f"{DA}/imaging/image_continuum_single_field.py",
        "compute_continuum_graph",
    ): _dict("cycle_input_params", "append_input_params"),
    (
        f"{DA}/imaging/image_continuum_single_field.py",
        "_finalize_continuum_image",
    ): KEYWORD,
    (
        f"{DA}/imaging/image_continuum_single_field.py",
        "compute_continuum_finalization_graph",
    ): _dict("input_params"),
    (
        f"{DA}/imaging/point_spread_function_cube_single_field.py",
        "point_spread_function_cube_single_field",
    ): KEYWORD,
    (
        f"{DA}/imaging/image_cube_single_field_delphi.py",
        "image_cube_single_field_delphi",
    ): KEYWORD,
    (f"{DA}/imaging/feather.py", "feather"): KEYWORD,
    (f"{DA}/simulation/simulate_processing_set.py", "simulate_processing_set"): KEYWORD,
    (
        f"{DA}/simulation/simulate_processing_set_report.py",
        "simulate_processing_set_report",
    ): KEYWORD,
    (
        f"{DA}/simulation/simulate_processing_set_report.py",
        "_add_point_spread_function",
    ): KEYWORD,
    (
        f"{DA}/simulation/simulate_processing_set_report.py",
        "_add_point_spread_function.point_spread_function",
    ): CLOSURE,
    # node tasks
    (f"{NT}/imaging/image_cube_single_field.py", "image_cube_single_field"): KEYWORD,
    (f"{NT}/imaging/image_cube_single_field.py", "run_cube_imaging_task"): KEYWORD,
    (f"{NT}/imaging/image_cube_mosaic.py", "image_cube_mosaic"): KEYWORD,
    (f"{NT}/imaging/image_cube_single_field.py", "_prepare_wide_field"): KEYWORD,
    (
        f"{NT}/imaging/image_continuum_single_field.py",
        "residual_update_continuum_single_field",
    ): KEYWORD,
    (
        f"{NT}/imaging/image_continuum_single_field.py",
        "_resolve_continuum_append_configuration",
    ): _dict("input_params"),
    (
        f"{NT}/imaging/image_continuum_single_field.py",
        "_prepare_continuum_image",
    ): _dict("input_params", "config"),
    (
        f"{NT}/imaging/image_continuum_single_field.py",
        "_prepare_post_update_continuum_model_state",
    ): _dict("input_params"),
    (
        f"{NT}/imaging/image_continuum_single_field.py",
        "model_update_continuum_single_field",
    ): _dict("input_params"),
    (
        f"{NT}/imaging/image_continuum_single_field.py",
        "continuum_cycle_append_node",
    ): _dict("input_params"),
    (
        f"{NT}/imaging/image_continuum_single_field.py",
        "continuum_finalize_node",
    ): _dict("input_params"),
    (
        f"{NT}/imaging/image_continuum_wide_field.py",
        "continuum_wide_field_setup_node",
    ): KEYWORD,
    (
        f"{NT}/imaging/image_continuum_wide_field.py",
        "residual_update_continuum_wide_field_node",
    ): KEYWORD,
    (
        f"{NT}/imaging/image_continuum_wide_field.py",
        "_load_data",
    ): _dict("config"),
    (
        f"{NT}/imaging/image_continuum_wide_field.py",
        "continuum_wide_field_setup_append_node",
    ): _dict("input_params"),
    (
        f"{NT}/imaging/image_continuum_wide_field.py",
        "taylor_region_functions_node",
    ): KEYWORD,
    (
        f"{NT}/imaging/image_continuum_wide_field.py",
        "continuum_wide_field_append_node",
    ): _dict("input_params"),
    (
        f"{NT}/imaging/point_spread_function_cube_single_field.py",
        "point_spread_function_cube_single_field",
    ): KEYWORD,
    (f"{NT}/imaging/feather.py", "feather"): _dict("input_params"),
    (f"{NT}/simulation/simulate_processing_set.py", "simulate_processing_set"): KEYWORD,
    # processing functions and the call sites
    (f"{IM}/model_update/deconvolve.py", "deconvolve"): KEYWORD,
    (f"{IM}/model_update/deconvolve.py", "deconvolve.update"): CLOSURE,
    (f"{IM}/model_update/deconvolve.py", "deconvolve.update.clean"): CLOSURE,
    (f"{IM}/model_update/deconvolve.py", "hogbom_clean"): KEYWORD,
    (f"{IM}/model_update/deconvolve.py", "hogbom_clean_many_threads"): KEYWORD,
    (f"{IM}/model_update/deconvolve.py", "_hogbom_clean"): KEYWORD,
    (f"{IM}/model_update/deconvolve.py", "asp_clean"): KEYWORD,
    (
        f"{IM}/model_update/model_update_by_regions.py",
        "model_update_by_regions",
    ): KEYWORD,
    (
        f"{IM}/model_update/model_update_by_regions.py",
        "clean_terms_by_regions",
    ): KEYWORD,
    (
        f"{IM}/model_update/model_update_by_regions.py",
        "subtract_components_by_regions",
    ): KEYWORD,
    (
        f"{IM}/model_update/model_update_by_regions.py",
        "_clean_square_of_pixels",
    ): KEYWORD,
    (
        f"{IM}/model_update/model_update_by_regions.py",
        "_clean_square_of_terms",
    ): KEYWORD,
    (f"{IM}/model_update/model_update_by_regions.py", "_clean_window"): KEYWORD,
    (f"{IM}/model_update/model_update_by_regions.py", "_clean_window.run"): CLOSURE,
    (f"{IM}/model_update/model_update_by_regions.py", "_run_on_pixels"): KEYWORD,
    (f"{IM}/model_update/subtract_response.py", "subtract_response"): KEYWORD,
    (f"{IM}/model_update/subtract_response.py", "subtract_response_of_terms"): KEYWORD,
    (f"{IM}/normalization/normalize_image.py", "ifft_norm_img_xds"): KEYWORD,
    (f"{IM}/normalization/normalize_image.py", "fft_norm_img_xds"): KEYWORD,
    (f"{IM}/normalization/weight_matrix.py", "make_weight_sums"): KEYWORD,
    (f"{IM}/normalization/weight_matrix.py", "_add_mueller_matrices"): KEYWORD,
    (
        f"{IM}/normalization/weight_matrix.py",
        "_add_products_of_mueller_matrices",
    ): KEYWORD,
    (f"{IM}/normalization/weight_matrix.py", "_mueller_matrices"): KEYWORD,
    (f"{IM}/feather.py", "feather_core"): KEYWORD,
    (
        f"{IM}/model_update/model_update.py",
        "model_update_cube_single_field",
    ): KEYWORD,
    (
        f"{IM}/model_update/model_update.py",
        "model_update_continuum_single_field",
    ): KEYWORD,
    (f"{IM}/imaging_setup/imaging_setup.py", "imaging_setup_single_field"): KEYWORD,
    (
        f"{IM}/imaging_setup/wide_field_products.py",
        "make_wide_field_products",
    ): KEYWORD,
    (
        f"{IM}/imaging_setup/make_point_spread_function.py",
        "make_point_spread_function_single_field",
    ): KEYWORD,
    (
        f"{IM}/imaging_setup/make_point_spread_function.py",
        "make_subtraction_point_spread_function_single_field",
    ): KEYWORD,
    (f"{IM}/imaging_cycle.py", "imaging_cycle"): KEYWORD,
    (f"{IM}/image_cube_single_field.py", "image_cube_single_field"): KEYWORD,
    (f"{IM}/image_cube_mosaic.py", "image_cube_mosaic"): KEYWORD,
    (
        f"{IM}/residual_update/prepare_continuum_model.py",
        "prepare_model_uv_continuum_single_field",
    ): KEYWORD,
    (
        f"{IM}/residual_update/prepare_continuum_model.py",
        "prepare_model_uv_mvc_single_field",
    ): KEYWORD,
    (
        f"{IM}/residual_update_continuum_single_field.py",
        "residual_update_continuum_single_field",
    ): KEYWORD,
    (
        f"{IM}/residual_update_continuum_wide_field.py",
        "continuum_wide_field_setup",
    ): KEYWORD,
    (
        f"{IM}/residual_update_continuum_wide_field.py",
        "residual_update_continuum_wide_field",
    ): KEYWORD,
    (f"{SIM}/sky_image_visibilities.py", "sky_image_visibilities"): KEYWORD,
    (f"{SIM}/sky_image_visibilities.py", "_predict"): KEYWORD,
    (f"{SIM}/simulate_processing_set.py", "_sky_image_visibilities"): KEYWORD,
    (f"{SIM}/simulate_processing_set.py", "simulate_processing_set"): KEYWORD,
    (f"{SIM}/calculate_visibilities.py", "calculate_visibilities"): KEYWORD,
    (f"{SIM}/calculate_visibilities.py", "calculate_visibilities.kernel"): CLOSURE,
    (f"{SIM}/measured_visibilities.py", "sum_of_samples"): KEYWORD,
    (f"{SIM}/subtract_sky_components.py", "subtract_sky_components"): KEYWORD,
    (
        f"{IM}/residual_update/predict_sky_model.py",
        "predict_sky_model_visibilities",
    ): KEYWORD,
    (f"{IM}/residual_update/predict_taylor_sky.py", "predict_taylor_sky"): KEYWORD,
    (
        f"{IM}/model_update_continuum_wide_field.py",
        "model_update_continuum_wide_field",
    ): KEYWORD,
    (f"{IM}/model_update/update_taylor_sky.py", "update_taylor_sky"): KEYWORD,
    (f"{IM}/model_update/update_taylor_sky.py", "update_taylor_sky.clean"): CLOSURE,
    (f"{IM}/model_update/update_taylor_sky.py", "update_taylor_sky.merge"): CLOSURE,
    (
        f"{IM}/model_update/clean_orthonormal_terms.py",
        "clean_orthonormal_terms",
    ): KEYWORD,
    (
        f"{IM}/model_update/clean_orthonormal_terms.py",
        "clean_orthonormal_terms.run",
    ): CLOSURE,
    (f"{IM}/model_update/clean_orthonormal_terms.py", "_run"): KEYWORD,
    (f"{IM}/model_update/clean_orthonormal_terms.py", "clean_one_plane"): KEYWORD,
    (f"{VP}/point_source_visibilities.py", "add_point_source_visibilities"): KEYWORD,
    (f"{VP}/calculate_visibilities_cpp.py", "calculate_visibilities_cpp"): KEYWORD,
    # the deconvolvers (hogbom, asp): the interfaces and their implementations
    (f"{DC}/deconvolver_base.py", "DeconvolverPixels.deconvolve"): KEYWORD,
    (f"{DC}/deconvolver_base.py", "DeconvolverTaylorTerms.deconvolve"): KEYWORD,
    (f"{DC}/deconvolver_base.py", "DeconvolverTaylorTerms.clean_plane"): KEYWORD,
    (f"{DC}/hogbom/deconvolver_hogbom.py", "DeconvolverHogbom.deconvolve"): KEYWORD,
    (
        f"{DC}/hogbom/deconvolver_hogbom_many_threads.py",
        "DeconvolverHogbomManyThreads.deconvolve",
    ): KEYWORD,
    (f"{DC}/aspclean/deconvolver_asp.py", "DeconvolverAsp.deconvolve"): KEYWORD,
    (f"{DC}/mtmfs/deconvolver_mtmfs.py", "DeconvolverMtmfs.deconvolve"): KEYWORD,
    # the memory of a model update, which depends on the selection
    (f"{DC}/deconvolver_bytes.py", "deconvolver_bytes"): KEYWORD,
    (
        f"{IM}/model_update/model_update_by_regions_bytes.py",
        "model_update_by_regions_bytes",
    ): KEYWORD,
    (
        f"{IM}/model_update/model_update_by_regions_bytes.py",
        "clean_terms_by_regions_bytes",
    ): KEYWORD,
    (f"{DC}/mtmfs/deconvolver_mtmfs.py", "DeconvolverMtmfs.clean_plane"): KEYWORD,
    # the imagers: the interfaces of the families and their implementations
    (f"{IM}/imager_cube_base.py", "ImagerCube.imaging_setup"): KEYWORD,
    (f"{IM}/imager_cube_base.py", "ImagerCube.residual_update"): KEYWORD,
    (f"{IM}/imager_cube_base.py", "ImagerCube.model_update"): KEYWORD,
    (f"{IM}/imager_continuum_base.py", "ImagerContinuum.imaging_setup"): KEYWORD,
    (f"{IM}/imager_continuum_base.py", "ImagerContinuum.residual_update"): KEYWORD,
    (f"{IM}/imager_continuum_base.py", "ImagerContinuum.prepare_combine"): KEYWORD,
    (
        f"{IM}/imager_cube_single_field.py",
        "ImagerCubeSingleField.imaging_setup",
    ): KEYWORD,
    (
        f"{IM}/imager_cube_single_field.py",
        "ImagerCubeSingleField.residual_update",
    ): KEYWORD,
    (
        f"{IM}/imager_cube_single_field.py",
        "ImagerCubeSingleField.model_update",
    ): KEYWORD,
    (f"{IM}/imager_cube_mosaic.py", "ImagerCubeMosaic.imaging_setup"): KEYWORD,
    (f"{IM}/imager_cube_mosaic.py", "ImagerCubeMosaic.residual_update"): KEYWORD,
    (f"{IM}/imager_cube_mosaic.py", "ImagerCubeMosaic.model_update"): KEYWORD,
    (
        f"{IM}/imager_continuum_single_field.py",
        "ImagerContinuumSingleField.imaging_setup",
    ): KEYWORD,
    (
        f"{IM}/imager_continuum_mvc_single_field.py",
        "ImagerContinuumMvcSingleField.imaging_setup",
    ): KEYWORD,
    (
        f"{IM}/imager_continuum_single_field.py",
        "ImagerContinuumSingleField.residual_update",
    ): KEYWORD,
    (
        f"{IM}/imager_continuum_mvc_single_field.py",
        "ImagerContinuumMvcSingleField.residual_update",
    ): KEYWORD,
    (
        f"{IM}/imager_continuum_single_field.py",
        "ImagerContinuumSingleField.prepare_combine",
    ): KEYWORD,
    (
        f"{IM}/imager_continuum_mvc_single_field.py",
        "ImagerContinuumMvcSingleField.prepare_combine",
    ): KEYWORD,
    (
        f"{IM}/imager_continuum_mvc_wide_field.py",
        "ImagerContinuumMvcWideField.imaging_setup",
    ): KEYWORD,
    (
        f"{IM}/imager_continuum_mvc_wide_field.py",
        "ImagerContinuumMvcWideField.residual_update",
    ): KEYWORD,
    (
        f"{IM}/imager_continuum_mvc_wide_field.py",
        "ImagerContinuumMvcWideField.prepare_combine",
    ): KEYWORD,
    (
        f"{IM}/imager_continuum_mvc_wide_field.py",
        "ImagerContinuumMvcWideField.model_update",
    ): KEYWORD,
    (
        f"{IM}/imager_continuum_mvc_mosaic.py",
        "ImagerContinuumMvcMosaic.imaging_setup",
    ): KEYWORD,
    (
        f"{IM}/imager_continuum_mvc_mosaic.py",
        "ImagerContinuumMvcMosaic.residual_update",
    ): KEYWORD,
    (
        f"{IM}/imager_continuum_mvc_mosaic.py",
        "ImagerContinuumMvcMosaic.model_update",
    ): KEYWORD,
    (
        f"{IM}/imager_continuum_single_field.py",
        "ImagerContinuumSingleField.combine",
    ): _dict("config"),
    (
        f"{IM}/imager_continuum_base.py",
        "ImagerContinuum.model_update",
    ): KEYWORD,
    (
        f"{IM}/imager_continuum_single_field.py",
        "ImagerContinuumSingleField.prepare_model_uv",
    ): _dict("input_params"),
    # the gridders (grid, dft_image, dft): the interface, its implementations,
    # the call-site functions and their callers
    (f"{GR}/gridder_base.py", "Gridder.grid"): KEYWORD,
    (f"{GR}/gridder_base.py", "Gridder.grid_uv_sampling"): KEYWORD,
    (f"{GR}/gridder_base.py", "Gridder.degrid"): KEYWORD,
    (f"{GR}/gridder_base.py", "Gridder.uv_to_image"): KEYWORD,
    (f"{GR}/gridder_base.py", "Gridder.image_to_uv"): KEYWORD,
    (f"{GR}/gridder_base.py", "LayeredGridder.grid_measurement_sets"): KEYWORD,
    (f"{GR}/gridder_base.py", "LayeredGridder.degrid_measurement_sets"): KEYWORD,
    (f"{GR}/anti_alias/gridder_anti_alias.py", "GridderAntiAlias.grid"): KEYWORD,
    (
        f"{GR}/anti_alias/gridder_anti_alias.py",
        "GridderAntiAlias.grid_uv_sampling",
    ): KEYWORD,
    (f"{GR}/anti_alias/gridder_anti_alias.py", "GridderAntiAlias.degrid"): KEYWORD,
    (
        f"{GR}/anti_alias/gridder_anti_alias.py",
        "GridderAntiAlias.uv_to_image",
    ): KEYWORD,
    (
        f"{GR}/anti_alias/gridder_anti_alias.py",
        "GridderAntiAlias.image_to_uv",
    ): KEYWORD,
    (
        f"{GR}/direct_fourier_transform/gridder_direct_fourier_transform.py",
        "GridderDirectFourierTransform.grid",
    ): KEYWORD,
    (
        f"{GR}/direct_fourier_transform/gridder_direct_fourier_transform.py",
        "GridderDirectFourierTransform.grid_uv_sampling",
    ): KEYWORD,
    (
        f"{GR}/direct_fourier_transform/gridder_direct_fourier_transform.py",
        "GridderDirectFourierTransform.degrid",
    ): KEYWORD,
    (
        f"{GR}/direct_fourier_transform/gridder_direct_fourier_transform.py",
        "GridderDirectFourierTransform.uv_to_image",
    ): KEYWORD,
    (
        f"{GR}/direct_fourier_transform/gridder_direct_fourier_transform.py",
        "GridderDirectFourierTransform.image_to_uv",
    ): KEYWORD,
    (
        f"{GR}/w_projection/gridder_w_projection.py",
        "GridderWProjection.grid",
    ): KEYWORD,
    (
        f"{GR}/w_projection/gridder_w_projection.py",
        "GridderWProjection.grid_uv_sampling",
    ): KEYWORD,
    (
        f"{GR}/w_projection/gridder_w_projection.py",
        "GridderWProjection.degrid",
    ): KEYWORD,
    (
        f"{GR}/w_projection/gridder_w_projection.py",
        "GridderWProjection.uv_to_image",
    ): KEYWORD,
    (
        f"{GR}/w_projection/gridder_w_projection.py",
        "GridderWProjection.image_to_uv",
    ): KEYWORD,
    **{
        (f"{GR}/w_projection/gridder_w_projection.py", name): KEYWORD
        for name in (
            "GridderWProjection.grid_measurement_sets",
            "GridderWProjection.degrid_measurement_sets",
            "w_projection_image",
            "w_projection_predict",
            "_set_to_zero",
        )
    },
    **{
        (f"{GR}/{path}", f"{name}.{method}"): KEYWORD
        for path, name in (
            ("aw_projection/gridder_aw_projection.py", "GridderAWProjection"),
            ("a_projection/gridder_a_projection.py", "GridderAProjection"),
        )
        for method in (
            "grid",
            "grid_uv_sampling",
            "degrid",
            "grid_measurement_sets",
            "degrid_measurement_sets",
            "uv_to_image",
            "image_to_uv",
        )
    },
    # reads the selection: the memory of a gridder depends on it
    (f"{GR}/gridder_bytes.py", "gridder_bytes"): KEYWORD,
    (f"{IM}/residual_update/degrid_sky_model.py", "degridder_bytes"): KEYWORD,
    (f"{GR}/measurement_sets.py", "grid_measurement_sets"): KEYWORD,
    (f"{GR}/measurement_sets.py", "degrid_measurement_sets"): KEYWORD,
    (f"{GR}/aw_projection/aw_projection_grid.py", "aw_projection_grid"): KEYWORD,
    (f"{GR}/aw_projection/aw_projection_grid.py", "aw_projection_degrid"): KEYWORD,
    (f"{GR}/aw_projection/aw_projection_image.py", "aw_projection_image"): KEYWORD,
    (f"{GR}/aw_projection/aw_projection_image.py", "aw_projection_predict"): KEYWORD,
    (
        f"{GR}/aw_projection/aw_projection_image.py",
        "add_aw_projection_image",
    ): KEYWORD,
    (
        f"{GR}/aw_projection/aw_projection_image.py",
        "predict_aw_projection_visibilities",
    ): KEYWORD,
    (
        f"{GR}/anti_alias/degrid_visibility_grid.py",
        "degrid_visibility_grid_single_field",
    ): KEYWORD,
    (
        f"{IM}/residual_update/make_visibility_grid.py",
        "add_visibility_grid_single_field",
    ): KEYWORD,
    (
        f"{IM}/residual_update/make_visibility_grid.py",
        "add_grid_single_field",
    ): KEYWORD,
    (
        f"{IM}/residual_update/make_visibility_grid.py",
        "add_taylor_grid_single_field",
    ): KEYWORD,
    (
        f"{IM}/residual_update/make_visibility_grid.py",
        "add_visibility_grid_continuum_single_field",
    ): KEYWORD,
    (
        f"{IM}/residual_update/make_visibility_grid.py",
        "get_visibility_grid_single_field",
    ): KEYWORD,
    (f"{IM}/residual_update/make_visibility_grid.py", "degrid_single_field"): KEYWORD,
    (
        f"{IM}/imaging_setup/make_point_spread_function.py",
        "add_uv_sampling_grid_single_field",
    ): KEYWORD,
    (
        f"{IM}/imaging_setup/make_point_spread_function.py",
        "add_uv_sampling_grid_continuum_single_field",
    ): KEYWORD,
    (
        f"{IM}/imaging_setup/make_point_spread_function.py",
        "grid_point_spread_function_single_field",
    ): KEYWORD,
    (
        f"{IM}/imaging_setup/make_point_spread_function.py",
        "grid_point_spread_function_single_field.add_grid",
    ): CLOSURE,
    (
        f"{IM}/imaging_setup/make_point_spread_function.py",
        "make_point_spread_function_continuum_single_field",
    ): KEYWORD,
    (
        f"{IM}/imaging_setup/make_region_point_spread_functions.py",
        "make_region_point_spread_functions",
    ): KEYWORD,
    (
        f"{IM}/imaging_setup/make_region_point_spread_functions.py",
        "_predict_source",
    ): KEYWORD,
    (
        f"{IM}/imaging_setup/make_region_point_spread_functions.py",
        "_image_of_source",
    ): KEYWORD,
    (
        f"{IM}/imaging_setup/taylor_region_functions.py",
        "make_taylor_region_functions",
    ): KEYWORD,
    (f"{IM}/residual_update/make_residual_image.py", "make_residual_image"): KEYWORD,
    (
        f"{IM}/residual_update/make_undeconvolved_image.py",
        "make_undeconvolved_image_single_field",
    ): KEYWORD,
    (
        f"{IM}/residual_update/make_undeconvolved_image.py",
        "make_undeconvolved_image_single_field.add_grid",
    ): CLOSURE,
    (
        f"{IM}/residual_update/make_undeconvolved_image.py",
        "make_undeconvolved_image_continuum_single_field",
    ): KEYWORD,
    (
        f"{IM}/residual_update/make_undeconvolved_image.py",
        "make_undeconvolved_image_continuum_single_field.add_grid",
    ): CLOSURE,
    (
        f"{IM}/residual_update/make_visibility_model.py",
        "predict_model_visibilities_single_field",
    ): KEYWORD,
    (
        f"{IM}/residual_update/make_visibility_model.py",
        "make_visibility_model_single_field",
    ): KEYWORD,
    (f"{IM}/residual_update/predict_sky_model.py", "add_direct_sum"): KEYWORD,
    (
        f"{IM}/residual_update/predict_sky_model.py",
        "add_listed_point_sources",
    ): KEYWORD,
    (f"{IM}/residual_update/predict_sky_model.py", "add_point_sources"): KEYWORD,
    (f"{IM}/residual_update/degrid_sky_model.py", "make_degridder"): KEYWORD,
    (
        f"{IM}/residual_update/degrid_sky_model.py",
        "make_degridder.direct_sum",
    ): CLOSURE,
    (f"{IM}/residual_update/degrid_sky_model.py", "make_degridder.degrid"): CLOSURE,
    (f"{IM}/residual_update/degrid_sky_model.py", "degrid_correlations"): KEYWORD,
    (
        f"{IM}/residual_update/degrid_taylor_sky.py",
        "make_taylor_degridder",
    ): KEYWORD,
    (
        f"{IM}/residual_update/degrid_taylor_sky.py",
        "make_taylor_degridder.direct_sum",
    ): CLOSURE,
    (
        f"{IM}/residual_update/degrid_taylor_sky.py",
        "make_taylor_degridder.degrid",
    ): CLOSURE,
    (
        f"{IM}/residual_update/make_visibility_model.py",
        "make_visibility_model_continuum_single_field",
    ): KEYWORD,
    (f"{IM}/imaging_setup/imaging_setup.py", "prepare_continuum_setup"): KEYWORD,
    # the imaging-weight gridder (weights)
    (
        f"{DA}/imaging/image_continuum_single_field.py",
        "prepare_continuum_imaging_weights_global",
    ): _dict("input_params"),
    (
        f"{DA}/imaging/image_continuum_single_field.py",
        "compute_continuum_imaging_weight_degrid_graph",
    ): _dict("input_params"),
    (
        f"{NT}/imaging/image_continuum_single_field.py",
        "grid_imaging_weight_density_continuum_node",
    ): KEYWORD,
    (
        f"{NT}/imaging/image_continuum_single_field.py",
        "degrid_imaging_weights_continuum_node",
    ): KEYWORD,
    (
        f"{IM}/imaging_setup/imaging_weighting/calculate_imaging_weights.py",
        "grid_imaging_weight_density_continuum",
    ): KEYWORD,
    (
        f"{IM}/imaging_setup/imaging_weighting/calculate_imaging_weights.py",
        "degrid_imaging_weights_continuum",
    ): KEYWORD,
    (
        f"{IM}/imaging_setup/imaging_weighting/calculate_imaging_weights.py",
        "calculate_imaging_weights",
    ): KEYWORD,
    (
        f"{IM}/imaging_setup/imaging_weighting/mosaic_imaging_weights.py",
        "prepare_mosaic_imaging_weights",
    ): KEYWORD,
    (
        f"{IM}/imaging_setup/imaging_weighting/mosaic_imaging_weights.py",
        "calculate_mosaic_imaging_weights",
    ): KEYWORD,
    (
        f"{IM}/imaging_setup/imaging_weighting/mosaic_imaging_weights.py",
        "_weigh_with_one_density",
    ): KEYWORD,
    (
        f"{IM}/imaging_setup/imaging_weighting/grid_imaging_weights.py",
        "grid_imaging_weights",
    ): KEYWORD,
    (
        f"{IM}/imaging_setup/imaging_weighting/grid_imaging_weights.py",
        "degrid_imaging_weights",
    ): KEYWORD,
}

#: The interface methods: the static methods of the base classes, which take
#: and document ``kernels`` for their implementations and are never called
#: (the registries hold the implementations).
INTERFACE_METHODS = {
    (f"{GR}/gridder_base.py", "Gridder.grid"),
    (f"{GR}/gridder_base.py", "Gridder.grid_uv_sampling"),
    (f"{GR}/gridder_base.py", "Gridder.degrid"),
    (f"{GR}/gridder_base.py", "Gridder.uv_to_image"),
    (f"{GR}/gridder_base.py", "Gridder.image_to_uv"),
    (f"{GR}/gridder_base.py", "LayeredGridder.grid_measurement_sets"),
    (f"{GR}/gridder_base.py", "LayeredGridder.degrid_measurement_sets"),
    (f"{DC}/deconvolver_base.py", "DeconvolverPixels.deconvolve"),
    (f"{DC}/deconvolver_base.py", "DeconvolverTaylorTerms.deconvolve"),
    (f"{DC}/deconvolver_base.py", "DeconvolverTaylorTerms.clean_plane"),
    (f"{IM}/imager_cube_base.py", "ImagerCube.imaging_setup"),
    (f"{IM}/imager_cube_base.py", "ImagerCube.residual_update"),
    (f"{IM}/imager_cube_base.py", "ImagerCube.model_update"),
    # those that ImagerContinuum leaves to every continuum imager
    (f"{IM}/imager_continuum_base.py", "ImagerContinuum.imaging_setup"),
    (f"{IM}/imager_continuum_base.py", "ImagerContinuum.residual_update"),
    (f"{IM}/imager_continuum_base.py", "ImagerContinuum.prepare_combine"),
}

#: The registries of the interface classes: (file, name) of a module-level
#: ``name = make_registry(...)``, whose arguments are the classes it holds.
REGISTRIES = {
    (f"{GR}/gridder_registry.py", "GRIDDERS"),
    (f"{DC}/deconvolver_registry.py", "DECONVOLVERS"),
    (f"{IM}/imager_registry.py", "IMAGERS"),
}
MAKE_REGISTRY = ("astroviper.utils.interface", ("make_registry",))

#: Registry calls that can reach only some of the classes the registry holds:
#: (file, caller, method) -> the classes, (file, class). A registry call not
#: listed is a call of the method of every class the registry holds.
REACHES = {
    # the PSF node task looks up the imager of CUBE_SINGLE_FIELD
    (
        f"{NT}/imaging/point_spread_function_cube_single_field.py",
        "point_spread_function_cube_single_field",
        "imaging_setup",
    ): {
        (f"{IM}/imager_cube_single_field.py", "ImagerCubeSingleField"),
    },
    # only a LayeredGridder has these methods
    **{
        (f"{GR}/measurement_sets.py", method, method): {
            (f"{GR}/w_projection/gridder_w_projection.py", "GridderWProjection"),
            (f"{GR}/a_projection/gridder_a_projection.py", "GridderAProjection"),
            (f"{GR}/aw_projection/gridder_aw_projection.py", "GridderAWProjection"),
        }
        for method in ("grid_measurement_sets", "degrid_measurement_sets")
    },
}

#: Keyword functions that have no docstring, so no entry to check.
NO_DOCSTRING = {
    (f"{DA}/simulation/simulate_processing_set_report.py", "_add_point_spread_function")
}

#: Keyword functions whose docstring has no ``kernels`` entry but names the
#: function whose entry documents it: (file, function) -> (the name as the
#: docstring writes it, that function). An implementation of an interface
#: method names that method (``:meth:`Gridder.grid```), not listed here.
DOCUMENTED_BY = {
    (f"{GR}/gridder_base.py", "Gridder.grid_uv_sampling"): (
        ":meth:`grid`",
        (f"{GR}/gridder_base.py", "Gridder.grid"),
    ),
    (f"{DA}/imaging/image_cube_single_field.py", "run_cube_imaging"): (
        ":func:`image_cube_single_field`",
        (f"{DA}/imaging/image_cube_single_field.py", "image_cube_single_field"),
    ),
    (f"{NT}/imaging/image_cube_single_field.py", "run_cube_imaging_task"): (
        ":func:`image_cube_single_field`",
        (f"{NT}/imaging/image_cube_single_field.py", "image_cube_single_field"),
    ),
    (f"{DA}/imaging/image_continuum_single_field.py", "run_continuum_imaging"): (
        ":func:`image_continuum_single_field`",
        (
            f"{DA}/imaging/image_continuum_single_field.py",
            "image_continuum_single_field",
        ),
    ),
    (f"{NT}/imaging/image_cube_single_field.py", "_prepare_wide_field"): (
        ":func:`image_cube_single_field`",
        (f"{NT}/imaging/image_cube_single_field.py", "image_cube_single_field"),
    ),
    (f"{IM}/normalization/weight_matrix.py", "_add_mueller_matrices"): (
        ":func:`make_weight_sums`",
        (f"{IM}/normalization/weight_matrix.py", "make_weight_sums"),
    ),
    (f"{IM}/normalization/weight_matrix.py", "_add_products_of_mueller_matrices"): (
        ":func:`_add_mueller_matrices`",
        (f"{IM}/normalization/weight_matrix.py", "_add_mueller_matrices"),
    ),
    (f"{IM}/normalization/weight_matrix.py", "_mueller_matrices"): (
        ":func:`make_weight_sums`",
        (f"{IM}/normalization/weight_matrix.py", "make_weight_sums"),
    ),
    (f"{GR}/w_projection/gridder_w_projection.py", "_set_to_zero"): (
        ":func:`w_projection_predict`",
        (f"{GR}/w_projection/gridder_w_projection.py", "w_projection_predict"),
    ),
    (f"{GR}/aw_projection/aw_projection_image.py", "add_aw_projection_image"): (
        ":meth:`LayeredGridder.grid_measurement_sets`",
        (f"{GR}/gridder_base.py", "LayeredGridder.grid_measurement_sets"),
    ),
    (
        f"{GR}/aw_projection/aw_projection_image.py",
        "predict_aw_projection_visibilities",
    ): (
        ":meth:`LayeredGridder.degrid_measurement_sets`",
        (f"{GR}/gridder_base.py", "LayeredGridder.degrid_measurement_sets"),
    ),
    (f"{IM}/model_update/clean_orthonormal_terms.py", "_run"): (
        ":func:`clean_orthonormal_terms`",
        (
            f"{IM}/model_update/clean_orthonormal_terms.py",
            "clean_orthonormal_terms",
        ),
    ),
    # they take the place of a method that the other continuum imagers inherit
    (
        f"{IM}/imager_continuum_mvc_wide_field.py",
        "ImagerContinuumMvcWideField.model_update",
    ): (
        "imager_continuum_base.ImagerContinuum.model_update`",
        (f"{IM}/imager_continuum_base.py", "ImagerContinuum.model_update"),
    ),
    (
        f"{IM}/imager_continuum_mvc_mosaic.py",
        "ImagerContinuumMvcMosaic.model_update",
    ): (
        "imager_continuum_base.ImagerContinuum.model_update`",
        (f"{IM}/imager_continuum_base.py", "ImagerContinuum.model_update"),
    ),
}

#: Keyword functions that take ``kernels`` and do not read it: their entry.
UNUSED = {
    (f"{DC}/mtmfs/deconvolver_mtmfs.py", "DeconvolverMtmfs.deconvolve"): [
        "Not used: no kernel of the MT-MFS model update has other",
        "implementations (see :mod:`astroviper._kernels`).",
    ],
    (f"{DC}/mtmfs/deconvolver_mtmfs.py", "DeconvolverMtmfs.clean_plane"): [
        "Not used, as in :meth:`deconvolve`.",
    ],
}

#: Carriers that are the dict another CHAIN function returns: (file, function,
#: name) -> the producer, which must return the selection under "kernels".
CONFIGURATIONS = {
    (
        f"{NT}/imaging/image_continuum_single_field.py",
        "_prepare_continuum_image",
        "config",
    ): (
        f"{NT}/imaging/image_continuum_single_field.py",
        "_resolve_continuum_append_configuration",
    ),
}

#: Calls from a CHAIN function to another that carry the selection in a
#: parameters file: delphi writes ``kernels`` into the file's arguments
#: (``arguments.update(..., kernels=kernels)``) and images from the file.
VIA_PARAMETERS_FILE = {
    (
        (
            f"{DA}/imaging/image_cube_single_field_delphi.py",
            "image_cube_single_field_delphi",
        ),
        (f"{DA}/imaging/image_cube_single_field.py", "image_cube_single_field"),
    ): "arguments.update",
}

#: The kernel entries: (shim or module, entry) -> kernel.
_SHIMS = "astroviper.processing_functions.imaging"
_DFT_SHIM = f"{_SHIMS}.gridders.direct_fourier_transform.direct_fourier_transform_cpp"
_GRID_SHIM = f"{_SHIMS}.gridders.anti_alias.anti_alias_grid_cpp"
_WEIGHTS_SHIM = f"{_SHIMS}.imaging_setup.imaging_weighting.grid_imaging_weights_cpp"
_VIS_SHIM = (
    "astroviper.processing_functions.visibility_prediction.visibility_kernel_cpp"
)
_AW_SHIM = f"{_SHIMS}.gridders.aw_projection.aw_projection_grid_cpp"
ENTRIES = {
    (_DFT_SHIM, "dft_predict"): "dft",
    (f"{_SHIMS}.model_update.deconvolvers.hogbom", "clean_cube"): "hogbom",
    (f"{_SHIMS}.model_update.deconvolvers.hogbom", "clean_cube_many_threads"): "hogbom",
    (f"{_SHIMS}.model_update.deconvolvers.aspclean", "clean"): "asp",
    (f"{_SHIMS}.model_update.deconvolvers.aspclean", "clean_cube"): "asp",
    (f"{_SHIMS}.normalization.fourier_transform", "ifft_uv_to_lm"): "fft",
    (f"{_SHIMS}.normalization.fourier_transform", "fft_lm_to_uv"): "fft",
    (f"{_SHIMS}.normalization.fourier_transform", "subtract_convolution"): "fft",
    (
        f"{_SHIMS}.normalization.fourier_transform",
        "subtract_weighted_convolutions",
    ): "fft",
    (_GRID_SHIM, "anti_alias_grid"): "grid",
    (_GRID_SHIM, "anti_alias_grid_uv_sampling"): "grid",
    (_GRID_SHIM, "anti_alias_degrid"): "grid",
    (_WEIGHTS_SHIM, "grid_imaging_weights"): "weights",
    (_WEIGHTS_SHIM, "degrid_imaging_weights"): "weights",
    (_DFT_SHIM, "dft_image"): "dft_image",
    (_DFT_SHIM, "dft_image_uv_sampling"): "dft_image",
    (_VIS_SHIM, "calculate_visibilities"): "vis",
    (_AW_SHIM, "aw_projection_grid"): "aw",
    (_AW_SHIM, "aw_projection_degrid"): "aw",
    **{
        (f"{_SHIMS}.gridders.{module}", entry): kernel
        for kernel, module, entries in (
            (
                "aw_image",
                "aw_projection.aw_projection_image",
                ("aw_projection_image", "aw_projection_predict"),
            ),
            (
                "w_image",
                "w_projection.gridder_w_projection",
                ("w_projection_image", "w_projection_predict"),
            ),
        )
        for entry in entries
    },
}

#: Shared bodies that read their kernel entry by name: (file, function) ->
#: (shim, kernel, the parameter that names the entry). The template is
#: ``alias = getattr(<shim>, <parameter>)`` and, inside
#: ``if kernels is not None:``, ``alias = resolve(kernels, <kernel>,
#: <parameter>)``; each call of the body names an entry of the kernel.
SHARED_BODIES = {
    (f"{IM}/model_update/deconvolve.py", "_hogbom_clean"): (
        f"{_SHIMS}.model_update.deconvolvers.hogbom",
        "hogbom",
        "entry",
    ),
}

#: Functions of a kernel that call the reference of another one, without a selection:
#: aw_image=gpu lets it check the arguments of a call.
CALL_THE_REFERENCE = {("_kernels/gpu/aw_image.py", "_check")}

#: The one module besides the CHAIN files that may import astroviper._kernels.
COMMON = f"{IM}/config_check/common.py"

#: Calls that read a function without running it (delphi reads the drivers'
#: signatures).
INSPECTING = {"signature"}

#: The CHAIN functions that no CHAIN function calls or hands on: the entry
#: points (the cube and PSF drivers are also called by delphi and the report),
#: and the gridding functions for one Measurement Set (an imager gives all of
#: them at once to the functions that these call).
ROOTS = {
    (
        f"{DA}/imaging/image_continuum_single_field.py",
        "image_continuum_single_field",
    ),
    (f"{DA}/imaging/image_continuum_mosaic.py", "image_continuum_mosaic"),
    (
        f"{DA}/imaging/image_cube_single_field_delphi.py",
        "image_cube_single_field_delphi",
    ),
    (f"{DA}/imaging/feather.py", "feather"),
    (f"{DA}/simulation/simulate_processing_set.py", "simulate_processing_set"),
    *(
        (f"{IM}/{module}.py", function)
        for module, function in (
            (
                "residual_update/make_visibility_grid",
                "add_visibility_grid_single_field",
            ),
            (
                "residual_update/make_visibility_grid",
                "add_visibility_grid_continuum_single_field",
            ),
            (
                "imaging_setup/make_point_spread_function",
                "add_uv_sampling_grid_single_field",
            ),
            (
                "imaging_setup/make_point_spread_function",
                "add_uv_sampling_grid_continuum_single_field",
            ),
        )
    ),
}

POINTER = [
    "Implementations of the compute kernels, as the distributed applications",
    "take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.",
]
NAME_LINE = "kernels : str, dict or None, optional"


# ---------------------------------------------------------------------------
# The source tree, parsed


def _module_name(rel):
    parts = ["astroviper", *Path(rel).with_suffix("").parts]
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _is_kernels_not_none(test):
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "kernels"
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.IsNot)
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value is None
    )


class Module:
    """One parsed module: its bindings and its functions."""

    def __init__(self, rel, source):
        self.rel = rel
        self.name = _module_name(rel)
        self.is_package = rel.endswith("__init__.py")
        self.tree = ast.parse(source)
        self.bindings = {}  # name -> ("def", qualname) | ("module", m) | ("from", m, x)
        self.functions = {}  # qualname -> FunctionDef
        self.parents = {}
        for node in ast.walk(self.tree):
            for child in ast.iter_child_nodes(node):
                self.parents[child] = node
        for stmt in self.tree.body:
            self._bind(stmt, self.bindings)
        self._collect(self.tree.body, "")
        self.scopes = {}  # qualname -> (its imports and functions, its other names)
        self.subscripts = {}  # qualname -> {name: the subscript of its one binding}
        for qual, function in self.functions.items():
            scope, assigned, stores, subscripts = {}, set(), [], {}
            for node in _own_nodes(function):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    self._bind(node, scope)
                elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    assigned.add(node.id)
                    stores.append(node.id)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    scope[node.name] = ("def", f"{qual}.{node.name}")
                elif (
                    isinstance(node, ast.Assign)
                    and [type(t) for t in node.targets] == [ast.Name]
                    and isinstance(node.value, ast.Subscript)
                ):
                    subscripts[node.targets[0].id] = node.value
            for node in function.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    scope[node.name] = ("def", f"{qual}.{node.name}")
            arguments = function.args
            for argument in (
                arguments.posonlyargs + arguments.args + arguments.kwonlyargs
            ):
                assigned.add(argument.arg)
            for argument in (arguments.vararg, arguments.kwarg):
                if argument is not None:
                    assigned.add(argument.arg)
            self.scopes[qual] = (scope, assigned - set(scope))
            self.subscripts[qual] = {
                name: subscript
                for name, subscript in subscripts.items()
                if stores.count(name) == 1 and name not in scope
            }

    def _absolute(self, node):
        if not node.level:
            return node.module
        base = self.name.split(".")
        if not self.is_package:
            base = base[:-1]
        base = base[: len(base) - (node.level - 1)]
        return ".".join(base + ([node.module] if node.module else []))

    def _bind(self, stmt, bindings):
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.asname:
                    bindings[alias.asname] = ("module", alias.name)
                else:
                    top = alias.name.split(".")[0]
                    bindings[top] = ("module", top)
        elif isinstance(stmt, ast.ImportFrom):
            module = self._absolute(stmt)
            for alias in stmt.names:
                bindings[alias.asname or alias.name] = ("from", module, alias.name)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bindings[stmt.name] = ("def", stmt.name)
        elif isinstance(stmt, ast.If):
            for inner in stmt.body + stmt.orelse:
                self._bind(inner, bindings)
        elif isinstance(stmt, ast.Try):
            for inner in stmt.body + [s for h in stmt.handlers for s in h.body]:
                self._bind(inner, bindings)

    def _collect(self, body, prefix):
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = prefix + stmt.name
                self.functions[qual] = stmt
                self._collect(stmt.body, qual + ".")
            elif isinstance(stmt, ast.ClassDef):
                self._collect(stmt.body, prefix + stmt.name + ".")
            elif hasattr(stmt, "body"):
                for field in ("body", "orelse", "finalbody"):
                    self._collect(getattr(stmt, field, []), prefix)
                for handler in getattr(stmt, "handlers", []):
                    self._collect(handler.body, prefix)

    def enclosing(self, node):
        """The qualified name of the function ``node`` is in ("" at module level)."""
        names = []
        while node in self.parents:
            node = self.parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.append(node.name)
        return ".".join(reversed(names))

    def inside(self, node, predicate):
        """Whether an ``if`` around ``node`` has a test for which ``predicate`` holds."""
        while node in self.parents:
            parent = self.parents[node]
            if isinstance(parent, ast.If) and node in parent.body:
                if predicate(parent.test):
                    return True
            node = parent
        return False


def _own_nodes(function):
    """The nodes of ``function``'s body, not the bodies of nested functions."""
    stack = list(function.body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
        ):
            stack.extend(ast.iter_child_nodes(node))


class Tree:
    """The parsed source of ``astroviper``, with name resolution.

    ``parsed`` holds the modules by (file, source), to share them between
    trees (a mutant's tree shares all but one).
    """

    def __init__(self, sources, parsed=None):
        parsed = {} if parsed is None else parsed
        self.modules = {}
        for rel, text in sources.items():
            if (rel, text) not in parsed:
                parsed[(rel, text)] = Module(rel, text)
            self.modules[rel] = parsed[(rel, text)]
        self.by_name = {m.name: m for m in self.modules.values()}
        # registry -> [(argument, class)] of its make_registry(...)
        self.registries = {}
        for rel, name in REGISTRIES:
            if rel in self.modules:
                module = self.modules[rel]
                self.registries[(module.name, (name,))] = self._registered(module, name)

    def _registered(self, module, name):
        for stmt in module.tree.body:
            if (
                isinstance(stmt, ast.Assign)
                and [ast.unparse(t) for t in stmt.targets] == [name]
                and isinstance(stmt.value, ast.Call)
                and self.resolve(module, "", stmt.value.func) == MAKE_REGISTRY
            ):
                return [
                    (ast.unparse(a), self.resolve(module, "", a))
                    for a in stmt.value.args
                ]
        return []

    def canonical(self, module, attrs, seen=()):
        """``(module, attrs)`` followed through the packages' bindings."""
        while attrs:
            current = self.by_name.get(module)
            name = attrs[0]
            binding = current.bindings.get(name) if current is not None else None
            if binding is not None and (module, name) not in seen:
                seen = (*seen, (module, name))
                if binding[0] == "def":
                    return module, tuple(attrs)
                if binding[0] == "module":
                    return self.canonical(binding[1], attrs[1:], seen)
                return self.canonical(binding[1], (binding[2], *attrs[1:]), seen)
            if f"{module}.{name}" in self.by_name:
                module, attrs = f"{module}.{name}", attrs[1:]
                continue
            return module, tuple(attrs)
        return module, ()

    def resolve(self, module, qual, node):
        """The canonical ``(module, attrs)`` that the expression ``node`` names."""
        attrs = []
        while isinstance(node, ast.Attribute):
            attrs.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return None
        attrs = [node.id, *reversed(attrs)]
        parts = qual.split(".") if qual else []
        while parts:
            scope, assigned = module.scopes.get(".".join(parts), ({}, ()))
            if node.id in scope:
                binding = scope[node.id]
                break
            if node.id in assigned:
                return None
            parts.pop()
        else:
            binding = module.bindings.get(node.id)
        if binding is None:
            return None
        if binding[0] == "def":
            return module.name, (*binding[1].split("."), *attrs[1:])
        if binding[0] == "module":
            return self.canonical(binding[1], tuple(attrs[1:]))
        return self.canonical(binding[1], (binding[2], *attrs[1:]))

    def classdef(self, target):
        """The ``ClassDef`` of the module-level class ``target`` names, or None."""
        module = self.by_name.get(target[0]) if target else None
        if module is None or len(target[1]) != 1:
            return None
        for stmt in module.tree.body:
            if isinstance(stmt, ast.ClassDef) and stmt.name == target[1][0]:
                return stmt
        return None

    def ancestors(self, target):
        """The class ``target`` names, then the classes it derives from."""
        found, stack = [], [target]
        while stack:
            current = stack.pop()
            classdef = self.classdef(current)
            if classdef is None or current in found:
                continue
            found.append(current)
            module = self.by_name[current[0]]
            bases = [self.resolve(module, "", base) for base in classdef.bases]
            stack.extend(base for base in reversed(bases) if base is not None)
        return found

    def method_of(self, target, name):
        """The method ``name`` of the class ``target``, where it is defined."""
        for current in self.ancestors(target):
            for stmt in self.classdef(current).body:
                if (
                    isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and stmt.name == name
                ):
                    return current[0], (*current[1], name)
        return None

    def held(self, module, qual, node):
        """The classes of the registry ``node``, a read ``<registry>[...].name``
        or ``<name>.name`` of a ``<name>`` bound once to ``<registry>[...]``,
        reads its method on; None if it reads none."""
        subscript = node.value
        if isinstance(subscript, ast.Name):
            subscript = module.subscripts.get(qual, {}).get(subscript.id)
        if not isinstance(subscript, ast.Subscript):
            return None
        return self.registries.get(self.resolve(module, qual, subscript.value))

    def dispatch(self, module, qual, node):
        """The methods ``node``, a read ``<registry>[...].name``, is; also
        ``<name>.name`` of a ``<name>`` bound once to ``<registry>[...]``."""
        held = self.held(module, qual, node)
        if held is None:
            return []
        reaches = REACHES.get((module.rel, qual, node.attr))
        classes = [
            cls
            for _, cls in held
            if cls
            and (
                reaches is None
                or (self.by_name[cls[0]].rel, ".".join(cls[1])) in reaches
            )
        ]
        methods = [self.method_of(cls, node.attr) for cls in classes]
        return [method for method in methods if method is not None]

    def references(self):
        """Every outermost name or attribute chain: (module, qual, node, target).

        A method read on a registry, or on a name bound once to a read of a
        registry (``imager = IMAGERS[...]``), is one reference to that method
        of each class the registry holds. A call site listed in REACHES refers
        only to the classes listed there.
        """
        for module in self.modules.values():
            names = {n for found in module.subscripts.values() for n in found}
            for node in ast.walk(module.tree):
                if not isinstance(node, (ast.Name, ast.Attribute)):
                    continue
                if not isinstance(node.ctx, ast.Load):
                    continue
                if isinstance(node, ast.Attribute) and (
                    isinstance(node.value, ast.Subscript)
                    or (
                        isinstance(node.value, ast.Name)
                        and node.value.id in names
                        and node.value.id
                        in module.subscripts.get(module.enclosing(node), {})
                    )
                ):
                    qual = module.enclosing(node)
                    for target in self.dispatch(module, qual, node):
                        yield module, qual, node, target
                    continue
                parent = module.parents.get(node)
                if isinstance(parent, ast.Attribute) and parent.value is node:
                    continue
                qual = module.enclosing(node)
                target = self.resolve(module, qual, node)
                if target is not None:
                    yield module, qual, node, target


def _sources():
    return {
        str(path.relative_to(SRC / "astroviper")): path.read_text()
        for path in sorted((SRC / "astroviper").rglob("*.py"))
    }


def _chain_targets(tree):
    """CHAIN as canonical (module, attrs) -> its key."""
    targets = {}
    for rel, qual in CHAIN:
        module = tree.modules[rel]
        targets[(module.name, tuple(qual.split(".")))] = (rel, qual)
    return targets


def _entry_targets(tree):
    return {
        tree.canonical(shim, (entry,)): (kernel, entry)
        for (shim, entry), kernel in ENTRIES.items()
    }


def _interfaces(tree):
    """INTERFACE_METHODS as (canonical class, method) -> its key."""
    interfaces = {}
    for rel, qual in INTERFACE_METHODS:
        owner, _, method = qual.rpartition(".")
        interfaces[((tree.modules[rel].name, (owner,)), method)] = (rel, qual)
    return interfaces


def _switched_entries(tree):
    """The (kernel, entry) pairs of the switch's ``_ENTRIES``."""
    for stmt in tree.modules["_kernels/_switch.py"].tree.body:
        targets = [ast.unparse(t) for t in getattr(stmt, "targets", [])]
        if isinstance(stmt, ast.Assign) and targets == ["_ENTRIES"]:
            entries = ast.literal_eval(stmt.value)
            return {(kernel, entry) for kernel in entries for entry in entries[kernel]}
    raise AssertionError("no _ENTRIES in astroviper._kernels._switch")


# ---------------------------------------------------------------------------
# The checks (each returns its findings; the tests and the mutants use them)


def _kernels_parameter(function):
    for argument, default in zip(
        function.args.kwonlyargs, function.args.kw_defaults, strict=True
    ):
        if argument.arg == "kernels":
            return argument, default
    return None, None


def _registry_text(tree):
    module = tree.modules[f"{IM}/_param_docs.py"]
    for stmt in module.tree.body:
        if isinstance(stmt, ast.Assign | ast.AnnAssign):
            target = stmt.targets[0] if isinstance(stmt, ast.Assign) else stmt.target
            if getattr(target, "id", None) == "IMAGING_PARAM_DOCS":
                for key, value in zip(stmt.value.keys, stmt.value.values, strict=True):
                    if isinstance(key, ast.Constant) and key.value == "kernels":
                        return ast.literal_eval(value).split("\n")
    raise AssertionError("no 'kernels' entry in IMAGING_PARAM_DOCS")


def _docstring_entry(function):
    """The lines of the docstring's ``kernels`` entry (None without one)."""
    lines = (ast.get_docstring(function) or "").splitlines()
    if NAME_LINE not in lines:
        return None
    body = []
    for line in lines[lines.index(NAME_LINE) + 1 :]:
        if not line.startswith(" "):
            break
        body.append(line.strip())
    return body


def _shares_param_docs(function):
    for decorator in function.decorator_list:
        node = decorator.func if isinstance(decorator, ast.Call) else decorator
        name = node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")
        if name == "shares_param_docs":
            return True
    return False


def _reference(tree, key):
    """The function ``key``'s docstring names for ``kernels``: (as written, key)."""
    if key in DOCUMENTED_BY:
        return DOCUMENTED_BY[key]
    rel, qual = key
    owner, _, method = qual.rpartition(".")
    if not owner:
        return None
    interfaces = _interfaces(tree)
    for base in tree.ancestors((tree.modules[rel].name, (owner,)))[1:]:
        if (base, method) in interfaces:
            return f":meth:`{base[1][0]}.{method}`", interfaces[(base, method)]
    return None


def _documenting(tree, key, seen=()):
    """The CHAIN function whose ``kernels`` entry documents ``key``'s: ``key``
    itself, or the function its docstring names (None for none)."""
    module = tree.modules.get(key[0])
    function = module.functions.get(key[1]) if module is not None else None
    if function is None or key not in CHAIN or key in seen:
        return None
    if _docstring_entry(function) is not None:
        return key
    reference = _reference(tree, key)
    docstring = ast.get_docstring(function) or ""
    if reference is None or not any(
        name in docstring for name in _named_as(tree, reference)
    ):
        return None
    return _documenting(tree, reference[1], (*seen, key))


def _named_as(tree, reference):
    """How a docstring may name the function ``reference`` gives: as written, or
    by its full path with ``~``."""
    written, (rel, qual) = reference
    return written, f":meth:`~{tree.modules[rel].name}.{qual}`"


def check_signatures(tree):
    findings = []
    registry = _registry_text(tree)
    for (rel, qual), (kind, _) in CHAIN.items():
        if kind != "keyword":
            continue
        function = tree.modules[rel].functions[qual]
        argument, default = _kernels_parameter(function)
        if argument is None:
            findings.append(f"{rel}::{qual}: no keyword-only kernels")
            continue
        if not (isinstance(default, ast.Constant) and default.value is None):
            findings.append(f"{rel}::{qual}: kernels does not default to None")
        annotation = argument.annotation
        if annotation is None or ast.unparse(annotation) != "str | dict | None":
            findings.append(f"{rel}::{qual}: kernels is not `str | dict | None`")
        names = [a.arg for a in function.args.posonlyargs + function.args.args]
        if "kernels" in names:
            findings.append(f"{rel}::{qual}: kernels is also positional")
        if (rel, qual) in NO_DOCSTRING:
            if ast.get_docstring(function) is not None:
                findings.append(f"{rel}::{qual}: has a docstring now; document kernels")
            continue
        if (rel, qual) in UNUSED and any(
            isinstance(node, ast.Name) and node.id == "kernels"
            for node in ast.walk(function)
        ):
            findings.append(f"{rel}::{qual}: reads kernels, documented as not used")
        entry = _docstring_entry(function)
        if (rel, qual) in UNUSED:
            expected = UNUSED[(rel, qual)]
        elif entry is None and _documenting(tree, (rel, qual)) is not None:
            continue  # it names the function whose entry documents it
        else:
            expected = registry if _shares_param_docs(function) else POINTER
        if entry != expected:
            findings.append(f"{rel}::{qual}: kernels entry {entry!r}, not {expected!r}")
    return findings


def _is_kernels_value(node, kind, carriers):
    """Whether ``node`` is how a function of ``kind`` passes its selection on."""
    if kind in ("keyword", "closure"):
        return isinstance(node, ast.Name) and node.id == "kernels"
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and len(node.args) == 1
        and not node.keywords
    ):
        holder, key = node.func.value, node.args[0]
    elif isinstance(node, ast.Subscript):
        holder, key = node.value, node.slice
    else:
        return False
    return (
        isinstance(holder, ast.Name)
        and holder.id in carriers
        and isinstance(key, ast.Constant)
        and key.value == "kernels"
    )


def _carriers(function, kind, declared):
    """The dict names in ``function`` that hold the selection."""
    carriers = set(declared)
    changed = True
    while changed:
        changed = False
        for node in _own_nodes(function):
            name = None
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target, value = node.targets[0], node.value
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name)
                    and isinstance(target.slice, ast.Constant)
                    and target.slice.value == "kernels"
                    and _is_kernels_value(value, kind, carriers)
                ):
                    name = target.value.id
                elif isinstance(target, ast.Name):
                    if isinstance(value, ast.Dict):
                        for key, item in zip(value.keys, value.values, strict=True):
                            if key is None and getattr(item, "id", None) in carriers:
                                name = target.id
                            elif (
                                isinstance(key, ast.Constant)
                                and key.value == "kernels"
                                and _is_kernels_value(item, kind, carriers)
                            ):
                                name = target.id
                    elif (
                        isinstance(value, ast.Call)
                        and value.args
                        and getattr(value.args[0], "id", None) in carriers
                        and ast.unparse(value.func) in ("dict", "copy.deepcopy")
                    ):
                        name = target.id
            if name is not None and name not in carriers:
                carriers.add(name)
                changed = True
    return carriers


def _passes_selection(call, kind, carriers):
    for keyword in call.keywords:
        if keyword.arg == "kernels":
            return _is_kernels_value(keyword.value, kind, carriers)
        if keyword.arg is None and getattr(keyword.value, "id", None) in carriers:
            return True
    return False


def _parameters(function):
    arguments = function.args
    return [a.arg for a in arguments.posonlyargs + arguments.args]


def _passes_carriers(call, callee, callee_carriers, carriers):
    """Whether ``call`` hands ``callee`` a carrier for each of its carrier parameters."""
    given = dict(zip(_parameters(callee), call.args, strict=False))
    given.update({k.arg: k.value for k in call.keywords if k.arg is not None})
    passed = [given[name] for name in callee_carriers if name in given]
    return bool(passed) and all(getattr(v, "id", None) in carriers for v in passed)


def _alias(module, node):
    """The name an assignment reads ``node`` into (through ``a if c else b``)."""
    child, parent = node, module.parents.get(node)
    while isinstance(parent, ast.IfExp) and child is not parent.test:
        child, parent = parent, module.parents.get(parent)
    if (
        isinstance(parent, ast.Assign)
        and parent.value is child
        and len(parent.targets) == 1
        and isinstance(parent.targets[0], ast.Name)
    ):
        return parent.targets[0].id
    return None


def check_forwards(tree):
    findings = []
    chain = _chain_targets(tree)
    for module, qual, node, target in tree.references():
        callee_key = chain.get(target)
        if callee_key is None or (module.rel, qual) not in CHAIN:
            continue
        kind, declared = CHAIN[(module.rel, qual)]
        function = module.functions[qual]
        carriers = _carriers(function, kind, declared)
        callee_kind, callee_carriers = CHAIN[callee_key]
        callee = tree.modules[callee_key[0]].functions[callee_key[1]]
        parent = module.parents[node]
        where = f"{module.rel}:{node.lineno} {qual} -> {callee_key[1]}"
        if callee_kind == "closure":
            continue  # it reads the kernels of the function it is nested in
        alias = _alias(module, node)
        if isinstance(parent, ast.Call) and parent.func is node:
            calls = [parent]
        elif alias is not None:
            # A CHAIN function read into a name: each use of the name is a call.
            uses = [
                use
                for use in ast.walk(function)
                if isinstance(use, ast.Name)
                and use.id == alias
                and isinstance(use.ctx, ast.Load)
            ]
            calls = [
                module.parents[use]
                for use in uses
                if isinstance(module.parents[use], ast.Call)
                and module.parents[use].func is use
            ]
            if not uses or len(calls) < len(uses):
                findings.append(f"{where}: {alias} is not only called")
                continue
        else:
            # A CHAIN function handed on as a value, also as one of two
            # (``a if c else b``): the call that takes it must also take the
            # selection (map: its input_params; the report and partial:
            # kernels).
            handed = node
            while isinstance(parent, ast.IfExp) and handed is not parent.test:
                handed, parent = parent, module.parents[parent]
            if not isinstance(parent, (ast.Call, ast.keyword)):
                findings.append(f"{where}: handed on outside a call")
                continue
            call = module.parents[parent] if isinstance(parent, ast.keyword) else parent
            outer = module.parents.get(call)
            callee_name = ast.unparse(call.func).rpartition(".")[2]
            if callee_name in INSPECTING:
                ok = True  # read, not run
            elif callee_name == "map":
                values = [k.value for k in call.keywords if k.arg == "input_params"]
                ok = len(values) == 1 and getattr(values[0], "id", None) in carriers
            elif callee_name in ("make_report", "partial"):
                ok = _passes_selection(call, kind, carriers)
            elif (
                callee_name == "delayed"
                and isinstance(outer, ast.Call)
                and outer.func is call
            ):
                ok = any(getattr(a, "id", None) in carriers for a in outer.args)
            elif chain.get(tree.resolve(module, qual, call.func)) is not None:
                ok = True  # a call of a CHAIN function: checked as a call above
            else:
                ok = False
            if not ok:
                findings.append(f"{where}: handed to {callee_name}() without kernels")
            continue
        for call in calls:
            where = f"{module.rel}:{call.lineno} {qual} -> {callee_key[1]}"
            via = VIA_PARAMETERS_FILE.get(((module.rel, qual), callee_key))
            if via is not None:
                updates = [
                    c
                    for c in _own_nodes(function)
                    if isinstance(c, ast.Call) and ast.unparse(c.func) == via
                ]
                if not any(_passes_selection(c, kind, carriers) for c in updates):
                    findings.append(f"{where}: {via}(...) does not record kernels")
            elif callee_kind == "dict":
                if not _passes_carriers(call, callee, callee_carriers, carriers):
                    findings.append(f"{where}: the dict it passes has no kernels")
            elif not _passes_selection(call, kind, carriers):
                findings.append(f"{where}: kernels is not passed on")
    return findings


def check_configurations(tree):
    """Each carrier of CONFIGURATIONS is the dict its producer returns, with kernels."""
    findings = []
    chain = _chain_targets(tree)
    for (rel, qual, name), producer in CONFIGURATIONS.items():
        module = tree.modules[rel]
        assigned = [
            node.value
            for node in _own_nodes(module.functions[qual])
            if isinstance(node, ast.Assign)
            and [ast.unparse(t) for t in node.targets] == [name]
        ]
        if not (
            len(assigned) == 1
            and isinstance(assigned[0], ast.Call)
            and chain.get(tree.resolve(module, qual, assigned[0].func)) == producer
        ):
            findings.append(f"{rel}::{qual}: {name} is not {producer[1]}(...)")
        function = tree.modules[producer[0]].functions[producer[1]]
        kind, declared = CHAIN[producer]
        returned = [
            node.value
            for node in _own_nodes(function)
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict)
        ]
        if not returned or not all(
            any(
                isinstance(key, ast.Constant)
                and key.value == "kernels"
                and _is_kernels_value(value, kind, set(declared))
                for key, value in zip(d.keys, d.values, strict=True)
            )
            for d in returned
        ):
            findings.append(f"{producer[0]}::{producer[1]}: returns no kernels")
    return findings


def check_callers(tree):
    chain, known = _chain_targets(tree), CHAIN.keys() | CALL_THE_REFERENCE
    return [
        f"{module.rel}:{node.lineno} {qual or '<module>'} uses {chain[target][1]}"
        for module, qual, node, target in tree.references()
        if target in chain and (module.rel, qual) not in known
    ]


def check_registries(tree):
    """Every class a registry holds implements its interface methods in CHAIN.

    Each call site of REACHES reads its method on a registry that holds the
    classes it lists.
    """
    findings = []
    chain = _chain_targets(tree)
    interfaces = _interfaces(tree)
    for rel, name in sorted(REGISTRIES):
        module = tree.modules.get(rel)
        held = [] if module is None else tree.registries[(module.name, (name,))]
        if not held:
            findings.append(f"{rel}: {name} holds no class")
        for text, target in held:
            ancestors = tree.ancestors(target) if target else []
            methods = sorted(m for base, m in interfaces if base in ancestors)
            if not methods:
                findings.append(f"{rel}: {name} holds {text}, of no interface")
            for method in methods:
                key = chain.get(tree.method_of(target, method))
                if key is None or key in INTERFACE_METHODS:
                    findings.append(
                        f"{rel}: {name} holds {text}, which does not implement "
                        f"{method} in CHAIN"
                    )
    for (rel, qual, method), classes in sorted(REACHES.items()):
        module = tree.modules.get(rel)
        function = None if module is None else module.functions.get(qual)
        reads = [
            tree.held(module, qual, node)
            for node in ([] if function is None else _own_nodes(function))
            if isinstance(node, ast.Attribute) and node.attr == method
        ]
        reads = [held for held in reads if held is not None]
        if not reads:
            findings.append(f"{rel}::{qual}: reads {method} on no registry")
        for held in reads:
            names = {
                (tree.by_name[cls[0]].rel, ".".join(cls[1])) for _, cls in held if cls
            }
            for _, listed in sorted(classes - names):
                findings.append(
                    f"{rel}::{qual}: the registry its {method} is read on does "
                    f"not hold {listed}"
                )
    return findings


def _template_blocks(function, name, value):
    """The ``if kernels is not None:`` blocks of ``function`` that set ``name`` to ``value``."""
    return [
        node
        for node in _own_nodes(function)
        if isinstance(node, ast.If)
        and _is_kernels_not_none(node.test)
        and any(
            isinstance(stmt, ast.Assign)
            and [ast.unparse(t) for t in stmt.targets] == [name]
            and ast.unparse(stmt.value) == value
            for stmt in node.body
        )
    ]


def _read_into(parent):
    """The name of ``alias = <node>``, ``parent`` being the node's parent."""
    if (
        isinstance(parent, ast.Assign)
        and len(parent.targets) == 1
        and isinstance(parent.targets[0], ast.Name)
    ):
        return parent.targets[0].id
    return None


def _dotted(target):
    return ".".join((target[0], *target[1]))


def _is_shared_body_template(module, qual, node, holder):
    """Whether ``node``, a ``getattr`` on a shim, is its shared body's template."""
    if (module.rel, qual) not in SHARED_BODIES:
        return False
    shim, kernel, parameter = SHARED_BODIES[(module.rel, qual)]
    function = module.functions[qual]
    arguments = function.args
    parent = module.parents[node]
    alias = _read_into(parent)
    value = f"resolve(kernels, {kernel!r}, {parameter})"
    return (
        _dotted(holder) == shim
        and [ast.unparse(a) for a in node.args[1:]] == [parameter]
        and not node.keywords
        and parameter
        in [
            a.arg for a in arguments.posonlyargs + arguments.args + arguments.kwonlyargs
        ]
        and not any(
            isinstance(n, ast.Name)
            and n.id == parameter
            and isinstance(n.ctx, ast.Store)
            for n in ast.walk(function)
        )
        and alias is not None
        and any(
            block.lineno > parent.lineno
            for block in _template_blocks(function, alias, value)
        )
    )


def _shared_body_findings(tree, entries, references):
    """A ``getattr`` of an entry only in a shared body's template, whose calls
    name entries of its kernel."""
    findings = []
    holders = {shim for shim, _ in ENTRIES} | {module for module, _ in entries}
    read = set()
    for module in tree.modules.values():
        if module.rel.startswith("_kernels/"):
            continue
        for node in ast.walk(module.tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and node.args
            ):
                continue
            qual = module.enclosing(node)
            holder = tree.resolve(module, qual, node.args[0])
            if holder is None or _dotted(holder) not in holders:
                continue
            read.add((module.rel, qual))
            if not _is_shared_body_template(module, qual, node, holder):
                findings.append(
                    f"{module.rel}:{node.lineno} {qual or '<module>'}: "
                    f"{ast.unparse(node)} is not called through a call site template"
                )
    findings += [
        f"{rel}::{qual}: reads no entry by getattr"
        for rel, qual in SHARED_BODIES
        if (rel, qual) not in read
    ]
    bodies = {
        (tree.modules[rel].name, tuple(qual.split("."))): (rel, qual)
        for rel, qual in SHARED_BODIES
    }
    for module, qual, node, target in references:
        key = bodies.get(target)
        if key is None:
            continue
        shim, kernel, parameter = SHARED_BODIES[key]
        body = tree.modules[key[0]].functions[key[1]]
        parent = module.parents[node]
        where = f"{module.rel}:{node.lineno} {qual or '<module>'} -> {key[1]}"
        if not (isinstance(parent, ast.Call) and parent.func is node):
            findings.append(f"{where}: handed on, so its entry is not known")
            continue
        given = dict(zip(_parameters(body), parent.args, strict=False))
        given.update({k.arg: k.value for k in parent.keywords if k.arg is not None})
        value = given.get(parameter)
        names = {e for (s, e), k in ENTRIES.items() if (s, k) == (shim, kernel)}
        if not (isinstance(value, ast.Constant) and value.value in names):
            shown = f"no {parameter}" if value is None else ast.unparse(value)
            findings.append(f"{where}: {shown} is not an entry of {kernel}")
    return findings


def check_entry_calls(tree):
    findings = []
    entries = _entry_targets(tree)
    references = list(tree.references())
    for module, qual, node, target in references:
        if target not in entries or module.rel.startswith("_kernels/"):
            continue
        kernel, entry = entries[target]
        where = f"{module.rel}:{node.lineno} {qual or '<module>'}: {ast.unparse(node)}"
        function = module.functions.get(qual)
        parent = module.parents[node]
        value = f"resolve(kernels, {kernel!r}, {entry!r})"
        alias = _read_into(parent)
        ok = False
        if function is not None and isinstance(node, ast.Name):
            # called or handed on by its import's name, after the block
            # that rebinds the name
            blocks = _template_blocks(function, node.id, value)
            ok = any(block.end_lineno < node.lineno for block in blocks)
        if function is not None and alias is not None and not ok:
            # `alias = <entry>` before the block that rebinds alias
            blocks = _template_blocks(function, alias, value)
            ok = any(block.lineno > parent.lineno for block in blocks)
        if not ok:
            findings.append(f"{where} is not called through a call site template")
    return findings + _shared_body_findings(tree, entries, references)


def _after_none_return(function, node):
    body = [s for s in function.body if not isinstance(s, ast.Expr)]
    first = body[0] if body else None
    return (
        isinstance(first, ast.If)
        and ast.unparse(first.test) == "kernels is None"
        and [ast.unparse(s) for s in first.body] == ["return"]
        and node.lineno > first.end_lineno
    )


def check_package_imports(tree):
    findings = []
    chain_files = {rel for rel, _ in CHAIN}
    for module in tree.modules.values():
        if module.rel.startswith("_kernels/"):
            continue
        for node in ast.walk(module.tree):
            if isinstance(node, ast.ImportFrom):
                names = [module._absolute(node) or ""]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif (
                isinstance(node, ast.Call)
                and ast.unparse(node.func)
                in ("import_module", "importlib.import_module")
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                names = [str(node.args[0].value)]
            else:
                continue
            if not any(
                n == "astroviper._kernels" or n.startswith("astroviper._kernels.")
                for n in names
            ):
                continue
            qual = module.enclosing(node)
            where = f"{module.rel}:{node.lineno} {qual or '<module>'}"
            if module.rel == COMMON and qual == "check_kernels":
                if not _after_none_return(module.functions[qual], node):
                    findings.append(f"{where}: before check_kernels's None return")
            elif module.rel not in chain_files and module.rel != COMMON:
                findings.append(f"{where}: imports astroviper._kernels")
            elif not module.inside(node, _is_kernels_not_none):
                findings.append(f"{where}: outside `if kernels is not None:`")
    return findings


CHECKS = {
    "signatures": check_signatures,
    "forwards": check_forwards,
    "configurations": check_configurations,
    "callers": check_callers,
    "registries": check_registries,
    "entry calls": check_entry_calls,
    "package imports": check_package_imports,
}


@pytest.fixture(scope="module")
def sources():
    return _sources()


@pytest.fixture(scope="module")
def parsed():
    return {}


@pytest.fixture(scope="module")
def tree(sources, parsed):
    return Tree(sources, parsed)


# ---------------------------------------------------------------------------
# The tree as it is


def test_every_chain_function_exists(tree):
    missing = [
        f"{rel}::{qual}"
        for rel, qual in CHAIN.keys() | CALL_THE_REFERENCE
        if rel not in tree.modules or qual not in tree.modules[rel].functions
    ]
    assert missing == []
    named = ROOTS | INTERFACE_METHODS | NO_DOCSTRING | set(UNUSED) | set(SHARED_BODIES)
    named |= set(DOCUMENTED_BY) | {key for _, key in DOCUMENTED_BY.values()}
    assert named - set(CHAIN) == set()


def test_the_kernel_entries_exist(tree):
    entries = _entry_targets(tree)
    assert len(entries) == len(ENTRIES)
    unbound = [
        f"{shim}.{entry}"
        for shim, entry in ENTRIES
        if shim not in tree.by_name or entry not in tree.by_name[shim].bindings
    ]
    assert unbound == []
    fft = tree.by_name[f"{_SHIMS}.normalization.fourier_transform"]
    assert {"ifft_uv_to_lm", "fft_lm_to_uv"} <= fft.functions.keys()
    listed = {(kernel, entry) for (_, entry), kernel in ENTRIES.items()}
    assert listed == _switched_entries(tree)


@pytest.mark.parametrize("name", list(CHECKS))
def test_the_plumbing(tree, name):
    assert CHECKS[name](tree) == []


def test_the_walk_sees_every_edge(tree):
    """The edges resolve by name, attribute, import alias, closure, class and
    registry; every CHAIN function but the entry points and the interface
    methods is reached from another, and no interface method is."""
    chain = _chain_targets(tree)
    edges = {
        ((module.rel, qual), chain[target])
        for module, qual, node, target in tree.references()
        if target in chain and (module.rel, qual) in CHAIN
        # A driver reads the signature of the public application for
        # the report. Only calls and forwarded functions form edges.
        if not (
            isinstance(parent := module.parents[node], ast.Call)
            and parent.func is not node
            and ast.unparse(parent.func).rpartition(".")[2] in INSPECTING
        )
    }
    cube = f"{IM}/image_cube_single_field.py", "image_cube_single_field"
    deconvolve = f"{IM}/model_update/deconvolve.py"
    for edge in [
        # by attribute through the package's re-export (pf.imaging....)
        ((f"{NT}/imaging/image_cube_single_field.py", "run_cube_imaging_task"), cube),
        ((f"{NT}/imaging/feather.py", "feather"), (f"{IM}/feather.py", "feather_core")),
        # handed to the graph (map), and to the report (make_report)
        (
            (f"{DA}/imaging/image_cube_single_field.py", "run_cube_imaging"),
            (f"{NT}/imaging/image_cube_single_field.py", "image_cube_single_field"),
        ),
        (
            (f"{DA}/simulation/simulate_processing_set.py", "simulate_processing_set"),
            (f"{DA}/simulation/simulate_processing_set_report.py", "simulate_processing_set_report"),
        ),
        # a closure, through its enclosing function's import
        (
            (f"{DA}/simulation/simulate_processing_set_report.py", "_add_point_spread_function.point_spread_function"),
            (f"{DA}/imaging/point_spread_function_cube_single_field.py", "point_spread_function_cube_single_field"),
        ),
        # an import alias (point_spread_function_node_task)
        (
            (f"{DA}/imaging/point_spread_function_cube_single_field.py", "point_spread_function_cube_single_field"),
            (f"{NT}/imaging/point_spread_function_cube_single_field.py", "point_spread_function_cube_single_field"),
        ),
        # dict nodes
        (
            (f"{NT}/imaging/image_continuum_single_field.py", "continuum_cycle_append_node"),
            (f"{NT}/imaging/image_continuum_single_field.py", "model_update_continuum_single_field"),
        ),
        # a module-level name
        ((deconvolve, "hogbom_clean"), (deconvolve, "_hogbom_clean")),
        # a static method by its class, and a function by the attribute of
        # the module a static method imports
        (
            (f"{IM}/residual_update/prepare_continuum_model.py", "prepare_model_uv_mvc_single_field"),
            (f"{GR}/anti_alias/gridder_anti_alias.py", "GridderAntiAlias.image_to_uv"),
        ),
        ((f"{DC}/aspclean/deconvolver_asp.py", "DeconvolverAsp.deconvolve"), (deconvolve, "asp_clean")),
        # a method read on a registry: called, and read into a name (grid_method)
        ((deconvolve, "deconvolve.update.clean"), (f"{DC}/aspclean/deconvolver_asp.py", "DeconvolverAsp.deconvolve")),
        (
            (f"{GR}/measurement_sets.py", "grid_measurement_sets"),
            (f"{GR}/direct_fourier_transform/gridder_direct_fourier_transform.py", "GridderDirectFourierTransform.grid_uv_sampling"),
        ),
        # a method read on a name bound to a read of a registry (imager)
        (
            (f"{IM}/residual_update_continuum_single_field.py", "residual_update_continuum_single_field"),
            (f"{IM}/imager_continuum_single_field.py", "ImagerContinuumSingleField.imaging_setup"),
        ),
        (
            (f"{IM}/residual_update_continuum_single_field.py", "residual_update_continuum_single_field"),
            (f"{IM}/imager_continuum_mvc_single_field.py", "ImagerContinuumMvcSingleField.imaging_setup"),
        ),
        (
            (f"{IM}/residual_update_continuum_single_field.py", "residual_update_continuum_single_field"),
            (f"{IM}/imager_continuum_single_field.py", "ImagerContinuumSingleField.residual_update"),
        ),
        (
            (f"{IM}/residual_update_continuum_single_field.py", "residual_update_continuum_single_field"),
            (f"{IM}/imager_continuum_mvc_single_field.py", "ImagerContinuumMvcSingleField.residual_update"),
        ),
        (
            (f"{IM}/residual_update_continuum_single_field.py", "residual_update_continuum_single_field"),
            (f"{IM}/imager_continuum_mvc_single_field.py", "ImagerContinuumMvcSingleField.prepare_combine"),
        ),
        (
            (f"{IM}/residual_update_continuum_wide_field.py", "residual_update_continuum_wide_field"),
            (f"{IM}/imager_continuum_mvc_wide_field.py", "ImagerContinuumMvcWideField.residual_update"),
        ),
        (
            (f"{NT}/imaging/image_continuum_single_field.py", "_prepare_continuum_image"),
            (f"{IM}/imager_continuum_single_field.py", "ImagerContinuumSingleField.combine"),
        ),
        (
            (f"{NT}/imaging/image_continuum_single_field.py", "model_update_continuum_single_field"),
            (f"{IM}/imager_continuum_base.py", "ImagerContinuum.model_update"),
        ),
        (
            (f"{NT}/imaging/image_continuum_single_field.py", "_prepare_post_update_continuum_model_state"),
            (f"{IM}/imager_continuum_single_field.py", "ImagerContinuumSingleField.prepare_model_uv"),
        ),
    ]:  # fmt: skip
        assert edge in edges
    reached = {callee for caller, callee in edges if caller != callee}
    assert set(CHAIN) - reached == ROOTS | INTERFACE_METHODS


# ---------------------------------------------------------------------------
# Mutants: each check finds what it is for

MUTANTS = {
    "a dropped forward": (
        "forwards",
        f"{IM}/model_update/model_update.py",
        "kernels=kernels,",
        "",
        "model_update_cube_single_field -> deconvolve: kernels is not passed on",
    ),
    "a forward of another value": (
        "forwards",
        f"{NT}/imaging/feather.py",
        'kernels=input_params.get("kernels"),',
        'kernels=input_params.get("kernel"),',
        "feather -> feather_core: kernels is not passed on",
    ),
    "a dict node handed no carrier": (
        "forwards",
        f"{NT}/imaging/image_continuum_single_field.py",
        "model_update_input_params = dict(input_params)",
        "model_update_input_params = {}",
        "continuum_cycle_append_node -> model_update_continuum_single_field: the "
        "dict it passes has no kernels",
    ),
    "a driver dict without kernels": (
        "forwards",
        f"{DA}/imaging/feather.py",
        '"kernels": kernels,',
        "",
        "feather -> feather: handed to map() without kernels",
    ),
    "a partial without kernels": (
        "forwards",
        f"{SIM}/simulate_processing_set.py",
        '        "kernels": kernels,\n    }\n',
        "    }\n",
        "simulate_processing_set -> sum_of_samples: handed to partial() "
        "without kernels",
    ),
    "the parameters file without kernels": (
        "forwards",
        f"{DA}/imaging/image_cube_single_field_delphi.py",
        "        kernels=kernels,\n    )\n    derived",
        "    )\n    derived",
        "arguments.update(...) does not record kernels",
    ),
    "a registry call without kernels": (
        "forwards",
        f"{IM}/model_update/deconvolve.py",
        "                mask_cube=mask_cube,\n"
        "                n_planes_at_once=n_planes_at_once,\n"
        "                kernels=kernels,\n",
        "                mask_cube=mask_cube,\n"
        "                n_planes_at_once=n_planes_at_once,\n",
        "deconvolve.update.clean -> DeconvolverHogbom.deconvolve: kernels is not passed on",
    ),
    "a registry read into a name, its method called without kernels": (
        "forwards",
        f"{IM}/residual_update_continuum_single_field.py",
        "            gridder=gridder,\n            kernels=kernels,\n        )\n\n"
        '        timing["T_prep"]',
        '            gridder=gridder,\n        )\n\n        timing["T_prep"]',
        "residual_update_continuum_single_field -> "
        "ImagerContinuumSingleField.imaging_setup: kernels is not passed on",
    ),
    "a registry method read into a name, called without kernels": (
        "forwards",
        f"{GR}/measurement_sets.py",
        "                kernels=kernels,\n            )\n            if factor is not None:",
        "            )\n            if factor is not None:",
        "grid_measurement_sets -> GridderAntiAlias.grid: kernels is not passed on",
    ),
    "a registry method read into a name, handed on": (
        "forwards",
        f"{GR}/measurement_sets.py",
        "grid_method(\n                ms_xdt,",
        "run(\n                grid_method,\n                ms_xdt,",
        "grid_measurement_sets -> GridderAntiAlias.grid: grid_method is not only "
        "called",
    ),
    "a configuration without kernels": (
        "configurations",
        f"{NT}/imaging/image_continuum_single_field.py",
        '        "kernels": input_params.get("kernels"),\n',
        "",
        "_resolve_continuum_append_configuration: returns no kernels",
    ),
    "a new caller": (
        "callers",
        f"{IM}/model_update/model_update.py",
        "@shares_param_docs\ndef model_update_cube_single_field(",
        "def another_caller(img_xds):\n"
        "    from astroviper.processing_functions.imaging.model_update.deconvolve import (\n"
        "        deconvolve as d,\n"
        "    )\n\n"
        "    return d(img_xds)\n\n\n"
        "@shares_param_docs\ndef model_update_cube_single_field(",
        "another_caller uses deconvolve",
    ),
    "a caller by attribute": (
        "callers",
        f"{IM}/model_update/model_update.py",
        "@shares_param_docs\ndef model_update_cube_single_field(",
        "def another_caller(img_xds):\n"
        "    import astroviper.processing_functions as pf\n\n"
        "    return pf.imaging.image_cube_single_field(img_xds)\n\n\n"
        "@shares_param_docs\ndef model_update_cube_single_field(",
        "another_caller uses image_cube_single_field",
    ),
    "a caller through a registry": (
        "callers",
        f"{IM}/model_update/model_update.py",
        "@shares_param_docs\ndef model_update_cube_single_field(",
        "def another_caller(residual, psf, model):\n"
        "    from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (\n"
        "        DECONVOLVERS,\n"
        "    )\n\n"
        '    return DECONVOLVERS["asp"].deconvolve(residual, psf, model)\n\n\n'
        "@shares_param_docs\ndef model_update_cube_single_field(",
        "another_caller uses DeconvolverAsp.deconvolve",
    ),
    "an interface method not implemented": (
        "registries",
        f"{DC}/aspclean/deconvolver_asp.py",
        "    def deconvolve(\n",
        "    def deconvolve_asp(\n",
        "DECONVOLVERS holds DeconvolverAsp, which does not implement deconvolve",
    ),
    "a direct entry call": (
        "entry calls",
        f"{IM}/model_update/deconvolve.py",
        "    return clean_cube(\n",
        "    return aspclean.clean_cube(\n",
        "aspclean.clean_cube is not called through a call site template",
    ),
    "an alias without the template": (
        "entry calls",
        f"{IM}/feather.py",
        'lm_to_uv = resolve(kernels, "fft", "fft_lm_to_uv")',
        "pass",
        "fft_lm_to_uv is not called through a call site template",
    ),
    "an entry called before its template": (
        "entry calls",
        f"{IM}/imaging_setup/imaging_weighting/grid_imaging_weights.py",
        "    if kernels is not None:\n"
        "        from astroviper._kernels import resolve\n\n"
        '        grid_imaging_weights_cpp = resolve(kernels, "weights", '
        '"grid_imaging_weights")\n',
        "    grid_imaging_weights_cpp(grid, sum_weight)\n"
        "    if kernels is not None:\n"
        "        from astroviper._kernels import resolve\n\n"
        '        grid_imaging_weights_cpp = resolve(kernels, "weights", '
        '"grid_imaging_weights")\n',
        "grid_imaging_weights: grid_imaging_weights_cpp is not called through a "
        "call site template",
    ),
    "an entry handed on without the template": (
        "entry calls",
        f"{GR}/anti_alias/gridder_anti_alias.py",
        '            anti_alias_grid = resolve(kernels, "grid", "anti_alias_grid")\n',
        "            pass\n",
        "GridderAntiAlias.grid: anti_alias_grid is not called through a call site "
        "template",
    ),
    "a shared body without its template": (
        "entry calls",
        f"{IM}/model_update/deconvolve.py",
        '        clean_cube = resolve(kernels, "hogbom", entry)\n',
        '        clean_cube = resolve(kernels, "hogbom", "clean_cube")\n',
        "getattr(hogbom, entry) is not called through a call site template",
    ),
    "a shared body called with another name": (
        "entry calls",
        f"{IM}/model_update/deconvolve.py",
        '        "clean_cube_many_threads",\n',
        '        "clean_cube_many_thread",\n',
        "hogbom_clean_many_threads -> _hogbom_clean: 'clean_cube_many_thread' is "
        "not an entry of hogbom",
    ),
    "a getattr of an entry outside a shared body": (
        "entry calls",
        f"{IM}/model_update/model_update.py",
        "@shares_param_docs\ndef model_update_cube_single_field(",
        "def another_caller():\n"
        "    from astroviper.processing_functions.imaging.model_update.deconvolvers import (\n"
        "        hogbom,\n"
        "    )\n\n"
        '    return getattr(hogbom, "clean_cube")\n\n\n'
        "@shares_param_docs\ndef model_update_cube_single_field(",
        "getattr(hogbom, 'clean_cube') is not called through a call site template",
    ),
    "a missing parameter": (
        "signatures",
        f"{IM}/residual_update_continuum_single_field.py",
        "    kernels: str | dict | None = None,\n    input_checked: bool = False,\n",
        "    input_checked: bool = False,\n",
        "no keyword-only kernels",
    ),
    "an implementation that names no interface method": (
        "signatures",
        f"{GR}/anti_alias/gridder_anti_alias.py",
        '""":meth:`Gridder.grid` with the C++ ``anti_alias_grid``.',
        '"""Grid with the C++ ``anti_alias_grid``.',
        "GridderAntiAlias.grid: kernels entry None",
    ),
    "an unused parameter read": (
        "signatures",
        f"{DC}/mtmfs/deconvolver_mtmfs.py",
        "            input_checked=input_checked,\n        )",
        "            input_checked=input_checked,\n            kernels=kernels,\n        )",
        "DeconvolverMtmfs.deconvolve: reads kernels, documented as not used",
    ),
    "an import on the default path": (
        "package imports",
        f"{IM}/feather.py",
        "    lm_to_uv = fft_lm_to_uv\n",
        "    import astroviper._kernels\n\n    lm_to_uv = fft_lm_to_uv\n",
        "outside `if kernels is not None:`",
    ),
}


@pytest.mark.parametrize("name", list(MUTANTS))
def test_a_mutant_is_found(sources, parsed, name):
    check, rel, old, new, message = MUTANTS[name]
    assert sources[rel].count(old) >= 1, (rel, old)
    mutant = dict(sources, **{rel: sources[rel].replace(old, new, 1)})
    findings = CHECKS[check](Tree(mutant, parsed))
    assert any(message in finding for finding in findings), findings
