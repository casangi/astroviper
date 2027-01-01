"""The layer rule of AGENTS.md, checked on the source without importing it.

Every import statement of src/astroviper counts: at module level and inside
functions, ``import x`` and ``from x import y``, relative ones resolved against
the importing module. A module of a layer imports from its own layer or a lower
one, in the order distributed_applications, node_tasks, processing_functions,
utils. The other top-level packages, calibration, data and _kernels, are not
layers: the order does not apply to imports from or into them.

The imagers are the entry to the stage packages of imaging
(processing_functions/imaging/AGENTS.md): node tasks and distributed applications import from them only the listed
operations that are no stage of an imager, and the public API exports from
them only the functions meant for direct calls, which keep their checks.
"""

import ast
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "src" / "astroviper"
LAYERS = ("distributed_applications", "node_tasks", "processing_functions", "utils")

#: The stage packages of the imaging stack, whose entry is an imager's method.
STAGE_PACKAGES = tuple(
    f"astroviper.processing_functions.imaging.{stage}"
    for stage in (
        "imaging_setup",
        "residual_update",
        "model_update",
        "imaging_conclude",
    )
)

#: Imports from a stage package by node tasks and distributed applications,
#: each an operation that is no stage of an imager: (importing file, module
#: imported from) -> the reason. The test fails when one is gone, so that this
#: list stays exact.
DIRECT_STAGE_IMPORTS = {
    (
        "distributed_applications/imaging/image_continuum_single_field.py",
        "astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.briggs_weighting",
    ): "the continuum's global imaging weights, formed by the application over all tasks",
    (
        "distributed_applications/imaging/image_continuum_single_field.py",
        "astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights",
    ): "the continuum's global imaging weights, formed by the application over all tasks",
    (
        "distributed_applications/imaging/task_memory.py",
        "astroviper.processing_functions.imaging.residual_update.degrid_sky_model",
    ): "the size of the degridder's tables, for the memory estimate of a task",
    (
        "distributed_applications/imaging/task_memory.py",
        "astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions",
    ): "the size of the PSFs of the regions, for the memory estimate of a task",
    (
        "distributed_applications/imaging/task_memory.py",
        "astroviper.processing_functions.imaging.imaging_setup.mosaic_beam",
    ): "the default size of the regions, for the memory estimate of a task",
    (
        "distributed_applications/imaging/task_memory.py",
        "astroviper.processing_functions.imaging.model_update.model_update_by_regions_bytes",
    ): "the memory of the deconvolver with the PSFs of the regions, for that of a task",
    (
        "distributed_applications/imaging/task_memory.py",
        "astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_bytes",
    ): "the memory of the deconvolver, for the memory estimate of a task",
    (
        "distributed_applications/imaging/task_memory.py",
        "astroviper.processing_functions.imaging.model_update.fit_point_sources_bytes",
    ): "the memory of the fit of the point sources, for the memory estimate of a task",
    (
        "node_tasks/imaging/image_continuum_single_field.py",
        "astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights",
    ): "the graph nodes of the continuum's global imaging weights",
    (
        "node_tasks/imaging/image_continuum_single_field.py",
        "astroviper.processing_functions.imaging.imaging_setup.fit_point_spread_function_continuum",
    ): "the beam fit of the reduced PSF, which the first append node runs",
    (
        "node_tasks/imaging/image_continuum_single_field.py",
        "astroviper.processing_functions.imaging.residual_update.make_residual_visibility_grid",
    ): "the residual of the reduced MFS grids, observed minus model",
    (
        "node_tasks/imaging/image_continuum_single_field.py",
        "astroviper.processing_functions.imaging.model_update.cycle_acceleration",
    ): "the continuum's cycle acceleration, which its append node runs between model updates",
    (
        "node_tasks/imaging/image_continuum_single_field.py",
        "astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry",
    ): "the constants that the deconvolver classes declare",
    (
        "distributed_applications/imaging/reports_generation/taylor_images.py",
        "astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry",
    ): "the residual that the restored image of a finished run holds, for its report",
    (
        "node_tasks/imaging/image_continuum_wide_field.py",
        "astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights",
    ): "the natural weights of a block of the data, which are not kept",
    (
        "node_tasks/imaging/image_continuum_wide_field.py",
        "astroviper.processing_functions.imaging.imaging_setup.wide_field_products",
    ): "the beams of the antennas for a block of the data",
    (
        "node_tasks/imaging/image_continuum_wide_field.py",
        "astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry",
    ): "the directions of the antennas in the image for a block of the data",
    (
        "node_tasks/imaging/image_continuum_wide_field.py",
        "astroviper.processing_functions.imaging.residual_update.taylor_sky_sums",
    ): "the empty sums to which the blocks of a map task are added",
    (
        "node_tasks/imaging/image_continuum_wide_field.py",
        "astroviper.processing_functions.imaging.residual_update.predict_taylor_sky",
    ): "the record of the degridder that the sum of two tasks keeps",
    (
        "node_tasks/imaging/image_continuum_wide_field.py",
        "astroviper.processing_functions.imaging.imaging_setup.fit_point_spread_function_continuum",
    ): "the beam fit of the PSF of all image channels, which the append node of the setup runs",
    (
        "node_tasks/imaging/image_continuum_wide_field.py",
        "astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions",
    ): "the regions, which that append node makes of the sums of all image channels",
    (
        "node_tasks/imaging/image_continuum_wide_field.py",
        "astroviper.processing_functions.imaging.imaging_setup.taylor_setup_sums",
    ): "the names of the sums that the record of a run can keep",
    (
        "node_tasks/imaging/image_continuum_wide_field.py",
        "astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions",
    ): "the graph nodes of the PSFs of the regions",
    (
        "distributed_applications/imaging/continuum_task_memory.py",
        "astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions",
    ): "the regions of an image and the size of their PSFs, for the memory of a run",
    (
        "distributed_applications/imaging/continuum_task_memory.py",
        "astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_bytes",
    ): "the memory of a deconvolver",
    (
        "distributed_applications/imaging/continuum_task_memory.py",
        "astroviper.processing_functions.imaging.model_update.model_update_by_regions_bytes",
    ): "the memory of a clean with a PSF for each region",
    (
        "distributed_applications/imaging/continuum_task_memory.py",
        "astroviper.processing_functions.imaging.residual_update.degrid_sky_model",
    ): "the memory of the degridder, for that of a residual update",
    (
        "distributed_applications/imaging/continuum_wide_field_cycles.py",
        "astroviper.processing_functions.imaging.residual_update.chi_squared",
    ): "the text of a warning of the last model update, for the record of the run",
    (
        "distributed_applications/imaging/reports_generation/image_cube_single_field_report.py",
        "astroviper.processing_functions.imaging.imaging_conclude.restore",
    ): "the report's convolution of its figures with the clean beam",
    (
        "distributed_applications/imaging/reports_generation/taylor_images.py",
        "astroviper.processing_functions.imaging.imaging_conclude.restore",
    ): "the model divided by the primary beam as the restore divides the image, for a report",
    (
        "distributed_applications/imaging/reports_generation/restored_noise.py",
        "astroviper.processing_functions.imaging.imaging_conclude.restore",
    ): "the residual at the restoring beam, as the restored image holds it, for a report",
    (
        "distributed_applications/imaging/reports_generation/compare_runs_report.py",
        "astroviper.processing_functions.imaging.imaging_conclude.primary_beam_correction",
    ): "the corrected image of a finished run that kept only the apparent one, for a report",
    (
        "distributed_applications/imaging/reports_generation/compare_runs_report.py",
        "astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north",
    ): "the axes to which Q and U refer in this correction",
    (
        "distributed_applications/imaging/reports_generation/compare_runs_report.py",
        "astroviper.processing_functions.imaging.imaging_conclude.add_point_sources",
    ): "the listed point sources in the restored image, which this correction takes out",
}

#: The functions of the stage packages that the public API exports, meant for
#: direct calls, which keep their configuration checks.
EXPORTED_STAGE_FUNCTIONS = {
    "accumulate_continuum_model",
    "correct_sky_by_primary_beam",
    "model_update_continuum_single_field",
    "prepare_model_uv_continuum_single_field",
    "restore_image",
}


def _in_stage_package(module):
    return any(
        module == package or module.startswith(f"{package}.")
        for package in STAGE_PACKAGES
    )


def _import_statements():
    """(file, line, module imported from, top-level package of astroviper reached).

    One entry for each top-level package of astroviper that an import statement
    reaches; ``file`` is relative to src/astroviper.
    """
    for path in sorted(SOURCE.rglob("*.py")):
        file = path.relative_to(SOURCE).as_posix()
        package = ["astroviper", *path.relative_to(SOURCE).parts[:-1]]
        tree = ast.parse(path.read_bytes(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                named = [(alias.name, alias.name) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = package[: len(package) - node.level + 1] if node.level else []
                module = ".".join([*base, *([node.module] if node.module else [])])
                named = [(module, f"{module}.{alias.name}") for alias in node.names]
            else:
                continue
            reached = {
                (module, name.split(".")[1])
                for module, name in named
                if name.startswith("astroviper.")
            }
            for module, target in sorted(reached):
                yield file, node.lineno, module, target


def test_imports_go_down_or_sideways():
    assert all((SOURCE / layer).is_dir() for layer in LAYERS), SOURCE
    upward = [
        f"{file}:{line} imports from {module} ({target})"
        for file, line, module, target in _import_statements()
        if file.split("/")[0] in LAYERS
        and target in LAYERS
        and LAYERS.index(target) < LAYERS.index(file.split("/")[0])
    ]
    assert not upward, "Imports from a higher layer:\n" + "\n".join(upward)


def test_node_tasks_and_applications_reach_the_stages_through_the_imagers():
    found = {
        (file, module)
        for file, _, module, _ in _import_statements()
        if file.split("/")[0] in ("node_tasks", "distributed_applications")
        and _in_stage_package(module)
    }
    new = sorted(found - set(DIRECT_STAGE_IMPORTS))
    assert not new, "Imports from a stage package outside an imager:\n" + "\n".join(
        f"{file} imports from {module}" for file, module in new
    )
    gone = sorted(set(DIRECT_STAGE_IMPORTS) - found)
    assert not gone, f"No longer in the tree: {gone}"


def test_the_public_api_exports_only_the_stage_functions_meant_for_direct_calls():
    init = SOURCE / "processing_functions" / "imaging" / "__init__.py"
    exported = {
        alias.asname or alias.name
        for node in ast.walk(ast.parse(init.read_bytes()))
        if isinstance(node, ast.ImportFrom)
        and node.module
        and _in_stage_package(node.module)
        for alias in node.names
    }
    assert exported == EXPORTED_STAGE_FUNCTIONS
