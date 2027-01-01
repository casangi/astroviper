"""Central parameter-documentation sync: marker + codegen engine.

A parameter such as ``image_params`` is spelled out in every layer of the
imaging stack (the distributed-graph driver, the node task, and the science
processing functions).  To keep those NumPy-style ``Parameters`` descriptions
identical without editing each docstring by hand, the canonical description of
each shared parameter lives in the registry of its subdomain
(``IMAGING_PARAM_DOCS``, ``IMAGE_ANALYSIS_PARAM_DOCS``,
``SIMULATION_PARAM_DOCS`` and ``VISIBILITY_MANIPULATION_PARAM_DOCS`` in
``processing_functions/<subdomain>/_param_docs.py``, merged by
:func:`_load_registry`); a ``"<function name>.<parameter name>"`` key gives the
functions of that name their own description, and a
``"<class name>.<method name>.<parameter name>"`` key the method of that class
(it takes precedence over the method's name alone). The :func:`sync_param_docs`
codegen rewrites the matching ``Parameters`` entries in the source files of
every function marked with :func:`shares_param_docs`.

Workflow
--------
1. Edit a description in the registry.
2. Run ``python -m astroviper.utils.param_docs sync`` to rewrite the source
   docstrings (``python -m astroviper.utils.param_docs check`` verifies that
   they are in sync, e.g. in CI).

This module is intentionally dependency-light at import time; ``libcst`` is
imported lazily inside the engine so that decorating a function with
:func:`shares_param_docs` never drags that tool into the runtime import path.
"""


def shares_param_docs(func):
    """Mark ``func`` as participating in central parameter-doc syncing.

    Pure marker -- it returns ``func`` unchanged (no runtime behaviour) and sets
    ``func.__shares_param_docs__ = True``.  The :func:`sync_param_docs` codegen
    discovers decorated functions by this decorator name in the source and
    rewrites the ``Parameters`` entries whose names appear in the central
    registry, leaving every other parameter (and the Summary / Returns / Notes
    sections) untouched.

    Parameters
    ----------
    func : callable
        The function whose shared parameter descriptions should be kept in sync.

    Returns
    -------
    callable
        ``func``, unchanged.
    """
    try:
        func.__shares_param_docs__ = True
    except (AttributeError, TypeError):
        pass
    return func


# --------------------------------------------------------------------------- #
# Codegen engine (lazy heavy imports).
# --------------------------------------------------------------------------- #
def _load_registry():
    """Return the merged shared-parameter registry ``{param_name: description}``.

    Each subdomain keeps its own registry module
    (``processing_functions/<subdomain>/_param_docs.py``); they are merged
    here, with duplicate parameter names across subdomains disallowed so a
    description always has exactly one source of truth.  The registry modules
    are pure data, so they are loaded directly from their file paths rather
    than imported through the package.  That lets the codegen run as a
    standalone script (``python src/astroviper/utils/param_docs.py check``)
    with only ``libcst`` installed -- no need to build the C++ extensions or
    import ``astroviper``.
    """
    import importlib.util
    import pathlib

    processing_functions = pathlib.Path(__file__).resolve().parents[1] / (
        "processing_functions"
    )
    registries = [
        ("imaging", "IMAGING_PARAM_DOCS"),
        ("image_analysis", "IMAGE_ANALYSIS_PARAM_DOCS"),
        ("simulation", "SIMULATION_PARAM_DOCS"),
        ("visibility_manipulation", "VISIBILITY_MANIPULATION_PARAM_DOCS"),
    ]
    merged = {}
    for subdomain, attr in registries:
        reg_path = processing_functions / subdomain / "_param_docs.py"
        spec = importlib.util.spec_from_file_location(
            f"_astroviper_{subdomain}_param_docs", reg_path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        registry = getattr(module, attr)
        duplicates = merged.keys() & registry.keys()
        assert not duplicates, (
            "Shared parameter name(s) defined in more than one _param_docs.py "
            f"registry: {sorted(duplicates)}"
        )
        merged.update(registry)
    return merged


def _target_files():
    """Return the absolute paths of the source files the codegen scans."""
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]  # src/astroviper
    rel = [
        "node_tasks/load_data.py",
        "utils/io/chunk_io/zarr_chunks.py",
        "processing_functions/imaging/utils/frequency_mapping.py",
        "distributed_applications/imaging/image_cube_single_field.py",
        "distributed_applications/imaging/image_cube_mosaic.py",
        "distributed_applications/imaging/feather.py",
        "distributed_applications/imaging/find_continuum/find_continuum.py",
        "distributed_applications/imaging/find_continuum_ultra.py",
        "distributed_applications/imaging/find_continuum_ultra_passes.py",
        "node_tasks/imaging/find_continuum_ultra.py",
        "processing_functions/imaging/find_continuum_ultra/settings.py",
        "processing_functions/imaging/find_continuum_ultra/cube_reductions.py",
        "distributed_applications/imaging/image_cube_single_field_delphi.py",
        "distributed_applications/imaging/point_spread_function_cube_single_field.py",
        "node_tasks/imaging/point_spread_function_cube_single_field.py",
        "distributed_applications/imaging/image_continuum_single_field.py",
        "distributed_applications/imaging/image_continuum_mosaic.py",
        "node_tasks/imaging/image_cube_single_field.py",
        "node_tasks/imaging/image_cube_mosaic.py",
        "node_tasks/imaging/image_continuum_single_field.py",
        "node_tasks/imaging/image_continuum_wide_field.py",
        "utils/io/measurement_set_v2_input.py",
        "processing_functions/image_analysis/common_beam.py",
        "processing_functions/image_analysis/primary_beam_annulus_statistics.py",
        "processing_functions/image_analysis/known_sky_comparison.py",
        "processing_functions/image_analysis/make_auto_mask.py",
        "processing_functions/imaging/image_cube_single_field.py",
        "processing_functions/imaging/image_cube_mosaic.py",
        "processing_functions/imaging/imaging_cycle.py",
        "processing_functions/imaging/residual_update_continuum_single_field.py",
        "processing_functions/imaging/residual_update_continuum_wide_field.py",
        "processing_functions/imaging/model_update_continuum_wide_field.py",
        "processing_functions/imaging/imaging_conclude_continuum_wide_field.py",
        "processing_functions/imaging/weight_statistics.py",
        "processing_functions/imaging/imaging_conclude/restore.py",
        "processing_functions/imaging/imaging_conclude/restore_taylor_sky.py",
        "processing_functions/imaging/imaging_setup/imaging_weighting/calculate_imaging_weights.py",
        "processing_functions/imaging/imager_cube_base.py",
        "processing_functions/imaging/imager_continuum_base.py",
        "processing_functions/imaging/imager_continuum_single_field.py",
        "processing_functions/imaging/imaging_setup/imaging_setup.py",
        "processing_functions/imaging/imaging_setup/fit_point_spread_function_continuum.py",
        "processing_functions/imaging/primary_beam/continuum_primary_beam.py",
        "processing_functions/imaging/primary_beam/make_primary_beam.py",
        "processing_functions/imaging/primary_beam/primary_beam_taylor.py",
        "processing_functions/imaging/imager_continuum_mvc_single_field.py",
        "processing_functions/imaging/residual_update/residual_update.py",
        "processing_functions/imaging/residual_update/calculate_residual_visibilities.py",
        "processing_functions/imaging/residual_update/make_visibility_grid.py",
        "processing_functions/imaging/residual_update/prepare_continuum_model.py",
        "processing_functions/imaging/model_update/model_update.py",
        "processing_functions/imaging/model_update/deconvolve.py",
        "processing_functions/imaging/model_update/continuum_clean_mask.py",
        "processing_functions/imaging/model_update/deconvolvers/mtmfs/mtmfs_clean.py",
        "processing_functions/imaging/config_check/check_config.py",
        "processing_functions/imaging/config_check/param_check_residual_update.py",
        "processing_functions/imaging/config_check/param_check_model_update.py",
        "processing_functions/imaging/config_check/param_check_driver_workflow.py",
        "processing_functions/imaging/config_check/spatial_hessian.py",
        "processing_functions/imaging/imaging_setup/make_point_spread_function.py",
        "processing_functions/imaging/normalization/weight_matrix.py",
        "processing_functions/imaging/gridding_convolution_functions/aw_term.py",
        "processing_functions/imaging/residual_update/make_undeconvolved_image.py",
        "processing_functions/imaging/gridders/anti_alias/degrid_visibility_grid.py",
        "processing_functions/imaging/gridders/gridder_base.py",
        "processing_functions/imaging/gridders/direct_fourier_transform/direct_fourier_transform.py",
        "processing_functions/imaging/model_update/cycle_acceleration.py",
        "processing_functions/imaging/utils/imaging_parameter_heuristics.py",
        "distributed_applications/image_analysis/moments.py",
        "node_tasks/image_analysis/moments.py",
        "processing_functions/image_analysis/moments.py",
        "node_tasks/image_analysis/image_statistics.py",
        "distributed_applications/simulation/simulate_processing_set.py",
        "node_tasks/simulation/simulate_processing_set.py",
        "processing_functions/simulation/simulate_processing_set.py",
        "processing_functions/coordinates/observation_geometry.py",
        "distributed_applications/visibility_manipulation/uv_continuum_subtraction.py",
        "node_tasks/visibility_manipulation/uv_continuum_subtraction.py",
        "processing_functions/visibility_manipulation/uv_continuum_subtraction.py",
    ]
    return [root / r for r in rel]


# The applications and the node task of a mosaic have the parameters of those of one field.
# Their texts come from the docstring in the second file, which is synced first. A key
# "image_cube_mosaic.<parameter name>" of a registry gives a mosaic its own text.
_TEXTS_FROM = {
    "distributed_applications/imaging/image_cube_mosaic.py": (
        "distributed_applications/imaging/image_cube_single_field.py"
    ),
    "distributed_applications/imaging/image_continuum_mosaic.py": (
        "distributed_applications/imaging/image_continuum_single_field.py"
    ),
    "node_tasks/imaging/image_cube_mosaic.py": (
        "node_tasks/imaging/image_cube_single_field.py"
    ),
}


def _parameter_texts(path):
    """The descriptions of the parameters of the function with the name of the file, by
    name, as they stand in its docstring."""
    import ast
    import inspect
    import re
    import textwrap

    source = path.read_text()
    (function,) = (
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == path.stem
    )
    # The text between the quotes, not its value: the escape sequences stay as they are
    # written, because the descriptions go into another docstring.
    docstring = ast.get_source_segment(source, function.body[0].value)[3:-3]
    docstring = inspect.cleandoc(docstring)
    section = docstring.split("Parameters\n----------\n")[1]
    # Up to the next title with a line below it.
    section = re.split(r"\n\n\S.*\n-{3,}\n", section)[0]
    # What stands before the first name, and then in turn a name and its description.
    _, *entries = re.split(r"^(\w+) *:.*\n", section, flags=re.MULTILINE)
    return {
        name: textwrap.dedent(description).strip("\n")
        for name, description in zip(entries[::2], entries[1::2], strict=True)
    }


def _rewrite_docstring(docstring, registry):
    """Return ``docstring`` with registry-known ``Parameters`` descriptions replaced.

    Only the *description* of each parameter present in the registry is changed;
    the ``name : type`` line and every other docstring section are preserved.
    Returns ``None`` if nothing changed.
    """
    import re

    lines = docstring.split("\n")

    # Locate the "Parameters" / "----------" section header.
    p_idx = None
    for i in range(len(lines) - 1):
        if lines[i].strip() == "Parameters" and set(lines[i + 1].strip()) == {"-"}:
            p_idx = i
            break
    if p_idx is None:
        return None

    header_indent = len(lines[p_idx]) - len(lines[p_idx].lstrip())
    body_indent = header_indent + 4  # numpydoc: descriptions indented 4 from name

    # Find the end of the Parameters section (next same-indent section header,
    # or end of docstring).
    end = len(lines)
    for i in range(p_idx + 2, len(lines) - 1):
        cur_indent = len(lines[i]) - len(lines[i].lstrip())
        if (
            lines[i].strip()
            and cur_indent == header_indent
            and set(lines[i + 1].strip()) == {"-"}
            and len(lines[i + 1].strip()) >= len(lines[i].strip())
        ):
            end = i
            break

    name_re = re.compile(r"^(\s*)([*\w]+)\s*:")
    out = list(lines[: p_idx + 2])
    i = p_idx + 2
    changed = False
    while i < end:
        line = lines[i]
        m = name_re.match(line)
        cur_indent = len(line) - len(line.lstrip())
        if m and cur_indent == header_indent:
            pname = m.group(2)
            out.append(line)  # keep the "name : type" line
            # Consume the existing description block (more-indented lines until
            # the next name line at header_indent or section end).
            j = i + 1
            while j < end:
                nxt = lines[j]
                nxt_indent = len(nxt) - len(nxt.lstrip())
                nm = name_re.match(nxt)
                if nxt.strip() and nm and nxt_indent == header_indent:
                    break
                j += 1
            if pname in registry:
                desc = registry[pname].rstrip("\n")
                for dl in desc.split("\n"):
                    out.append((" " * body_indent + dl).rstrip() if dl else "")
                # Preserve a trailing blank line from the consumed block (e.g.
                # the separator before the next section when this parameter is
                # the last one in the Parameters section).
                if j > i + 1 and not lines[j - 1].strip():
                    out.append("")
                changed = True
            else:
                out.extend(lines[i + 1 : j])
            i = j
        else:
            out.append(line)
            i += 1

    out.extend(lines[end:])
    if not changed:
        return None
    new_doc = "\n".join(out)
    return new_doc if new_doc != docstring else None


def sync_param_docs(check=False):
    """Sync (or check) shared parameter descriptions across the subdomains.

    Parameters
    ----------
    check : bool, optional
        If ``True``, do not write any file; instead return the list of files that
        are *out of sync* with the registry (empty when everything matches).  If
        ``False`` (default), rewrite the source files in place and return the list
        of files that were changed.

    Returns
    -------
    list of str
        Paths of files changed (``check=False``) or out of sync (``check=True``).
    """
    import pathlib

    import libcst as cst

    registry = _load_registry()
    root = pathlib.Path(__file__).resolve().parents[1]  # src/astroviper
    affected = []

    def _has_marker(node):
        for dec in node.decorators:
            d = dec.decorator
            name = None
            if isinstance(d, cst.Name):
                name = d.value
            elif isinstance(d, cst.Attribute):
                name = d.attr.value
            elif isinstance(d, cst.Call):
                f = d.func
                if isinstance(f, cst.Name):
                    name = f.value
                elif isinstance(f, cst.Attribute):
                    name = f.attr.value
            if name == "shares_param_docs":
                return True
        return False

    class _DocTransformer(cst.CSTTransformer):
        def __init__(self, path):
            self.changed = False
            self.classes = []
            self.path = path

        def visit_ClassDef(self, node):
            self.classes.append(node.name.value)

        def leave_ClassDef(self, original_node, updated_node):
            self.classes.pop()
            return updated_node

        def _maybe_rewrite(self, node):
            # Only rewrite functions explicitly marked with @shares_param_docs.
            if not _has_marker(node):
                return node
            body = node.body.body
            if not body or not isinstance(body[0], cst.SimpleStatementLine):
                return node
            stmt = body[0].body[0]
            if not isinstance(stmt, cst.Expr) or not isinstance(
                stmt.value, cst.SimpleString
            ):
                return node
            raw = stmt.value
            try:
                current = raw.raw_value  # source content (escapes preserved)
            except Exception:
                return node
            if not isinstance(current, str):
                return node
            # A "<function name>.<parameter name>" key gives the functions of
            # that name their own description of the parameter, and a
            # "<class name>.<method name>.<parameter name>" key the method of
            # that class.
            function_registry = dict(registry)
            source = _TEXTS_FROM.get(self.path.relative_to(root).as_posix())
            if source is not None and node.name.value == self.path.stem:
                function_registry = {**registry, **_parameter_texts(root / source)}
            prefixes = [node.name.value + "."]
            if self.classes:
                prefixes.append(f"{self.classes[-1]}.{node.name.value}.")
            for function_prefix in prefixes:
                for key, description in registry.items():
                    if key.startswith(function_prefix):
                        function_registry[key[len(function_prefix) :]] = description
            new_doc = _rewrite_docstring(current, function_registry)
            if new_doc is None:
                return node
            self.changed = True
            prefix = raw.prefix
            quote = raw.quote
            new_value = f"{prefix}{quote}{new_doc}{quote}"
            new_raw = raw.with_changes(value=new_value)
            new_stmt = stmt.with_changes(value=new_raw)
            new_simple = body[0].with_changes(body=[new_stmt])
            new_body = node.body.with_changes(body=[new_simple, *body[1:]])
            return node.with_changes(body=new_body)

        def leave_FunctionDef(self, original_node, updated_node):
            return self._maybe_rewrite(updated_node)

    for path in _target_files():
        src = path.read_text()
        module = cst.parse_module(src)
        transformer = _DocTransformer(path)
        new_module = module.visit(transformer)
        if transformer.changed and new_module.code != src:
            affected.append(str(path))
            if not check:
                path.write_text(new_module.code)

    return affected


def _main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m astroviper.utils.param_docs",
        description="Sync shared parameter docstrings from the subdomains' registries.",
    )
    parser.add_argument(
        "command",
        choices=["sync", "check"],
        help="'sync' rewrites the source docstrings; 'check' verifies they match.",
    )
    args = parser.parse_args(argv)

    affected = sync_param_docs(check=(args.command == "check"))
    if args.command == "check":
        if affected:
            print("Out of sync (run `python -m astroviper.utils.param_docs sync`):")
            for f in affected:
                print("  " + f)
            return 1
        print("Parameter docs are in sync.")
        return 0
    if affected:
        print("Updated parameter docs in:")
        for f in affected:
            print("  " + f)
    else:
        print("Parameter docs already in sync.")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_main())
