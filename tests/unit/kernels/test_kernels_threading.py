"""``kernels`` reaches every kernel call site: the plumbing, read statically.

An ``ast`` walk over ``src/astroviper`` (nothing is imported). ``CHAIN``
lists every function on the way from a distributed application to a kernel
call site (the table below). Names are resolved through the imports of each
function and module, and through the packages' re-exports, so a call by name,
by attribute (``pf.imaging.image_cube_single_field``) or by an import alias is
the same function. The tests check that:

- every keyword ``CHAIN`` function takes ``kernels`` keyword-only with default
  ``None`` and documents it (the synced registry text where the function
  shares the parameter docs, else the pointer entry);
- every call from a ``CHAIN`` function to a ``CHAIN`` function passes the
  selection on: ``kernels=kernels``, a dict holding it, or, from a dict node,
  ``kernels=input_params.get("kernels")`` (or ``config["kernels"]``);
- a ``CHAIN`` function handed to a graph (``map(node_task=...)``) or to the
  report goes with a dict, or a ``kernels`` argument, that carries the value;
- every function anywhere in ``src`` that calls or hands on a ``CHAIN``
  function is itself in ``CHAIN``, so a new caller cannot silently run the
  reference;
- every kernel entry outside ``astroviper._kernels`` is called through a call
  site template (no direct ``hogbom.clean_cube(``, ``ifft_uv_to_lm(``, ...);
- only the ``CHAIN`` files and ``config_check/_common.py`` import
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
    (
        f"{DA}/imaging/image_continuum_single_field.py",
        "image_continuum_single_field",
    ): KEYWORD,
    (
        f"{DA}/imaging/image_continuum_single_field.py",
        "compute_continuum_graph",
    ): _dict("cycle_input_params", "append_input_params"),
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
        f"{NT}/imaging/point_spread_function_cube_single_field.py",
        "point_spread_function_cube_single_field",
    ): KEYWORD,
    (f"{NT}/imaging/feather.py", "feather"): _dict("input_params"),
    (f"{NT}/simulation/simulate_processing_set.py", "simulate_processing_set"): KEYWORD,
    # processing functions and the call sites
    (f"{IM}/deconvolution.py", "deconvolve"): KEYWORD,
    (f"{IM}/deconvolution.py", "hogbom_clean"): KEYWORD,
    (f"{IM}/deconvolution.py", "hogbom_clean_many_threads"): KEYWORD,
    (f"{IM}/deconvolution.py", "asp_clean"): KEYWORD,
    (
        f"{IM}/direct_fourier_transform.py",
        "predict_dft_visibilities_single_field",
    ): KEYWORD,
    (
        f"{IM}/direct_fourier_transform.py",
        "make_dft_visibility_model_single_field",
    ): KEYWORD,
    (
        f"{IM}/direct_fourier_transform.py",
        "make_dft_visibility_model_continuum_single_field",
    ): KEYWORD,
    (f"{IM}/fft_normalize_anti_alias_gridder.py", "ifft_norm_img_xds"): KEYWORD,
    (f"{IM}/fft_normalize_anti_alias_gridder.py", "fft_norm_img_xds"): KEYWORD,
    (
        f"{IM}/fft_normalize_anti_alias_gridder.py",
        "fft_norm_continuum_img_xds",
    ): KEYWORD,
    (f"{IM}/fft_normalize_anti_alias_gridder.py", "_fft_norm_image_planes"): KEYWORD,
    (f"{IM}/feather.py", "feather_core"): KEYWORD,
    (f"{IM}/model_update.py", "model_update_cube_single_field"): KEYWORD,
    (f"{IM}/residual_update.py", "imaging_setup_single_field"): KEYWORD,
    (f"{IM}/residual_update.py", "residual_update_cube_single_field"): KEYWORD,
    (
        f"{IM}/make_point_spread_function.py",
        "make_point_spread_function_single_field",
    ): KEYWORD,
    (
        f"{IM}/make_point_spread_function.py",
        "make_subtraction_point_spread_function_single_field",
    ): KEYWORD,
    (
        f"{IM}/residual_cycle_continuum_single_field.py",
        "residual_cycle_continuum_single_field",
    ): KEYWORD,
    (f"{IM}/image_cube_single_field.py", "imaging_preparation_single_field"): KEYWORD,
    (f"{IM}/image_cube_single_field.py", "image_cube_single_field"): KEYWORD,
    (
        f"{IM}/image_continuum_single_field.py",
        "prepare_model_uv_continuum_single_field",
    ): KEYWORD,
    (
        f"{IM}/image_continuum_single_field.py",
        "prepare_model_uv_mvc_single_field",
    ): KEYWORD,
    (
        f"{IM}/image_continuum_single_field.py",
        "residual_update_continuum_single_field",
    ): KEYWORD,
    (
        f"{IM}/image_continuum_single_field.py",
        "model_update_mtmfs_single_field",
    ): KEYWORD,
    (f"{SIM}/sky_image_visibilities.py", "sky_image_visibilities"): KEYWORD,
    (f"{SIM}/simulate_processing_set.py", "_sky_image_visibilities"): KEYWORD,
    (f"{SIM}/simulate_processing_set.py", "simulate_processing_set"): KEYWORD,
    # the gridder (grid): the call-site functions and their callers
    (f"{IM}/add_visibility_grid.py", "add_visibility_grid_single_field"): KEYWORD,
    (
        f"{IM}/add_visibility_grid_continuum.py",
        "add_visibility_grid_continuum_single_field",
    ): KEYWORD,
    (
        f"{IM}/add_visibility_grid_continuum_mvc.py",
        "add_visibility_grid_mvc_single_field",
    ): KEYWORD,
    (f"{IM}/degrid_visibility_grid.py", "degrid_visibility_grid_single_field"): KEYWORD,
    (f"{IM}/get_visibility_grid.py", "get_visibility_grid_single_field"): KEYWORD,
    (
        f"{IM}/make_point_spread_function.py",
        "add_uv_sampling_grid_single_field",
    ): KEYWORD,
    (
        f"{IM}/make_point_spread_function_continuum_single_field.py",
        "add_uv_sampling_grid_continuum_single_field",
    ): KEYWORD,
    (
        f"{IM}/make_point_spread_function_continuum_single_field.py",
        "make_point_spread_function_mvc_single_field",
    ): KEYWORD,
    (
        f"{IM}/make_point_spread_function_continuum_single_field.py",
        "make_point_spread_function_continuum_single_field",
    ): KEYWORD,
    (
        f"{IM}/make_undeconvolved_image.py",
        "make_undeconvolved_image_single_field",
    ): KEYWORD,
    (
        f"{IM}/make_undeconvolved_image_continuum.py",
        "make_undeconvolved_image_continuum_single_field",
    ): KEYWORD,
    (
        f"{IM}/make_undeconvolved_image_continuum_mvc.py",
        "make_undeconvolved_image_mvc_single_field",
    ): KEYWORD,
    (
        f"{IM}/residual_cycle_continuum_single_field.py",
        "make_visibility_model_continuum_single_field",
    ): KEYWORD,
    (f"{IM}/residual_update.py", "make_visibility_model_single_field"): KEYWORD,
    (
        f"{IM}/imaging_setup_continuum_single_field.py",
        "imaging_setup_continuum_single_field",
    ): KEYWORD,
    (
        f"{IM}/image_continuum_single_field.py",
        "imaging_preparation_continuum_single_field",
    ): KEYWORD,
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
        f"{IM}/calculate_imaging_weights.py",
        "grid_imaging_weight_density_continuum",
    ): KEYWORD,
    (
        f"{IM}/calculate_imaging_weights.py",
        "degrid_imaging_weights_continuum",
    ): KEYWORD,
    (f"{IM}/calculate_imaging_weights.py", "calculate_imaging_weights"): KEYWORD,
    (
        f"{IM}/imaging_weighting/grid_imaging_weights.py",
        "grid_imaging_weights",
    ): KEYWORD,
    (
        f"{IM}/imaging_weighting/grid_imaging_weights.py",
        "degrid_imaging_weights",
    ): KEYWORD,
    # the DFT imager (dft_image): the call-site functions and their callers
    (f"{IM}/direct_fourier_transform.py", "add_dft_image_single_field"): KEYWORD,
    (
        f"{IM}/direct_fourier_transform.py",
        "add_dft_image_continuum_single_field",
    ): KEYWORD,
    (
        f"{IM}/direct_fourier_transform.py",
        "make_dft_undeconvolved_image_single_field",
    ): KEYWORD,
    (
        f"{IM}/direct_fourier_transform.py",
        "make_dft_point_spread_function_single_field",
    ): KEYWORD,
    (
        f"{IM}/direct_fourier_transform.py",
        "make_dft_undeconvolved_image_continuum_single_field",
    ): KEYWORD,
    (
        f"{IM}/direct_fourier_transform.py",
        "make_dft_point_spread_function_continuum_single_field",
    ): KEYWORD,
}

#: Keyword functions that have no docstring, so no entry to check.
NO_DOCSTRING = {
    (f"{DA}/simulation/simulate_processing_set_report.py", "_add_point_spread_function")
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

#: The kernel entries: (shim or module, entry) -> (kernel, entry name).
_SHIMS = "astroviper.processing_functions.imaging"
ENTRIES = {
    (f"{_SHIMS}.gridders.direct_fourier_transform_cpp", "dft_predict"): "dft",
    (f"{_SHIMS}.deconvolvers.hogbom", "clean_cube"): "hogbom",
    (f"{_SHIMS}.deconvolvers.hogbom", "clean_cube_many_threads"): "hogbom",
    (f"{_SHIMS}.deconvolvers.aspclean", "clean"): "asp",
    (f"{_SHIMS}.deconvolvers.aspclean", "clean_cube"): "asp",
    (f"{_SHIMS}.fft_normalize_anti_alias_gridder", "ifft_uv_to_lm"): "fft",
    (f"{_SHIMS}.fft_normalize_anti_alias_gridder", "fft_lm_to_uv"): "fft",
    (f"{_SHIMS}.gridders.anti_alias_grid_cpp", "anti_alias_grid"): "grid",
    (f"{_SHIMS}.gridders.anti_alias_grid_cpp", "anti_alias_grid_uv_sampling"): "grid",
    (f"{_SHIMS}.gridders.anti_alias_grid_cpp", "anti_alias_degrid"): "grid",
    (
        f"{_SHIMS}.imaging_weighting.grid_imaging_weights_cpp",
        "grid_imaging_weights",
    ): "weights",
    (
        f"{_SHIMS}.imaging_weighting.grid_imaging_weights_cpp",
        "degrid_imaging_weights",
    ): "weights",
    (f"{_SHIMS}.gridders.direct_fourier_transform_cpp", "dft_image"): "dft_image",
    (
        f"{_SHIMS}.gridders.direct_fourier_transform_cpp",
        "dft_image_uv_sampling",
    ): "dft_image",
}

#: The one module besides the CHAIN files that may import astroviper._kernels.
COMMON = f"{IM}/config_check/_common.py"

#: Calls that read a function without running it (delphi reads the drivers'
#: signatures).
INSPECTING = {"signature"}

#: The CHAIN functions that no CHAIN function calls or hands on: the entry
#: points (the cube and PSF drivers are also called by delphi and the report).
ROOTS = {
    (
        f"{DA}/imaging/image_continuum_single_field.py",
        "image_continuum_single_field",
    ),
    (
        f"{DA}/imaging/image_cube_single_field_delphi.py",
        "image_cube_single_field_delphi",
    ),
    (f"{DA}/imaging/feather.py", "feather"),
    (f"{DA}/simulation/simulate_processing_set.py", "simulate_processing_set"),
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
    """The parsed source of ``astroviper``, with name resolution."""

    def __init__(self, sources):
        self.modules = {rel: Module(rel, text) for rel, text in sources.items()}
        self.by_name = {m.name: m for m in self.modules.values()}
        self.scopes = {}
        for module in self.modules.values():
            for qual, function in module.functions.items():
                scope, assigned = {}, set()
                for node in _own_nodes(function):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        module._bind(node, scope)
                    elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                        assigned.add(node.id)
                    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        scope[node.name] = ("def", f"{qual}.{node.name}")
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
                self.scopes[(module.rel, qual)] = (scope, assigned - set(scope))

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
            scope, assigned = self.scopes.get((module.rel, ".".join(parts)), ({}, ()))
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

    def references(self):
        """Every outermost name or attribute chain: (module, qual, node, target)."""
        for module in self.modules.values():
            for node in ast.walk(module.tree):
                if not isinstance(node, (ast.Name, ast.Attribute)):
                    continue
                if not isinstance(node.ctx, ast.Load):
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
        entry = _docstring_entry(function)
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
        if isinstance(parent, ast.Call) and parent.func is node:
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
                if not _passes_carriers(parent, callee, callee_carriers, carriers):
                    findings.append(f"{where}: the dict it passes has no kernels")
            elif not _passes_selection(parent, kind, carriers):
                findings.append(f"{where}: kernels is not passed on")
            continue
        # A CHAIN function handed on as a value: the call that takes it must
        # also take the selection (map: its input_params; the report: kernels).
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
        elif callee_name == "make_report":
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
    chain = _chain_targets(tree)
    return [
        f"{module.rel}:{node.lineno} {qual or '<module>'} uses {chain[target][1]}"
        for module, qual, node, target in tree.references()
        if target in chain and (module.rel, qual) not in CHAIN
    ]


def _template_rebinds(function, name, kernel, entry):
    """Whether an ``if kernels is not None:`` block of ``function`` sets ``name`` to the entry."""
    for node in _own_nodes(function):
        if isinstance(node, ast.If) and _is_kernels_not_none(node.test):
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and [ast.unparse(t) for t in stmt.targets] == [name]
                    and ast.unparse(stmt.value)
                    == f"resolve(kernels, {kernel!r}, {entry!r})"
                ):
                    return True
    return False


def check_entry_calls(tree):
    findings = []
    entries = _entry_targets(tree)
    for module, qual, node, target in tree.references():
        if target not in entries or module.rel.startswith("_kernels/"):
            continue
        kernel, entry = entries[target]
        where = f"{module.rel}:{node.lineno} {qual or '<module>'}: {ast.unparse(node)}"
        function = module.functions.get(qual)
        parent = module.parents[node]
        if isinstance(parent, ast.Call) and parent.func is node:
            ok = (
                function is not None
                and isinstance(node, ast.Name)
                and _template_rebinds(function, node.id, kernel, entry)
            )
        else:  # `alias = <entry>` right before the block that resolves alias
            ok = (
                function is not None
                and isinstance(parent, ast.Assign)
                and len(parent.targets) == 1
                and isinstance(parent.targets[0], ast.Name)
                and _template_rebinds(function, parent.targets[0].id, kernel, entry)
            )
        if not ok:
            findings.append(f"{where} is not called through a call site template")
    return findings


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
    "entry calls": check_entry_calls,
    "package imports": check_package_imports,
}


@pytest.fixture(scope="module")
def sources():
    return _sources()


@pytest.fixture(scope="module")
def tree(sources):
    return Tree(sources)


# ---------------------------------------------------------------------------
# The tree as it is


def test_every_chain_function_exists(tree):
    missing = [
        f"{rel}::{qual}"
        for rel, qual in CHAIN
        if rel not in tree.modules or qual not in tree.modules[rel].functions
    ]
    assert missing == []


def test_the_kernel_entries_exist(tree):
    entries = _entry_targets(tree)
    assert len(entries) == len(ENTRIES)
    fft = tree.by_name[f"{_SHIMS}.fft_normalize_anti_alias_gridder"]
    assert {"ifft_uv_to_lm", "fft_lm_to_uv"} <= fft.functions.keys()


@pytest.mark.parametrize("name", list(CHECKS))
def test_the_plumbing(tree, name):
    assert CHECKS[name](tree) == []


def test_the_walk_sees_every_edge(tree):
    """The edges resolve by name, attribute, import alias and closure, and
    every CHAIN function but the entry points is reached from another."""
    chain = _chain_targets(tree)
    edges = {
        ((module.rel, qual), chain[target])
        for module, qual, node, target in tree.references()
        if target in chain and (module.rel, qual) in CHAIN
    }
    cube = f"{IM}/image_cube_single_field.py", "image_cube_single_field"
    for edge in [
        # by attribute through the package's re-export (pf.imaging....)
        ((f"{NT}/imaging/image_cube_single_field.py", "image_cube_single_field"), cube),
        ((f"{NT}/imaging/feather.py", "feather"), (f"{IM}/feather.py", "feather_core")),
        # handed to the graph (map), and to the report (make_report)
        (
            (f"{DA}/imaging/image_cube_single_field.py", "image_cube_single_field"),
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
        ((f"{IM}/deconvolution.py", "deconvolve"), (f"{IM}/deconvolution.py", "asp_clean")),
    ]:  # fmt: skip
        assert edge in edges
    reached = {callee for caller, callee in edges if caller != callee}
    assert set(CHAIN) - reached == ROOTS


# ---------------------------------------------------------------------------
# Mutants: each check finds what it is for

MUTANTS = {
    "a dropped forward": (
        "forwards",
        f"{IM}/model_update.py",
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
    "the parameters file without kernels": (
        "forwards",
        f"{DA}/imaging/image_cube_single_field_delphi.py",
        "        kernels=kernels,\n    )\n    derived",
        "    )\n    derived",
        "arguments.update(...) does not record kernels",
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
        f"{IM}/model_update.py",
        "def model_update_cube_single_field(",
        "def another_caller(img_xds):\n"
        "    from astroviper.processing_functions.imaging.deconvolution import (\n"
        "        deconvolve as d,\n"
        "    )\n\n"
        "    return d(img_xds)\n\n\n"
        "def model_update_cube_single_field(",
        "another_caller uses deconvolve",
    ),
    "a caller by attribute": (
        "callers",
        f"{IM}/model_update.py",
        "def model_update_cube_single_field(",
        "def another_caller(img_xds):\n"
        "    import astroviper.processing_functions as pf\n\n"
        "    return pf.imaging.image_cube_single_field(img_xds)\n\n\n"
        "def model_update_cube_single_field(",
        "another_caller uses image_cube_single_field",
    ),
    "a direct entry call": (
        "entry calls",
        f"{IM}/deconvolution.py",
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
    "a missing parameter": (
        "signatures",
        f"{IM}/residual_update.py",
        "    kernels: str | dict | None = None,\n    input_checked: bool = False,\n",
        "    input_checked: bool = False,\n",
        "no keyword-only kernels",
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
def test_a_mutant_is_found(sources, name):
    check, rel, old, new, message = MUTANTS[name]
    assert sources[rel].count(old) >= 1, (rel, old)
    mutant = dict(sources, **{rel: sources[rel].replace(old, new, 1)})
    findings = CHECKS[check](Tree(mutant))
    assert any(message in finding for finding in findings), findings
