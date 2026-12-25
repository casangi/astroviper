"""No AstroVIPER code imports CuPy unless a ``gpu`` kernel runs.

Third-party packages may import CuPy themselves (zarr does, at import, when it
is installed), after which an ``import cupy`` is served from ``sys.modules``
without reaching any finder. So every import route is watched: a meta-path
finder for first imports, and wrappers of ``builtins.__import__`` and
``importlib.import_module`` for every import, cached or not. Each records and
refuses an import of a ``cupy*`` package whose importing frame is AstroVIPER
code. A lookup by ``importlib.util.find_spec``, which locates a top-level
package without importing it (``_runtime.check_environment()``'s test that
CuPy is installed, which ``--check`` of a ``gpu`` selection runs), is not an
import: the finder lets it through (before zarr has imported CuPy, as in a
``--check`` of ``dft=gpu``, the first registered kernel, it reaches the
finder). A process given a ``kernels`` value (in its arguments) then checks it
(``python -m astroviper._kernels --check``), imports every shim and the
production modules that call them, and calls a Hogbom, the FFT, an Asp, the
gridder, the DFT, the imaging-weight, the DFT imager's, the visibility, the beam
gridder's and the w layers' entries through ``resolve`` with that value, as the call sites do. A positive
control, an AstroVIPER-path ``import cupy`` made after zarr's, must be caught.
``fourier_transform`` defines its own entries: it is imported with the shims, and
feather.py, which imports them by name, with the callers. The prewarm module
imports where ``click`` is missing too (only its Dask preload hook needs it).
"""

import importlib
import importlib.machinery
import importlib.util
import json
import platform
from pathlib import Path

import pytest

from astroviper._kernels import parse_kernels
from astroviper._kernels.gpu import _runtime, aspclean
from astroviper._kernels.gpu import dft_image as gpu_dft_image
from tests.unit.kernels.conftest import (
    ALL_REF,
    SELF_HOOKED,
    SHIMS,
    TINY_ASP,
    TINY_AW,
    TINY_DFT,
    TINY_DFT_IMAGE,
    TINY_FFT,
    TINY_GRID,
    TINY_HOGBOM,
    TINY_LAYERS,
    TINY_VIS,
    TINY_WEIGHTS,
)

#: The shims and the module that defines the FFT entries.
HOOKED = [shim for shim, _, _ in SHIMS.values()]
HOOKED += [name for name, _, _ in SELF_HOOKED.values()]
#: Production modules that import the shims (or their entries).
CALLERS = [
    "astroviper.processing_functions.imaging.model_update.deconvolve",
    "astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform",
    "astroviper.processing_functions.visibility_prediction.calculate_visibilities_cpp",
    "astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_image",
]
CALLERS += [caller for _, _, callers in SELF_HOOKED.values() for caller in callers]

BLOCKED = f"""
import builtins, importlib, importlib.abc, importlib.util, json, os, sys

KERNELS = json.loads(sys.argv[1])
PACKAGE =os.path.dirname(importlib.util.find_spec("astroviper").origin) + os.sep
IMPORT_MACHINERY = ("<frozen importlib", importlib.__file__)
blocked = []


def is_cupy(name, level=0):
    return level == 0 and name.partition(".")[0].startswith("cupy")


def check(name, frame):
    while frame and frame.f_code.co_filename.startswith(IMPORT_MACHINERY):
        frame = frame.f_back
    if frame and frame.f_code.co_filename.startswith(PACKAGE):
        blocked.append(f"{{name}} from {{frame.f_code.co_filename}}:{{frame.f_lineno}}")
        raise ModuleNotFoundError(f"{{name}} imported by AstroVIPER", name=name)


def is_lookup(frame):
    # importlib.util.find_spec("cupy") locates the package without importing it
    util = ("<frozen importlib.util>", importlib.util.__file__)
    while frame:
        code = frame.f_code
        if code.co_name == "find_spec" and code.co_filename in util:
            return True
        if not code.co_filename.startswith(IMPORT_MACHINERY):
            return False
        frame = frame.f_back
    return False


class BlockCupy(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if is_cupy(name) and not is_lookup(sys._getframe(1)):
            check(name, sys._getframe(1))
        return None


original_import, original_import_module = builtins.__import__, importlib.import_module


def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if is_cupy(name, level):
        check(name, sys._getframe(1))
    return original_import(name, globals, locals, fromlist, level)


def guarded_import_module(name, package=None):
    if is_cupy(name):
        check(name, sys._getframe(1))
    return original_import_module(name, package)


sys.meta_path.insert(0, BlockCupy())
builtins.__import__ = guarded_import
importlib.import_module = guarded_import_module

from astroviper._kernels.__main__ import main

text = KERNELS if isinstance(KERNELS, str) else json.dumps(KERNELS)
checked = main(["--check", text])  # 1 for a gpu selection without CuPy or its NVRTC
for module in {HOOKED!r} + {CALLERS!r}:
    importlib.import_module(module)
{TINY_HOGBOM}
{TINY_FFT}
{TINY_ASP}
{TINY_GRID}
{TINY_DFT}
{TINY_WEIGHTS}
{TINY_DFT_IMAGE}
{TINY_VIS}
{TINY_AW}
{TINY_LAYERS}
errors = {{}}
# vis=gpu runs calls in single precision, which the reference refuses.
dtype = "complex64" if "vis=gpu" in text else "complex128"
calls = (
    ("hogbom", tiny_hogbom),
    ("fft", tiny_fft),
    ("asp", tiny_asp),
    ("grid", tiny_grid),
    ("dft", tiny_dft),
    ("weights", tiny_weights),
    ("dft_image", tiny_dft_image),
    ("vis", lambda kernels: tiny_vis(kernels, dtype)),
    ("aw", tiny_aw),
    ("aw_image", tiny_aw_image),
    ("w_image", tiny_w_image),
)
for kernel, call in calls:
    try:
        call(KERNELS)
    except RuntimeError as e:  # a gpu call, without CuPy
        errors[kernel] = str(e)
found = list(blocked)

# Positive control, made a cached import: zarr has imported CuPy by now when it
# is installed, else this (non-AstroVIPER) frame does.
if "cupy" not in sys.modules and importlib.util.find_spec("cupy") is not None:
    import cupy
cached = "cupy" in sys.modules
control = compile("import cupy", PACKAGE + "_kernels/_control.py", "exec")
try:
    exec(control, {{}})
    caught = False
except ModuleNotFoundError:
    caught = True
print("RESULT", json.dumps({{"blocked": found, "cached": cached, "caught": caught, "errors": errors, "checked": checked}}))
"""


def _installed(relative):
    """Whether the extension module ``astroviper/<relative>`` is installed: its
    file, found without importing it (an import would import the reference
    shims at collection), in any of the package's search locations (an editable
    install's installed tree holds the compiled modules)."""
    spec = importlib.util.find_spec("astroviper")
    suffixes = importlib.machinery.EXTENSION_SUFFIXES
    return any(
        (Path(location) / (relative + suffix)).is_file()
        for location in spec.submodule_search_locations
        for suffix in suffixes
    )


FAST_DFT = pytest.param(
    "dft=fast",
    marks=pytest.mark.skipif(
        not _installed("_kernels/fast/dft/_dft_fast_ext"),
        reason="fast DFT module not built",
    ),
)
FAST_HOGBOM = pytest.param(
    "hogbom=fast",
    marks=pytest.mark.skipif(
        not _installed("_kernels/fast/hogbom/_hogbom_fast_ext"),
        reason="fast Hogbom module not built",
    ),
)
FAST_ASP = pytest.param(
    "asp=fast",
    marks=pytest.mark.skipif(
        not _installed("_kernels/fast/aspclean/_aspclean_fast_ext"),
        reason="fast Asp module not built",
    ),
)
FAST_GRID = pytest.param(
    "grid=fast",
    marks=pytest.mark.skipif(
        not _installed("_kernels/fast/grid/_grid_fast_ext"),
        reason="fast gridder module not built",
    ),
)
FAST_WEIGHTS = pytest.param(
    "weights=fast",
    marks=pytest.mark.skipif(
        not _installed("_kernels/fast/weights/_weights_fast_ext"),
        reason="fast imaging-weight module not built",
    ),
)
FAST_VIS = pytest.param(
    "vis=fast",
    marks=pytest.mark.skipif(
        not _installed("_kernels/fast/vis/_vis_fast_ext"),
        reason="fast visibility module not built",
    ),
)
FAST_AW = pytest.param(
    "aw=fast",
    marks=pytest.mark.skipif(
        not _installed("_kernels/fast/aw/_aw_fast_ext"),
        reason="fast module of the gridder with beams not built",
    ),
)

# A hogbom=gpu or fft=gpu call of 8 x 8 pixels, an asp=gpu call of 32 x 32
# pixels and a dft=gpu or dft_image=gpu call of 32 terms run on the CPU (below
# the floor), and so do a grid=gpu call of one visibility (below the
# stencil-update floor), a weights=gpu call of one sample (below the sample
# floor), a vis=gpu call of one source and one visibility and the calls of
# aw_image=gpu and w_image=gpu for 32 x 32 pixels.
# Without the fast build (macOS) an asp=gpu call raises ImportError (its host
# module, and asp=fast below the floor), a vis=gpu call ImportError (vis=fast), a
# dft_image=gpu call RuntimeError (the fast imager) and a weights=gpu call runs on
# the reference: their cases skip.
#: The module a kernel's GPU path needs, besides CuPy.
HOST_MODULES = {
    "asp": "_kernels/fast/aspclean/_aspclean_dev_ext",
    "weights": "_kernels/fast/weights/_weights_fast_ext",
    "dft_image": "_kernels/fast/dft_image/_dft_image_fast_ext",
    "vis": "_kernels/fast/vis/_vis_fast_ext",
}


def _gpu_selection(selection, kernels):
    """``selection`` as a case, skipped where a module of ``kernels`` is not
    built."""
    missing = [k for k in kernels if not _installed(HOST_MODULES[k])]
    reason = "not built: " + ", ".join(HOST_MODULES[k] for k in missing)
    return pytest.param(
        selection, marks=pytest.mark.skipif(bool(missing), reason=reason)
    )


GPU_HOGBOM = "hogbom=gpu"
GPU_FFT = "fft=gpu"
GPU_ASP = _gpu_selection("asp=gpu", ["asp"])
GPU_GRID = "grid=gpu"
GPU_DFT = "dft=gpu"
GPU_WEIGHTS = "weights=gpu"
GPU_DFT_IMAGE = _gpu_selection("dft_image=gpu", ["dft_image"])
GPU_VIS = _gpu_selection("vis=gpu", ["vis"])
GPU_LAYERS = "aw_image=gpu,w_image=gpu"
GPU_ALL = _gpu_selection("gpu", ["asp", "dft_image", "vis"])
#: Whether CuPy is installed (the control is then a cached import).
CUPY = importlib.util.find_spec("cupy") is not None
#: Whether the host is x86-64, the only one where weights=gpu runs calls on the GPU.
X86_64 = platform.machine().lower() in ("x86_64", "amd64")


def _gpu_check(kernels):
    """--check's status for a gpu selection: 1 without CuPy, or where CuPy
    would find no NVRTC or CUDA headers (or, for ``fft=gpu``, ``aw_image=gpu``
    and ``w_image=gpu``, no cuFFT; for ``asp=gpu``, where its host module is not
    built; for ``dft_image=gpu``, where the fast imager is not)."""
    selection = parse_kernels(kernels).selection
    try:
        _runtime.check_environment()
        if "gpu" in (selection[kernel] for kernel in ("fft", "aw_image", "w_image")):
            _runtime.check_cufft()
    except (RuntimeError, ValueError):
        return 1
    if selection["asp"] == "gpu" and not aspclean.available():
        return 1
    if selection["dft_image"] == "gpu" and not gpu_dft_image.available():
        return 1
    return 0


@pytest.mark.parametrize(
    "selection",
    [
        "ref",
        ALL_REF,
        FAST_DFT,
        FAST_HOGBOM,
        FAST_ASP,
        FAST_GRID,
        FAST_WEIGHTS,
        FAST_VIS,
        FAST_AW,
        GPU_HOGBOM,
        GPU_FFT,
        GPU_ASP,
        GPU_GRID,
        GPU_DFT,
        GPU_WEIGHTS,
        GPU_DFT_IMAGE,
        GPU_VIS,
        GPU_LAYERS,
        GPU_ALL,
    ],
)
def test_a_selecting_process_never_imports_cupy(run_python, selection):
    out = run_python("-c", BLOCKED, json.dumps(selection))
    result = json.loads(out.rpartition("RESULT ")[2])
    assert result["blocked"] == [] and result["errors"] == {}
    assert result["checked"] == (_gpu_check(selection) if "gpu" in selection else 0)
    assert result["caught"] is True, "the blocker missed an AstroVIPER import"
    if CUPY:
        assert result["cached"] is True, "the control was not a cached import"


@pytest.mark.parametrize(
    "kernel",
    [
        "hogbom", "fft", "asp", "grid", "dft", "weights", "dft_image", "vis",
        "aw_image", "w_image",
    ],
)  # fmt: skip
def test_a_gpu_call_imports_cupy_in_the_gpu_runtime_only(run_python, kernel):
    """The same process with its Hogbom, FFT, Asp, gridder, DFT, imaging-weight,
    DFT imager, visibility or w layers' calls on the GPU (a ``gpu_min_size`` of 0): the one
    AstroVIPER import of CuPy is the GPU runtime's, at that call, which then
    raises RuntimeError (here because the import is refused). An Asp call
    first looks CuPy up (``check_environment``): where CuPy is not installed
    it raises that RuntimeError without importing anything."""
    if kernel in HOST_MODULES and not _installed(HOST_MODULES[kernel]):
        pytest.skip(f"{kernel}=gpu's module {HOST_MODULES[kernel]} is not built")
    kernels = {"selection": f"{kernel}=gpu", "gpu_min_size": {kernel: 0}}
    out = run_python("-c", BLOCKED, json.dumps(kernels))
    result = json.loads(out.rpartition("RESULT ")[2])
    runtime = "/astroviper/_kernels/gpu/_runtime.py:"
    if kernel == "weights" and not X86_64:
        # Off x86-64 weights=gpu routes every call to the CPU path ("fp_environment",
        # gpu/weights.py:331, the device making x86's NaNs) before it would import
        # CuPy: the call imports nothing and raises nothing. A follow-up PR (the
        # device making the host's NaN convention) is to lift that routing on AArch64.
        assert result["blocked"] == [] and result["errors"] == {}
    else:
        if kernel == "asp" and not CUPY:
            assert result["blocked"] == []
        else:
            assert result["blocked"] and all(runtime in b for b in result["blocked"])
        assert list(result["errors"]) == [kernel]
        assert result["errors"][kernel].startswith("CuPy is not available")
    assert result["checked"] == _gpu_check(kernels) and result["caught"] is True


#: Imports the prewarm module where ``import click`` fails, then looks up its
#: Dask preload hook.
WITHOUT_CLICK = """
import json, sys

sys.modules["click"] = None  # import click raises ImportError
from astroviper._kernels.gpu import prewarm

try:
    prewarm.dask_setup
    hook = "made"
except ImportError:
    hook = "ImportError"
print("RESULT", json.dumps({"main": callable(prewarm.main), "hook": hook}))
"""


def test_the_prewarm_needs_click_only_for_its_dask_hook(run_python):
    """The prewarm module (``python -m astroviper._kernels.gpu.prewarm``,
    ``prewarm()``) imports without ``click``, a dependency of Dask's
    distributed that AstroVIPER does not declare; only its Dask preload hook,
    ``dask_setup``, made at its first lookup, needs it."""
    out = run_python("-c", WITHOUT_CLICK)
    result = json.loads(out.rpartition("RESULT ")[2])
    assert result == {"main": True, "hook": "ImportError"}
