"""No AstroVIPER code imports CuPy unless a ``gpu`` kernel runs.

Third-party packages may import CuPy themselves (zarr does, at import, when it
is installed), after which an ``import cupy`` is served from ``sys.modules``
without reaching any finder. So every import route is watched: a meta-path
finder for first imports, and wrappers of ``builtins.__import__`` and
``importlib.import_module`` for every import, cached or not. Each records and
refuses an import of a ``cupy*`` package whose importing frame is AstroVIPER
code. A hooked process then checks its selection, imports every shim and the
production modules that call them, and makes a hooked call. A positive
control, an AstroVIPER-path ``import cupy`` made after zarr's, must be caught.
The FFT module hooks its own functions: it is imported with the shims, and
feather.py, which imports them by name, with the callers.
"""

import importlib
import importlib.machinery
import importlib.util
import json
from pathlib import Path

import pytest

from astroviper._kernels._switch import parse
from astroviper._kernels.gpu import _runtime, aspclean
from tests.unit.kernels.conftest import (
    ALL_REF,
    SELF_HOOKED,
    SHIMS,
    TINY_ASP,
    TINY_FFT,
    TINY_HOGBOM,
)

#: The hooked shims and modules.
HOOKED = [shim for shim, _, _ in SHIMS.values()]
HOOKED += [name for name, _, _ in SELF_HOOKED.values()]
#: Production modules that import the hooked shims (or their entries).
CALLERS = [
    "astroviper.processing_functions.imaging.deconvolution",
    "astroviper.processing_functions.imaging.direct_fourier_transform",
]
CALLERS += [caller for _, _, callers in SELF_HOOKED.values() for caller in callers]

BLOCKED = f"""
import builtins, importlib, importlib.abc, importlib.util, json, os, sys

PACKAGE = os.path.dirname(importlib.util.find_spec("astroviper").origin) + os.sep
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


class BlockCupy(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if is_cupy(name):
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

checked = main(["--check"])  # 1 for a gpu selection without CuPy or its NVRTC
for module in {HOOKED!r} + {CALLERS!r}:
    importlib.import_module(module)
{TINY_HOGBOM}
{TINY_FFT}
{TINY_ASP}
errors = {{}}
for kernel, call in (("hogbom", tiny_hogbom), ("fft", tiny_fft), ("asp", tiny_asp)):
    try:
        call()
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
    shims, and fix the process ISA, at collection)."""
    package = Path(importlib.util.find_spec("astroviper").origin).parent
    suffixes = importlib.machinery.EXTENSION_SUFFIXES
    return any((package / (relative + suffix)).is_file() for suffix in suffixes)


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

# A hogbom=gpu or fft=gpu call of 8 x 8 pixels, and an asp=gpu call of 32 x 32
# pixels, run on the CPU (below the pixel floor).
GPU_HOGBOM = "hogbom=gpu"
GPU_FFT = "fft=gpu"
GPU_ASP = "asp=gpu"
#: Whether CuPy is installed (the control is then a cached import).
CUPY = importlib.util.find_spec("cupy") is not None


def _gpu_check(selection):
    """--check's status for a gpu selection: 1 without CuPy, or where CuPy
    would find no NVRTC or CUDA headers (or, for ``fft=gpu``, no cuFFT; for
    ``asp=gpu``, where its host module is not built)."""
    try:
        _runtime.check_environment()
        if parse(selection)["fft"] == "gpu":
            _runtime.check_cufft()
    except (RuntimeError, ValueError):
        return 1
    if parse(selection)["asp"] == "gpu" and not aspclean.available():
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
        GPU_HOGBOM,
        GPU_FFT,
        GPU_ASP,
        "gpu",
    ],
)
def test_hooked_process_never_imports_cupy(run_python, selection):
    out = run_python("-c", BLOCKED, ASTROVIPER_KERNELS=selection)
    result = json.loads(out.rpartition("RESULT ")[2])
    assert result["blocked"] == [] and result["errors"] == {}
    assert result["checked"] == (_gpu_check(selection) if "gpu" in selection else 0)
    assert result["caught"] is True, "the blocker missed an AstroVIPER import"
    if CUPY:
        assert result["cached"] is True, "the control was not a cached import"


@pytest.mark.parametrize(
    "kernel, floor",
    [
        ("hogbom", "ASTROVIPER_KERNELS_GPU_MIN_PIXELS"),
        ("fft", "ASTROVIPER_KERNELS_GPU_FFT_MIN_PIXELS"),
        ("asp", "ASTROVIPER_KERNELS_GPU_ASP_MIN_PIXELS"),
    ],
)
def test_a_gpu_call_imports_cupy_in_the_gpu_runtime_only(run_python, kernel, floor):
    """The same process with its Hogbom, FFT or Asp calls on the GPU: the one
    AstroVIPER import of CuPy is the GPU runtime's, at that call, which then
    raises RuntimeError (here because the import is refused)."""
    out = run_python("-c", BLOCKED, ASTROVIPER_KERNELS=f"{kernel}=gpu", **{floor: "0"})
    result = json.loads(out.rpartition("RESULT ")[2])
    runtime = "/astroviper/_kernels/gpu/_runtime.py:"
    assert result["blocked"] and all(runtime in b for b in result["blocked"])
    assert list(result["errors"]) == [kernel]
    assert result["errors"][kernel].startswith("CuPy is not available")
    assert result["checked"] == _gpu_check(f"{kernel}=gpu") and result["caught"] is True
