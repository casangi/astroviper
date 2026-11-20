"""
``python -m astroviper._kernels.gpu.prewarm``: get the GPU kernels ready ahead
of the first timed call.

Checks the environment as ``python -m astroviper._kernels --check`` does,
creates the CUDA context, compiles the kernels (or loads them from CuPy's
cache, ``CUPY_CACHE_DIR``) of the GPU implementations that
``ASTROVIPER_KERNELS`` selects (when it selects none, every one whose compiled
extension is available, :func:`prewarm_kernels`) and runs them
once: each Hogbom entry for each image dtype, on a small cube, each FFT entry
for each complex dtype, on small planes of even and odd sizes (which loads
cuFFT), and Asp's ``clean_cube`` for each image dtype, on a two-plane cube of
64 x 64 that cleans in one long Hogbom run on the device (its floor at 0),
then prints the timings as one JSON line. Exits with status 1 and the reason
on standard error when the GPU cannot run them (no CuPy, no device, no NVRTC,
no cuFFT, asp=gpu's host module not built, an invalid
``CUPY_GPU_MEMORY_LIMIT``, ``ASTROVIPER_KERNELS_GPU_MIN_PIXELS``,
``ASTROVIPER_KERNELS_GPU_FFT_MIN_PIXELS`` or
``ASTROVIPER_KERNELS_GPU_ASP_MIN_PIXELS``, a compile error, a failed
self-test, a plane that does not fit in the device memory that is free and
allowed). :func:`prewarm` does
the same in the calling process, which then pays none of it at its first
call; as a Dask worker preload (``--preload astroviper._kernels.gpu.prewarm``,
or ``DASK_DISTRIBUTED__WORKER__PRELOAD``) it prewarms each worker, and a worker
that cannot use the GPU fails to start.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

from astroviper._kernels._switch import selected
from astroviper._kernels.gpu import _runtime, aspclean, fft, hogbom

#: The GPU implementation of each kernel that has one. Each imports with
#: neither CuPy nor a fast module; one that needs a compiled extension says
#: whether it is there with ``available()`` (hogbom's and fft's need none;
#: asp's needs ``_aspclean_dev_ext``).
MODULES = {"hogbom": hogbom, "fft": fft, "asp": aspclean}


def prewarm_kernels():
    """The kernels to prewarm: those that ``ASTROVIPER_KERNELS`` selects as
    ``gpu``, whose checks then fail loudly when they cannot run; when it
    selects none, every kernel of :data:`MODULES` whose module is available
    (its ``available()``, true when it has none), so that a plain prewarm in a
    build without some extension prewarms the others."""
    selection = [k for k, name in selected().items() if name == "gpu"]
    if selection:
        return selection
    return [k for k, module in MODULES.items() if _available(module)]


def _available(module):
    return getattr(module, "available", lambda: True)()


def _cube(dtype):
    """A 2-plane cube of 64 x 64 (two strips: the grid barrier runs) with a
    mask and a point source, as keyword arguments of the entries."""
    n = 64
    y = np.arange(n)[:, None] - n // 2
    x = np.arange(n)[None, :] - n // 2
    psf = np.exp(-0.5 * (x**2 + y**2) / 4.0).astype(dtype)
    residual = np.stack([np.roll(psf, (3, -5), (0, 1)), 0.5 * psf])[None, None]
    mask = np.zeros(residual.shape, bool)
    mask[..., 8:56, 8:56] = True
    return {
        "residual_cube": np.ascontiguousarray(residual),
        "psf_cube": np.ascontiguousarray(np.broadcast_to(psf, residual.shape)),
        "model_cube": np.zeros_like(residual),
        "mask_cube": mask,
        "max_iter_per_cycle_updated": np.full((1, 1, 2), 20, np.intc),
        "gain": 0.2,
        "threshold_per_cycle": np.zeros((1, 1, 2), dtype),
        "record_iteration_history": True,
    }


def _asp_cube(dtype):
    """A 2-plane cube of 64 x 64 with one PSF plane (two slots share it), as
    keyword arguments of Asp's ``clean_cube``: a point source in each plane,
    with ``asp_fused_threshold`` above the peak, so that each plane cleans in
    one Hogbom run, on the device from its second point update."""
    n = 64
    y = np.arange(n)[:, None] - n // 2
    x = np.arange(n)[None, :] - n // 2
    psf = np.exp(-0.5 * (x**2 + y**2) / 4.0)
    residual = np.stack(
        [np.roll(psf, (3, -5), (0, 1)), 0.5 * np.roll(psf, (-6, 4), (0, 1))]
    )
    return {
        "residual": np.ascontiguousarray(residual[None, None], dtype),
        "psf": np.ascontiguousarray(psf[None, None, None], dtype),
        "model": np.zeros((1, 1, 2, n, n), dtype),
        "threshold_per_cycle": np.zeros((1, 1, 2)),
        "max_iter_per_cycle_updated": np.full((1, 1, 2), 20, np.intc),
        "gain": 0.2,
        "asp_fused_threshold": 2.0,  # the peak is 1
        "processing_function_threads": 2,
    }


def _bound(call, kernel, entry):
    """``call``, the prewarm's call of ``entry`` as the GPU module bound it,
    or ``RuntimeError`` when the module declined it (None)."""
    if call is None:
        raise RuntimeError(f"{kernel}=gpu: the GPU declined the prewarm's {entry} call")
    return call


def prewarm():
    """Initialize CUDA, compile the selected GPU kernels (see the module
    docstring) and run them once; returns the timings (seconds), the kernels
    and the device, as a dict."""
    kernels = prewarm_kernels()
    t0 = time.perf_counter()
    for kernel in kernels:
        MODULES[kernel].check_environment()
    device = _runtime.require_device()
    t1 = time.perf_counter()
    if "hogbom" in kernels:
        for entry in hogbom._ENTRIES:
            for dtype in (np.float32, np.float64):
                call = hogbom._bind(entry, (), _cube(dtype))
                hogbom._run(_bound(call, "hogbom", entry))
    if "fft" in kernels:
        for entry in fft._INPUT:
            reference = fft.impl("fft", entry, "ref")
            for dtype in (np.complex64, np.complex128):
                for shape in ((64, 64), (63, 65)):
                    # scipy.fft is always installed, and no backend changes the GPU's work
                    args, kwargs = (np.ones(shape, dtype),), {"fft_backend": "scipy"}
                    call = fft._bind(entry, reference, args, kwargs)
                    fft._run(_bound(call, "fft", entry))  # _DoesNotFit: RuntimeError
    if "asp" in kernels:
        for dtype in (np.float32, np.float64):
            aspclean._prewarm(_asp_cube(dtype))  # RuntimeError unless on the GPU
    t2 = time.perf_counter()
    return {
        "kernels": kernels,
        "device": device.name,
        "versions": device.versions,
        "init_s": device.init_s,
        "require_device_s": t1 - t0,
        "compile_or_load_s": sum(device.compile_s.values()),
        "run_s": t2 - t1,
        "total_s": t2 - t0,
        "cupy_cache_dir": os.environ.get("CUPY_CACHE_DIR"),
    }


def dask_setup(worker):
    """Dask's hook of a worker preload: prewarm the worker's process."""
    prewarm()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m astroviper._kernels.gpu.prewarm")
    parser.parse_args(argv)
    try:
        timings = prewarm()
    except (RuntimeError, ValueError, ImportError) as e:
        print(f"GPU prewarm failed: {e}", file=sys.stderr)
        return 1
    print(json.dumps(timings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
