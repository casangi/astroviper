"""
``python -m astroviper._kernels.gpu.prewarm [--kernels KERNELS]``: get the GPU
kernels ready ahead of the first timed call.

Checks ``KERNELS`` (a ``kernels`` value: a selection string, or the dict form
as a JSON object) as ``python -m astroviper._kernels --check KERNELS`` does,
creates the CUDA context, compiles the kernels (or loads them from CuPy's
cache, ``CUPY_CACHE_DIR``) of the GPU implementations that it selects (when
it selects none, every one whose module is available, :func:`prewarm_kernels`)
and runs them once, within its ``gpu_memory_limit``: each Hogbom entry for
each image dtype, on a small cube, each FFT for each complex dtype, on
small planes of even and odd sizes (which loads cuFFT), a small convolution for
images of each dtype, Asp's ``clean_cube`` for each image dtype, on a two-plane
cube of 64 x 64 that cleans in one long Hogbom run on the device (its floor at
0), each gridder entry in each production signature, on a small grid
(``grid._prewarm_calls``), the DFT's
``dft_predict`` at each cos/sin variant that its "auto" rule can choose on the
device, for a real and a complex model of 64 x 64 pixels with w != 0
(``dft.prewarm_call``), each imaging-weight entry for each density-grid dtype
and cell rule (``weights._prewarm_calls``), the DFT imager's two entries
for each image dtype, on 64 x 64 pixels with w != 0, then the kernels that
its "auto" rule chooses for 160 x 160 pixels (``dft_image.prewarm_call``),
the visibilities of 300 sources with all Mueller elements and with those of the
diagonal, without and with a width of the channels (``vis._prewarm``), and the
images and predictions of the gridders with w layers, for a small image
(``aw_image._prewarm`` and ``w_image._prewarm``), then prints the timings as one JSON
line. Without
``--kernels`` every available GPU implementation is prewarmed, with no memory
limit but CuPy's.
Exits with status 1 and the reason on standard error when the GPU cannot run
them (an invalid ``KERNELS``, no CuPy, no device, no NVRTC, no cuFFT, asp=gpu's
host module, weights=fast, vis=fast or dft_image=gpu's fast imager,
``dft_image=fast``, not built, a compile error, a failed self-test, a
plane, a gridder or a visibility call that does not fit in the device memory
that is free and allowed).
:func:`prewarm` does the same in the calling process, which then pays none of it at its first
call; as a Dask worker preload (``--preload astroviper._kernels.gpu.prewarm``
with ``--preload-argv --kernels KERNELS``, or Dask's configuration keys
``distributed.worker.preload`` and ``distributed.worker.preload-argv``) it
prewarms each worker, and a worker that cannot use the GPU fails to start.
"""

import argparse
import functools
import json
import os
import sys
import time

import numpy as np

from astroviper._kernels._switch import (
    check,
    kernels_argument,
    memory_limit,
    parse_kernels,
)
from astroviper._kernels.gpu import (
    _layers,
    _runtime,
    aspclean,
    aw_image,
    dft,
    dft_image,
    fft,
    grid,
    hogbom,
    vis,
    w_image,
    weights,
)

#: The GPU implementation of each kernel that has one. Each imports with
#: neither CuPy nor a fast module; one that needs a compiled extension says
#: whether it is there with ``available()`` (hogbom's, fft's, grid's, aw_image's and
#: w_image's need none: grid=gpu runs without grid=fast; asp's needs ``_aspclean_dev_ext``;
#: dft's says whether CuPy is installed; weights=gpu's GPU path needs
#: ``_weights_fast_ext``; dft_image's says whether CuPy is installed and the
#: fast imager, ``_dft_image_fast_ext``, is built; vis=gpu needs ``_vis_fast_ext``).
MODULES = {
    "hogbom": hogbom,
    "fft": fft,
    "asp": aspclean,
    "grid": grid,
    "dft": dft,
    "weights": weights,
    "dft_image": dft_image,
    "vis": vis,
    "aw_image": aw_image,
    "w_image": w_image,
}


def prewarm_kernels(kernels=None):
    """The kernels to prewarm for ``kernels`` (a ``kernels`` value, or None):
    those it selects as ``gpu``, whose checks then fail loudly when they cannot
    run; when it selects none, every kernel of :data:`MODULES` whose module is
    available (its ``available()``, true when it has none), so that a plain
    prewarm in a build without some extension prewarms the others. Validates
    ``kernels`` (``parse_kernels``) and touches no device."""
    selection = {} if kernels is None else parse_kernels(kernels).selection
    chosen = [k for k, name in selection.items() if name == "gpu"]
    if chosen:
        return chosen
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


def prewarm(kernels=None):
    """Initialize CUDA, compile the GPU kernels that ``kernels`` selects (see
    the module docstring and :func:`prewarm_kernels`; ``None``: every
    available GPU implementation) and run them once; returns the timings
    (seconds), the kernels and the device, as a dict."""
    t0 = time.perf_counter()
    limit = None
    if kernels is not None:
        choice = check(kernels)
        limit = memory_limit(choice.gpu_memory_limit, "kernels['gpu_memory_limit']")
    kernels = prewarm_kernels(kernels)
    for kernel in kernels:
        MODULES[kernel].check_environment()
    device = _runtime.require_device()
    t1 = time.perf_counter()
    if "hogbom" in kernels:
        for entry in hogbom._ENTRIES:
            for dtype in (np.float32, np.float64):
                call = hogbom._bind(entry, (), _cube(dtype))
                hogbom._run(_bound(call, "hogbom", entry), limit=limit)
    if "fft" in kernels:
        for entry in fft._INPUT:
            reference = fft.impl("fft", entry, "ref")
            for dtype in (np.complex64, np.complex128):
                for shape in ((64, 64), (63, 65)):
                    # scipy.fft is always installed, and no backend changes the GPU's work
                    args, kwargs = (np.ones(shape, dtype),), {"fft_backend": "scipy"}
                    call = fft._bind(entry, reference, args, kwargs)
                    # _DoesNotFit: a RuntimeError
                    fft._run(_bound(call, "fft", entry), limit=limit)
        # The PSFs of a mosaic are in single precision, whatever its images are.
        psf = np.ones((24, 24), np.float32)
        convolutions = [
            fft._Convolution(
                [np.zeros((64, 64), dtype)],
                [np.ones((8, 8), dtype)],
                psf,
                first=np.zeros(2, int),
                processing_function_threads=1,
                fft_backend="scipy",
            )
            for dtype in (np.float32, np.float64)
        ]
        # RuntimeError unless on the GPU
        _layers.prewarm(convolutions, "fft", limit)
    if "asp" in kernels:
        for dtype in (np.float32, np.float64):
            # RuntimeError unless on the GPU
            aspclean._prewarm(_asp_cube(dtype), limit=limit)
    if "grid" in kernels:
        for call in grid._prewarm_calls():
            # at a floor of 0, whatever the kernels value sets
            path, reason = grid._run(call, 0, limit)
            if (path, reason) != (grid.GPU, None):
                raise RuntimeError(
                    f"grid=gpu: the GPU did not run the prewarm's {call.entry} "
                    f"call ({path}: {reason})"
                )
    if "dft" in kernels:
        dft.prewarm_call(limit=limit)  # RuntimeError unless on the GPU
    if "weights" in kernels:
        weights._prewarm(
            limit
        )  # RuntimeError unless the GPU runs each call (at a floor of 0)
    if "dft_image" in kernels:
        dft_image.prewarm_call(limit=limit)  # RuntimeError unless on the GPU
    if "vis" in kernels:
        vis._prewarm(limit)  # RuntimeError unless the GPU runs each call
    for kernel in ("aw_image", "w_image"):
        if kernel in kernels:
            MODULES[kernel]._prewarm(limit)  # RuntimeError unless on the GPU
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


_KERNELS_HELP = (
    "the kernels value whose GPU kernels to prewarm: a selection string, or the "
    "dict form as a JSON object (default: every available GPU implementation)"
)


@functools.cache
def _dask_setup():
    """``dask_setup``, Dask's hook of a worker preload, as the ``click``
    command that Dask runs with the preload's argv. Made at the first lookup
    of the name, so that this module needs ``click`` (a dependency of Dask's
    distributed) only where Dask uses it."""
    import click

    @click.command()
    @click.option("--kernels", default=None, metavar="KERNELS", help=_KERNELS_HELP)
    def dask_setup(worker, kernels):
        """Dask's hook of a worker preload: prewarm the worker's process (Dask
        passes ``--kernels`` from the preload's argv)."""
        prewarm(None if kernels is None else kernels_argument(kernels))

    return dask_setup


def __getattr__(name):
    if name == "dask_setup":
        return _dask_setup()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m astroviper._kernels.gpu.prewarm")
    parser.add_argument("--kernels", metavar="KERNELS", help=_KERNELS_HELP)
    args = parser.parse_args(argv)
    try:
        kernels = None if args.kernels is None else kernels_argument(args.kernels)
        timings = prewarm(kernels)
    except (RuntimeError, ValueError, TypeError, ImportError, OSError) as e:
        print(f"GPU prewarm failed: {e}", file=sys.stderr)
        return 1
    print(json.dumps(timings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
