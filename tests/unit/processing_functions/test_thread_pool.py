"""The passes of the kernels on pocketfft's pool (thread_pool.hpp): its C++ test, compiled
and run, and the kernels in a child of fork()."""

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

# Two threads for every kernel with a pool and for SciPy's transforms, which have their
# own: before a fork, in the child, and after it.
FORK = """
import importlib.util
import os
import signal

import numpy as np

from astroviper.processing_functions import fft
from astroviper.processing_functions.imaging.model_update.deconvolvers import (
    aspclean,
    mtmfs,
)

cleaners = [aspclean.clean]
if importlib.util.find_spec("astroviper._kernels.fast.aspclean._aspclean_fast_ext"):
    from astroviper._kernels.fast.aspclean import clean

    cleaners.append(clean)
x, y = np.ogrid[-90:90, -100:100]
psf = np.exp(-(x**2 + y**2) / 8)
image = psf + 3 * np.exp(-((x - 20) ** 2 + (y + 10) ** 2) / 50)
limits = {"max_iter_per_cycle_updated": 3, "processing_function_threads": 2}


def results():
    results = [fft.rfft2(image, processing_function_threads=2, fft_backend="scipy")]
    for clean in cleaners:
        residual, model = image.copy(), np.zeros_like(image)
        clean(residual, psf, model, **limits)
        results += [residual, model]
    residual = np.stack([image, 0.1 * image])
    model = np.zeros_like(residual)
    psfs = np.stack([psf, 0 * psf, 0.1 * psf])
    mtmfs.clean(residual, psfs, model, scales=[0, 5], **limits)
    return [a.tobytes() for a in (*results, residual, model)]


before = results()
child = os.fork()
if child == 0:
    signal.alarm(40)  # ends a child that waits for threads which it does not have
    os._exit(results() != before)
print("child", os.waitpid(child, 0)[1], "parent", int(results() != before))
"""


def test_parts_blocks_states_exceptions_and_forks(tmp_path):
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler or shutil.which(compiler[0]) is None:
        pytest.skip("the test of a C++ header requires a C++ compiler")
    directory = Path(__file__).resolve().parent
    executable = tmp_path / "test_thread_pool"
    result = subprocess.run(
        [
            *compiler,
            "-std=c++23",
            "-O2",
            "-pthread",
            "-DPOCKETFFT_CACHE_SIZE=16",
            "-DPOCKETFFT_PTHREADS",
            "-I",
            str(directory.parents[2] / "src/astroviper/processing_functions/include"),
            str(directory / "include/test_thread_pool.cpp"),
            "-o",
            str(executable),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    result = subprocess.run(
        [str(executable)], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="macOS needs an exec after a fork")
def test_every_kernel_with_a_pool_runs_in_a_child_of_fork():
    result = subprocess.run(
        [sys.executable, "-c", FORK], capture_output=True, text=True, timeout=120
    )
    assert result.stdout == "child 0 parent 0\n", result.stdout + result.stderr
