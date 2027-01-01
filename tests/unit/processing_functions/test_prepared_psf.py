"""A failed MT-MFS component search must leave a prepared PSF reusable."""

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest


def test_reuse_after_allocation_failure(tmp_path):
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler or shutil.which(compiler[0]) is None:
        pytest.skip("the allocation test requires a C++ compiler")
    directory = Path(__file__).resolve().parent
    functions = directory.parents[2] / "src/astroviper/processing_functions"
    kernel = functions / "imaging/model_update/deconvolvers/mtmfs"
    program = tmp_path / "test_prepared_psf"
    command = [
        *compiler,
        "-std=c++23",
        "-O1",
        "-ffp-contract=off",
        "-pthread",
        "-DPOCKETFFT_CACHE_SIZE=16",
        "-DPOCKETFFT_PTHREADS",
        "-I",
        str(functions / "include"),
        "-I",
        str(kernel / "include"),
        str(directory / "include/test_prepared_psf.cpp"),
        *(str(file) for file in sorted((kernel / "src").glob("*.cpp"))),
        "-o",
        str(program),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    result = subprocess.run([str(program)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
