"""Compile and run the C++ test of the kernels' threads.

parallel_for.hpp, the parallel loops of the kernels, and the RowThreadPool of
the many-threads Hogbom (hclean.cpp).
"""

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_parallel_for_threads_chunks_and_counts_below_one(tmp_path):
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler or shutil.which(compiler[0]) is None:
        pytest.skip("parallel_for header tests require a C++ compiler")
    directory = Path(__file__).resolve().parent
    source = directory.parents[2] / "src/astroviper/processing_functions"
    executable = tmp_path / "test_parallel_for"
    result = subprocess.run(
        [
            *compiler,
            "-std=c++23",
            "-O2",
            "-pthread",
            "-I",
            str(source / "include"),
            "-I",
            str(source / "imaging/model_update/deconvolvers/hogbom/src"),
            str(directory / "include/test_parallel_for.cpp"),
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


def test_an_exception_on_a_worker_thread_raises_in_python():
    """A support of -1 throws std::length_error in every worker of the anti-alias
    kernels, without allocating. In a process of its own, which an exception that
    does not leave its thread would end."""
    code = """
import numpy as np
from astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp import (
    anti_alias_degrid, anti_alias_grid, anti_alias_grid_uv_sampling,
)

grid = np.zeros((1, 1, 1, 8, 8), complex)
normalization = np.zeros((1, 1, 1))
visibilities = np.ones((1, 8, 1, 1), complex)
index = np.zeros(1, np.int64)
samples = (np.zeros((1, 8, 3)), np.array([1e9]), index, index, index)
table = np.ones(4)
for threads in (1, 4):
    for kernel, arguments in (
        (anti_alias_grid, (grid, normalization, visibilities, *samples, np.ones((1, 8, 1, 1)))),
        (anti_alias_grid_uv_sampling, (grid, normalization, *samples, np.ones((1, 8, 1, 1)))),
        (anti_alias_degrid, (grid, visibilities, *samples)),
    ):
        try:
            kernel(*arguments, table, np.array([8, 8]), np.array([1e-5, 1e-5]), support=-1,
                   oversampling=1, processing_function_threads=threads)
        except ValueError:
            print("raised")
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["raised"] * 6
