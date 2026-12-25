"""Compile and run the C++ test of thread_pool.hpp, the passes on pocketfft's pool."""

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest


def test_parts_blocks_states_and_exceptions(tmp_path):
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
