"""Tests of the GPU gridder and degridder (``kernels="grid=gpu"``).

The module is called directly (``astroviper._kernels.gpu.grid``), with the
oracles and the decline corpus of ``grid_cases``: the reference binding as
given, and ``grid=ref1`` (the reference at one thread), compared on
unsigned-integer views of every array a call holds (the padded parents of
the corpus's views included).

* Declines (grid-gpu section 10.6): every row of the shared corpus takes the
  path and reason its rule gives (declined, routed or the GPU), and so do the
  rules beyond the corpus (array subclasses, dtypes with metadata, NumPy
  scalar counts, the kernel table's shortest length, the ``int`` limits as
  shape predicates). Every call that the GPU does not run gives the
  reference's outcome: its exception type and message, or its result, and
  every array's bytes, with the device run made to fail if it were reached.
* The subset rule (P3): what the GPU takes, the reference runs as given, over
  the corpus, the GPU's random corpus and the edge cases; and the GPU takes
  those production-like calls. The leg "what the GPU takes, grid=fast takes"
  runs once grid=fast's raw entries are built (lane l1), and skips before.
* Routing (section 10.7): the floor (``bind``'s ``gpu_min_size``: its default,
  0, the call at the floor, invalid values refused by ``bind``; and
  ``check_environment``), ``empty``, ``pol_map`` permuted, repeated and of 3
  polarizations, a support of 33, ``shape`` on the predicate, a NaN in the
  initial normalization, and the order of the rules.
* The CPU path without grid=fast (its import blocked): routed grid and uv
  calls are ref1 bit for bit at 1, 6, 0 and -1 threads (complex64 grids and
  visibilities included), a routed degrid and a declined call run the
  reference as given; with a stand-in for grid=fast's raw entries, the calls
  go to it first and run the reference when it declines (a call with a
  keyword ``isa`` runs the reference without it). The path, reason
  and ``cpu_path`` are reported before each stage that may raise and again
  after grid=fast's entry returns (P4), and the trace line has them.
* A call that the GPU takes reaches the device run with the caller's own
  arrays and the binding's values; importing the module imports neither CuPy
  nor a fast module (a subprocess).
* The degrid on the GPU (sections 10.1, 10.4, 10.5, 10.8, 10.10, 10.11 and
  P6; these tests skip without CuPy or a CUDA device): the random corpus in
  its four dtype pairs at 1, 6, 0 and -1 threads, the cases that cover every
  support, oversampling, interpolation and polarization count, and the edge
  cases (NaN current values left alone, kernel sums that are not positive,
  offsets of half a cell with the shortest table, misaligned arrays and a
  Taylor-term view) are the reference's bit for bit, on unsigned-integer
  views of every array. A NaN result in chunk 3 of 5 leaves the rows from
  that chunk to the CPU path (``cpu_from_row``), as at most two slices of the
  caller's arrays; so does an allocation that fails in chunk 2, while one in
  chunk 0 routes the call; a CUDA error raises with ``rows_written``; a busy
  device routes the call (``device_busy``); the memory pool holds nothing
  after a call; the trace line has the device's fields; and the PTX of every
  degrid signature is exact.
* The grid and uv sampling entries on the GPU, through ``impl("grid", entry,
  "gpu")`` (sections 10.1-10.3 and U3; the same skips): the random corpus,
  each case in one dtype pair of its entry at 1, 6, 0 and -1 threads, the
  cases that cover every support, oversampling, interpolation, polarization
  count and grid, and the edge cases are ref1's bit for bit on
  unsigned-integer views, on the GPU or, where ref1 makes a NaN, routed whole
  to ref1; the hot spot's bits do not depend on the tile split, the launch
  windows, the chunks or the order of the work items; chunks and the pieces
  of the normalization's sums change no bit; a Taylor-term view changes only
  its slice; complex64 visibilities are taken as they are, with ref1's bits
  (U3); a 512 x 512 x 2 call of 50,000 samples is the GPU's in its trace
  line; a busy device routes a call to ref1; the memory pool holds nothing
  after a call; and the PTX of every grid and uv signature (every support up
  to ``S_MAX``, at each architecture) is exact.
* The gridder's limits (sections 10.4, 10.5, 10.7-10.10; the same skips):
  weights of every kind and complex64 narrowing to infinities and
  subnormals run on the GPU with ref1's bits; the NaN rule (inf - inf in a
  cell, a NaN in the kernel table, a NaN in the initial grid inside a
  touched tile) reruns the whole call on ref1, which finds the caller's
  arrays as they were (no copy back of the GPU's work), while NaNs outside
  the touched tiles stay on the GPU with their bits; the transfer rule
  (two samples at opposite corners of a 1024 x 1024 grid); the chunk plan
  against the device memory (one ``Device.reclaim``, chunks shrunk to the
  largest power of two that fits, else ``"does not fit"``), an allocation
  that fails in chunk 2, a failing launch (nothing written) and a failing
  copy back (its note); in subprocesses, a ``gpu_memory_limit`` of 64 MiB
  (chunks) and 8 MiB (``"does not fit"``, logged once), a call that fits
  only once a registered cache is evicted, the pool empty after each call,
  the host's resident set after the prewarm, and a forked child; and the
  host scratch (``tracemalloc``) and the pages of a fresh grid
  (``/proc/self/pagemap``) within their bounds.
* The prewarm and the ISA (sections 7.4, 10.11 and 10.13): the prewarm's
  16 calls are one of each production signature, all on the grid;
  ``prewarm()`` with grid=gpu runs every one on the GPU and leaves its
  module on the device, and fails with its reason under a memory limit that
  holds no box (a subprocess); the PTX of exactly those signatures is exact
  at each architecture; and a routed call gives the GPU's bits here and in a
  subprocess.
  The Dask workers' calls are ``test_grid_gpu_dask``'s.
"""

import itertools
import json
import logging
import mmap
import re
import socket
import sys
import threading
import tracemalloc
import types
from pathlib import Path

import numpy as np
import pytest

from astroviper._kernels import _switch, impl
from astroviper._kernels.gpu import _runtime, prewarm
from astroviper._kernels.gpu import grid as gpu_grid
from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
    DEFAULT_GRIDDING_KERNEL_PARAMS,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.kernel_lookup import (
    INTERPOLATIONS,
)
from tests.unit.kernels import grid_cases as gc
from tests.unit.kernels import ptx_audit
from tests.unit.kernels.conftest import patch_device

ENTRIES = gc.ENTRIES
GRID_ENTRIES = gc.GRID_ENTRIES
#: The device memory limit of the calls here (the desktop's 6 GiB), and the
#: options of a call that the GPU runs whenever it can take it (floor 0).
LIMIT = 6442450944
ON_GPU = {"gpu_min_size": 0, "gpu_memory_limit": LIMIT}
#: The entries the tests call: the module's (the default floor), or bound to
#: ``ON_GPU`` under ``floor_zero``.
GPU = {entry: getattr(gpu_grid, entry) for entry in ENTRIES}
REFERENCE = {entry: impl("grid", entry, "ref") for entry in ENTRIES}
REF1 = {entry: impl("grid", entry, "ref1") for entry in ENTRIES}
C64, C128 = np.complex64, np.complex128
#: (grid dtype, visibility dtype) of each entry that the binding takes as
#: given, and anti_alias_grid's complex64 visibilities (U3).
DTYPES = {
    "anti_alias_grid": [(C128, C128), (C64, C128), (C128, C64), (C64, C64)],
    "anti_alias_grid_uv_sampling": [(C128, C128), (C64, C128)],
    "anti_alias_degrid": [(C128, C128), (C128, C64), (C64, C128), (C64, C64)],
}
THREADS = (1, 6, 0, -1)


@pytest.fixture
def floor_zero(monkeypatch):
    """Every call that the GPU can take goes to the GPU: ``GPU``'s entries
    bound to ``ON_GPU`` (``gpu_min_size=0``)."""
    for entry in ENTRIES:
        monkeypatch.setitem(GPU, entry, gpu_grid.bind(entry, **ON_GPU))


@pytest.fixture
def default_floor(monkeypatch):
    """The default floor (``DEFAULT_MIN_SIZE``): ``GPU``'s entries are the
    module's own; the small calls here are below it."""
    for entry in ENTRIES:
        monkeypatch.setitem(GPU, entry, getattr(gpu_grid, entry))


@pytest.fixture
def no_device_run(monkeypatch):
    """The device run fails the call if it is reached."""

    def reached(call, floor, limit=None):
        raise AssertionError(f"the GPU ran {call.entry}")

    monkeypatch.setattr(gpu_grid, "_run", reached)


@pytest.fixture
def no_fast(monkeypatch):
    """grid=fast's raw entries cannot be imported (as before lane l1 merges):
    the CPU path's first call tries, fails and logs it."""
    monkeypatch.setitem(sys.modules, gpu_grid.FAST_EXTENSION, None)
    monkeypatch.setattr(gpu_grid, "_fast", None)


@pytest.fixture
def reports(monkeypatch):
    """The ``report_path`` calls of the module, as ``(kernel, path, fields)``."""
    seen = []
    monkeypatch.setattr(
        gpu_grid,
        "report_path",
        lambda kernel, path, **fields: seen.append((kernel, path, fields)),
    )
    return seen


@pytest.fixture
def resolved(monkeypatch):
    """The implementations that the CPU path runs, as ``(entry, name, args,
    kwargs)``, each called as the module calls it."""
    seen = []

    def spy(kernel, entry, name):
        function = impl(kernel, entry, name)

        def run(*args, **kwargs):
            seen.append((entry, name, args, kwargs))
            return function(*args, **kwargs)

        return run

    monkeypatch.setattr(gpu_grid, "impl", spy)
    return seen


def _path(call, floor=0):
    """``"gpu"``, ``"routed:<reason>"`` or ``"declined:<reason>"``: the path
    that the call takes at ``floor`` (no device involved)."""
    try:
        bound = gpu_grid._bind(call.entry, call.args, call.kwargs)
    except gpu_grid._Declined as declined:
        return f"declined:{declined.reason}"
    reason = gpu_grid._routing(bound, floor)
    return "gpu" if reason is None else f"routed:{reason}"


def _same_outcome(a, b):
    """The same exception (type and message) and every array's bits."""
    assert a[0] == b[0]
    assert a[1].keys() == b[1].keys()
    differ = [name for name, x in a[1].items() if not gc.same_bits(x, b[1][name])]
    assert differ == []


def _assert_written(entry, got, expected):
    """The arrays that ``entry`` writes have the same bits in both calls."""
    for name in gc.WRITTEN[entry]:
        assert gc.same_bits(got.values[name], expected.values[name]), name


def _as_given(resolved_call, call):
    """Whether a recorded ``(entry, name, args, kwargs)`` got ``call``'s own
    arguments: the same objects, by position and by keyword."""
    _, _, args, kwargs = resolved_call
    return (
        len(args) == len(call.args)
        and all(a is b for a, b in zip(args, call.args, strict=True))
        and kwargs.keys() == call.kwargs.keys()
        and all(kwargs[k] is v for k, v in call.kwargs.items())
    )


# ---------------------------------------------------------------- the corpus
def _each(path, **by_entry):
    """``{entry: path}`` with ``by_entry``'s exceptions."""
    return dict.fromkeys(ENTRIES, path) | by_entry


_ON_GPU_DEGRID = {"anti_alias_degrid": "gpu"}
#: The path of each corpus row (``grid_cases.CORPUS``), per entry.
EXPECTED = {
    "all_positional": "gpu",
    "defaults_absent": "gpu",
    "too_many_positionals": "declined:arguments",
    "unknown_keyword": "declined:arguments",
    "threads_given_twice": "declined:arguments",
    "missing_oversampling": "declined:arguments",
    "grid_complex64": "gpu",
    "grid_list": "declined:grid",
    "grid_float64": "declined:grid",
    "grid_transposed": "declined:grid",
    "grid_big_endian": "declined:grid",
    "grid_readonly": _each("declined:grid", **_ON_GPU_DEGRID),
    "grid_misaligned": _each("declined:grid", **_ON_GPU_DEGRID),
    "grid_taylor_view": "gpu",
    "normalization_float32": "declined:normalization",
    "normalization_big_endian": "declined:normalization",
    "normalization_strided": "declined:normalization",
    "normalization_list": "declined:normalization",
    "normalization_readonly": "declined:normalization",
    "normalization_misaligned": "declined:normalization",
    "normalization_short": "declined:normalization",
    "normalization_in_grid": "declined:aliased",
    "vis_complex64": "gpu",
    "vis_float64": "declined:vis_data",
    "vis_strided": "declined:vis_data",
    "vis_list": "declined:vis_data",
    "vis_big_endian": "declined:vis_data",
    "vis_readonly": _each("gpu", anti_alias_degrid="declined:vis_data"),
    "vis_misaligned": "gpu",
    "vis_short": "declined:vis_data",
    "vis_in_grid": "declined:aliased",
    "weight_float32": "declined:weight",
    "weight_strided": "declined:weight",
    "weight_misaligned": "gpu",
    "weight_short": "declined:weight",
    "uvw_float32": "declined:uvw",
    "uvw_two_columns": "declined:uvw",
    "uvw_flat": "declined:uvw",
    "uvw_misaligned": "gpu",
    "frequency_coord_longer": "declined:frequency_coord",
    "frequency_coord_2d": "declined:frequency_coord",
    "frequency_coord_float32": "declined:frequency_coord",
    "frequency_coord_short": "declined:frequency_coord",
    "frequency_map_int32": "declined:frequency_map",
    "frequency_map_misaligned": "gpu",
    "pol_map_permuted": "routed:pol_map",
    "pol_map_repeated": "routed:pol_map",
    "time_map_longer": "declined:time_map",
    "time_map_short": "declined:time_map",
    "frequency_map_out_of_range": "declined:frequency_map",
    "time_map_out_of_range": "declined:time_map",
    "pol_map_negative": "declined:pol_map",
    "cgk_2d": "declined:cgk_1D",
    "cgk_float32": "declined:cgk_1D",
    "cgk_misaligned": "gpu",
    "cgk_nan_entry": "gpu",
    "cgk_one_short_linear": "declined:cgk_1D",
    "cgk_short_linear": "declined:cgk_1D",
    "cgk_minimal_nearest_os1": "gpu",
    "cgk_production_nearest_os1": "declined:cgk_1D",
    "support_0": "declined:support",
    "support_negative": "declined:support",
    "support_129": "routed:support",
    "support_float": "declined:support",
    "support_numpy_float32": "declined:support",
    "oversampling_0_linear": "declined:oversampling",
    "oversampling_0_nearest": "declined:oversampling",
    "oversampling_2pow20_plus_1": "declined:oversampling",
    "interpolation_2": "gpu",
    "interpolation_minus_1": "gpu",
    "interpolation_float": "declined:interpolation",
    "threads_string": "declined:processing_function_threads",
    "threads_float": "declined:processing_function_threads",
    "threads_2pow31": "declined:processing_function_threads",
    "threads_6": "gpu",
    "threads_0": "gpu",
    "threads_minus_1": "gpu",
    "n_uv_list": "declined:n_uv",
    "n_uv_int32": "gpu",
    "n_uv_float": "declined:n_uv",
    "n_uv_string": "declined:n_uv",
    "delta_lm_float32": "gpu",
    "delta_lm_list": "declined:delta_lm",
    "delta_lm_3": "declined:delta_lm",
    "delta_lm_2d": "declined:delta_lm",
    "delta_lm_size_1": "declined:delta_lm",
    "no_rows": "routed:empty",
    "no_polarizations": "routed:empty",
    "no_channels": "routed:empty",
    "no_rows_frequency_coord_short": "declined:frequency_coord",
    "no_rows_delta_lm_size_1": "declined:delta_lm",
}


def _expected(row, entry):
    path = EXPECTED.get(row.name, "not in EXPECTED")
    return path if isinstance(path, str) else path[entry]


class _Subclass(np.ndarray):
    """An array subclass: the binding takes it as an array, the GPU does not."""


def _with_dtype_metadata(array):
    """The same bytes, with a dtype that is equal to the array's but not
    NumPy's singleton (it carries metadata)."""
    return array.view(np.dtype(array.dtype.type, metadata={"unit": "Jy"}))


def _changed(entry, **changes):
    """:func:`grid_cases.base_call` of ``entry`` with ``changes``: values, or
    callables of the base value and the call."""
    call = gc.base_call(entry)
    for name, change in changes.items():
        if name in call.values:
            value = call.values[name]
            call.values[name] = change(value, call) if callable(change) else change
    return call


def _in_grid(value, call):
    """``value`` copied into the grid's last bytes, and returned as a view of
    them (an input that shares memory with the written grid)."""
    flat = call.values["grid"].reshape(-1).view(np.uint8)
    view = flat[flat.size - value.nbytes :].view(value.dtype)
    view[...] = value.reshape(-1)
    return view.reshape(value.shape)


#: Rules beyond the corpus: ``(name, entries, build(entry), path, run)``;
#: ``run=False``: never run the reference on it as given (undefined).
EXTRA = [
    (
        "grid_subclass",
        ENTRIES,
        lambda e: _changed(e, grid=lambda g, c: g.view(_Subclass)),
        "declined:grid",
        True,
    ),
    (
        "grid_dtype_metadata",
        ENTRIES,
        lambda e: _changed(e, grid=lambda g, c: _with_dtype_metadata(g)),
        "declined:grid",
        True,
    ),
    (
        "vis_dtype_metadata",
        ("anti_alias_degrid",),
        lambda e: _changed(e, vis_data=lambda v, c: _with_dtype_metadata(v)),
        "declined:vis_data",
        True,
    ),
    (
        "n_uv_subclass",
        ENTRIES,
        lambda e: _changed(e, n_uv=lambda n, c: n.view(_Subclass)),
        "declined:n_uv",
        True,
    ),
    (
        "n_uv_bool",
        ENTRIES,
        lambda e: _changed(e, n_uv=np.array([True, True])),
        "declined:n_uv",
        True,
    ),
    (
        "delta_lm_float16",
        ENTRIES,
        lambda e: _changed(e, delta_lm=lambda d, c: d.astype(np.float16)),
        "declined:delta_lm",
        True,
    ),
    (
        "delta_lm_strided",
        ENTRIES,
        lambda e: _changed(e, delta_lm=lambda d, c: np.repeat(d, 2)[::2]),
        "gpu",
        True,
    ),
    (
        "weight_in_grid",
        GRID_ENTRIES,
        lambda e: _changed(e, weight=_in_grid),
        "declined:aliased",
        True,
    ),
    (
        "uvw_in_vis",
        ("anti_alias_degrid",),
        lambda e: _changed(
            e,
            uvw=lambda u, c: (
                c.values["vis_data"].reshape(-1).view(np.float64)[: u.size]
            ).reshape(u.shape),
        ),
        "declined:aliased",
        True,
    ),
    (
        "numpy_integer_scalars",
        ENTRIES,
        lambda e: _changed(
            e,
            support=np.int32(7),
            oversampling=np.uint16(10),
            interpolation=np.int64(1),
            processing_function_threads=np.int8(6),
        ),
        "gpu",
        True,
    ),
    (
        "bool_interpolation",
        ENTRIES,
        lambda e: _changed(e, interpolation=True),
        "gpu",
        True,
    ),
    (
        "support_32",
        ENTRIES,
        lambda e: _changed(e, support=32, cgk_1D=gc.kernel_table(32, 10, 1)),
        "gpu",
        True,
    ),
    (
        "support_33",
        ENTRIES,
        lambda e: _changed(e, support=33, cgk_1D=gc.kernel_table(33, 10, 1)),
        "routed:support",
        True,
    ),
    (
        "three_polarizations",
        ENTRIES,
        lambda e: gc.random_case(
            3,
            support=5,
            oversampling=10,
            plane=(32, 32),
            rows=(2, 4, 2, 3),
            arange_pols=True,
        ).call(e),
        "routed:pol_map",
        True,
    ),
    (
        "four_polarizations",
        ENTRIES,
        lambda e: gc.random_case(
            4,
            support=5,
            oversampling=10,
            plane=(32, 32),
            rows=(2, 4, 2, 4),
            arange_pols=True,
        ).call(e),
        "gpu",
        True,
    ),
    (
        "map_values_beyond_int",
        ENTRIES,
        lambda e: _changed(e, time_map=np.array([0, 2**32], np.int64)),
        "declined:time_map",
        False,
    ),
    (
        "table_index_overflows_int",
        ENTRIES,
        lambda e: _changed(e, support=2**29),
        "declined:support",
        False,
    ),
    (
        "nan_normalization",
        GRID_ENTRIES,
        lambda e: _changed(
            e,
            normalization=lambda n, c: np.where(
                np.arange(n.size) == 5, np.nan, n.reshape(-1)
            ).reshape(n.shape),
        ),
        "routed:nan",
        True,
    ),
]
EXTRA_CALLS = [
    (name, entry, build, path, run)
    for name, entries, build, path, run in EXTRA
    for entry in entries
]


ROWS = [(row, entry) for row in gc.CORPUS for entry in row.labels]
ROW_IDS = [f"{row.name}-{entry}" for row, entry in ROWS]
#: The rows that run, and that the GPU does not take.
NOT_TAKEN = [(row, e) for row, e in ROWS if row.run and _expected(row, e) != "gpu"]


def test_the_table_covers_the_corpus():
    assert set(EXPECTED) == {row.name for row in gc.CORPUS}


@pytest.mark.parametrize("row, entry", ROWS, ids=ROW_IDS)
def test_each_corpus_row_takes_its_path(row, entry):
    assert _path(row.call(entry)) == _expected(row, entry), gc.classify(row.call(entry))


@pytest.mark.parametrize(
    "name, entry, build, path, run",
    EXTRA_CALLS,
    ids=[f"{name}-{entry}" for name, entry, *_ in EXTRA_CALLS],
)
def test_each_rule_beyond_the_corpus_takes_its_path(name, entry, build, path, run):
    assert _path(build(entry)) == path


@pytest.mark.parametrize(
    "row, entry",
    NOT_TAKEN,
    ids=[f"{row.name}-{entry}" for row, entry in NOT_TAKEN],
)
def test_corpus_calls_the_gpu_does_not_take_are_the_references(
    floor_zero, no_device_run, row, entry
):
    """The reference's exception type and message, or result, and the bytes
    of every array (the padded parents included)."""
    _same_outcome(
        gc.outcome(GPU[entry], row.call(entry)),
        gc.outcome(REFERENCE[entry], row.call(entry)),
    )


EXTRA_NOT_TAKEN = [c for c in EXTRA_CALLS if c[3] != "gpu" and c[4]]


@pytest.mark.parametrize(
    "name, entry, build, path, run",
    EXTRA_NOT_TAKEN,
    ids=[f"{name}-{entry}" for name, entry, *_ in EXTRA_NOT_TAKEN],
)
def test_other_calls_the_gpu_does_not_take_are_the_references(
    floor_zero, no_device_run, name, entry, build, path, run
):
    _same_outcome(
        gc.outcome(GPU[entry], build(entry)), gc.outcome(REFERENCE[entry], build(entry))
    )


def test_the_int_limits_are_shape_predicates():
    for name, grid_shape, vis_shape, uvw_shape, exceeds in gc.INT_LIMITS:
        assert gpu_grid._exceeds_int(grid_shape, vis_shape, uvw_shape) is exceeds, name


@pytest.mark.parametrize(
    "name", [n for n in gc.EDGE_CASES if n.startswith("half_offsets")]
)
def test_the_shortest_table_taken_is_the_one_the_reference_reads_within(name):
    """At offsets of exactly +0.5 the reference reads the furthest table
    value: a table of ``_table_length`` values is read in bounds (the oracle's
    accesses) and taken; one value less is declined."""
    case = gc.edge_case(name)
    length = gpu_grid._table_length(case.support, case.oversampling, case.interpolation)
    for entry in ENTRIES:
        case.cgk_1D = gc.kernel_table(
            case.support, case.oversampling, case.interpolation, length
        )
        assert gc.classify(case.call(entry))[0] == gc.RUNS
        assert _path(case.call(entry)) == "gpu"
        case.cgk_1D = case.cgk_1D[:-1].copy()
        assert _path(case.call(entry)) == "declined:cgk_1D"


# ---------------------------------------------------------------- the subset rule
def _gpu_takes(call):
    return _path(call) == "gpu"


def _case_calls(entry):
    """``(name, make)`` of the GPU's random corpus and the edge cases, in each
    pair of dtypes the entry takes."""
    cases = [gc.gpu_corpus_case(seed) for seed in range(12)]
    cases += [gc.edge_case(name) for name in gc.EDGE_CASES]
    return [
        (
            f"{case.name}-{np.dtype(g).name}-{np.dtype(v).name}",
            lambda case=case, g=g, v=v: case.call(entry, g, v),
        )
        for case in cases
        for g, v in DTYPES[entry]
    ]


def _all_calls(entry):
    extra = [
        (f"{n}", lambda b=b, e=e: b(e)) for n, e, b, *_ in EXTRA_CALLS if e == entry
    ]
    return gc.corpus_calls(entry) + extra + _case_calls(entry)


@pytest.mark.parametrize("entry", ENTRIES)
def test_what_the_gpu_takes_the_reference_runs_as_given(entry):
    assert gc.check_subset(entry, _all_calls(entry), _gpu_takes, None) == []


@pytest.mark.parametrize("entry", ENTRIES)
def test_the_gpu_takes_its_corpus_and_the_edge_cases(entry):
    assert [name for name, make in _case_calls(entry) if not _gpu_takes(make())] == []


@pytest.mark.parametrize("entry", ENTRIES)
def test_what_the_gpu_takes_grid_fast_takes(entry):
    fast = pytest.importorskip(
        gpu_grid.FAST_EXTENSION,
        reason="grid=fast's raw entries are not built (lane l1): this leg waits for them",
        exc_type=ModuleNotFoundError,
    )

    def fast_takes(call):
        if gc.classify(call)[0] not in gc.TAKEN_OK:
            return (
                False  # never run as given here; test_grid_fast checks fast declines it
            )
        return call.run(getattr(fast, entry)) != fast.DECLINED

    assert gc.check_subset(entry, _all_calls(entry), _gpu_takes, fast_takes) == []


# ---------------------------------------------------------------- routing
def _reason(call, floor):
    return gpu_grid._routing(gpu_grid._bind(call.entry, call.args, call.kwargs), floor)


def test_the_floor_and_its_defaults():
    assert gpu_grid.DEFAULT_MIN_SIZE == 156_000_000
    assert gpu_grid.S_MAX == 32 and gpu_grid.CHUNK_SAMPLES == 2**20


@pytest.mark.parametrize(
    "value, floor",
    [(None, 156_000_000), (0, 0), (288, 288), (2**25 + 1, 2**25 + 1)],
)
def test_the_floor_is_the_gpu_min_size_option(monkeypatch, value, floor):
    """``bind(entry, gpu_min_size=value)``'s floor reaches the routing (None:
    ``DEFAULT_MIN_SIZE``); ``bind(entry)`` is the module's entry."""
    floors = []
    monkeypatch.setattr(
        gpu_grid, "_routing", lambda call, f: floors.append(f) or "floor"
    )
    monkeypatch.setattr(gpu_grid, "_on_cpu", lambda *args, **fields: None)
    for entry in ENTRIES:
        assert gpu_grid.bind(entry) is getattr(gpu_grid, entry)
        gc.base_call(entry).run(gpu_grid.bind(entry, gpu_min_size=value))
    assert floors == [floor] * len(ENTRIES)


@pytest.mark.parametrize(
    "value, error",
    [(-1, ValueError), (1.5, TypeError), ("0", TypeError), (True, TypeError)],
)
def test_an_invalid_floor_is_refused(value, error):
    """By ``bind`` and so by ``impl`` (and the ``kernels`` value), before any
    call; another entry too."""
    message = re.escape(f"gpu_min_size={value!r}: expected an integer >= 0")
    for entry in ENTRIES:
        with pytest.raises(error, match=message):
            gpu_grid.bind(entry, gpu_min_size=value)
        with pytest.raises(error, match=message):
            impl("grid", entry, "gpu", gpu_min_size=value)
    with pytest.raises(ValueError, match="'dft_predict' is not an entry of"):
        gpu_grid.bind("dft_predict")


def test_check_environment_checks_the_gpu_runtime(monkeypatch):
    checked = []
    monkeypatch.setattr(_runtime, "check_environment", lambda: checked.append(1))
    gpu_grid.check_environment()
    assert checked == [1]


@pytest.mark.parametrize("entry", ENTRIES)
def test_the_floor_counts_stencil_updates(entry):
    """40 visibilities x 7**2: at the floor the GPU runs the call, above it
    the CPU path; an empty call is empty whatever the floor."""
    call = gc.base_call(entry)
    updates = 2 * 5 * 2 * 2 * 7**2
    assert gpu_grid._bind(entry, call.args, call.kwargs).updates == updates
    reasons = [_reason(call, f) for f in (0, updates, updates + 1, 2**25)]
    assert reasons == [None, None, "floor", "floor"]
    empty = next(row for row in gc.CORPUS if row.name == "no_rows").call(entry)
    assert [_reason(empty, f) for f in (0, 2**25)] == ["empty", "empty"]


@pytest.mark.parametrize("entry", ENTRIES)
def test_the_routing_rules_and_their_order(monkeypatch, entry):
    permuted = _changed(entry, pol_map=lambda m, c: m[::-1].copy())
    repeated = _changed(entry, pol_map=np.zeros(2, np.int64))
    assert _reason(permuted, 0) == _reason(repeated, 0) == "pol_map"
    assert _reason(permuted, 2**25) == "floor"  # the floor first
    monkeypatch.setattr(gpu_grid, "CHUNK_SAMPLES", 1)  # rows of 2 channels
    assert _reason(gc.base_call(entry), 0) == "shape"
    monkeypatch.setattr(gpu_grid, "CHUNK_SAMPLES", 2)
    assert _reason(gc.base_call(entry), 0) is None
    if entry in GRID_ENTRIES:
        nan = _changed(entry, normalization=np.full((2, 2, 2), np.nan))
        assert _reason(nan, 0) == "nan"
        nan_grid = _changed(entry, grid=lambda g, c: np.where(g == g, np.nan, g))
        assert _reason(nan_grid, 0) is None  # found on the device, not before
        empty = next(row for row in gc.CORPUS if row.name == "no_rows").call(entry)
        empty.values["normalization"][...] = np.nan
        assert _reason(empty, 0) == "empty"


# ---------------------------------------------------------------- the CPU path
def _routed_case(seed=7):
    """A small random call that the GPU takes at floor 0 (arange
    polarizations, NaN, infinite and zero data among the samples)."""
    return gc.random_case(
        seed, "mixed", support=7, oversampling=100, plane=(64, 64), arange_pols=True
    )


GRID_PAIRS = [(e, g, v) for e in GRID_ENTRIES for g, v in DTYPES[e]]


@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize(
    "entry, grid_dtype, vis_dtype",
    GRID_PAIRS,
    ids=[f"{e}-{np.dtype(g).name}-{np.dtype(v).name}" for e, g, v in GRID_PAIRS],
)
def test_routed_grid_calls_are_ref1_without_grid_fast(
    default_floor,
    no_fast,
    no_device_run,
    reports,
    resolved,
    entry,
    grid_dtype,
    vis_dtype,
    threads,
):
    """Below the floor (the default): grid=ref1 at any thread count, bit for
    bit (NaN bits included), on the arguments as given."""
    case = _routed_case()
    call = case.call(entry, grid_dtype, vis_dtype, threads)
    expected = case.call(entry, grid_dtype, vis_dtype, threads)
    assert call.run(GPU[entry]) is None
    expected.run(REF1[entry])
    _assert_written(entry, call, expected)
    assert [(e, name) for e, name, _, _ in resolved] == [(entry, "ref1")]
    assert _as_given(resolved[0], call)
    assert reports == [("grid", "routed", {"reason": "floor", "cpu_path": "ref1"})]


DEGRID_PAIRS = DTYPES["anti_alias_degrid"]


@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize(
    "grid_dtype, vis_dtype",
    DEGRID_PAIRS,
    ids=[f"{np.dtype(g).name}-{np.dtype(v).name}" for g, v in DEGRID_PAIRS],
)
def test_a_routed_degrid_is_the_reference_as_given_without_grid_fast(
    default_floor,
    no_fast,
    no_device_run,
    reports,
    resolved,
    grid_dtype,
    vis_dtype,
    threads,
):
    """The reference with the threads given, and so its bits at one thread
    (the degrid is deterministic)."""
    entry, case = "anti_alias_degrid", _routed_case(8)
    call = case.call(entry, grid_dtype, vis_dtype, threads)
    one_thread = case.call(entry, grid_dtype, vis_dtype, 1)
    call.run(GPU[entry])
    one_thread.run(REFERENCE[entry])
    _assert_written(entry, call, one_thread)
    assert [(e, name) for e, name, _, _ in resolved] == [(entry, "ref")]
    assert _as_given(resolved[0], call)
    assert reports == [("grid", "routed", {"reason": "floor", "cpu_path": "ref"})]


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_declined_call_is_the_reference_as_given_without_grid_fast(
    floor_zero, no_fast, no_device_run, reports, resolved, entry
):
    """A list ``n_uv``, at 6 threads: the reference gets the call's own
    arguments (the list and the thread count included)."""
    call = _changed(entry, n_uv=[64, 64], processing_function_threads=6)
    call.run(GPU[entry])
    assert [(e, name) for e, name, _, _ in resolved] == [(entry, "ref")]
    assert _as_given(resolved[0], call)
    assert reports == [("grid", "declined", {"reason": "n_uv", "cpu_path": "ref"})]


def test_a_missing_grid_fast_is_logged_once(default_floor, no_fast, caplog):
    with caplog.at_level(logging.WARNING, logger="astroviper.kernels"):
        for entry in ENTRIES:
            gc.base_call(entry).run(GPU[entry])
            gc.base_call(entry).run(GPU[entry])
    warnings = [r for r in caplog.records if "grid=fast is not available" in r.message]
    assert len(warnings) == 1
    assert gpu_grid._fast is False


def _stand_in(takes=True, raises=None):
    """A stand-in for grid=fast's raw entries: each records its call and
    returns ``"fast"`` having run ref1 (``takes``), returns ``DECLINED``
    having run nothing, or raises ``raises``."""
    calls = []

    def entry_of(name):
        def run(*args, **kwargs):
            calls.append(name)
            if raises is not None:
                raise raises
            if not takes:
                return "declined"
            REF1[name](*args, **kwargs)
            return "fast"

        return run

    fast = types.SimpleNamespace(DECLINED="declined", calls=calls)
    for name in ENTRIES:
        setattr(fast, name, entry_of(name))
    return fast


@pytest.mark.parametrize("entry", ENTRIES)
def test_the_cpu_path_asks_grid_fast_first(
    default_floor, monkeypatch, reports, resolved, entry
):
    """Routed and declined calls go to grid=fast's raw entry; the path, reason
    and cpu_path are reported before it runs and again after it returns, and
    a call it declines runs the reference as given."""
    fast = _stand_in(takes=True)
    monkeypatch.setattr(gpu_grid, "_fast", fast)
    routed, expected = gc.base_call(entry, threads=6), gc.base_call(entry, threads=1)
    routed.run(GPU[entry])
    expected.run(REF1[entry])
    _assert_written(entry, routed, expected)
    declined = _changed(entry, n_uv=[32, 32])
    declined.run(GPU[entry])
    assert fast.calls == [entry, entry] and resolved == []
    taken = {"cpu_path": "fast"}
    assert reports == [
        ("grid", "routed", {"reason": "floor"} | taken),
        ("grid", "routed", {"reason": "floor"} | taken),
        ("grid", "declined", {"reason": "n_uv"} | taken),
        ("grid", "declined", {"reason": "n_uv"} | taken),
    ]

    reports.clear()
    fast = _stand_in(takes=False)
    monkeypatch.setattr(gpu_grid, "_fast", fast)
    call, reference = gc.base_call(entry), gc.base_call(entry)
    call.run(GPU[entry])
    reference.run(REFERENCE[entry])
    _assert_written(entry, call, reference)
    assert fast.calls == [entry] and [(e, n) for e, n, *_ in resolved] == [
        (entry, "ref")
    ]
    assert reports == [
        ("grid", "routed", {"reason": "floor", "cpu_path": "fast"}),
        ("grid", "routed", {"reason": "floor", "cpu_path": "ref"}),
    ]


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_keyword_isa_is_declined_to_the_reference_not_grid_fast(
    floor_zero, no_device_run, monkeypatch, reports, resolved, entry
):
    """A keyword ``isa``, which the reference does not take, is declined and
    runs the reference, which raises its ``TypeError`` and writes nothing; it
    never reaches grid=fast's raw entries, whose own option it would be."""

    def with_isa(function):
        return lambda *args, **kwargs: function(*args, isa="generic", **kwargs)

    fast = _stand_in(takes=True)
    monkeypatch.setattr(gpu_grid, "_fast", fast)
    got = gc.outcome(with_isa(GPU[entry]), gc.base_call(entry))
    expected = gc.outcome(with_isa(REFERENCE[entry]), gc.base_call(entry))
    assert got[0] is not None and got[0][0] == "TypeError"
    _same_outcome(got, expected)
    untouched = gc.base_call(entry).arrays()
    assert [n for n, a in got[1].items() if not gc.same_bits(a, untouched[n])] == []
    assert fast.calls == [] and [(e, n) for e, n, *_ in resolved] == [(entry, "ref")]
    assert reports == [("grid", "declined", {"reason": "arguments", "cpu_path": "ref"})]


def test_a_failing_cpu_path_keeps_its_report(
    default_floor, monkeypatch, reports, resolved
):
    monkeypatch.setattr(gpu_grid, "_fast", _stand_in(raises=MemoryError("scratch")))
    with pytest.raises(MemoryError, match="scratch"):
        gc.base_call("anti_alias_grid").run(GPU["anti_alias_grid"])
    assert resolved == []
    assert reports == [("grid", "routed", {"reason": "floor", "cpu_path": "fast"})]


def test_the_trace_line_has_the_path_reason_and_cpu_path(
    default_floor, no_fast, tmp_path
):
    """Through the switch's traced call (``_switch._call_traced``, which a
    hooked shim makes): a reason and cpu_path on every CPU-path line, and a
    declined call that the reference refuses keeps its path with the
    reference's error (P4)."""

    def traced(entry, call):
        return _switch._call_traced(
            str(tmp_path), "grid", entry, "gpu", GPU[entry], call.args, call.kwargs
        )

    traced("anti_alias_grid", gc.base_call("anti_alias_grid", threads=6))
    traced("anti_alias_degrid", gc.base_call("anti_alias_degrid", threads=0))
    traced(
        "anti_alias_grid_uv_sampling",
        _changed("anti_alias_grid_uv_sampling", n_uv=[32, 32]),
    )
    with pytest.raises(TypeError, match="incompatible function arguments"):
        traced(
            "anti_alias_grid",
            _changed("anti_alias_grid", processing_function_threads="x"),
        )
    (path,) = tmp_path.glob(f"kernels-{socket.gethostname()}-*.jsonl")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [
        (r["entry"], r["impl"], r["path"], r["reason"], r["cpu_path"], r["error"])
        for r in records
    ] == [
        ("anti_alias_grid", "gpu", "routed", "floor", "ref1", None),
        ("anti_alias_degrid", "gpu", "routed", "floor", "ref", None),
        ("anti_alias_grid_uv_sampling", "gpu", "declined", "n_uv", "ref", None),
        (
            "anti_alias_grid",
            "gpu",
            "declined",
            "processing_function_threads",
            "ref",
            "TypeError",
        ),
    ]


# ---------------------------------------------------------------- the GPU's calls
@pytest.mark.parametrize("entry", ENTRIES)
def test_a_call_the_gpu_takes_reaches_the_device_run_as_given(
    floor_zero, monkeypatch, entry
):
    """The bound call holds the caller's own arrays (no conversion, no copy:
    complex64 visibilities stay complex64, U3), ``delta_lm``'s values as the
    binding casts them, and the scalars, with the floor (0, which turns the
    transfer rule off); at the default floor nothing reaches the device
    run."""
    runs = []
    monkeypatch.setattr(gpu_grid, "_run", lambda *run: runs.append(run))
    call = gc.base_call(
        entry, C64, C64 if entry != "anti_alias_grid_uv_sampling" else C128, 6
    )
    call.values["delta_lm"] = call.values["delta_lm"].astype(np.float32)
    call.values["interpolation"] = 2
    assert call.run(GPU[entry]) is None
    ((bound, floor, limit),) = runs
    assert floor == 0 and limit == ("bytes", LIMIT)
    v = call.values
    assert bound.entry == entry
    for field, name in [
        ("grid", "grid"),
        ("normalization", "normalization"),
        ("vis", "vis_data"),
        ("weight", "weight"),
        ("uvw", "uvw"),
        ("frequency_coord", "frequency_coord"),
        ("frequency_map", "frequency_map"),
        ("time_map", "time_map"),
        ("pol_map", "pol_map"),
        ("cgk_1D", "cgk_1D"),
    ]:
        assert getattr(bound, field) is v.get(name), field
    assert (bound.dl, bound.dm) == tuple(float(x) for x in v["delta_lm"])
    assert type(bound.dl) is float
    assert (bound.support, bound.oversampling, bound.interpolation, bound.threads) == (
        7,
        10,
        2,
        6,
    )
    assert bound.shape == (2, 5, 2, 2) and bound.visibilities == 40
    monkeypatch.setattr(gpu_grid, "_fast", False)  # the CPU path without grid=fast
    gc.base_call(entry).run(getattr(gpu_grid, entry))  # the default floor
    assert len(runs) == 1


IMPORT = """
import json, sys
import numpy, astroviper
before = set(sys.modules)
import astroviper._kernels.gpu.grid
print("RESULT", json.dumps(sorted(set(sys.modules) - before)))
"""


def test_importing_the_module_imports_neither_cupy_nor_a_fast_module(run_python):
    new = json.loads(run_python("-c", IMPORT).rpartition("RESULT ")[2])
    gpu_libraries = [m for m in new if m.partition(".")[0] in ("cuda", "nvidia")]
    assert [m for m in new if m.startswith("cupy")] == [] and gpu_libraries == []
    assert {m for m in new if m.startswith("astroviper")} == {
        "astroviper._kernels",
        "astroviper._kernels._switch",
        "astroviper._kernels.gpu",
        "astroviper._kernels.gpu._runtime",
        "astroviper._kernels.gpu.grid",
    }


# ---------------------------------------------------------------- the degrid on the GPU
DEGRID = "anti_alias_degrid"
PAIR_IDS = [f"{np.dtype(g).name}-{np.dtype(v).name}" for g, v in DEGRID_PAIRS]


@pytest.fixture(scope="module")
def device():
    """The CUDA device: the tests that use it skip without CuPy or a device."""
    try:
        return _runtime.require_device()
    except RuntimeError as e:
        pytest.skip(f"no GPU: {e}")


@pytest.fixture
def on_gpu(device, floor_zero, no_fast, reports):
    """Every call that the GPU can take goes to it, its CPU path is the
    reference (grid=fast blocked); the module's reports."""
    return reports


def _final(reports):
    """``(path, fields)`` of the last report: the call's trace line."""
    kernel, path, fields = reports[-1]
    assert kernel == "grid"
    return path, fields


def _check_degrid(case, grid_dtype, vis_dtype, threads):
    """Degrid ``case`` with the GPU's entry at ``threads`` threads: every
    array of the call has the bits it has after the reference's call at one
    thread (the inputs unchanged, ``vis_data`` written). Returns both calls."""
    call = case.call(DEGRID, grid_dtype, vis_dtype, threads)
    expected = case.call(DEGRID, grid_dtype, vis_dtype, 1)
    assert call.run(GPU[DEGRID]) is None
    expected.run(REFERENCE[DEGRID])
    got, want = call.arrays(), expected.arrays()
    assert [name for name in want if not gc.same_bits(got[name], want[name])] == []
    return call, expected


def _wrote_nan(case, grid_dtype, vis_dtype, expected):
    """Whether the reference wrote a NaN over a value that had none."""
    before = case.call(DEGRID, grid_dtype, vis_dtype).values["vis_data"]
    after = expected.values["vis_data"]
    return bool((np.isnan(after) & ~np.isnan(before)).any())


def _check_path(reports, case, grid_dtype, vis_dtype, expected):
    """A one-chunk call: the GPU's (no reason, no ``cpu_from_row``), or
    routed for its NaN when the reference wrote one."""
    path, fields = _final(reports)
    if _wrote_nan(case, grid_dtype, vis_dtype, expected):
        assert (path, fields) == ("routed", {"reason": "nan", "cpu_path": "ref"})
    else:
        assert path == "gpu" and "reason" not in fields and "cpu_from_row" not in fields


def _check_wrote(reports, case, grid_dtype, vis_dtype, expected):
    """The call is not empty: it places samples (a box) and the reference
    writes visibilities."""
    before = case.call(DEGRID, grid_dtype, vis_dtype).values["vis_data"]
    assert not gc.same_bits(expected.values["vis_data"], before)
    assert _final(reports)[1].get("box_bytes", 1) > 0


DEGRID_CORPUS = [gc.gpu_corpus_case(seed) for seed in range(12)]


@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize("grid_dtype, vis_dtype", DEGRID_PAIRS, ids=PAIR_IDS)
@pytest.mark.parametrize("seed", range(len(DEGRID_CORPUS)))
def test_the_degrid_corpus_is_the_reference_bit_for_bit(
    on_gpu, seed, grid_dtype, vis_dtype, threads
):
    case = DEGRID_CORPUS[seed]
    _, expected = _check_degrid(case, grid_dtype, vis_dtype, threads)
    _check_path(on_gpu, case, grid_dtype, vis_dtype, expected)
    _check_wrote(on_gpu, case, grid_dtype, vis_dtype, expected)


#: Degrid cases that cover each support, oversampling, interpolation and
#: polarization count of the random corpus (grid-gpu section 10.1) on its
#: grids (64 x 64, 129 x 130 and 512 x 512), each in one dtype pair (the four
#: in turn): (support, oversampling, interpolation, n_pol, plane, kind).
DEGRID_COVER = [
    (1, 1, 0, 1, (64, 64), "base"),
    (2, 3, 1, 2, (129, 130), "mixed"),
    (3, 100, 2, 4, (64, 64), "nan_heavy"),
    (5, 10000, -1, 1, (129, 130), "inf"),
    (7, 1, 1, 2, (512, 512), "base"),
    (8, 3, 0, 2, (64, 64), "zero_weights"),
    (9, 100, -1, 4, (129, 130), "mixed"),
    (13, 10000, 1, 1, (512, 512), "base"),
    (32, 3, 2, 1, (64, 64), "nan_heavy"),
    (32, 10000, 1, 4, (129, 130), "base"),
    (13, 100, 0, 4, (64, 64), "mixed"),
    (1, 10000, 1, 2, (129, 130), "inf"),
]


@pytest.mark.parametrize(
    "index",
    range(len(DEGRID_COVER)),
    ids=[f"S{c[0]}-os{c[1]}-i{c[2]}-P{c[3]}-{c[4][0]}" for c in DEGRID_COVER],
)
def test_the_degrid_covers_the_supports_oversamplings_and_lookups(on_gpu, index):
    support, oversampling, interpolation, n_pol, plane, kind = DEGRID_COVER[index]
    rng = np.random.default_rng(index)
    rows = (int(rng.integers(1, 5)), int(rng.integers(5, 40)), int(rng.integers(1, 4)))
    case = gc.random_case(
        900 + index,
        kind,
        support=support,
        oversampling=oversampling,
        interpolation=interpolation,
        plane=plane,
        rows=(*rows, n_pol),
        arange_pols=True,
    )
    if support == 1:  # the production-shaped table is all zero (its last cell)
        case.cgk_1D = 0.5 + 0.5 * np.cos(np.linspace(0.0, 1.5, case.cgk_1D.size))
    # A cell size other than 1 / m: then the uv scale's rounding depends on
    # the order of its operations (with 1 / m every order gives the same).
    case.delta_lm = case.delta_lm * 1.0000123
    grid_dtype, vis_dtype = DEGRID_PAIRS[index % len(DEGRID_PAIRS)]
    for threads in THREADS:
        _, expected = _check_degrid(case, grid_dtype, vis_dtype, threads)
        _check_path(on_gpu, case, grid_dtype, vis_dtype, expected)
        _check_wrote(on_gpu, case, grid_dtype, vis_dtype, expected)


@pytest.mark.parametrize("grid_dtype, vis_dtype", DEGRID_PAIRS, ids=PAIR_IDS)
@pytest.mark.parametrize("name", list(gc.EDGE_CASES))
def test_the_degrid_edge_cases_are_the_reference_bit_for_bit(
    on_gpu, name, grid_dtype, vis_dtype
):
    """Stencils on and over every edge, u and v NaN, infinite and 1e300,
    offsets of half a cell, zero edge values, complex64 extremes, initial
    grids of -0.0, subnormals, infinities and 1e308, and the hot spot."""
    case = gc.edge_case(name)
    _, expected = _check_degrid(case, grid_dtype, vis_dtype, 6)
    _check_path(on_gpu, case, grid_dtype, vis_dtype, expected)


def test_a_nan_result_runs_the_call_on_the_cpu_path(on_gpu, resolved):
    """Infinite grid cells under a zero kernel value: the reference writes
    NaNs, so the GPU's one chunk is not written and the reference runs the
    call as given."""
    case = gc.edge_case("accumulation")
    call, expected = _check_degrid(case, C128, C128, 1)
    assert _wrote_nan(case, C128, C128, expected)
    assert _final(on_gpu) == ("routed", {"reason": "nan", "cpu_path": "ref"})
    assert [(e, name) for e, name, _, _ in resolved] == [(DEGRID, "ref")]
    assert _as_given(resolved[0], call)


def _nan_payloads(model):
    """``model`` with NaNs in one part or both, some with payloads."""
    model = model.copy()
    parts = model.view(np.float64).reshape(-1)
    parts[0::12] = np.nan
    parts[5::12] = np.nan
    parts[9::24] = np.uint64(0x7FF4DEAD0000BEEF).view(np.float64)  # signalling
    parts[3::24] = np.uint64(0xFFF8000000C0FFEE).view(np.float64)
    return model


@pytest.mark.filterwarnings("ignore:invalid value encountered in cast:RuntimeWarning")
def test_a_nan_current_value_is_left_as_it_is(on_gpu):
    """A NaN in one part or both, signalling and with payloads (narrowed to
    complex64 as NumPy narrows them): the bits stay, and the other
    correlations are written."""
    case = gc.edge_case("edges")
    case.model_vis = _nan_payloads(case.model_vis)
    for grid_dtype, vis_dtype in DEGRID_PAIRS:
        call, _ = _check_degrid(case, grid_dtype, vis_dtype, 1)
        before = case.call(DEGRID, grid_dtype, vis_dtype).values["vis_data"]
        nan = np.isnan(before)
        assert nan.any() and gc.same_bits(call.values["vis_data"][nan], before[nan])
        assert _final(on_gpu)[0] == "gpu"


def _signs_case():
    """S = 1, os = 8, linear: a stencil's one kernel value along an axis is
    positive for an offset within a quarter cell and negative beyond 5/16 of
    a cell, so its kernel sum (the product of its u and v values) is negative
    where one offset is small and the other large."""
    rng = np.random.default_rng(16)
    positions = rng.uniform(-6.0, 6.0, (64, 2))
    table = np.array([1.0, 1.0, 0.5, -0.5, -1.0, -1.0, -1.0, -1.0])
    return gc._edge("signs", positions, support=1, oversampling=8, cgk_1D=table)


@pytest.mark.parametrize("table", ["zero", "nan", "signs"])
def test_a_kernel_sum_that_is_not_positive_writes_nothing(on_gpu, table):
    """A zero table (every sum 0) and a NaN one (every sum NaN) write no
    visibility; a table of both signs writes those whose sum is positive."""
    case = gc.edge_case("edges")
    if table == "signs":
        case = _signs_case()
    else:
        case.cgk_1D = np.full_like(case.cgk_1D, 0.0 if table == "zero" else np.nan)
    for grid_dtype, vis_dtype in DEGRID_PAIRS:
        call, _ = _check_degrid(case, grid_dtype, vis_dtype, 1)
        before = case.call(DEGRID, grid_dtype, vis_dtype).values["vis_data"]
        after = call.values["vis_data"]
        kept = (gc.bits(after) == gc.bits(before)).reshape(-1, 2).all(axis=1)
        assert kept.all() if table != "signs" else (kept.any() and not kept.all())
        assert _final(on_gpu)[0] == "gpu"


HALF_OFFSETS = [name for name in gc.EDGE_CASES if name.startswith("half_offsets")]


@pytest.mark.parametrize("name", HALF_OFFSETS)
def test_offsets_of_half_a_cell_with_the_shortest_table(on_gpu, name):
    """Offsets of exactly +0.5 and an ulp inside either side, nearest (at os =
    1 too) and linear, with the shortest table that the GPU takes."""
    case = gc.edge_case(name)
    length = gpu_grid._table_length(case.support, case.oversampling, case.interpolation)
    case.cgk_1D = gc.kernel_table(
        case.support, case.oversampling, case.interpolation, length
    )
    for grid_dtype, vis_dtype in DEGRID_PAIRS:
        _check_degrid(case, grid_dtype, vis_dtype, 1)
        assert _final(on_gpu)[0] == "gpu"


def _scale_case():
    """A 129 x 130 grid (S = 7, os = 10000, linear) and cell sizes other than
    1 / m, with 3 channels whose uv scales ``-(f * dl * m) / c`` round
    differently when the products are taken in another order, and 40 samples
    whose stencils touch the grid's first rows and columns: there an ulp of u
    or v is an ulp of the offset, so the order of the reference's products
    shows in the bits."""
    m_u, m_v, c = 129, 130, gc.C
    dl, dm = -1.0000123 / m_u, 1.0000321 / m_v
    freq = [
        f
        for f in 1.0e9 + 7919.0 * np.arange(4000)
        if -(f * dl * m_u) / c != -(f * (dl * m_u)) / c
        and -(f * dm * m_v) / c != -(f * (dm * m_v)) / c
    ][:3]
    assert len(freq) == 3
    freq = np.array(freq)
    rng = np.random.default_rng(130)
    shape, planes = (1, 40, 3, 2), (1, 1, 2, m_u, m_v)
    uvw = np.zeros((1, 40, 3))
    scale_u, scale_v = -(freq[0] * dl * m_u) / c, -(freq[0] * dm * m_v) / c
    uvw[0, :, 0] = (rng.uniform(3.3, 9.0, 40) - m_u // 2) / scale_u
    uvw[0, :, 1] = (rng.uniform(3.3, 9.0, 40) - m_v // 2) / scale_v
    return gc.Case(
        name="uv_scale",
        grid=rng.standard_normal(planes) + 1j * rng.standard_normal(planes),
        normalization=np.ones(planes[:3]),
        vis=rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        model_vis=rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        uvw=uvw,
        frequency_coord=freq,
        frequency_map=np.zeros(3, np.int64),
        time_map=np.zeros(1, np.int64),
        pol_map=np.arange(2, dtype=np.int64),
        weight=np.ones(shape),
        cgk_1D=gc.kernel_table(7, 10000, 1),
        delta_lm=np.array([dl, dm]),
        support=7,
        oversampling=10000,
        interpolation=1,
    )


def test_the_uv_scale_is_the_references_to_the_bit(on_gpu):
    case = _scale_case()
    for grid_dtype, vis_dtype in DEGRID_PAIRS:
        _, expected = _check_degrid(case, grid_dtype, vis_dtype, 1)
        assert _final(on_gpu)[0] == "gpu"
        _check_wrote(on_gpu, case, grid_dtype, vis_dtype, expected)


def test_subnormal_cells_and_results_are_not_flushed(on_gpu):
    """A grid of values about 1e-41 (subnormal as complex64) and visibilities
    that the degrid writes about as small: nothing is flushed to zero, by the
    widening of a complex64 cell or the narrowing of a result."""
    case = gc.edge_case("edges")
    case.grid = case.grid * 1e-41
    for grid_dtype, vis_dtype in DEGRID_PAIRS:
        call, expected = _check_degrid(case, grid_dtype, vis_dtype, 1)
        assert _final(on_gpu)[0] == "gpu"
        written = call.values["vis_data"]
        if vis_dtype == C64:
            tiny = np.abs(written.real) < np.finfo(np.float32).tiny
            assert (tiny & (written.real != 0)).any()  # subnormal results kept
        _check_wrote(on_gpu, case, grid_dtype, vis_dtype, expected)


def test_misaligned_arrays_and_a_taylor_view_are_taken(on_gpu):
    """The degrid's misaligned grid, visibilities and inputs, and a grid that
    is a Taylor-term view of a larger parent (as ``grid[:, t:t + 1]``)."""
    case = gc.edge_case("edges")
    for grid_dtype, vis_dtype in DEGRID_PAIRS:
        expected = case.call(DEGRID, grid_dtype, vis_dtype)
        expected.run(REFERENCE[DEGRID])
        misaligned = case.call(DEGRID, grid_dtype, vis_dtype)
        for name in (
            "grid",
            "vis_data",
            "uvw",
            "frequency_coord",
            "time_map",
            "cgk_1D",
        ):
            misaligned.values[name] = gc.misaligned(misaligned.values[name])
        taylor = case.call(DEGRID, grid_dtype, vis_dtype)
        parent, taylor.values["grid"] = gc.taylor_view(taylor.values["grid"])
        before = parent.copy()
        for call in (misaligned, taylor):
            call.run(GPU[DEGRID])
            assert _final(on_gpu)[0] == "gpu"
            assert gc.same_bits(call.values["vis_data"], expected.values["vis_data"])
        assert not misaligned.values["grid"].flags.aligned
        assert gc.same_bits(parent, before)


def _five_chunks(nan):
    """A degrid of 8 times x 640 baselines x 1 channel x 2 polarizations on a
    64 x 64 grid (S = 7, os = 10, linear; an exact uv scale): 5 chunks of 1,024
    rows at ``CHUNK_SAMPLES = 2**10``. Only the samples of chunk 3 (rows 3,072
    to 4,095, from time 4 baseline 512 on) reach the grid cells 21 to 27 cells
    from the centre along u and v, and the cell (24, 24) of polarization 0 is
    NaN when ``nan``."""
    rng = np.random.default_rng(35)
    n_time, n_baseline, shape = 8, 640, (8, 640, 1, 2)
    freq, delta_lm = gc.exact_geometry(64, 64, 1)
    uvw = np.zeros((n_time, n_baseline, 3))
    rows = uvw.reshape(-1, 3)
    rows[:, :2] = rng.uniform(-20.0, 10.0, (n_time * n_baseline, 2))
    rows[3072:4096, :2] = rng.uniform(22.0, 26.0, (1024, 2))
    rows[3072:3080, :2] = 24.0
    planes = (1, 1, 2, 64, 64)
    grid = rng.standard_normal(planes) + 1j * rng.standard_normal(planes)
    if nan:
        grid[0, 0, 0, 56, 56] = complex(np.nan, 0.0)
    return gc.Case(
        name=f"five_chunks-{nan}",
        grid=grid,
        normalization=np.ones(planes[:3]),
        vis=rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        model_vis=rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        uvw=uvw,
        frequency_coord=freq,
        frequency_map=np.zeros(1, np.int64),
        time_map=np.zeros(n_time, np.int64),
        pol_map=np.arange(2, dtype=np.int64),
        weight=np.ones(shape),
        cgk_1D=gc.kernel_table(7, 10, 1),
        delta_lm=delta_lm,
        support=7,
        oversampling=10,
        interpolation=1,
    )


@pytest.fixture
def small_chunks(monkeypatch):
    """Chunks of 2**10 samples (rows here)."""
    monkeypatch.setattr(gpu_grid, "CHUNK_SAMPLES", 2**10)


def _cpu_slices(resolved, call):
    """The CPU path's calls: ``(implementation, vis_data shape, uvw shape,
    time_map)``, each on views of the caller's arrays."""
    slices = []
    for entry, name, args, kwargs in resolved:
        assert entry == DEGRID and kwargs == {}
        assert np.shares_memory(args[1], call.values["vis_data"])
        assert np.shares_memory(args[2], call.values["uvw"])
        slices.append((name, args[1].shape, args[2].shape, args[5].tolist()))
    return slices


def test_a_nan_in_chunk_3_of_5_leaves_the_rest_to_the_cpu_path(
    on_gpu, resolved, small_chunks
):
    """Chunks 0 to 2 are the GPU's; the reference runs the rows from chunk 3
    on, as the rest of time 4 and then times 5 to 7: bit for bit the
    reference's."""
    case = _five_chunks(nan=True)
    for grid_dtype, vis_dtype in DEGRID_PAIRS:
        on_gpu.clear()
        resolved.clear()
        call, expected = _check_degrid(case, grid_dtype, vis_dtype, 6)
        assert _wrote_nan(case, grid_dtype, vis_dtype, expected)
        path, fields = _final(on_gpu)
        assert path == "gpu" and fields["chunks"] == 4
        assert (fields["reason"], fields["cpu_from_row"], fields["cpu_path"]) == (
            "nan",
            3072,
            "ref",
        )
        assert _cpu_slices(resolved, call) == [
            ("ref", (1, 128, 1, 2), (1, 128, 3), [0]),
            ("ref", (3, 640, 1, 2), (3, 640, 3), [0, 0, 0]),
        ]


@pytest.mark.parametrize("chunk", [0, 2])
def test_an_allocation_that_fails_in_a_chunk(
    on_gpu, resolved, small_chunks, monkeypatch, device, chunk
):
    """In chunk 2 the CPU path runs the rows from it on; in chunk 0 the call
    is routed: bit for bit the reference's either way."""
    allocate, calls = gpu_grid._Degridder._chunk_buffers, []

    def failing(self, first, end):
        calls.append(first)
        if len(calls) == chunk + 1:
            raise device.cp.cuda.memory.OutOfMemoryError(2**40, 0)
        return allocate(self, first, end)

    monkeypatch.setattr(gpu_grid._Degridder, "_chunk_buffers", failing)
    call, _ = _check_degrid(_five_chunks(nan=False), C128, C64, 1)
    path, fields = _final(on_gpu)
    if chunk == 0:
        assert (path, fields) == (
            "routed",
            {"reason": "does not fit", "cpu_path": "ref"},
        )
        assert len(resolved) == 1 and _as_given(resolved[0], call)
    else:
        assert path == "gpu" and fields["chunks"] == 2
        assert (fields["reason"], fields["cpu_from_row"]) == ("does not fit", 2048)
        assert _cpu_slices(resolved, call) == [
            ("ref", (1, 512, 1, 2), (1, 512, 3), [0]),
            ("ref", (4, 640, 1, 2), (4, 640, 3), [0, 0, 0, 0]),
        ]
    assert calls == [0, 1024, 2048][: chunk + 1]


@pytest.mark.parametrize("budget", ["one chunk", "after reclaim", "smaller", "none"])
def test_the_chunk_plan_fits_the_device_memory(
    on_gpu, resolved, monkeypatch, device, budget
):
    """``Device.available`` made to report a budget: the whole call in one
    chunk (its uvw kept from the extents pass) when it fits; one
    ``Device.reclaim`` when it does not, then the largest power-of-two chunk
    of samples down to ``MIN_CHUNK_SAMPLES`` that fits; else routed. Bit for
    bit the reference's every time."""
    monkeypatch.setattr(gpu_grid, "MIN_CHUNK_SAMPLES", 2**10)
    case = _five_chunks(nan=False)  # 5,120 rows of 2 complex128 visibilities
    _check_degrid(case, C128, C128, 1)
    aligned = gpu_grid._aligned
    # the box, the group table and the flags, then the chunk's uvw and visibilities
    call_bytes = aligned(_final(on_gpu)[1]["box_bytes"]) + 2 * aligned(1)
    resident = call_bytes + aligned(5120 * 32)  # the uvw already on the device
    whole = call_bytes + aligned(5120 * 24) + aligned(5120 * 32)
    rows_1024 = call_bytes + aligned(1024 * 24) + aligned(1024 * 32)
    before, after = {
        "one chunk": (resident, None),
        "after reclaim": (0, whole),
        "smaller": (rows_1024, None),
        "none": (0, None),
    }[budget]
    reclaims = []

    def reclaim():
        reclaims.append(1)
        return after is not None

    def available(limit=None):
        return (after if reclaims and after is not None else before), 0

    patch_device(monkeypatch, device, "available", available)
    patch_device(monkeypatch, device, "reclaim", reclaim)
    on_gpu.clear()
    _check_degrid(case, C128, C128, 1)
    path, fields = _final(on_gpu)
    if budget == "none":
        assert (path, fields) == (
            "routed",
            {"reason": "does not fit", "cpu_path": "ref"},
        )
    else:
        assert path == "gpu" and "reason" not in fields
        assert fields["chunks"] == (5 if budget == "smaller" else 1)
    assert len(reclaims) == (0 if budget == "one chunk" else 1)
    assert [name for _, name, _, _ in resolved] == (["ref"] if budget == "none" else [])


def test_a_cuda_error_raises_with_the_rows_written(
    on_gpu, small_chunks, monkeypatch, device
):
    """A failing launch of chunk 2: ``RuntimeError`` with ``rows_written``
    (chunks 0 and 1 are written, the later rows unchanged), no device memory
    kept, and the next call is right."""
    launch, degrids = gpu_grid._launch, []

    def failing(kernel, blocks, args):
        if len(args) == 19:  # a degrid launch
            degrids.append(blocks)
            if len(degrids) == 3:
                raise device.errors[1](700)
        launch(kernel, blocks, args)

    monkeypatch.setattr(gpu_grid, "_launch", failing)
    case = _five_chunks(nan=False)
    call, expected = case.call(DEGRID), case.call(DEGRID)
    expected.run(REFERENCE[DEGRID])
    before = call.values["vis_data"].copy()
    with pytest.raises(RuntimeError, match="grid=gpu: CUDA error") as raised:
        call.run(GPU[DEGRID])
    assert raised.value.rows_written == 2048
    assert any("its first 2048 of 5120 rows" in n for n in raised.value.__notes__)
    got = call.values["vis_data"].reshape(5120, -1)
    assert gc.same_bits(
        got[:2048], expected.values["vis_data"].reshape(5120, -1)[:2048]
    )
    assert gc.same_bits(got[2048:], before.reshape(5120, -1)[2048:])
    assert device.pool.free_bytes() == 0
    monkeypatch.setattr(gpu_grid, "_launch", launch)
    _check_degrid(case, C128, C128, 1)
    assert _final(on_gpu)[0] == "gpu"


def test_a_busy_device_routes_the_degrid_to_the_cpu_path(on_gpu, resolved, device):
    """Another thread holds the device lock (P6): the reference runs each call
    as given, which is the GPU's bits."""
    held, release = threading.Event(), threading.Event()

    def hold():
        with device.lock:
            held.set()
            release.wait(60)

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert held.wait(60)
        for grid_dtype, vis_dtype in DEGRID_PAIRS:
            _check_degrid(gc.edge_case("edges"), grid_dtype, vis_dtype, 6)
    finally:
        release.set()
        holder.join()
    busy = ("grid", "routed", {"reason": "device_busy", "cpu_path": "ref"})
    assert on_gpu == [busy] * len(DEGRID_PAIRS)
    assert [(e, name) for e, name, _, _ in resolved] == [(DEGRID, "ref")] * 4


def test_a_degrid_frees_its_device_memory_and_reports_its_work(on_gpu, device):
    used = device.pool.used_bytes()
    _check_degrid(DEGRID_CORPUS[3], C64, C128, 0)
    assert device.pool.used_bytes() == used and device.pool.free_bytes() == 0
    path, fields = _final(on_gpu)
    assert path == "gpu" and set(fields) == {
        "init_s",
        "device_s",
        "versions",
        "chunks",
        "box_bytes",
        "device_bytes",
    }
    assert fields["chunks"] == 1 and fields["versions"] == device.versions
    assert 0 < fields["box_bytes"] <= fields["device_bytes"]


def test_the_trace_line_of_a_degrid_on_the_gpu(
    device, floor_zero, no_fast, small_chunks, tmp_path
):
    """Through the switch's traced call: path ``"gpu"`` with the device's
    fields, and ``cpu_from_row`` with the reason and cpu_path for a degrid
    that the CPU path finished."""
    for call in (gc.base_call(DEGRID), _five_chunks(nan=True).call(DEGRID)):
        _switch._call_traced(
            str(tmp_path), "grid", DEGRID, "gpu", GPU[DEGRID], call.args, call.kwargs
        )
    (path,) = tmp_path.glob(f"kernels-{socket.gethostname()}-*.jsonl")
    first, second = (json.loads(line) for line in path.read_text().splitlines())
    assert (first["impl"], first["path"], first["chunks"]) == ("gpu", "gpu", 1)
    assert "cpu_from_row" not in first and "reason" not in first
    assert first["init_s"] >= 0 and first["device_s"] > 0 and first["box_bytes"] > 0
    assert (second["path"], second["chunks"], second["cpu_from_row"]) == (
        "gpu",
        4,
        3072,
    )
    assert (second["reason"], second["cpu_path"], second["error"]) == (
        "nan",
        "ref",
        None,
    )


#: The float conversions of the exact kernels (grid-gpu section 10.11): the
#: rounding narrowing, the exact widening, floor, the cast to int and back.
EXACT_CVT = (
    "cvt.rn.f32.f64",
    "cvt.f64.f32",
    "cvt.rmi.f64.f64",
    "cvt.rzi.s32.f64",
    "cvt.rn.f64.s32",
)


def _degrid_signatures(supports):
    """The kernels of every degrid signature of ``supports``."""
    names = [f"extents<{s}>" for s in supports]
    names += [
        f"degrid<{g}, {v}, {i}, {s}, {p}>"
        for g in ("float", "double")
        for v in ("float", "double")
        for i in (0, 1)
        for s in supports
        for p in (1, 2, 4)
    ]
    return names


#: The supports whose degrid signatures (every grid and visibility type,
#: lookup and polarization count) the PTX audit compiles per architecture:
#: those of the corpus at an RTX 3090's (the device of these tests), and at
#: the others one of each code shape (a single cell, an unrolled stencil and
#: a stencil past 16, whose rows are not unrolled), which have the same
#: helpers. (About 55 s of NVRTC for the corpus's 225 kernels, M.)
PTX_SUPPORTS = {arch: (1, 13, 32) for arch in ptx_audit.ARCHS} | {86: gc.SUPPORTS}


@pytest.mark.parametrize("arch", ptx_audit.ARCHS)
def test_the_degrid_ptx_is_exact(arch):
    """No ``.ftz``, ``fma`` or ``mad``; add, sub and mul only ``.rn``;
    ``div`` only ``div.rn.f64``; the float conversions only those of
    ``EXACT_CVT``; and no float ``abs``, ``neg``, ``min`` or ``max`` (the
    audit's ``NOT_EXACT``), as CuPy compiles the module (``-ftz=true``)."""
    ptx = ptx_audit.module_ptx(
        "grid_exact",
        _degrid_signatures(PTX_SUPPORTS[arch]),
        arch,
        prelude="exact_fp.cuh",
    )
    assert ptx_audit.violations(ptx, allow=("div.rn.f64",), cvt=EXACT_CVT) == []
    ops = {".".join(op) for op in ptx_audit.float_ops(ptx)}
    assert {"add.rn.f64", "mul.rn.f64", "sub.rn.f64", "div.rn.f64"} <= ops
    assert {"cvt.rn.f32.f64", "cvt.f64.f32"} <= ops


# ---------------------------------------------------------------- the gridder on the GPU
GRID_IDS = [f"{e}-{np.dtype(g).name}-{np.dtype(v).name}" for e, g, v in GRID_PAIRS]


def test_grid_gpu_selects_the_modules_entries():
    for entry in ENTRIES:
        assert impl("grid", entry, "gpu") is getattr(gpu_grid, entry)


def _parts(array):
    """A complex array as its real parts' array (re, im interleaved)."""
    array = np.ascontiguousarray(array)
    return array.view(array.real.dtype) if array.dtype.kind == "c" else array


def _check_grid(case, entry, grid_dtype, vis_dtype, threads):
    """Grid ``case`` with ``impl("grid", entry, "gpu")`` at ``threads``
    threads: every array of the call has the bits it has after ref1's call
    (the inputs unchanged; grid and normalization written). Returns both
    calls."""
    call = case.call(entry, grid_dtype, vis_dtype, threads)
    expected = case.call(entry, grid_dtype, vis_dtype, 1)
    assert call.run(impl("grid", entry, "gpu", **ON_GPU)) is None
    expected.run(REF1[entry])
    got, want = call.arrays(), expected.arrays()
    assert [name for name in want if not gc.same_bits(got[name], want[name])] == []
    return call, expected


def _made_nan(case, entry, grid_dtype, vis_dtype, expected):
    """Whether ref1 wrote a NaN into grid or normalization over a value that
    was not one."""
    before = case.call(entry, grid_dtype, vis_dtype).values
    return any(
        bool(
            (np.isnan(_parts(expected.values[n])) & ~np.isnan(_parts(before[n]))).any()
        )
        for n in gc.WRITTEN[entry]
    )


def _check_grid_path(reports, case, entry, grid_dtype, vis_dtype, expected):
    """The GPU's (no reason), or routed whole to ref1 for its NaN when ref1
    made one (the initial values here hold none). Returns the path."""
    path, fields = _final(reports)
    if _made_nan(case, entry, grid_dtype, vis_dtype, expected):
        assert (path, fields) == ("routed", {"reason": "nan", "cpu_path": "ref1"})
    else:
        assert path == "gpu" and "reason" not in fields and fields["box_bytes"] > 0
    return path


def _check_grid_wrote(case, entry, grid_dtype, vis_dtype, expected):
    """The call is not empty: ref1 changes the grid and the normalization."""
    before = case.call(entry, grid_dtype, vis_dtype).values
    for name in gc.WRITTEN[entry]:
        assert not gc.same_bits(expected.values[name], before[name]), name


#: The random corpus (``gc.gpu_corpus_case``, grids 64 x 64 and 129 x 130)
#: for both grid entries, each case in one dtype pair of its entry (the pairs
#: in turn, complex64 visibilities included: U3), so that the corpus compiles
#: one module per case and entry rather than per pair.
GRID_CORPUS = [
    (seed, entry, *DTYPES[entry][seed % len(DTYPES[entry])])
    for seed in range(len(DEGRID_CORPUS))
    for entry in GRID_ENTRIES
]


@pytest.mark.parametrize("threads", THREADS)
@pytest.mark.parametrize(
    "seed, entry, grid_dtype, vis_dtype",
    GRID_CORPUS,
    ids=[
        f"{s}-{e}-{np.dtype(g).name}-{np.dtype(v).name}" for s, e, g, v in GRID_CORPUS
    ],
)
def test_the_grid_corpus_is_ref1_bit_for_bit(
    on_gpu, seed, entry, grid_dtype, vis_dtype, threads
):
    case = DEGRID_CORPUS[seed]
    _, expected = _check_grid(case, entry, grid_dtype, vis_dtype, threads)
    _check_grid_path(on_gpu, case, entry, grid_dtype, vis_dtype, expected)
    _check_grid_wrote(case, entry, grid_dtype, vis_dtype, expected)


#: Grid cases that cover each support, oversampling, interpolation and
#: polarization count of the random corpus (grid-gpu section 10.1) on its
#: grids (64 x 64, 129 x 130 and 512 x 512), with data that make no NaN, so
#: that the GPU runs them all: (support, oversampling, interpolation, n_pol,
#: plane, kind).
GRID_COVER = [
    (1, 3, 1, 1, (64, 64), "base"),
    (2, 1, 0, 2, (129, 130), "zero_weights"),
    (3, 100, 2, 4, (512, 512), "base"),
    (5, 10000, -1, 2, (64, 64), "nan_heavy"),
    (7, 3, 1, 4, (129, 130), "base"),
    (8, 100, 0, 1, (512, 512), "zero_weights"),
    (9, 10000, 1, 2, (129, 130), "base"),
    (13, 1, -1, 4, (64, 64), "nan_heavy"),
    (13, 10000, 1, 2, (512, 512), "base"),
    (32, 100, 2, 1, (129, 130), "base"),
    (32, 3, 1, 4, (64, 64), "zero_weights"),
    (1, 10000, 0, 2, (512, 512), "nan_heavy"),
]


def _cover_case(index):
    support, oversampling, interpolation, n_pol, plane, kind = GRID_COVER[index]
    rng = np.random.default_rng(index)
    rows = (int(rng.integers(1, 5)), int(rng.integers(5, 40)), int(rng.integers(1, 4)))
    case = gc.random_case(
        700 + index,
        kind,
        support=support,
        oversampling=oversampling,
        interpolation=interpolation,
        plane=plane,
        rows=(*rows, n_pol),
        arange_pols=True,
    )
    if support == 1:  # the production-shaped table is all zero (its last cell)
        case.cgk_1D = 0.5 + 0.5 * np.cos(np.linspace(0.0, 1.5, case.cgk_1D.size))
    case.delta_lm = case.delta_lm * 1.0000123  # a uv scale whose order matters
    return case


@pytest.mark.parametrize("entry", GRID_ENTRIES)
@pytest.mark.parametrize(
    "index",
    range(len(GRID_COVER)),
    ids=[f"S{c[0]}-os{c[1]}-i{c[2]}-P{c[3]}-{c[4][0]}" for c in GRID_COVER],
)
def test_the_grid_covers_the_supports_oversamplings_and_lookups(on_gpu, index, entry):
    case = _cover_case(index)
    grid_dtype, vis_dtype = DTYPES[entry][index % len(DTYPES[entry])]
    for threads in THREADS:
        _, expected = _check_grid(case, entry, grid_dtype, vis_dtype, threads)
        assert (
            _check_grid_path(on_gpu, case, entry, grid_dtype, vis_dtype, expected)
            == "gpu"
        )
        _check_grid_wrote(case, entry, grid_dtype, vis_dtype, expected)


@pytest.mark.parametrize("entry, grid_dtype, vis_dtype", GRID_PAIRS, ids=GRID_IDS)
@pytest.mark.parametrize("name", list(gc.EDGE_CASES))
def test_the_grid_edge_cases_are_ref1_bit_for_bit(
    on_gpu, name, entry, grid_dtype, vis_dtype
):
    """Stencils on and over every edge, u and v NaN, infinite and 1e300,
    offsets of half a cell with the shortest tables, weights 0, -0.0, NaN,
    infinite, negative and subnormal, +-0 visibility parts, zero edge values
    onto -0.0 cells, complex64 narrowing to infinities and subnormals,
    initial grids and normalizations of -0.0, 5e-324, infinities and 1e308,
    and the hot spot: ref1's bits, on the GPU or (where ref1 makes a NaN)
    routed whole to ref1."""
    case = gc.edge_case(name)
    _, expected = _check_grid(case, entry, grid_dtype, vis_dtype, 6)
    _check_grid_path(on_gpu, case, entry, grid_dtype, vis_dtype, expected)


@pytest.mark.parametrize("entry, grid_dtype, vis_dtype", GRID_PAIRS, ids=GRID_IDS)
def test_words_that_no_sample_adds_to_keep_their_bits(
    on_gpu, entry, grid_dtype, vis_dtype
):
    """A grid and a normalization of -0.0, and polarization 1 skipped by
    every sample (weights +-0): its normalization word stays -0.0 (its terms
    are -0.0, which adds nothing), and so do its grid words, while
    polarization 0 is gridded; ref1's bits."""
    case = gc.edge_case("zero_vis")
    case.grid[...] = complex(-0.0, -0.0)
    case.normalization[...] = -0.0
    signs = np.where(np.arange(case.weight.shape[1]) % 2, 0.0, -0.0)
    case.weight[..., 1] = signs.reshape(1, -1, 1)
    _, expected = _check_grid(case, entry, grid_dtype, vis_dtype, 6)
    assert _final(on_gpu)[0] == "gpu"
    normalization = expected.values["normalization"]
    assert (
        np.signbit(normalization[..., 1]).all() and (normalization[..., 1] == 0).all()
    )
    assert (normalization[..., 0] > 0).all()


#: (support, polarizations) of the padding test: the supports smaller than
#: a tile's ``TILE_U`` rows, at each tile shape (4 x 8 for 1 polarization,
#: 4 x 4 for 2 and 4).
SMALL_SUPPORTS = list(itertools.product((1, 2, 3), (1, 2, 4)))


@pytest.mark.parametrize("entry", GRID_ENTRIES)
@pytest.mark.parametrize(
    "index", range(len(SMALL_SUPPORTS)), ids=[f"S{s}-P{p}" for s, p in SMALL_SUPPORTS]
)
def test_a_tiles_padding_entries_add_nothing(on_gpu, index, entry):
    """Supports 1 to 3 on a grid and a normalization of -0.0, with tiles of
    1, 2, 3 and 5 samples: the tile kernel pads each batch of keys to a
    multiple of ``U`` with entries that cover no cell, so the words that no
    sample adds to keep their -0.0; ref1's bits, on the GPU (the entry's
    dtype pairs in turn)."""
    support, n_pol = SMALL_SUPPORTS[index]
    corners = [(-8.0, -8.0), (-8.0, 4.0), (4.0, -8.0), (4.0, 4.0)]
    positions = [
        (u + 0.1 + 0.02 * i, v + 0.15 - 0.02 * i)
        for (u, v), samples in zip(corners, (1, 2, 3, 5), strict=True)
        for i in range(samples)
    ]
    case = gc._edge(
        f"padding-S{support}-P{n_pol}",
        positions,
        support=support,
        plane=(32, 32),
        n_pol=n_pol,
    )
    case.cgk_1D = 0.5 + 0.5 * np.cos(np.linspace(0.0, 1.5, case.cgk_1D.size))
    case.grid[...] = complex(-0.0, -0.0)
    case.normalization[...] = -0.0
    grid_dtype, vis_dtype = DTYPES[entry][index % len(DTYPES[entry])]
    _, expected = _check_grid(case, entry, grid_dtype, vis_dtype, 6)
    assert _final(on_gpu)[0] == "gpu"
    parts = _parts(expected.values["grid"])
    assert (parts != 0).any() and (np.signbit(parts) & (parts == 0)).any()


@pytest.mark.parametrize("entry, grid_dtype, vis_dtype", GRID_PAIRS, ids=GRID_IDS)
def test_subnormal_complex64_data_and_words_are_not_flushed(
    on_gpu, entry, grid_dtype, vis_dtype
):
    """Complex64 visibilities of about 1e-41 (subnormal floats, widened
    exactly; uv sampling: weights of about 1e-41) onto a grid of about 1e-41
    (a complex64 grid's words and sums subnormal): no NaN, no infinity, so the
    GPU runs it, with ref1's bits (CuPy compiles with -ftz=true)."""
    rng = np.random.default_rng(41)
    shape = (1, 40, 1, 2)
    tiny = rng.uniform(0.5, 2.0, shape) * 1e-41
    vis = (rng.uniform(-1.0, 1.0, shape) + 1j * rng.uniform(-1.0, 1.0, shape)) * 1e-41
    if entry == "anti_alias_grid":
        weight = np.full(shape, 1.5)
    else:
        weight = tiny
    case = gc._edge("subnormal", rng.uniform(-6, 6, (40, 2)), vis=vis, weight=weight)
    case.grid = case.grid * 1e-41
    call, expected = _check_grid(case, entry, grid_dtype, vis_dtype, 6)
    assert _final(on_gpu)[0] == "gpu"
    if vis_dtype == C64 and entry == "anti_alias_grid":
        parts = _parts(call.values["vis_data"])
        assert (np.abs(parts) < np.finfo(np.float32).tiny).all() and parts.all()
    if grid_dtype == C64:
        words = _parts(expected.values["grid"])
        before = _parts(case.call(entry, grid_dtype, vis_dtype).values["grid"])
        changed = words != before
        assert (
            changed.any() and (np.abs(words[changed]) < np.finfo(np.float32).tiny).any()
        )


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("entry", GRID_ENTRIES)
def test_a_nan_the_gpu_would_make_reruns_the_whole_call_on_ref1(
    on_gpu, resolved, entry
):
    """Infinite weights under zero kernel values: the flag discards the
    GPU's work, and ref1 runs the call as given, with no warning from the
    normalization's sums (inf - inf) on the host."""
    case = gc.edge_case("weights")
    call, expected = _check_grid(case, entry, C128, C128, 6)
    assert _made_nan(case, entry, C128, C128, expected)
    assert _final(on_gpu) == ("routed", {"reason": "nan", "cpu_path": "ref1"})
    assert [(e, name) for e, name, _, _ in resolved] == [(entry, "ref1")]
    assert _as_given(resolved[0], call)


@pytest.mark.parametrize("entry", GRID_ENTRIES)
def test_the_hot_spot_bits_do_not_depend_on_splits_windows_chunks_or_order(
    on_gpu, monkeypatch, entry
):
    """20,000 samples on the centre of a 128 x 128 grid (its busiest tile
    holds all of them): the same bits, ref1's, for every SPLIT_ENTRIES (0,
    4096, never), WINDOW_ENTRIES (7, 2**16), CHUNK_SAMPLES (2**10, 2**16,
    2**20) and the work items reversed."""
    case = gc.edge_case("hot_spot")
    expected = case.call(entry)
    expected.run(REF1[entry])
    heaviest_first = gpu_grid._item_order
    seen = {}
    for split, window, chunk, reverse in itertools.product(
        (0, 4096, 2**62), (7, 2**16), (2**10, 2**16, 2**20), (False, True)
    ):
        monkeypatch.setattr(gpu_grid, "SPLIT_ENTRIES", split)
        monkeypatch.setattr(gpu_grid, "WINDOW_ENTRIES", window)
        monkeypatch.setattr(gpu_grid, "CHUNK_SAMPLES", chunk)
        order = (lambda cost: heaviest_first(cost)[::-1]) if reverse else heaviest_first
        monkeypatch.setattr(gpu_grid, "_item_order", order)
        call = case.call(entry)
        assert call.run(impl("grid", entry, "gpu", **ON_GPU)) is None
        _assert_written(entry, call, expected)
        path, fields = _final(on_gpu)
        assert path == "gpu" and fields["chunks"] == -(-20000 // chunk)
        seen[split, window, chunk, reverse] = fields
    busiest = seen[0, 2**16, 2**20, False]["busiest_entries"]
    assert busiest == 20000  # every sample touches the centre's tile
    for chunk in (2**10, 2**16, 2**20):
        whole, split = seen[2**62, 2**16, chunk, False], seen[0, 2**16, chunk, False]
        # anti_alias_grid splits every tile in two at SPLIT_ENTRIES = 0
        assert split["items"] == whole["items"] * (
            2 if entry == "anti_alias_grid" else 1
        )
        assert seen[0, 7, chunk, False]["launches"] > split["launches"]


def _big_case():
    """A 512 x 512 x 2 call of 50,000 samples (10 times x 1,250 baselines x 4
    channels; support 13, oversampling 10000, linear), with up to 2 time and
    3 channel planes."""
    return gc.random_case(
        512,
        "base",
        support=13,
        oversampling=10000,
        interpolation=1,
        plane=(512, 512),
        rows=(10, 1250, 4, 2),
        arange_pols=True,
    )


@pytest.mark.parametrize("entry, grid_dtype, vis_dtype", GRID_PAIRS, ids=GRID_IDS)
def test_a_512_squared_call_of_50k_samples_runs_on_the_gpu(
    device, floor_zero, no_fast, tmp_path, entry, grid_dtype, vis_dtype
):
    """Through the switch's traced call (``impl("grid", entry, "gpu")``):
    ref1's bits, path ``"gpu"`` with the device's fields."""
    case = _big_case()
    call, expected = (
        case.call(entry, grid_dtype, vis_dtype, 6),
        case.call(entry, grid_dtype, vis_dtype, 1),
    )
    _switch._call_traced(
        str(tmp_path),
        "grid",
        entry,
        "gpu",
        impl("grid", entry, "gpu", **ON_GPU),
        call.args,
        call.kwargs,
    )
    expected.run(REF1[entry])
    _assert_written(entry, call, expected)
    (path,) = tmp_path.glob(f"kernels-{socket.gethostname()}-*.jsonl")
    (line,) = (json.loads(text) for text in path.read_text().splitlines())
    assert (line["impl"], line["path"], line["error"], line["chunks"]) == (
        "gpu",
        "gpu",
        None,
        1,
    )
    assert "reason" not in line and line["box_bytes"] > 0 and line["device_s"] > 0
    assert line["items"] >= line["launches"] >= 1 and line["busiest_entries"] >= 1
    assert line["init_s"] >= 0 and line["device_bytes"] > line["box_bytes"]


@pytest.mark.parametrize("entry", GRID_ENTRIES)
def test_chunks_and_fold_pieces_change_no_bit(on_gpu, monkeypatch, entry):
    """The 50,000-sample call in chunks of 2**12 samples (13 chunks, whose
    normalization terms continue each word's sum), and with the terms added
    in pieces of 7: ref1's bits."""
    case = _big_case()
    expected = case.call(entry)
    expected.run(REF1[entry])
    for chunk, piece in ((2**12, 2**16), (2**20, 7), (2**12, 7)):
        monkeypatch.setattr(gpu_grid, "CHUNK_SAMPLES", chunk)
        monkeypatch.setattr(gpu_grid, "FOLD_PIECE", piece)
        call = case.call(entry)
        assert call.run(impl("grid", entry, "gpu", **ON_GPU)) is None
        _assert_written(entry, call, expected)
        path, fields = _final(on_gpu)
        assert path == "gpu" and fields["chunks"] == -(-50000 // chunk)


@pytest.mark.parametrize("entry, grid_dtype, vis_dtype", GRID_PAIRS, ids=GRID_IDS)
def test_a_taylor_view_changes_only_its_slice(on_gpu, entry, grid_dtype, vis_dtype):
    """The accumulation case (initial -0.0, 5e-324, infinities, 1e308) into
    ``grid[:, 1:2]`` of a 3-term parent: the view gets ref1's bits, the rest
    of the parent keeps its bytes."""
    case = gc.edge_case("accumulation")
    expected = case.call(entry, grid_dtype, vis_dtype)
    expected.run(REF1[entry])
    call = case.call(entry, grid_dtype, vis_dtype)
    parent, call.values["grid"] = gc.taylor_view(call.values["grid"])
    before = parent.copy()
    assert call.run(impl("grid", entry, "gpu", **ON_GPU)) is None
    assert _final(on_gpu)[0] == "gpu"
    _assert_written(entry, call, expected)
    m_chan = call.values["grid"].shape[1]
    others = np.ones(parent.shape[1], bool)
    others[m_chan : 2 * m_chan] = False
    assert gc.same_bits(parent[:, others], before[:, others])


@pytest.mark.parametrize("grid_dtype", [C128, C64])
def test_complex64_visibilities_are_widened_exactly_on_the_gpu(on_gpu, grid_dtype):
    """U3: anti_alias_grid takes complex64 visibilities as they are (no
    copy, unchanged), with the bits of ref1 given them, which are those of
    ref1 given their exact complex128 widening."""
    entry, case = "anti_alias_grid", _cover_case(8)
    call = case.call(entry, grid_dtype, C64, 6)
    vis = call.values["vis_data"]
    before = vis.copy()
    assert call.run(impl("grid", entry, "gpu", **ON_GPU)) is None
    assert _final(on_gpu)[0] == "gpu"
    assert vis.dtype == C64 and gc.same_bits(vis, before)
    for widened in (False, True):
        expected = case.call(entry, grid_dtype, C64)
        if widened:
            expected.values["vis_data"] = expected.values["vis_data"].astype(C128)
        expected.run(REF1[entry])
        _assert_written(entry, call, expected)


@pytest.mark.parametrize("entry", GRID_ENTRIES)
def test_a_grid_call_frees_its_device_memory_and_reports_its_work(
    on_gpu, device, entry
):
    used = device.pool.used_bytes()
    _check_grid(_cover_case(4), entry, C128, C128, 0)
    assert device.pool.used_bytes() == used and device.pool.free_bytes() == 0
    path, fields = _final(on_gpu)
    assert path == "gpu" and set(fields) == {
        "init_s",
        "device_s",
        "versions",
        "chunks",
        "box_bytes",
        "device_bytes",
        "items",
        "launches",
        "busiest_entries",
    }
    assert fields["chunks"] == 1 and fields["versions"] == device.versions


@pytest.mark.parametrize("entry", GRID_ENTRIES)
def test_a_busy_device_routes_a_grid_call_to_ref1(on_gpu, resolved, device, entry):
    """Another thread holds the device lock (P6): ref1 runs the call as
    given, which is the GPU's bits."""
    held, release = threading.Event(), threading.Event()

    def hold():
        with device.lock:
            held.set()
            release.wait(60)

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert held.wait(60)
        _check_grid(_cover_case(4), entry, C64, C128, 6)
    finally:
        release.set()
        holder.join()
    assert on_gpu == [("grid", "routed", {"reason": "device_busy", "cpu_path": "ref1"})]
    assert [(e, name) for e, name, _, _ in resolved] == [(entry, "ref1")]


def _grid_signatures(supports):
    """The kernels of every grid and uv sampling signature of ``supports``."""
    names = ["tile_starts", "tile_of"]
    names += [f"extents<{s}>" for s in supports]
    names += [
        f"geometry<{v}, {i}, {s}, {p}, {psf}>"
        for v, psf in (("float", "false"), ("double", "false"), ("double", "true"))
        for i in (0, 1)
        for s in supports
        for p in (1, 2, 4)
    ]
    names += [f"tile_keys<4, {tv}, {s}>" for tv in (4, 8) for s in supports]
    names += [
        f"grid_tiles<{g}, 4, {tv}, {s}, {pb}, {psf}, 128, 4>"
        for g in ("float", "double")
        for tv, pb in ((8, 1), (4, 2))
        for s in supports
        for psf in ("false", "true")
    ]
    return names


def test_the_grid_kernels_ptx_constants_mirror_the_host():
    """The host's tile, batch and key constants are the source's."""
    source = _runtime.module_source("grid_exact")
    assert f"#define SAMPLE_BITS {gpu_grid._SAMPLE_BITS}\n" in source
    assert (gpu_grid.TILE_U, gpu_grid.BATCH, gpu_grid.U, gpu_grid._WARP) == (
        4,
        128,
        4,
        32,
    )
    assert gpu_grid.CHUNK_SAMPLES <= 2**gpu_grid._SAMPLE_BITS


#: Every support that the GPU runs, in four parts of eight, at each
#: architecture: every grid and uv sampling signature (grid-gpu 10.11).
GRID_PTX = [
    (arch, tuple(range(first, first + 8)))
    for arch in ptx_audit.ARCHS
    for first in range(1, gpu_grid.S_MAX + 1, 8)
]


@pytest.mark.parametrize(
    "arch, supports", GRID_PTX, ids=[f"{a}-S{s[0]}-{s[-1]}" for a, s in GRID_PTX]
)
def test_the_grid_ptx_is_exact(arch, supports):
    """As the degrid's (``test_the_degrid_ptx_is_exact``), for every grid
    and uv sampling signature of ``supports``: float adds only
    ``add.rn.f32``, no ``.ftz``, ``fma``, ``mad`` or float ``abs``, ``neg``,
    ``min`` or ``max``."""
    ptx = ptx_audit.module_ptx(
        "grid_exact",
        _grid_signatures(supports),
        arch,
        prelude="exact_fp.cuh",
    )
    assert ptx_audit.violations(ptx, allow=("div.rn.f64",), cvt=EXACT_CVT) == []
    ops = {".".join(op) for op in ptx_audit.float_ops(ptx)}
    assert {"add.rn.f64", "mul.rn.f64", "add.rn.f32", "cvt.rn.f32.f64"} <= ops
    assert "cvt.f64.f32" in ops  # complex64 visibilities, widened exactly


# ---------------------------------------------------------------- the gridder's limits
#: The subprocesses import the corpus from the repository root, whatever the
#: directory the session runs in.
ROOT = str(Path(__file__).resolve().parents[3])
PYTHONPATH = ROOT  # given to them as the fixture's keyword (Python's own variable)


def _positive_table(support, oversampling):
    """A kernel table of no zero (from 1 down to 0.25): every kernel value is
    positive, so an infinite datum makes infinite words, never NaN ones."""
    return np.linspace(1.0, 0.25, gc.table_length(support, oversampling, 1))


#: Samples whose stencils (S = 7) share no cell, along a 64-cell grid.
APART = [(8.0 * i - 28.0, (-1.0) ** i * 6.0 + 0.25 * i) for i in range(8)]


def _weights_case():
    """Weights 0, -0.0, NaN, +-inf, negative and subnormal, the two
    polarizations differing, each sample alone in its cells, with a table of
    no zero: +inf is polarization 0's only infinity and -inf polarization
    1's, so the GPU makes no NaN (anti_alias_grid skips the NaN and zero
    weights; uv sampling skips them too)."""
    weight = np.array(
        [
            (0.0, -0.0),
            (-0.0, 0.0),
            (np.nan, 1.0),
            (np.inf, 2.0),
            (1.5, -np.inf),
            (-1.5, -2.5),
            (5e-324, 1.0),
            (2.0, np.nan),
        ]
    ).reshape(1, 8, 1, 2)
    return gc._edge(
        "weights_on_gpu", APART, weight=weight, cgk_1D=_positive_table(7, 10)
    )


@pytest.mark.parametrize("entry, grid_dtype, vis_dtype", GRID_PAIRS, ids=GRID_IDS)
def test_weights_of_every_kind_run_on_the_gpu(on_gpu, entry, grid_dtype, vis_dtype):
    """Zero, -0.0 and NaN weights add nothing; infinite ones make infinite
    words and an infinite normalization of each sign; negative and
    subnormal ones add their products: ref1's bits, on the GPU."""
    case = _weights_case()
    _, expected = _check_grid(case, entry, grid_dtype, vis_dtype, 6)
    assert _final(on_gpu)[0] == "gpu"
    assert not _made_nan(case, entry, grid_dtype, vis_dtype, expected)
    normalization = expected.values["normalization"][0, 0]
    assert normalization[0] == np.inf and normalization[1] == -np.inf
    assert np.isinf(_parts(expected.values["grid"])).any()


def _narrowing_case():
    """Products that a complex64 grid narrows to +-inf and to subnormals, on
    a grid of -0.0, each sample alone in its cells: anti_alias_grid's data
    of +-3e38 (complex64 visibilities hold them) and 1e-41 times weights of
    1.5, uv sampling's weights of +-4.5e38 and 1.5e-41."""
    scale = np.array([3e38, -3e38, 1e-41, -1e-41, 1.0, 2e-45, 3e38, 1e-41])
    vis = np.repeat(scale * (1 - 0.5j), 2).reshape(1, 8, 1, 2)
    weight = np.full((1, 8, 1, 2), 1.5)
    case = gc._edge("narrowing", APART, vis=vis, weight=weight)
    case.grid[...] = complex(-0.0, -0.0)
    return case


@pytest.mark.parametrize("entry, grid_dtype, vis_dtype", GRID_PAIRS, ids=GRID_IDS)
def test_complex64_narrowing_to_infinities_and_subnormals_runs_on_the_gpu(
    on_gpu, entry, grid_dtype, vis_dtype
):
    """A complex64 grid's words become +-inf and subnormal (no NaN, so the
    GPU runs the call) with ref1's bits; a complex128 grid's stay finite."""
    case = _narrowing_case()
    if entry == "anti_alias_grid_uv_sampling":
        case.weight = (1.5 * case.vis.real).copy()
    _, expected = _check_grid(case, entry, grid_dtype, vis_dtype, 6)
    assert _final(on_gpu)[0] == "gpu"
    words = _parts(expected.values["grid"])
    tiny = np.finfo(np.float32).tiny
    if grid_dtype == C64:
        assert np.isposinf(words).any() and np.isneginf(words).any()
        assert ((np.abs(words) < tiny) & (words != 0)).any()
    else:
        assert np.isfinite(words).all()


@pytest.fixture
def copies(device, monkeypatch):
    """The 2-D copies of the calls (``memcpy2DAsync``: the box up, the
    write-back down), as ``(kind, dst, dpitch, src, spitch, width,
    height)``."""
    runtime, seen = device.cp.cuda.runtime, []
    copy = runtime.memcpy2DAsync

    def spy(dst, dpitch, src, spitch, width, height, kind, stream):
        seen.append((kind, dst, dpitch, src, spitch, width, height))
        return copy(dst, dpitch, src, spitch, width, height, kind, stream)

    monkeypatch.setattr(runtime, "memcpy2DAsync", spy)
    return seen


def _down(copies, device):
    """The device-to-host copies among ``copies``."""
    return [c for c in copies if c[0] == device.cp.cuda.runtime.memcpyDeviceToHost]


@pytest.fixture
def cpu_saw(monkeypatch):
    """What the CPU path found: per call that it ran, ``(name, grid,
    normalization)``, copies of the caller's two written arrays as they were
    when it started."""
    seen = []

    def spy(kernel, entry, name):
        function = impl(kernel, entry, name)

        def run(*args, **kwargs):
            seen.append((name, args[0].copy(), args[1].copy()))
            return function(*args, **kwargs)

        return run

    monkeypatch.setattr(gpu_grid, "impl", spy)
    return seen


def _nan_rule_case(kind, entry="anti_alias_grid"):
    """Two samples at one position (cell 32, 32 of a 64 x 64 grid, S = 7) and
    two further out (centres 42, 39 and 38, 45), with a table of no zero;
    ``kind`` makes ref1 write a NaN: ``"inf - inf"`` (data of +inf and -inf,
    or uv sampling's weights, in the same cells), ``"table"`` (NaN table
    values that every stencil reads), ``"grid"`` (a NaN in the initial grid
    at the first stencil's centre) or ``"grid, untouched cell"`` (one at
    cell 28, 28, in a tile that the first stencil touches but in no
    stencil; the real part, the uv sampling's word); any other ``kind`` none.
    The box spans rows 24 to 47 and columns 28 to 51."""
    case = gc._edge(
        f"nan_rule {kind}",
        [(0.3, -0.2), (0.3, -0.2), (10.25, 6.5), (5.5, 12.75)],
        cgk_1D=_positive_table(7, 10),
    )
    if kind == "inf - inf" and entry == "anti_alias_grid":
        case.vis[0, :2, 0, 0] = (complex(np.inf, 1.0), complex(-np.inf, 1.0))
    elif kind == "inf - inf":
        case.weight[0, :2, 0, 0] = (np.inf, -np.inf)
    elif kind == "table":
        case.cgk_1D[10:20] = np.nan
    elif kind == "grid":
        case.grid[0, 0, 0, 32, 32] = complex(np.nan, 1.0)
    elif kind == "grid, untouched cell":
        case.grid[0, 0, 1, 28, 28] = complex(np.nan, 2.0)
    return case


NAN_RULE = ["inf - inf", "table", "grid", "grid, untouched cell"]


@pytest.mark.parametrize("entry, grid_dtype, vis_dtype", GRID_PAIRS, ids=GRID_IDS)
@pytest.mark.parametrize("kind", NAN_RULE)
def test_a_nan_reruns_the_whole_call_on_ref1_with_nothing_written_first(
    on_gpu, copies, cpu_saw, device, kind, entry, grid_dtype, vis_dtype
):
    """The NaN rule: ``"routed"``/``"nan"``, ref1's bits, and ref1 found the
    caller's grid and normalization as they were: the GPU copied nothing
    back."""
    case = _nan_rule_case(kind, entry)
    call, expected = _check_grid(case, entry, grid_dtype, vis_dtype, 6)
    assert _final(on_gpu) == ("routed", {"reason": "nan", "cpu_path": "ref1"})
    written = [expected.values[name] for name in gc.WRITTEN[entry]]
    assert any(np.isnan(_parts(array)).any() for array in written)
    assert _down(copies, device) == []
    before = case.call(entry, grid_dtype, vis_dtype).values
    ((name, grid, normalization),) = cpu_saw
    assert name == "ref1" and gc.same_bits(grid, before["grid"])
    assert gc.same_bits(normalization, before["normalization"])


#: NaNs of a NaN rule case's grid outside every touched tile: (polarization,
#: u, v) outside the box, in the box beside the runs, and in a run (in a
#: tile of its band that no stencil touches), with their bits (a signalling
#: NaN and a negative one with payloads) as complex128 and complex64 parts.
OUTSIDE = [(0, 5, 5), (1, 26, 50), (0, 25, 30)]
NAN_BITS = {
    C128: (0x7FF0000000000123, 0xFFF8000000000042),
    C64: (0x7F800123, 0xFFC00042),
}


@pytest.mark.parametrize("entry, grid_dtype, vis_dtype", GRID_PAIRS, ids=GRID_IDS)
def test_nans_outside_the_touched_tiles_stay_on_the_gpu(
    on_gpu, copies, device, entry, grid_dtype, vis_dtype
):
    """They are neither read by a work item nor copied back except as the
    box holds them: path ``"gpu"``, every word ref1's, the NaNs' bits too."""
    case = _nan_rule_case("none")
    calls = [case.call(entry, grid_dtype, vis_dtype, t) for t in (6, 1)]
    for call in calls:
        parts = call.values["grid"].view(gc.bits(call.values["grid"]).dtype)
        for (p, u, v), bits in zip(OUTSIDE, itertools.cycle(NAN_BITS[grid_dtype])):
            parts[0, 0, p, u, 2 * v : 2 * v + 2] = bits
    got, expected = calls
    assert got.run(impl("grid", entry, "gpu", **ON_GPU)) is None
    expected.run(REF1[entry])
    assert _final(on_gpu)[0] == "gpu"
    _assert_written(entry, got, expected)
    grid = expected.values["grid"]
    assert all(np.isnan(grid[0, 0, p, u, v].real) for p, u, v in OUTSIDE)
    assert _down(copies, device)  # the runs


def _corners(m=1024):
    """Two samples at opposite corners of an m x m grid (S = 7, one
    polarization): the box is nearly the whole grid, for 98 stencil
    updates."""
    half = m // 2
    return gc._edge(
        "corners",
        [(8.0 - half, 8.0 - half), (half - 9.0, half - 9.0)],
        plane=(m, m),
        n_pol=1,
    )


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_box_that_costs_more_to_copy_than_the_gpu_saves_is_routed(
    device, no_fast, reports, monkeypatch, entry
):
    """The transfer rule: at a floor of 1 the two corner samples run on the
    CPU path (``"transfer"``), a compact call of 2,000 samples on the same
    grid on the GPU; at a floor of 0 the corners run on the GPU too. The
    CPU path's bits (ref1, or the reference for the degrid) every time."""
    oracle = REF1[entry] if entry in GRID_ENTRIES else REFERENCE[entry]
    rng = np.random.default_rng(1024)
    compact = gc._edge(
        "compact", rng.uniform(-3.0, 3.0, (2000, 2)), plane=(1024, 1024), n_pol=1
    )
    for floor, case, path in (
        (1, _corners(), ("routed", "transfer")),
        (1, compact, ("gpu", None)),
        (0, _corners(), ("gpu", None)),
    ):
        call, expected = case.call(entry, threads=6), case.call(entry)
        options = {"gpu_min_size": floor, "gpu_memory_limit": LIMIT}
        assert call.run(impl("grid", entry, "gpu", **options)) is None
        expected.run(oracle)
        _assert_written(entry, call, expected)
        got, fields = _final(reports)
        assert (got, fields.get("reason")) == path
        if path[0] == "routed":
            assert fields["cpu_path"] == ("ref1" if entry in GRID_ENTRIES else "ref")
        elif case is not compact:
            assert fields["box_bytes"] >= (1024 - 16) ** 2 * 16


@pytest.mark.parametrize("entry", GRID_ENTRIES)
def test_an_allocation_that_fails_before_the_write_back_reruns_the_call(
    on_gpu, copies, cpu_saw, small_chunks, monkeypatch, device, entry
):
    """An ``OutOfMemoryError`` in chunk 2 of 5: ``"does not fit"``, and ref1
    runs the whole call on the caller's arrays as they were."""
    chunk, calls = gpu_grid._Gridder._chunk, []

    def failing(self, *args):
        calls.append(args[1])
        if len(calls) == 3:
            raise device.cp.cuda.memory.OutOfMemoryError(2**40, 0)
        return chunk(self, *args)

    monkeypatch.setattr(gpu_grid._Gridder, "_chunk", failing)
    case = _five_chunks(nan=False)
    _check_grid(case, entry, C128, C64 if entry == "anti_alias_grid" else C128, 1)
    assert _final(on_gpu) == ("routed", {"reason": "does not fit", "cpu_path": "ref1"})
    assert calls == [0, 1024, 2048] and _down(copies, device) == []
    before = case.call(entry).values
    ((name, grid, normalization),) = cpu_saw
    assert name == "ref1" and gc.same_bits(grid, before["grid"])
    assert gc.same_bits(normalization, before["normalization"])


class _NoSortBuffers:
    """An array whose sort fails as CuPy's thrust fails when the pool cannot
    give it its buffers: a plain ``MemoryError`` (``std::bad_alloc``)."""

    size, itemsize = 2**20, 8

    def sort(self):
        raise MemoryError("std::bad_alloc")


@pytest.mark.parametrize("entry", GRID_ENTRIES)
@pytest.mark.parametrize("which", ["keys", "starts"])
def test_a_sort_that_cannot_allocate_routes_the_call(
    on_gpu, copies, cpu_saw, small_chunks, monkeypatch, device, entry, which
):
    """A plain ``MemoryError`` from chunk 2's sort of its tile keys, or of
    its tiles' starts (of 5 chunks): raised as ``OutOfMemoryError``, so
    ``"does not fit"``, ref1 runs the whole call on the caller's arrays as
    they were, and the pool holds nothing afterwards."""
    sort, sorts = gpu_grid._Gridder._sort, []

    def failing(self, array):
        sorts.append(np.dtype(array.dtype).name)
        if len(sorts) == (3 if which == "keys" else 4):
            return sort(self, _NoSortBuffers())
        return sort(self, array)

    monkeypatch.setattr(gpu_grid._Gridder, "_sort", failing)
    case, used = _five_chunks(nan=False), device.pool.used_bytes()
    _check_grid(case, entry, C128, C128, 1)
    assert _final(on_gpu) == ("routed", {"reason": "does not fit", "cpu_path": "ref1"})
    expected = ["uint64", "int32", "uint64", "int32"]
    assert sorts == expected[: 3 if which == "keys" else 4]
    assert _down(copies, device) == []
    before = case.call(entry).values
    ((name, grid, normalization),) = cpu_saw
    assert name == "ref1" and gc.same_bits(grid, before["grid"])
    assert gc.same_bits(normalization, before["normalization"])
    assert device.pool.used_bytes() == used and device.pool.free_bytes() == 0


#: Budgets of the gridder's chunk plan, and the chunks of 5,120 rows they give.
GRID_BUDGETS = {
    "one chunk": 1,
    "after reclaim": 1,
    "2048 rows": 3,
    "1024 rows": 5,
    "none": None,
}


@pytest.mark.parametrize("entry", GRID_ENTRIES)
@pytest.mark.parametrize("budget", list(GRID_BUDGETS))
def test_the_gridders_chunk_plan_fits_the_device_memory(
    on_gpu, resolved, monkeypatch, device, budget, entry
):
    """``Device.available`` made to report a budget (from the plan's own
    counts of the call's bytes and of a chunk's): the whole call in one chunk
    (its uvw kept from the extents pass) when it fits; one
    ``Device.reclaim`` when it does not, then the largest power-of-two chunk
    of samples down to ``MIN_CHUNK_SAMPLES`` that fits (2,048 rows when that
    is the most; 1,024, the least); else routed. ref1's bits every time."""
    monkeypatch.setattr(gpu_grid, "MIN_CHUNK_SAMPLES", 2**10)
    case = _five_chunks(nan=False)  # 5,120 rows of one channel
    plan, counts = gpu_grid._Device.plan, {}

    def counting(self, call_bytes):
        counts.setdefault("call", call_bytes)
        counts.setdefault("resident", self._chunk_bytes(self.rows))
        for rows in (1024, 2048):
            counts.setdefault(rows, self._chunk_bytes(rows))
        return plan(self, call_bytes)

    monkeypatch.setattr(gpu_grid._Device, "plan", counting)
    _check_grid(case, entry, C128, C128, 1)
    whole = counts["resident"] + gpu_grid._aligned(5120 * 24)  # and its uvw
    before, after = {
        "one chunk": (counts["call"] + counts["resident"], None),
        "after reclaim": (0, counts["call"] + whole),
        "2048 rows": (counts["call"] + counts[2048], None),
        "1024 rows": (counts["call"] + counts[1024], None),
        "none": (0, None),
    }[budget]
    reclaims = []

    def reclaim():
        reclaims.append(1)
        return after is not None

    def available(limit=None):
        return (after if reclaims and after is not None else before), 0

    patch_device(monkeypatch, device, "available", available)
    patch_device(monkeypatch, device, "reclaim", reclaim)
    on_gpu.clear()
    resolved.clear()
    _check_grid(case, entry, C128, C128, 1)
    path, fields = _final(on_gpu)
    if budget == "none":
        assert (path, fields) == (
            "routed",
            {"reason": "does not fit", "cpu_path": "ref1"},
        )
    else:
        assert path == "gpu" and "reason" not in fields
        assert fields["chunks"] == GRID_BUDGETS[budget]
    assert len(reclaims) == (0 if budget == "one chunk" else 1)
    assert [name for _, name, _, _ in resolved] == (
        ["ref1"] if budget == "none" else []
    )


@pytest.mark.parametrize("entry", GRID_ENTRIES)
@pytest.mark.parametrize("launch", ["extents", "tiles of chunk 1"])
def test_a_failing_launch_raises_having_written_nothing(
    on_gpu, copies, small_chunks, monkeypatch, device, entry, launch
):
    """A CUDA error at the extents pass's first launch, or at chunk 1's
    first tile launch (of 5 chunks): ``RuntimeError`` with its note, grid
    and normalization unchanged, no device memory kept while the exception
    is, and the next call is right."""
    real, tiles = gpu_grid._launch, []

    def failing(kernel, blocks, args, threads=gpu_grid._THREADS):
        if threads == gpu_grid._WARP:
            tiles.append(blocks)
        if launch == "extents" or len(tiles) == 2:
            raise device.errors[1](700)
        real(kernel, blocks, args, threads)

    monkeypatch.setattr(gpu_grid, "_launch", failing)
    case = _five_chunks(nan=False)
    call, used = case.call(entry), device.pool.used_bytes()
    with pytest.raises(RuntimeError, match="grid=gpu: CUDA error") as raised:
        call.run(impl("grid", entry, "gpu", **ON_GPU))
    assert f"grid=gpu: {entry} wrote nothing" in "".join(raised.value.__notes__)
    assert len(tiles) == (0 if launch == "extents" else 2)
    _assert_written(entry, call, case.call(entry))
    assert device.pool.used_bytes() == used and device.pool.free_bytes() == 0
    assert _down(copies, device) == []
    monkeypatch.setattr(gpu_grid, "_launch", real)
    _check_grid(case, entry, C128, C128, 1)
    assert _final(on_gpu)[0] == "gpu"


@pytest.mark.parametrize("entry", GRID_ENTRIES)
def test_a_copy_back_that_fails_part_way_says_so(on_gpu, monkeypatch, device, entry):
    """The third of the write-back's copies fails: ``RuntimeError`` whose note
    says that part of grid may be written; the normalization is unchanged
    (committed last), every grid word is its initial one or ref1's, and the
    next call is right."""
    runtime = device.cp.cuda.runtime
    copy, downs = runtime.memcpy2DAsync, []

    def failing(dst, dpitch, src, spitch, width, height, kind, stream):
        if kind == runtime.memcpyDeviceToHost:
            downs.append(height)
            if len(downs) == 3:
                raise device.errors[0](1)
        return copy(dst, dpitch, src, spitch, width, height, kind, stream)

    monkeypatch.setattr(runtime, "memcpy2DAsync", failing)
    case = _big_case()
    call, used = case.call(entry), device.pool.used_bytes()
    expected = case.call(entry)
    expected.run(REF1[entry])
    with pytest.raises(RuntimeError, match="grid=gpu: CUDA error") as raised:
        call.run(impl("grid", entry, "gpu", **ON_GPU))
    assert any(
        "part of grid may be written, normalization is unchanged" in n
        for n in raised.value.__notes__
    )
    before = case.call(entry).values
    assert gc.same_bits(call.values["normalization"], before["normalization"])
    got, initial, final = (
        gc.bits(a)
        for a in (call.values["grid"], before["grid"], expected.values["grid"])
    )
    assert ((got == initial) | (got == final)).all() and (got != initial).any()
    assert device.pool.used_bytes() == used and device.pool.free_bytes() == 0
    monkeypatch.setattr(runtime, "memcpy2DAsync", copy)
    _check_grid(case, entry, C128, C128, 1)
    assert _final(on_gpu)[0] == "gpu"


#: The subprocesses' call: 512 x 512 x 2 of one time and one channel plane,
#: 12,500 rows of 4 channels (50,000 samples) spread over the grid,
#: support ``S``.
PLANE_CASE = """
import json, logging, os, sys
import numpy as np
from astroviper._kernels import impl
from astroviper._kernels.gpu import _runtime
from astroviper._kernels.gpu import grid as gg
from tests.unit.kernels import grid_cases as gc

sys.modules[gg.FAST_EXTENSION] = None  # the CPU path without grid=fast
# the GPU calls' options: every call that the GPU can take (floor 0), within
# the device memory limit of the arguments (a byte count, or null)
OPTIONS = {"gpu_min_size": 0, "gpu_memory_limit": json.loads(sys.argv[1])}
FLOOR, LIMIT = _runtime.bind_options(**OPTIONS)
reports, logged = [], []
gg.report_path = lambda kernel, path, **fields: reports.append((path, fields))
logging.getLogger("astroviper.kernels").addHandler(
    type("H", (logging.Handler,), {"emit": lambda self, r: logged.append(r.getMessage())})()
)


def plane_case(support, rows=(10, 1250, 4, 2)):
    case = gc.random_case(64, "base", support=support, oversampling=100, interpolation=1,
                          plane=(512, 512), rows=rows, arange_pols=True)
    case.grid = np.ascontiguousarray(case.grid[:1, :1])
    case.normalization = np.ascontiguousarray(case.normalization[:1, :1])
    case.time_map[:] = 0
    case.frequency_map[:] = 0
    return case


def run(case, entry, *dtypes):
    want = case.call(entry, *dtypes)
    want.run(impl("grid", entry, "ref" if entry == "anti_alias_degrid" else "ref1"))
    got = case.call(entry, *dtypes, threads=6)
    got.run(gg.bind(entry, **OPTIONS))
    path, fields = reports[-1]
    device = _runtime.require_device()
    return {
        "path": path, "reason": fields.get("reason"), "cpu_path": fields.get("cpu_path"),
        "chunks": fields.get("chunks"),
        "same": all(gc.same_bits(got.values[n], want.values[n]) for n in gc.WRITTEN[entry]),
        "used": device.pool.used_bytes(), "free": device.pool.free_bytes(),
    }
"""

LIMITED = (
    PLANE_CASE
    + """
gg.MIN_CHUNK_SAMPLES = 2**12  # the test's calls have 50,000 samples
case = plane_case(32)
out = {entry: run(case, entry) for entry in gc.ENTRIES}
out["logged"] = [m for m in logged if "does not fit" in m]
print("RESULT", json.dumps(out))
"""
)


@pytest.mark.parametrize("limit", [64 * 2**20, 8 * 2**20])
def test_the_device_memory_limit_shrinks_the_chunks_or_routes(
    device, run_python, limit
):
    """Under a ``gpu_memory_limit`` (a subprocess; ``MIN_CHUNK_SAMPLES``
    lowered to 2**12 for its 50,000 samples): at 64 MiB the grid and uv calls
    (support 32, about 1.9 kB of device memory a sample beside an 8 MiB box)
    run on the GPU in chunks, the degrid in one; at 8 MiB the box does not
    fit, and the three calls run on the CPU path (``"does not fit"``, logged
    once). The CPU path's bits, and the pool empty after every call."""
    out = run_python(
        "-c",
        LIMITED,
        json.dumps(limit),
        PYTHONPATH=PYTHONPATH,
    )
    result = json.loads(out.rpartition("RESULT ")[2])
    logged = result.pop("logged")
    for entry, got in result.items():
        assert got["same"] is True and got["used"] == got["free"] == 0, (entry, got)
        if limit == 8 * 2**20:
            assert (got["path"], got["reason"]) == ("routed", "does not fit"), got
        elif entry in GRID_ENTRIES:
            assert got["path"] == "gpu" and got["chunks"] > 1, (entry, got)
        else:
            assert got["path"] == "gpu" and got["chunks"] == 1, got
    assert len(logged) == (1 if limit == 8 * 2**20 else 0), logged


EVICTS = (
    PLANE_CASE
    + """
device = _runtime.require_device()
case = plane_case(13, rows=(4, 1250, 4, 2))  # 20,000 samples
needs = []
plan = gg._Device.plan
def counting(self, call_bytes):
    rows = plan(self, call_bytes)
    if rows is not None:
        needs.append(device.pool.used_bytes() + call_bytes + self._chunk_bytes(rows))
    return rows
gg._Device.plan = counting
out = {"alone": run(case, "anti_alias_grid")}  # what the call needs on its own
need, cache = max(needs), 32 * 2**20
kept = {"array": device.cp.zeros(cache, np.uint8)}  # a kernel's cache of 32 MiB
device.pool.set_limit(size=need + cache // 2)  # the call fits without it, not beside it
_runtime.register_cache("test", lambda: False)  # a cache that keeps its memory
out["kept"] = run(case, "anti_alias_grid")
out["kept"]["used"] -= cache
_runtime.register_cache("test", lambda: kept.pop("array", None) is not None)
out["evicted"] = run(case, "anti_alias_grid")
out["held"] = sorted(kept)
print("RESULT", json.dumps(out))
"""
)


def test_a_call_that_fits_once_a_registered_cache_is_evicted_runs(device, run_python):
    """A cache of 32 MiB (registered with ``_runtime.register_cache``) under
    a limit that holds the call only without it: a cache that keeps its
    memory leaves the call to the CPU path (``"does not fit"``); one that
    gives it up lets the call run on the GPU, ref1's bits, and the pool
    holds nothing afterwards."""
    out = run_python(
        "-c",
        EVICTS,
        json.dumps(LIMIT),
        PYTHONPATH=PYTHONPATH,
    )
    result = json.loads(out.rpartition("RESULT ")[2])
    assert result["alone"]["path"] == "gpu" and result["alone"]["chunks"] == 1
    kept, evicted = result["kept"], result["evicted"]
    assert (kept["path"], kept["reason"], kept["same"]) == (
        "routed",
        "does not fit",
        True,
    )
    assert (evicted["path"], evicted["chunks"], evicted["same"]) == ("gpu", 1, True)
    assert result["held"] == [] and evicted["used"] == evicted["free"] == 0


SORT_FAILS = (
    PLANE_CASE
    + """
device = _runtime.require_device()
case = plane_case(13, rows=(4, 1250, 4, 2))  # 20,000 samples
gg._sort_bytes = lambda n, itemsize: 0  # the plan leaves the sorts' buffers out
needs, failed = [], []
plan, sort = gg._Device.plan, gg._Gridder._sort
def counting(self, call_bytes):
    rows = plan(self, call_bytes)
    if rows is not None:
        needs.append(device.pool.used_bytes() + call_bytes + self._chunk_bytes(rows))
    return rows
def recording(self, array):
    try:
        return sort(self, array)
    except BaseException as e:
        failed.append([type(e).__name__, type(e.__cause__).__name__])
        raise
gg._Device.plan, gg._Gridder._sort = counting, recording
out = {}
for entry in gc.GRID_ENTRIES:
    needs.clear()
    out[entry] = {"alone": run(case, entry)}  # what the call needs, but its sorts
    device.pool.set_limit(size=max(needs) + 65536)  # its plan fits, thrust's buffers not
    out[entry]["limited"] = run(case, entry)
    out[entry]["failed"] = failed[:]
    failed.clear()
    device.pool.set_limit(size=0)
    out[entry]["after"] = run(case, entry)
print("RESULT", json.dumps(out))
"""
)


def test_a_sort_that_the_pool_cannot_hold_routes_the_call(device, run_python):
    """A pool limit that holds the call's planned bytes, but not thrust's
    buffers of its tile keys' sort (the plan's sort term made 0): the sort's
    ``MemoryError`` becomes ``OutOfMemoryError``, the call is routed
    ``"does not fit"`` with the CPU path's bits, the pool holds nothing, and
    the next call, without the limit, runs on the GPU."""
    out = run_python(
        "-c",
        SORT_FAILS,
        json.dumps(LIMIT),
        PYTHONPATH=PYTHONPATH,
    )
    for entry, result in json.loads(out.rpartition("RESULT ")[2]).items():
        alone, limited, after = result["alone"], result["limited"], result["after"]
        assert (alone["path"], alone["chunks"], alone["same"]) == ("gpu", 1, True)
        assert (limited["path"], limited["reason"], limited["cpu_path"]) == (
            "routed",
            "does not fit",
            "ref1",
        ), (entry, limited)
        assert limited["same"] is True and limited["used"] == limited["free"] == 0
        assert result["failed"] == [["OutOfMemoryError", "MemoryError"]], entry
        assert (after["path"], after["same"]) == ("gpu", True)


@pytest.mark.parametrize("entry", GRID_ENTRIES)
def test_the_host_scratch_stays_within_its_bound(
    on_gpu, monkeypatch, entry, record_testsuite_property
):
    """``tracemalloc``'s peak of a call (after a first call of its signature)
    is within grid-gpu 6.2's bound plus 1 MiB: 8 * FOLD_PIECE + 8 *
    |normalization| + 16 C + 4 (n_time + n_chan) + 8 Q P + 56 bytes a
    non-empty tile of a chunk (recorded as a property of the junit file)."""
    case = _big_case()
    _check_grid(case, entry, C128, C128, 1)
    tiles, items = [], gpu_grid._Gridder._items

    def counting(self, starts, chunk_tiles):
        tiles.append(chunk_tiles.size)
        return items(self, starts, chunk_tiles)

    monkeypatch.setattr(gpu_grid._Gridder, "_items", counting)
    call = case.call(entry)
    tracemalloc.start()
    try:
        assert call.run(impl("grid", entry, "gpu", **ON_GPU)) is None
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert _final(on_gpu)[0] == "gpu"
    n_time, _, n_chan, n_pol = case.vis.shape
    groups = np.unique(case.time_map).size * np.unique(case.frequency_map).size
    bound = 8 * gpu_grid.FOLD_PIECE + 8 * case.normalization.size + 16 * n_chan
    bound += 4 * (n_time + n_chan) + 8 * groups * n_pol + 56 * max(tiles)
    scratch = {"peak": peak, "bound": bound, "tiles": max(tiles)}
    record_testsuite_property(f"{entry} host_scratch", json.dumps(scratch))
    assert peak <= bound + 2**20, scratch


def _fresh(shape, dtype):
    """An array of fresh pages: an anonymous private mapping, never touched
    (``np.zeros`` may reuse pages that the process has used)."""
    nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    pages = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    return np.frombuffer(pages, dtype).reshape(shape)


def _pagemap(array):
    """Per page of ``array``'s (page-aligned) buffer, from
    ``/proc/self/pagemap``: ``(present, exclusive)``. Reading a fresh page
    maps the shared zero page, which is present but not exclusive (and not
    resident); a page written is committed: present and exclusive."""
    page, address = mmap.PAGESIZE, array.ctypes.data
    assert address % page == 0 and array.nbytes % page == 0
    with open("/proc/self/pagemap", "rb") as f:
        f.seek(8 * (address // page))
        words = np.frombuffer(f.read(8 * (array.nbytes // page)), np.uint64)
    return (words >> 63 & 1).astype(bool), (words >> 56 & 1).astype(bool)


def _touched_pages(array, copies, at):
    """The pages of ``array``'s buffer that the 2-D copies reach, at their
    destination (``at`` 1) or their source (3)."""
    page, base = mmap.PAGESIZE, array.ctypes.data
    mask = np.zeros(array.nbytes // page, bool)
    for copy in copies:
        start, pitch, width, height = copy[at], copy[at + 1], copy[5], copy[6]
        if not base <= start < base + array.nbytes:
            continue
        for r in range(height):
            first = start + r * pitch - base
            mask[first // page : (first + width - 1) // page + 1] = True
    return mask


def _resident():
    with open("/proc/self/status") as f:
        return next(
            int(line.split()[1]) * 1024 for line in f if line.startswith("VmRSS:")
        )


def _plane_case(support=13, rows=(10, 1250, 4, 2), seed=64):
    """The subprocesses' call (``PLANE_CASE``): 512 x 512 x 2 of one time and
    one channel plane, ``rows`` spread over the grid."""
    case = gc.random_case(
        seed,
        "base",
        support=support,
        oversampling=100,
        interpolation=1,
        plane=(512, 512),
        rows=rows,
        arange_pols=True,
    )
    case.grid = np.ascontiguousarray(case.grid[:1, :1])
    case.normalization = np.ascontiguousarray(case.normalization[:1, :1])
    case.time_map[:] = 0
    case.frequency_map[:] = 0
    return case


@pytest.mark.parametrize("entry", GRID_ENTRIES)
def test_a_fresh_grid_commits_only_the_pages_of_the_runs(
    on_gpu, copies, device, entry, record_testsuite_property
):
    """On a fresh 512 x 512 x 2 grid: the box's copy up commits no page
    (those of the box are at most the shared zero page), the write-back's
    runs commit theirs, the pages outside the box stay non-present, and the
    pages committed are at most 1.15 times ref1's on a fresh grid of its own,
    for 50,000 samples and for 300 spread over the grid; for two clusters of
    1,000 (whose box holds untouched cells between them) at most 2.1 times
    (grid-gpu 6.3, isolated stencils). Recorded as properties of the junit
    file: ``host_page_ratio``, both counts and the resident-set growths."""
    rng = np.random.default_rng(300)
    centres = np.repeat([[-150.0], [150.0]], 1000, axis=0)
    uv = centres + rng.uniform(-20.0, 20.0, (2000, 2))
    clusters = gc._edge("clusters", uv, support=13, oversampling=100, plane=(512, 512))
    for label, case, most in (
        ("", _plane_case(), 1.15),
        ("sparse_", _plane_case(rows=(1, 300, 1, 2)), 1.15),
        ("clusters_", clusters, 2.1),
    ):
        counts = {}
        for name in ("gpu", "ref1"):
            call = case.call(entry, threads=6 if name == "gpu" else 1)
            call.values["grid"] = _fresh(call.values["grid"].shape, C128)
            copies.clear()
            resident = _resident()
            options = ON_GPU if name == "gpu" else {}
            assert call.run(impl("grid", entry, name, **options)) is None
            counts[f"{name}_rss"] = _resident() - resident
            present, exclusive = _pagemap(call.values["grid"])
            counts[name] = int(exclusive.sum())
            if name == "gpu":
                assert _final(on_gpu)[0] == "gpu"
                runs = _touched_pages(call.values["grid"], _down(copies, device), 1)
                box = _touched_pages(call.values["grid"], copies, 3)
                assert np.array_equal(exclusive, runs) and not (runs & ~box).any()
                assert not present[~box].any()
                counts["box"], counts["read"] = int(box.sum()), int((box & ~runs).sum())
                # the clusters' box: pages read only, and pages outside it
                if label == "clusters_":
                    assert counts["read"] > 0 and (~box).any()
                got = call
        expected = case.call(entry)
        expected.values["grid"] = np.zeros_like(case.grid)
        expected.run(REF1[entry])
        _assert_written(entry, got, expected)
        ratio = counts["gpu"] / counts["ref1"]
        record_testsuite_property(f"{entry} {label}host_page_ratio", f"{ratio:.4f}")
        record_testsuite_property(f"{entry} {label}host_pages", json.dumps(counts))
        assert ratio <= most, (label, counts)


MEMORY = (
    PLANE_CASE
    + """
def status(field):
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) * 1024 for line in f if line.startswith(field))


for call in gg._prewarm_calls():  # the prewarm's grid branch
    assert gg._run(call, 0, LIMIT) == (gg.GPU, None), call.entry
device = _runtime.require_device()
case = plane_case(13)  # a prewarmed signature: support 13, linear, 2 polarizations, complex128


def growth(call):
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")  # the peak resident set is now the current one
    base = status("VmRSS:")
    call.run(gg.bind(call.entry, **OPTIONS))
    return status("VmHWM:") - base


out = {}
for entry in gc.ENTRIES:
    modules = len(device._modules)
    first = {"growth": growth(case.call(entry))}  # the first call of this shape
    first |= {"compiled": len(device._modules) - modules, "path": reports[-1][0]}
    call = case.call(entry)
    inputs = sum(a.nbytes for a in call.arrays().values())
    out[entry] = {"inputs": inputs, "growth": growth(call), "path": reports[-1][0], "first": first}
print("RESULT", json.dumps(out))
"""
)


def test_the_resident_set_stays_within_the_inputs(
    device, run_python, record_testsuite_property
):
    """After the prewarm's calls (``grid._prewarm_calls``, run as its grid
    branch runs them), the first call of the 512 x 512 x 2 case, and a
    second one (as ``test_hogbom_gpu``'s), each grow the peak resident set
    by at most 10 % of the inputs (their pages, the grid's runs included,
    are resident: the grid holds random values), on the GPU (a subprocess;
    recorded as a property of the junit file). The case's signature is a
    prewarmed one (support 13, linear, 2 polarizations, complex128; its
    oversampling, 100, is not part of a kernel's signature): its first call
    compiles or loads no module."""
    out = run_python("-c", MEMORY, json.dumps(LIMIT), PYTHONPATH=PYTHONPATH)
    result = json.loads(out.rpartition("RESULT ")[2])
    record_testsuite_property("resident_set_growth", json.dumps(result))
    for entry, got in result.items():
        first = got["first"]
        assert got["path"] == first["path"] == "gpu", (entry, got)
        assert first["compiled"] == 0, (entry, got)
        assert max(first["growth"], got["growth"]) <= 0.1 * got["inputs"], (entry, got)


FORKED = """
import json, os, signal, sys
from astroviper._kernels import impl
from astroviper._kernels.gpu import grid as gg
from tests.unit.kernels import grid_cases as gc

sys.modules[gg.FAST_EXTENSION] = None
OPTIONS = {"gpu_min_size": 0, "gpu_memory_limit": json.loads(sys.argv[1])}
case = gc.edge_case("edges")


def right():
    same = []
    for entry in gc.ENTRIES:
        want = case.call(entry)
        want.run(impl("grid", entry, "ref" if entry == "anti_alias_degrid" else "ref1"))
        got = case.call(entry, threads=6)
        got.run(gg.bind(entry, **OPTIONS))
        same.append(all(gc.same_bits(got.values[n], want.values[n]) for n in gc.WRITTEN[entry]))
    return same


first = right()  # the parent opens the device
read, write = os.pipe()
pid = os.fork()
if pid == 0:
    signal.alarm(60)
    child = []
    for entry in gc.ENTRIES:
        call = case.call(entry)
        before = {n: call.values[n].copy() for n in gc.WRITTEN[entry]}
        try:
            call.run(gg.bind(entry, **OPTIONS))
            child.append("ran")
        except RuntimeError as e:
            same = all(gc.same_bits(call.values[n], before[n]) for n in before)
            child.append(str(e) + ("" if same else " (written)"))
    os.write(write, json.dumps(child).encode())
    os._exit(0)
os.close(write)
status = os.waitpid(pid, 0)[1]
child = json.loads(os.read(read, 1 << 16).decode())
print("RESULT", json.dumps({"first": first, "status": status, "child": child, "after": right()}))
"""


def test_a_forked_child_raises_at_its_first_gpu_call(device, run_python):
    """A process forked after its parent opened the device raises
    ``RuntimeError`` at each entry's first call that would run on the GPU,
    having written nothing; the parent's calls stay right."""
    out = run_python(
        "-W",
        "ignore::DeprecationWarning",
        "-c",
        FORKED,
        json.dumps(LIMIT),
        PYTHONPATH=PYTHONPATH,
    )
    result = json.loads(out.rpartition("RESULT ")[2])
    assert result["first"] == result["after"] == [True] * 3 and result["status"] == 0
    assert all(
        m.startswith("the CUDA device was opened before this process was forked")
        and not m.endswith("(written)")
        for m in result["child"]
    ), result["child"]


# ---------------------------------------------------------------- the prewarm and the ISA
def _signature(call):
    """The kernels that the GPU compiles for the bound ``call``: its
    worker's ``names()``, from the call alone (no device)."""
    n_pol = call.shape[3]
    if call.entry == DEGRID:
        worker = types.SimpleNamespace(
            call=call, n_pol=n_pol, vis_part=gpu_grid._PART[call.vis.dtype]
        )
        return gpu_grid._Degridder.names(worker)
    psf = call.entry == "anti_alias_grid_uv_sampling"
    planes = min(n_pol, 2)
    worker = types.SimpleNamespace(
        call=call,
        n_pol=n_pol,
        psf=psf,
        planes_per_block=planes,
        tile=(gpu_grid.TILE_U, gpu_grid._WARP // (gpu_grid.TILE_U * planes)),
        vis_part=gpu_grid._F64 if psf else gpu_grid._PART[call.vis.dtype],
    )
    return gpu_grid._Gridder.names(worker)


#: What the prewarm's calls cover (grid-gpu 7.4): each kernel of
#: ``PREWARM_KERNELS`` x each grid type x anti_alias_grid with complex128 and
#: complex64 visibilities, the uv sampling and the degrid with complex128 ones.
PREWARMED = {
    (entry, np.dtype(g), None if v is None else np.dtype(v), support, oversampling)
    for support, oversampling in gpu_grid.PREWARM_KERNELS
    for g in (C64, C128)
    for entry, v in (
        ("anti_alias_grid", C128),
        ("anti_alias_grid", C64),
        ("anti_alias_grid_uv_sampling", None),
        (DEGRID, C128),
    )
}


def test_the_prewarm_calls_cover_the_production_signatures():
    """16 calls, each bound (none declined) and kept on the GPU at a floor
    of 0: the linear lookup, 2 polarizations, 2,000 samples, every stencil
    on the 128 x 128 grid, the benchmark's kernel (support 13 at 10000) and
    the default gridding kernel's (``DEFAULT_GRIDDING_KERNEL_PARAMS``: its
    support, oversampling and lookup)."""
    calls = gpu_grid._prewarm_calls()
    seen = [
        (c.entry, c.grid.dtype, None if c.vis is None else c.vis.dtype)
        + (c.support, c.oversampling)
        for c in calls
    ]
    assert len(calls) == len(set(seen)) == 16 and set(seen) == PREWARMED
    default = DEFAULT_GRIDDING_KERNEL_PARAMS
    assert gpu_grid.PREWARM_KERNELS == (
        (13, 10000),
        (default["support"], default["oversampling"]),
    )
    for c in calls:
        assert isinstance(c, gpu_grid._Call) and gpu_grid._routing(c, 0) is None
        assert c.interpolation == INTERPOLATIONS[default["interpolation"]]
        assert c.shape == (4, 50, 10, 2)
        assert c.grid.shape == (1, 1, 2, 128, 128)
        g = gc.geometry(
            c.uvw,
            c.frequency_coord,
            c.delta_lm,
            c.grid.shape[3:],
            c.support,
            c.oversampling,
            c.interpolation,
        )
        assert g.placed.all()


def test_the_prewarm_runs_every_production_signature_on_the_gpu(
    on_gpu, device, monkeypatch
):
    """``prewarm()`` with grid=gpu selected (and the session's memory limit),
    at the default floor, runs each
    of the 16 calls on the GPU at a floor of 0 (``_run`` gives ``("gpu",
    None)``; every report is ``"gpu"``, without a reason), which leaves the
    module of each signature compiled or loaded on the device."""
    ran = []
    run = gpu_grid._run

    def spy(call, floor, limit=None):
        ran.append((floor, limit, run(call, floor, limit)))
        return ran[-1][2]

    monkeypatch.setattr(gpu_grid, "_run", spy)
    kernels = {"selection": "grid=gpu", "gpu_memory_limit": LIMIT}
    assert prewarm.prewarm(kernels)["kernels"] == ["grid"]
    assert ran == [(0, ("bytes", LIMIT), (gpu_grid.GPU, None))] * 16
    assert {path for _, path, _ in on_gpu} == {"gpu"}
    assert not any("reason" in fields for *_, fields in on_gpu)
    for call in gpu_grid._prewarm_calls():
        key = ("grid_exact", _signature(call), False, gpu_grid._PRELUDE)
        assert key in device._modules, key


def test_a_prewarm_whose_grid_does_not_fit_fails(device, run_python):
    """Under a limit that holds no 128 x 128 box, ``python -m
    astroviper._kernels.gpu.prewarm`` with grid=gpu exits with status 1 and
    the reason (the CPU path ran the call, not the GPU), as for its other
    failures."""
    done = run_python(
        "-m",
        "astroviper._kernels.gpu.prewarm",
        "--kernels",
        json.dumps({"selection": "grid=gpu", "gpu_memory_limit": 65536}),
        check=False,
    )
    assert done.returncode == 1, done.stderr
    line = (
        "GPU prewarm failed: grid=gpu: the GPU did not run the prewarm's "
        "anti_alias_grid call (routed: does not fit)"
    )
    assert line in done.stderr.splitlines(), done.stderr
    assert "Traceback" not in done.stderr and done.stdout == ""


@pytest.mark.parametrize("arch", ptx_audit.ARCHS)
def test_the_prewarm_signatures_ptx_is_exact(arch):
    """G8: the PTX of exactly the prewarm's signatures (``_prewarm_calls``)
    at each architecture, audited as every grid and degrid signature is
    (``test_the_grid_ptx_is_exact``, ``test_the_degrid_ptx_is_exact``)."""
    names = {name for call in gpu_grid._prewarm_calls() for name in _signature(call)}
    assert len(names) == 24
    ptx = ptx_audit.module_ptx(
        "grid_exact", sorted(names), arch, prelude="exact_fp.cuh"
    )
    assert ptx_audit.violations(ptx, allow=("div.rn.f64",), cvt=EXACT_CVT) == []
    ops = {".".join(op) for op in ptx_audit.float_ops(ptx)}
    assert {"add.rn.f64", "mul.rn.f64", "add.rn.f32", "div.rn.f64"} <= ops
    assert {"cvt.rn.f32.f64", "cvt.f64.f32"} <= ops


#: The case of the ISA test: 270 samples (540 visibilities) on a 64 x 64
#: grid, no NaN that the GPU would make (``gc.random_case(71, "base",
#: **ISA_CASE)``).
ISA_CASE = {
    "support": 7,
    "oversampling": 100,
    "interpolation": 1,
    "plane": [64, 64],
    "rows": [3, 30, 3, 2],
    "arange_pols": True,
}
#: The subprocess of the ISA test: the case's calls, routed below the floor
#: (grid=fast not blocked: the CPU path is grid=fast when it is built).
ROUTED = """
import json, sys
import numpy as np
from astroviper._kernels.gpu import grid as gg
from tests.unit.kernels import grid_cases as gc

reports = []
gg.report_path = lambda kernel, path, **fields: reports.append((path, fields))
case = gc.random_case(71, "base", **json.loads(sys.argv[1]))
out, arrays = {}, {}
for entry in gc.ENTRIES:
    call = case.call(entry, threads=6)
    call.run(gg.bind(entry, gpu_min_size=int(sys.argv[3])))
    path, fields = reports[-1]
    out[entry] = [path, fields.get("reason"), fields.get("cpu_path")]
    arrays |= {f"{entry}.{name}": call.values[name] for name in gc.WRITTEN[entry]}
np.savez(sys.argv[2], **arrays)
print("RESULT", json.dumps(out))
"""


def _written(case, entry, function, threads=6):
    """The arrays that ``function`` writes for ``case``'s ``entry`` call, by
    ``"<entry>.<name>"``."""
    call = case.call(entry, threads=threads)
    assert call.run(function) is None
    return {f"{entry}.{name}": call.values[name] for name in gc.WRITTEN[entry]}


def test_routed_calls_give_the_gpus_bits_here_and_in_a_subprocess(
    on_gpu, run_python, tmp_path
):
    """grid-gpu 10.13: a call that the GPU runs (a floor of 0) and the same
    call routed below the floor (``gpu_min_size``) give the same bits, here
    and in a subprocess (their CPU path is grid=fast once it is built, whose
    entries run ``isa="best"``; its two instruction sets give the same bits,
    ``test_grid_fast.py``; ref1, or the reference for the degrid, before):
    grid and uv sampling ref1's, the degrid the reference's, on
    unsigned-integer views."""
    case = gc.random_case(71, "base", **ISA_CASE)
    call = case.call(DEGRID)
    floor = gpu_grid._bind(DEGRID, call.args, call.kwargs).updates + 1
    expected, runs = {}, {"gpu": {}, "routed": {}}
    for entry in ENTRIES:
        cpu = REFERENCE[entry] if entry == DEGRID else REF1[entry]
        expected |= _written(case, entry, cpu, threads=1)
        runs["gpu"] |= _written(case, entry, GPU[entry])
        assert _final(on_gpu)[0] == "gpu"
    initial = {
        f"{entry}.{name}": case.call(entry).values[name]
        for entry in ENTRIES
        for name in gc.WRITTEN[entry]
    }
    assert [k for k in expected if gc.same_bits(expected[k], initial[k])] == []
    for entry in ENTRIES:
        routed = gpu_grid.bind(entry, gpu_min_size=floor, gpu_memory_limit=LIMIT)
        runs["routed"] |= _written(case, entry, routed)
        cpu_path = "ref" if entry == DEGRID else "ref1"
        assert _final(on_gpu) == ("routed", {"reason": "floor", "cpu_path": cpu_path})
    saved = tmp_path / "routed_subprocess.npz"
    args = ("-c", ROUTED, json.dumps(ISA_CASE), str(saved), str(floor))
    paths = json.loads(
        run_python(*args, PYTHONPATH=PYTHONPATH).rpartition("RESULT ")[2]
    )
    for entry, (path, reason, cpu_path) in paths.items():
        assert (path, reason) == ("routed", "floor"), entry
        assert cpu_path in {"fast", "ref" if entry == DEGRID else "ref1"}, entry
    with np.load(saved) as arrays:
        runs["routed, subprocess"] = {k: arrays[k] for k in arrays}
    for label, got in runs.items():
        assert got.keys() == expected.keys(), label
        differ = [k for k in expected if not gc.same_bits(got[k], expected[k])]
        assert differ == [], label
