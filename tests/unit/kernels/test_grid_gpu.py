"""Tests of the GPU gridder and degridder (``ASTROVIPER_KERNELS=grid=gpu``).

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
* Routing (section 10.7): the floor (its default, 0, the call at the floor,
  invalid values raising ``ValueError`` at every call and in
  ``check_environment``), ``empty``, ``pol_map`` permuted, repeated and of 3
  polarizations, a support of 33, ``shape`` on the predicate, a NaN in the
  initial normalization, and the order of the rules.
* The CPU path without grid=fast (its import blocked): routed grid and uv
  calls are ref1 bit for bit at 1, 6, 0 and -1 threads (complex64 grids and
  visibilities included), a routed degrid and a declined call run the
  reference as given; with a stand-in for grid=fast's raw entries, the calls
  go to it first and run the reference when it declines. The path, reason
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
  after a call; and the PTX of every grid and uv signature is exact.
"""

import itertools
import json
import logging
import re
import socket
import sys
import threading
import types

import numpy as np
import pytest

from astroviper._kernels import _switch, impl
from astroviper._kernels.gpu import _runtime
from astroviper._kernels.gpu import grid as gpu_grid
from tests.unit.kernels import grid_cases as gc
from tests.unit.kernels import ptx_audit

ENTRIES = gc.ENTRIES
GRID_ENTRIES = gc.GRID_ENTRIES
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
    """Every call that the GPU can take goes to the GPU."""
    monkeypatch.setenv(gpu_grid.MIN_UPDATES_ENV, "0")


@pytest.fixture
def default_floor(monkeypatch):
    """The default floor, whatever the session sets (the kernels plugin sets
    it to 0 for a grid=gpu session): the small calls here are below it."""
    monkeypatch.delenv(gpu_grid.MIN_UPDATES_ENV, raising=False)


@pytest.fixture
def no_device_run(monkeypatch):
    """The device run fails the call if it is reached."""

    def reached(call):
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
    "delta_lm_3": "gpu",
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
    assert gpu_grid.MIN_UPDATES_ENV == "ASTROVIPER_KERNELS_GPU_GRID_MIN_UPDATES"
    assert gpu_grid.DEFAULT_MIN_UPDATES == 2**25
    assert gpu_grid.S_MAX == 32 and gpu_grid.CHUNK_SAMPLES == 2**20


@pytest.mark.parametrize(
    "value, floor",
    [(None, 2**25), ("0", 0), (" 288 ", 288), ("33554433", 2**25 + 1)],
)
def test_the_floor_is_read(monkeypatch, value, floor):
    if value is None:
        monkeypatch.delenv(gpu_grid.MIN_UPDATES_ENV, raising=False)
    else:
        monkeypatch.setenv(gpu_grid.MIN_UPDATES_ENV, value)
    assert gpu_grid.min_updates() == floor


@pytest.mark.parametrize("value", ["-1", "1.5", "4GiB", "", "x"])
def test_an_invalid_floor_raises_at_every_call(monkeypatch, no_device_run, value):
    monkeypatch.setenv(gpu_grid.MIN_UPDATES_ENV, value)
    message = re.escape(
        f"{gpu_grid.MIN_UPDATES_ENV}={value!r}: expected a stencil update count >= 0"
    )
    with pytest.raises(ValueError, match=message):
        gpu_grid.min_updates()
    with pytest.raises(ValueError, match=message):
        gpu_grid.check_environment()
    for entry in ENTRIES:
        for call in (
            gc.base_call(entry),
            _changed(entry, processing_function_threads="x"),  # declined
        ):
            error, arrays = gc.outcome(GPU[entry], call)
            assert error[0] == "ValueError" and re.match(message, error[1])
            untouched = gc.base_call(entry).arrays()
            assert all(gc.same_bits(a, untouched[k]) for k, a in arrays.items())


def test_check_environment_checks_the_floor_and_the_gpu_runtime(monkeypatch):
    checked = []
    monkeypatch.setattr(_runtime, "check_environment", lambda: checked.append(1))
    monkeypatch.setenv(gpu_grid.MIN_UPDATES_ENV, "0")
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
    """Through the switch's traced call (the module has no registry row yet):
    a reason and cpu_path on every CPU-path line, and a declined call that
    the reference refuses keeps its path with the reference's error (P4)."""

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
    binding casts them, and the scalars; at the default floor nothing reaches
    the device run."""
    runs = []
    monkeypatch.setattr(gpu_grid, "_run", runs.append)
    call = gc.base_call(
        entry, C64, C64 if entry != "anti_alias_grid_uv_sampling" else C128, 6
    )
    call.values["delta_lm"] = call.values["delta_lm"].astype(np.float32)
    call.values["interpolation"] = 2
    assert call.run(GPU[entry]) is None
    (bound,) = runs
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
    monkeypatch.delenv(gpu_grid.MIN_UPDATES_ENV)
    monkeypatch.setattr(gpu_grid, "_fast", False)  # the CPU path without grid=fast
    gc.base_call(entry).run(GPU[entry])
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
        "astroviper._kernels._knobs",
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

    def available():
        return (after if reclaims and after is not None else before), 0

    monkeypatch.setattr(device, "available", available)
    monkeypatch.setattr(device, "reclaim", reclaim)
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
    assert call.run(impl("grid", entry, "gpu")) is None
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
        assert call.run(impl("grid", entry, "gpu")) is None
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
        impl("grid", entry, "gpu"),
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
        assert call.run(impl("grid", entry, "gpu")) is None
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
    assert call.run(impl("grid", entry, "gpu")) is None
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
    assert call.run(impl("grid", entry, "gpu")) is None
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


@pytest.mark.parametrize("arch", ptx_audit.ARCHS)
def test_the_grid_ptx_is_exact(arch):
    """As the degrid's (``test_the_degrid_ptx_is_exact``), for every grid
    and uv sampling signature of the supports ``PTX_SUPPORTS``: float adds
    only ``add.rn.f32``, no ``.ftz``, ``fma``, ``mad`` or float ``abs``,
    ``neg``, ``min`` or ``max``."""
    ptx = ptx_audit.module_ptx(
        "grid_exact",
        _grid_signatures(PTX_SUPPORTS[arch]),
        arch,
        prelude="exact_fp.cuh",
    )
    assert ptx_audit.violations(ptx, allow=("div.rn.f64",), cvt=EXACT_CVT) == []
    ops = {".".join(op) for op in ptx_audit.float_ops(ptx)}
    assert {"add.rn.f64", "mul.rn.f64", "add.rn.f32", "cvt.rn.f32.f64"} <= ops
    assert "cvt.f64.f32" in ops  # complex64 visibilities, widened exactly
