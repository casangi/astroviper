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
"""

import json
import logging
import re
import socket
import sys
import types

import numpy as np
import pytest

from astroviper._kernels import _switch, impl
from astroviper._kernels.gpu import _runtime
from astroviper._kernels.gpu import grid as gpu_grid
from tests.unit.kernels import grid_cases as gc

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
