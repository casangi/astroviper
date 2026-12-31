"""``grid=fast``: the decline rules (DESIGN section 5), one row per rule.

The fast entries decline every call that the reference binding would not run
exactly as given, with defined behaviour, or that the fast path cannot run;
a declined call writes nothing, and the selected wrapper then runs the
reference with the same arguments, so its result, or its exception (type and
message), is the reference's. Each row is a call of the shared decline corpus
(``grid_cases.CORPUS``, labelled with what the reference does with it) or a
row of this lane (:data:`LANE_ROWS`, labelled the same way and checked
against ``grid_cases.classify``), and gives, for each entry:

* the path of the extension's entry (``"fast"`` or ``"declined"``; a declined
  call leaves every array, and every padded parent, as it was);
* the rule that declines it, from the private entry ``_grid_blocked``
  (``stats["reason"]``), or none;
* the trace line of the call through the entry that ``resolve`` gives for
  ``grid=fast`` with a trace (path ``"declined"`` or ``"fast"``), and
  its outcome: for a declined call the reference's result or exception, for
  an accepted one the bits of the reference at one thread (NaN-aware), on
  aligned copies of a misaligned call's arrays.

The gridders take ``vis_data`` and ``weight`` in single or double precision
with any strides (positive rows); a float64, ``>c16``, ``>c8`` or list
``vis_data`` declines. Every entry has positive controls on each dtype
pair it takes, the subset rule of the shared corpus (fast takes => the
reference runs the call as given) holds on every row, and the ``int`` range
predicate is tested through ``_exceeds_int`` on shapes only (such arrays are
never allocated). Rule 6 (resources) is tested by fault injection on
``_grid_blocked``: a failing scratch allocation, or a thread of the call's
team that fails to start, declines before anything is written, and no
thread is left behind; so is rule 5's failing aligned copy of a misaligned
``cgk_1D``. Rule 4's nearest-table bound is pinned at its edge (the
shortest table runs, reading its last value; one value less declines), and
rule 4's floating-point traps are tested in a subprocess that unmasks an
exception on the calling thread. Every array here is tiny: the corpus row
with an 8 MB kernel table (``oversampling_2pow20_plus_1``) is replaced by a
lane row with two table values that the reference reads only inside of.
"""

import functools
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from tests.unit.kernels import grid_cases as gc
from tests.unit.kernels.conftest import OPTIONS

ext = pytest.importorskip(
    "astroviper._kernels.fast.grid._grid_fast_ext",
    reason="fast gridder module not built",
    exc_type=ModuleNotFoundError,
)

from astroviper._kernels import resolve  # noqa: E402
from astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp import (  # noqa: E402
    _anti_alias_grid_ext as reference,
)

#: The routines that the extension's entries run here: the session's
#: ``--kernels-isa``.
ISA = OPTIONS["isa"]


def run_blocked(entry, *args, **kwargs):
    """``_grid_blocked`` of the extension, with the routines of ``ISA``."""
    return ext._grid_blocked(entry, *args, isa=ISA, **kwargs)


def fast_entry(entry):
    """The extension's public entry ``entry``, with the routines of ``ISA``."""
    return functools.partial(getattr(ext, entry), isa=ISA)


GRID, UV, DEGRID = gc.ENTRIES
REFERENCE = {entry: getattr(reference, entry) for entry in gc.ENTRIES}
C64, C128 = np.complex64, np.complex128

#: The rules, as ``_grid_blocked`` names them (``python/bindings.cpp``);
#: FAST: the call runs.
BINDING = "rule 1: arguments"
GRID_TYPE = "rule 2: grid type"
VIS_TYPE = "rule 2: vis_data type"
ARRAY_TYPE = "rule 2: array type"
CAST = "rule 2: n_uv or delta_lm"
INT = "rule 2: int argument"
DIMENSIONS = "rule 3: dimensions"
CONTIGUITY = "rule 3: C-contiguity"
READ_ONLY = "rule 3: read-only output"
INT_RANGE = "rule 4: int range"
SHAPES = "rule 4: shapes"
MAP_VALUES = "rule 4: map values"
LIMITS = "rule 4: support or oversampling"
TABLE = "rule 4: kernel table"
TRAPS = "rule 4: floating-point traps"
MISALIGNED_OUTPUT = "rule 5: misaligned output"
OVERLAP = "rule 5: overlap"
CGK_COPY = "rule 5: cgk_1D copy"
SCRATCH = "rule 6: scratch"
THREAD_START = "rule 6: thread start"
FAST = None


def _gridders(reason, degrid):
    return {GRID: reason, UV: reason, DEGRID: degrid}


#: What the fast entries do with each row of the shared corpus: the rule that
#: declines it (one for every entry, or ``{entry: rule}``), or FAST.
CORPUS_EXPECTED = {
    "all_positional": FAST,
    "defaults_absent": FAST,
    "too_many_positionals": BINDING,
    "unknown_keyword": BINDING,
    "threads_given_twice": BINDING,
    "missing_oversampling": BINDING,
    "grid_complex64": FAST,
    "grid_list": GRID_TYPE,
    "grid_float64": GRID_TYPE,
    "grid_transposed": CONTIGUITY,
    "grid_big_endian": GRID_TYPE,
    "grid_readonly": _gridders(READ_ONLY, FAST),
    "grid_misaligned": _gridders(MISALIGNED_OUTPUT, FAST),
    "grid_taylor_view": FAST,
    "normalization_float32": ARRAY_TYPE,
    "normalization_big_endian": ARRAY_TYPE,
    "normalization_strided": ARRAY_TYPE,
    "normalization_list": ARRAY_TYPE,
    "normalization_readonly": READ_ONLY,
    "normalization_misaligned": MISALIGNED_OUTPUT,
    "normalization_short": SHAPES,
    "normalization_in_grid": OVERLAP,
    "vis_complex64": FAST,
    "vis_float64": VIS_TYPE,
    "vis_strided": {GRID: FAST, DEGRID: CONTIGUITY},
    "vis_list": VIS_TYPE,
    "vis_big_endian": VIS_TYPE,
    "vis_readonly": {GRID: FAST, DEGRID: READ_ONLY},
    "vis_misaligned": FAST,
    "vis_short": SHAPES,
    "vis_in_grid": OVERLAP,
    "weight_float32": FAST,
    "weight_strided": FAST,
    "weight_misaligned": FAST,
    "weight_short": SHAPES,
    "uvw_float32": ARRAY_TYPE,
    "uvw_two_columns": DIMENSIONS,
    "uvw_flat": DIMENSIONS,
    "uvw_misaligned": FAST,
    "frequency_coord_longer": SHAPES,
    "frequency_coord_2d": SHAPES,
    "frequency_coord_float32": ARRAY_TYPE,
    "frequency_coord_short": SHAPES,
    "frequency_map_int32": ARRAY_TYPE,
    "frequency_map_misaligned": FAST,
    "pol_map_permuted": FAST,
    "pol_map_repeated": FAST,
    "time_map_longer": SHAPES,
    "time_map_short": SHAPES,
    "frequency_map_out_of_range": MAP_VALUES,
    "time_map_out_of_range": MAP_VALUES,
    "pol_map_negative": MAP_VALUES,
    "cgk_2d": TABLE,
    "cgk_float32": ARRAY_TYPE,
    "cgk_misaligned": FAST,
    "cgk_nan_entry": FAST,
    "cgk_one_short_linear": TABLE,
    "cgk_short_linear": TABLE,
    "cgk_minimal_nearest_os1": FAST,
    "cgk_production_nearest_os1": TABLE,
    "support_0": LIMITS,
    "support_negative": LIMITS,
    "support_129": LIMITS,
    "support_float": INT,
    "support_numpy_float32": FAST,
    "oversampling_0_linear": LIMITS,
    "oversampling_0_nearest": LIMITS,
    "oversampling_2pow20_plus_1": LIMITS,
    "interpolation_2": FAST,
    "interpolation_minus_1": FAST,
    "interpolation_float": INT,
    "threads_string": INT,
    "threads_float": INT,
    "threads_2pow31": INT,
    "threads_6": FAST,
    "threads_0": FAST,
    "threads_minus_1": FAST,
    "n_uv_list": FAST,
    "n_uv_int32": FAST,
    "n_uv_float": FAST,
    "n_uv_string": CAST,
    "delta_lm_float32": FAST,
    "delta_lm_list": FAST,
    "delta_lm_3": DIMENSIONS,
    "delta_lm_2d": DIMENSIONS,
    "delta_lm_size_1": DIMENSIONS,
    "no_rows": FAST,
    "no_polarizations": FAST,
    "no_channels": FAST,
    "no_rows_frequency_coord_short": SHAPES,
    "no_rows_delta_lm_size_1": DIMENSIONS,
}
#: Corpus rows not run here: its arrays are not tiny (an 8 MB kernel table);
#: ``oversampling_2pow20_plus_1_two_values`` is the same rule on two values.
NOT_TINY = {"oversampling_2pow20_plus_1"}


# ------------------------------------------------------------ lane rows
def _changed(**changes):
    """A builder of the base call with ``changes[name](value, call)`` (or a
    plain value) for each argument the entry takes."""

    def build(entry, fill=0):
        call = gc.base_call(entry)
        for name, change in changes.items():
            if name in call.values:
                value = call.values[name]
                if callable(change):
                    call.values[name] = change(value, call)
                else:  # a plain value (an array copied)
                    call.values[name] = (
                        change.copy() if isinstance(change, np.ndarray) else change
                    )
        return call

    return build


def _strided_complex64(vis, call):
    return np.repeat(vis.astype(C64), 2, axis=-1)[..., ::2]


def _strided_float32(weight, call):
    return np.repeat(weight.astype(np.float32), 2, axis=-1)[..., ::2]


def _after_strided_weights(normalization, call):
    """The normalization in the last bytes of the memory that strided weights
    span."""
    parent = np.repeat(call.values["weight"], 2, axis=-1)
    call.values["weight"] = parent[..., ::2]
    view = parent.reshape(-1)[-normalization.size - 1 : -1]
    return view.reshape(normalization.shape)


def _integer_uvw(uvw, call):
    """Whole metres: every offset is 0 (1 and 2 cells per metre), so a
    support-1 linear lookup reads the table values 0 and 1 only."""
    return np.round(uvw)


def _view_of(name, dtype):
    """A change that puts the value into the first bytes of argument
    ``name`` and returns it as a view of them."""

    def change(value, call):
        value = np.asarray(value)
        target = call.values[name].reshape(-1).view(np.uint8)
        view = target[: value.nbytes].view(dtype).reshape(value.shape)
        view[...] = value
        return view

    return change


def _no_rows(n_baseline):
    """No rows (``n_time = 0``) and ``n_baseline`` baselines: arrays of 0 bytes."""

    def change(value, call):
        v = call.values
        v["uvw"] = np.zeros((0, n_baseline, 3))
        v["time_map"] = np.zeros(0, np.int64)
        for name in ("vis_data", "weight"):
            if name in v:
                v[name] = np.zeros((0, n_baseline, *v[name].shape[2:]), v[name].dtype)
        return v["uvw"]

    return change


def _empty_planes_over_int(grid, call):
    """A grid of 0 bytes, (0, 3, 1, 32768, 32768), whose trailing products
    exceed int, and its normalization."""
    _no_rows(5)(None, call)
    call.values["pol_map"] = np.zeros(2, np.int64)
    if "normalization" in call.values:
        call.values["normalization"] = np.zeros((0, 3, 1))
    return np.zeros((0, 3, 1, 32768, 32768), grid.dtype)


def _labels(grid, uv, degrid):
    return {GRID: grid, UV: uv, DEGRID: degrid}


#: This lane's rows: ``(Row, expected)``, the expected rules as in
#: :data:`CORPUS_EXPECTED`.
LANE_ROWS = [
    (
        gc.Row(
            "vis_complex64_big_endian",
            {GRID: gc.RAISES, DEGRID: gc.RAISES},
            _changed(vis_data=lambda vis, call: vis.astype(">c8")),
        ),
        VIS_TYPE,
    ),
    (
        gc.Row(
            "vis_complex64_strided",
            {GRID: gc.RUNS, DEGRID: gc.RAISES},
            _changed(vis_data=_strided_complex64),
        ),
        {GRID: FAST, DEGRID: CONTIGUITY},
    ),
    (
        gc.Row(
            "samples_single_precision_strided",
            dict.fromkeys(gc.GRID_ENTRIES, gc.RUNS),
            _changed(vis_data=_strided_complex64, weight=_strided_float32),
            "one channel of a chunk of float32 weights, as imaging gives it",
        ),
        FAST,
    ),
    (
        gc.Row(
            "normalization_between_weights",
            dict.fromkeys(gc.GRID_ENTRIES, gc.ALIASED),
            _changed(normalization=_after_strided_weights),
            "past the first weight.nbytes bytes of the weights' memory",
        ),
        OVERLAP,
    ),
    (
        gc.Row(
            "oversampling_2pow20_plus_1_two_values",
            dict.fromkeys(gc.ENTRIES, gc.RUNS),
            _changed(
                support=1,
                oversampling=2**20 + 1,
                interpolation=1,
                uvw=_integer_uvw,
                cgk_1D=np.array([1.0, 0.5]),
            ),
            "above the fast path's static limit; the reference reads cgk_1D[0:2]",
        ),
        LIMITS,
    ),
    (
        gc.Row(
            "normalization_in_weight",
            dict.fromkeys(gc.GRID_ENTRIES, gc.ALIASED),
            _changed(normalization=_view_of("weight", np.float64)),
        ),
        OVERLAP,
    ),
    (
        gc.Row(
            "uvw_in_vis",
            {GRID: gc.RUNS, DEGRID: gc.ALIASED},
            _changed(uvw=_view_of("vis_data", np.float64)),
            "anti_alias_grid only reads vis_data",
        ),
        {GRID: FAST, DEGRID: OVERLAP},
    ),
    (
        gc.Row(
            "n_uv_in_grid",
            _labels(gc.ALIASED, gc.ALIASED, gc.RUNS),
            _changed(n_uv=_view_of("grid", np.int64)),
            "the degrid only reads the grid",
        ),
        _gridders(OVERLAP, FAST),
    ),
    (
        gc.Row(
            "cgk_in_grid",
            _labels(gc.ALIASED, gc.ALIASED, gc.RUNS),
            _changed(cgk_1D=_view_of("grid", np.float64)),
            "the degrid only reads the grid",
        ),
        _gridders(OVERLAP, FAST),
    ),
    (
        gc.Row(
            "support_1",
            dict.fromkeys(gc.ENTRIES, gc.RUNS),
            _changed(support=1, cgk_1D=gc.kernel_table(1, 10, 1)),
        ),
        FAST,
    ),
    (
        gc.Row(
            "support_128",
            dict.fromkeys(gc.ENTRIES, gc.RUNS),
            _changed(support=128, cgk_1D=gc.kernel_table(128, 10, 1)),
            "every stencil is wider than the grid",
        ),
        FAST,
    ),
    (
        gc.Row(
            "oversampling_1_linear",
            dict.fromkeys(gc.ENTRIES, gc.RUNS),
            _changed(oversampling=1, cgk_1D=gc.kernel_table(7, 1, 1)),
        ),
        FAST,
    ),
    (
        gc.Row(
            "int_range_empty_planes",
            dict.fromkeys(gc.ENTRIES, gc.UNDEFINED),
            _changed(grid=_empty_planes_over_int),
            "a grid of 0 bytes whose strides exceed int; no rows",
            run=False,
        ),
        INT_RANGE,
    ),
    (
        gc.Row(
            "int_range_many_baselines",
            dict.fromkeys(gc.ENTRIES, gc.UNDEFINED),
            _changed(uvw=_no_rows(715827883)),
            "715,827,883 baselines of 0 rows: uvw.size and the vis strides exceed int",
            run=False,
        ),
        INT_RANGE,
    ),
]


def _expected(expected, entry):
    return expected.get(entry) if isinstance(expected, dict) else expected


ROWS = [
    (row, entry, _expected(CORPUS_EXPECTED[row.name], entry))
    for row in gc.CORPUS
    if row.name not in NOT_TINY
    for entry in row.labels
]
ROWS += [
    (row, entry, _expected(expected, entry))
    for row, expected in LANE_ROWS
    for entry in row.labels
]
IDS = [f"{row.name}-{entry}" for row, entry, _ in ROWS]


def test_every_corpus_row_has_its_rule():
    assert set(CORPUS_EXPECTED) == {row.name for row in gc.CORPUS}
    for row in gc.CORPUS:
        expected = CORPUS_EXPECTED[row.name]
        if isinstance(expected, dict):
            assert set(expected) == set(row.labels), row.name


@pytest.mark.parametrize(
    "row, entry",
    [(row, entry) for row, _ in LANE_ROWS for entry in row.labels],
    ids=[f"{row.name}-{entry}" for row, _ in LANE_ROWS for entry in row.labels],
)
def test_each_lane_row_is_labelled_as_classify_says(row, entry):
    label, reason = gc.classify(row.call(entry))
    assert label == row.labels[entry], reason


# --------------------------------------------------------------- helpers
@pytest.fixture
def switched(tmp_path):
    """``switched(call)``: ``(path, error, arrays)`` of ``call`` run through
    the entry that ``resolve`` gives for ``grid=fast`` with a trace
    directory: its trace line's path, and the exception (type name and
    message) and the arrays afterwards (:func:`grid_cases.outcome`)."""
    kernels = {"selection": "grid=fast", "trace": str(tmp_path)}
    hooked = {entry: resolve(kernels, "grid", entry) for entry in gc.ENTRIES}

    def run(call):
        with np.errstate(all="ignore"):
            error, arrays = gc.outcome(hooked[call.entry], call)
        (trace,) = tmp_path.glob("kernels-*.jsonl")
        record = json.loads(trace.read_text().splitlines()[-1])
        assert (record["kernel"], record["entry"], record["impl"]) == (
            "grid",
            call.entry,
            "fast",
        )
        assert record["error"] == (error[0] if error else None)
        return record["path"], error, arrays

    return run


def _oracle(call, label):
    """The reference's run of an accepted ``call`` at one thread (on aligned
    copies of a misaligned call's arrays): the call afterwards."""
    if label == gc.MISALIGNED:
        call = gc.aligned(call)
    if "processing_function_threads" in call.values:
        call.values["processing_function_threads"] = 1
    with np.errstate(all="ignore"):
        call.run(REFERENCE[call.entry])
    return call


def _assert_oracle(entry, arrays, oracle):
    """The arrays of an accepted call against its oracle's: the written ones
    (and their padded parents) NaN-aware bitwise, the others byte for byte."""
    written = set(gc.WRITTEN[entry]) | {f"parent of {w}" for w in gc.WRITTEN[entry]}
    expected = oracle.arrays()
    assert set(expected) <= set(arrays)
    for name, value in expected.items():
        assert gc.same_bits(arrays[name], value, nan_payload=name not in written), name


def _untouched(call, before):
    return [k for k, v in call.arrays().items() if not gc.same_bits(v, before[k])]


# ------------------------------------------------------------------ rows
@pytest.mark.parametrize("row, entry, rule", ROWS, ids=IDS)
def test_each_row(row, entry, rule, switched):
    """The row's path from the extension's entry, the rule that declines it,
    and its outcome through the switch: the reference's result or exception
    for a declined call, the reference's bits at one thread for an accepted
    one."""
    path = "fast" if rule is None else "declined"
    call = row.call(entry)
    before = {k: v.copy() for k, v in call.arrays().items()}
    with np.errstate(all="ignore"):
        assert fast_entry(entry)(*call.args, **call.kwargs) == path
    if rule is not None:
        assert _untouched(call, before) == []
    blocked = row.call(entry)
    with np.errstate(all="ignore"):
        blocked_path, stats = run_blocked(entry, *blocked.args, **blocked.kwargs)
    assert (blocked_path, stats["reason"]) == (path, rule)
    if rule is not None and not row.run:
        return  # never run on the reference as given (see the row's note)
    traced, error, arrays = switched(row.call(entry))
    assert traced == path
    if rule is None:
        assert error is None
        _assert_oracle(entry, arrays, _oracle(row.call(entry), row.labels[entry]))
        return
    ref_error, ref_arrays = gc.outcome(REFERENCE[entry], row.call(entry))
    assert error == ref_error
    assert set(arrays) == set(ref_arrays)
    assert [k for k in arrays if not gc.same_bits(arrays[k], ref_arrays[k])] == []


@pytest.mark.parametrize("entry", gc.ENTRIES)
def test_the_subset_rule_holds(entry):
    """Fast takes a call => the reference runs it as given (the shared
    corpus's rule, INTEGRATION P3), over every row of the entry."""

    def fast_takes(call):
        with np.errstate(all="ignore"):
            return fast_entry(entry)(*call.args, **call.kwargs) == "fast"

    calls = [
        (row.name, lambda row=row: row.call(entry))
        for row, row_entry, _ in ROWS
        if row_entry == entry
    ]
    assert gc.check_subset(entry, calls, None, fast_takes) == []


DTYPE_PAIRS = [
    (GRID, C128, C128),
    (GRID, C64, C128),
    (GRID, C128, C64),
    (GRID, C64, C64),
    (UV, C128, C128),
    (UV, C64, C128),
    (DEGRID, C128, C128),
    (DEGRID, C128, C64),
    (DEGRID, C64, C128),
    (DEGRID, C64, C64),
]


@pytest.mark.parametrize(
    "entry, grid_dtype, vis_dtype",
    DTYPE_PAIRS,
    ids=[f"{e}-{np.dtype(g).name}-vis_{np.dtype(v).name}" for e, g, v in DTYPE_PAIRS],
)
def test_positive_controls(entry, grid_dtype, vis_dtype, switched):
    """The base call of each entry on each dtype pair it takes (a
    complex64 ``vis_data`` of ``anti_alias_grid``) runs fast, through the
    switch, with the reference's bits at one thread."""
    traced, error, arrays = switched(gc.base_call(entry, grid_dtype, vis_dtype, 6))
    assert (traced, error) == ("fast", None)
    oracle = _oracle(gc.base_call(entry, grid_dtype, vis_dtype), gc.RUNS)
    _assert_oracle(entry, arrays, oracle)
    written = gc.WRITTEN[entry][0]
    initial = gc.base_call(entry, grid_dtype, vis_dtype).values[written]
    assert not gc.same_bits(arrays[written], initial)  # it wrote


# ------------------------------------------------------------ int range
#: More shapes at the ``int`` limit, as :data:`grid_cases.INT_LIMITS`.
MORE_LIMITS = [
    ("grid_size_at_limit", (gc.INT_MAX, 1, 1, 1, 1), (1, 1, 1, 1), (1, 1, 3), False),
    ("grid_extent_over", (1, 1, 1, 1, 2**31), (1, 1, 1, 1), (1, 1, 3), True),
    (
        "normalization_over",
        (2**16, 2**16, 1, 0, 0),
        (1, 1, 1, 1),
        (1, 1, 3),
        True,
    ),
    (
        "uvw_at_limit",
        (1, 1, 1, 8, 8),
        (1, 715827882, 1, 1),
        (1, 715827882, 3),
        False,
    ),
    ("empty_everything", (0, 0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 3), False),
]


@pytest.mark.parametrize(
    "grid_shape, vis_shape, uvw_shape, exceeds",
    [limit[1:] for limit in gc.INT_LIMITS + MORE_LIMITS],
    ids=[limit[0] for limit in gc.INT_LIMITS + MORE_LIMITS],
)
def test_exceeds_int(grid_shape, vis_shape, uvw_shape, exceeds):
    assert ext._exceeds_int(grid_shape, vis_shape, uvw_shape) is exceeds
    assert gc.exceeds_int(grid_shape, vis_shape, uvw_shape) is exceeds


def test_exceeds_int_is_the_corpus_predicate():
    """On 2,000 random shapes of extents around the limits, the rule's
    predicate is the corpus's (shapes only)."""
    rng = np.random.default_rng(20261124)
    pool = [0, 1, 2, 3, 7, 46340, 46341, 2**15, 2**16, 2**30, gc.INT_MAX, 2**31]
    for _ in range(2000):
        grid, vis, uvw = (tuple(int(x) for x in rng.choice(pool, n)) for n in (5, 4, 2))
        uvw = (*uvw, 3)
        assert ext._exceeds_int(grid, vis, uvw) is gc.exceeds_int(grid, vis, uvw), (
            grid,
            vis,
            uvw,
        )


def test_exceeds_int_takes_shapes_only():
    with pytest.raises(ValueError, match="grid_shape must have 5 extents"):
        ext._exceeds_int((1, 1, 1, 1), (1, 1, 1, 1), (1, 1, 3))
    with pytest.raises(ValueError, match="vis_shape has a negative extent"):
        ext._exceeds_int((1, 1, 1, 1, 1), (1, -1, 1, 1), (1, 1, 3))


# ------------------------------------------------------------ rule 6 faults
def _tasks():
    """The task (thread) ids of this process (Linux: /proc/self/task)."""
    return {task.name for task in Path("/proc/self/task").iterdir()}


def _new_live_threads(before):
    """The tasks of this process that were not there before and have not
    exited (a joined thread's task, while the kernel still lists it, is a
    zombie or dead: state Z or X). Unlike a count of the process's threads,
    a thread of another owner that ends meanwhile changes nothing.
    Re-checked every 10 ms for up to 2 s: a joined thread may still be exiting."""
    deadline = time.monotonic() + 2.0
    while True:
        live = []
        for task in Path("/proc/self/task").iterdir():
            if task.name in before:
                continue
            try:
                state = (task / "stat").read_text().rpartition(")")[2].split()[0]
            except OSError:  # gone meanwhile
                continue
            if state not in ("Z", "X"):
                live.append((task.name, state))
        if not live or time.monotonic() >= deadline:
            return live
        time.sleep(0.01)


#: A team of 4: the first, a middle and the last of its started threads fail.
TEAM = 4


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or len(os.sched_getaffinity(0)) < TEAM,
    reason="needs /proc and 4 CPUs",
)
@pytest.mark.parametrize(
    "fault",
    [("fail_alloc", True), *(("fail_thread_start", w) for w in range(1, TEAM))],
    ids=["fail_alloc", *(f"fail_thread_start_{w}" for w in range(1, TEAM))],
)
@pytest.mark.parametrize("entry", gc.ENTRIES)
def test_rule_6_faults(entry, fault):
    """Rule 6 by fault injection on ``_grid_blocked``, on a team of 4 threads
    (the cap by work off): a scratch allocation that fails, or the start of
    worker 1, 2 or 3 that fails (the started workers then leave the start
    barrier without working and are joined), declines with every array as it
    was and no thread of the call outliving it; the same call without the
    fault runs fast on the 4 threads."""
    call = gc.base_call(entry, threads=TEAM)
    before = {k: v.copy() for k, v in call.arrays().items()}
    tasks = _tasks()
    path, stats = run_blocked(
        entry, *call.args, work_cap=False, **dict([fault]), **call.kwargs
    )
    assert _new_live_threads(tasks) == []
    rule = SCRATCH if fault[0] == "fail_alloc" else THREAD_START
    assert (path, stats["reason"]) == ("declined", rule)
    assert _untouched(call, before) == []
    control = gc.base_call(entry, threads=TEAM)
    path, stats = run_blocked(entry, *control.args, work_cap=False, **control.kwargs)
    assert (path, stats["reason"], stats["threads"]) == ("fast", None, TEAM)
    assert _untouched(control, before) != []


@pytest.mark.parametrize("entry", gc.ENTRIES)
def test_rule_5_cgk_copy_fault(entry):
    """Rule 5's aligned copy of a misaligned ``cgk_1D`` by fault injection on
    ``_grid_blocked`` (``fail_cgk_copy``: the copy fails, as when NumPy cannot
    allocate it): the call declines with every array as it was. Without the
    fault the same call runs fast on the copy, and with an aligned ``cgk_1D``
    no copy is made, so the fault is never reached."""
    call = gc.base_call(entry)
    call.values["cgk_1D"] = gc.misaligned(call.values["cgk_1D"], 3)
    before = {k: v.copy() for k, v in call.arrays().items()}
    path, stats = run_blocked(entry, *call.args, fail_cgk_copy=True, **call.kwargs)
    assert (path, stats["reason"]) == ("declined", CGK_COPY)
    assert _untouched(call, before) == []
    path, stats = run_blocked(entry, *call.args, **call.kwargs)
    assert (path, stats["reason"]) == ("fast", None)
    assert _untouched(call, before) != []
    aligned = gc.base_call(entry)
    assert aligned.values["cgk_1D"].flags.aligned
    path, stats = run_blocked(
        entry, *aligned.args, fail_cgk_copy=True, **aligned.kwargs
    )
    assert (path, stats["reason"]) == ("fast", None)


# ------------------------------------------------- rule 4: nearest table
#: (support, oversampling) where the nearest lookup's largest index, os * sc
#: + (os + 1) // 2 (sc = support // 2), is read: odd supports at an odd and
#: an even os, and even supports at even ones (an even support at an odd os
#: reads one value less, so the rule is one value conservative there).
NEAREST_EDGES = [(7, 2), (7, 3), (7, 10), (7, 101), (8, 2), (8, 10), (1, 3)]


def _shortest_nearest(support, oversampling):
    """Rule 4's shortest nearest table (``bindings.cpp`` ``table_length``):
    ``os * sc + (os + 1) // 2 + 1``, shorter than production's ``os * (sc +
    1)`` from os = 4 on."""
    return oversampling * (support // 2) + (oversampling + 1) // 2 + 1


@pytest.mark.parametrize(
    "support, oversampling",
    NEAREST_EDGES,
    ids=[f"S{s}-os{o}" for s, o in NEAREST_EDGES],
)
@pytest.mark.parametrize("entry", gc.ENTRIES)
def test_nearest_table_bound(entry, support, oversampling):
    """Rule 4's nearest-table bound at its edge, on uv positions at offsets of
    +0.5 cells and an ulp either side: the shortest table that rule 4 accepts,
    followed in memory by NaNs, runs fast with the reference's bits and no NaN
    in its outputs (nothing past it is read); with its last value NaN instead
    the outputs change in both (the last value is read); and a table one
    value shorter declines (rule 4: kernel table) with nothing written. A
    bound loosened by one would take that call and read past the table."""
    length = _shortest_nearest(support, oversampling)
    case = gc._half_offsets(support, oversampling, 0)  # its table replaced below

    def with_table(call, last=None, size=length):
        # positive values (a production table of support 1 is all zeros), then NaNs
        buffer = np.full(size + 16, np.nan)
        buffer[:size] = np.linspace(1.0, 0.5, size)
        if last is not None:
            buffer[size - 1] = last
        call.values["cgk_1D"] = buffer[:size]
        return call

    outputs = {}
    for last in (None, np.nan):
        ref_call = with_table(case.call(entry), last)
        fast_call = with_table(case.call(entry), last)
        with np.errstate(all="ignore"):
            ref_call.run(REFERENCE[entry])
            path, stats = run_blocked(entry, *fast_call.args, **fast_call.kwargs)
        assert (path, stats["reason"]) == ("fast", None), last
        for name in gc.WRITTEN[entry]:
            assert gc.same_bits(
                ref_call.values[name], fast_call.values[name], nan_payload=False
            ), (last, name)
        outputs[last is None] = [fast_call.values[n] for n in gc.WRITTEN[entry]]
    for value in outputs[True]:
        assert not np.isnan(value).any()
    changed = [
        not gc.same_bits(a, b)
        for a, b in zip(outputs[True], outputs[False], strict=True)
    ]
    assert any(changed), "the last value is read"
    short = with_table(case.call(entry), size=length - 1)
    before = {k: v.copy() for k, v in short.arrays().items()}
    with np.errstate(all="ignore"):
        path, stats = run_blocked(entry, *short.args, **short.kwargs)
        assert fast_entry(entry)(*short.args, **short.kwargs) == "declined"
    assert (path, stats["reason"]) == ("declined", TABLE)
    assert _untouched(short, before) == []


# ------------------------------------------- rule 4: floating-point traps
FP_TRAPS_RUN = """
import ctypes, json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from tests.unit.kernels import grid_cases as gc
from astroviper._kernels.fast import grid as fast
from astroviper._kernels.fast.grid import _grid_fast_ext as ext
from astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp import (
    _anti_alias_grid_ext as reference,
)

libm = ctypes.CDLL("libm.so.6")
mode = ctypes.create_string_buffer(8)  # glibc x86-64 femode_t: x87 control word, MXCSR at 4


def mxcsr(value=None):
    libm.fegetmode(mode)
    if value is not None:
        mode[4:8] = value.to_bytes(4, "little")
        libm.fesetmode(mode)
    return int.from_bytes(mode.raw[4:8], "little")


def unmasked(bit, function, *args, **kwargs):
    mxcsr(default & ~bit)
    try:
        return function(*args, **kwargs)
    finally:
        mxcsr(default)


def snapshot(call):
    return {k: v.tobytes() for k, v in call.arrays().items()}


GRID, UV, DEGRID = gc.ENTRIES
INVALID, OVERFLOW = 0x80, 0x400
SNAN = 0x7FF0000000000001
case = gc.random_case(4242, "base", support=7, oversampling=100, interpolation=1,
                      plane=(64, 64), rows=(2, 60, 2, 2), arange_pols=True)
case.uvw = case.uvw * np.array([0.3, 0.3, 1.0])


def uv_snan_imag():
    # signalling-NaN imaginary parts, which the reference never reads
    call = case.call(UV)
    call.values["grid"].view(np.uint64)[..., 1::2] = SNAN
    return call


def degrid_dead_pol():
    # polarization 1 skipped (its current visibilities NaN) over a plane of signalling NaNs
    call = case.call(DEGRID)
    call.values["vis_data"][..., 0] = 1.0 + 1.0j
    call.values["vis_data"][..., 1] = complex(np.nan, 0.0)
    call.values["grid"][:, :, 1].view(np.uint64)[...] = SNAN
    return call


def grid_zero_and_invalid():
    # Both sets leave the grid untouched. Only the valid zeros contribute weight.
    # For the NaNs, even evaluating the unused weight * norm would trap.
    call = case.call(GRID)
    call.values["vis_data"][..., 1] = 0.0
    call.values["weight"][..., 1] = 1.0
    call.values["vis_data"][:, ::2, :, 1] = complex(np.nan, 0.0)
    call.values["weight"][:, ::2, :, 1] = 1.7e308
    call.values["normalization"][..., 1] = 0.0
    return call


default = mxcsr()
out = {"default_masked": default & 0x1F80 == 0x1F80, "masks": {}, "scenarios": {}}
for entry in gc.ENTRIES:
    for bit in (0x80, 0x100, 0x200, 0x400, 0x800, 0x1000):
        call = gc.base_call(entry)
        args, kwargs, before = call.args, call.kwargs, snapshot(call)
        path, stats = unmasked(bit, ext._grid_blocked, entry, *args, **kwargs)
        out["masks"][f"{entry} {bit:#x}"] = [path, stats["reason"], snapshot(call) == before]
for build, bit in ((uv_snan_imag, INVALID), (degrid_dead_pol, INVALID), (grid_zero_and_invalid, OVERFLOW)):
    call = build()
    entry = call.entry
    before = snapshot(call)
    raw = unmasked(bit, getattr(ext, entry), *call.args, **call.kwargs)
    untouched = snapshot(call) == before
    unmasked(bit, getattr(fast, entry), *call.args, **call.kwargs)  # declined: the reference runs
    oracle = build()
    unmasked(bit, getattr(reference, entry), *oracle.args, **oracle.kwargs)
    masked = build()
    if build is grid_zero_and_invalid:
        norm = call.values["normalization"][..., 1]
        assert np.isfinite(norm).all() and (norm > 0).any()
        assert gc.same_bits(call.values["grid"][:, :, 1], masked.values["grid"][:, :, 1])
    with np.errstate(all="ignore"):
        path, _ = ext._grid_blocked(entry, *masked.args, **masked.kwargs)
        declined_same = all(
            gc.same_bits(call.values[w], oracle.values[w]) for w in gc.WRITTEN[entry]
        )
        fast_same = all(
            gc.same_bits(masked.values[w], oracle.values[w], nan_payload=False)
            for w in gc.WRITTEN[entry]
        )
    out["scenarios"][build.__name__] = [raw, untouched, declined_same, path, fast_same]
print("RESULT", json.dumps(out))
"""


@pytest.mark.skipif(
    platform.machine().lower() not in ("x86_64", "amd64")
    or not sys.platform.startswith("linux"),
    reason="sets MXCSR through glibc's femode_t",
)
def test_floating_point_traps_decline(run_python):
    """Rule 4's floating-point traps, in a fresh interpreter: with any one of
    the six exceptions unmasked in MXCSR on the calling thread, every entry
    declines (rule 4: floating-point traps) with nothing written. Three calls
    in which the fast path would run an operation that the reference never
    runs, and that traps once its exception is unmasked (uv sampling over
    signalling-NaN imaginary parts, invalid; a degrid polarization skipped
    over a plane of signalling NaNs, invalid; a gridder polarization with
    unit-weight zero residuals and NaNs whose unused normalization terms
    would overflow): with the
    exception unmasked each declines, and the selected wrapper then runs the
    reference, which completes with its own bits; with every exception masked
    each runs fast with the reference's bits."""
    root = str(Path(__file__).parents[3])
    result = json.loads(run_python("-c", FP_TRAPS_RUN, root).rpartition("RESULT ")[2])
    assert result["default_masked"]
    assert len(result["masks"]) == 3 * 6
    for key, row in result["masks"].items():
        assert row == ["declined", TRAPS, True], key
    assert result["scenarios"] == {
        name: ["declined", True, True, "fast", True]
        for name in ("uv_snan_imag", "degrid_dead_pol", "grid_zero_and_invalid")
    }


# ---------------------------------------------------------- binding edge
def test_an_unencodable_keyword_is_the_reference(run_python):
    """A keyword name that UTF-8 cannot encode (a lone surrogate) declines,
    writing nothing (names are compared in place, by no conversion that could
    raise), and the call is then the reference's. Each outcome is that of a
    fresh interpreter, compared whole: exit status and standard error."""
    code = (
        "import sys\n"
        "import numpy as np\n"
        "from astroviper._kernels import impl\n"
        "from astroviper._kernels.fast.grid import _grid_fast_ext as ext\n"
        "sys.path.insert(0, sys.argv[2])\n"
        "from tests.unit.kernels import grid_cases as gc\n"
        "call = gc.base_call('anti_alias_grid')\n"
        "kwargs = call.kwargs | {'\\udcff': 1}\n"
        "if sys.argv[1] == 'fast':\n"
        "    before = call.values['grid'].tobytes()\n"
        "    print(ext.anti_alias_grid(*call.args, **kwargs), flush=True)\n"
        "    assert call.values['grid'].tobytes() == before\n"
        "impl('grid', 'anti_alias_grid', sys.argv[1])(*call.args, **kwargs)\n"
    )
    root = str(__import__("pathlib").Path(__file__).parents[3])
    quiet = {"PYTHONFAULTHANDLER": "", "PYTHONDEVMODE": ""}  # its frames differ
    fast_run, ref_run = (
        run_python("-c", code, name, root, check=False, **quiet)
        for name in ("fast", "ref")
    )
    assert fast_run.stdout == "declined\n" and ref_run.returncode != 0
    assert (fast_run.returncode, fast_run.stderr) == (
        ref_run.returncode,
        ref_run.stderr,
    )
