"""Tests of the gridder cases, corpus and geometry oracle (``grid_cases``).

* The geometry oracle is the reference's: :func:`grid_cases.numpy_gridder`,
  which grids, samples and normalizes from the oracle's centres, liveness and
  kernel values alone, gives the reference binding's bits at one thread (a
  NaN equals any NaN) on grid-fast's 70-case edge suite, on grid-gpu's
  random corpus and on every named edge case, for every grid and visibility
  dtype each entry takes. The edge cases reach what they are built for (the
  stencils on and over each edge, offsets of exactly +0.5, the nearest
  lookup's last table value).
* Every corpus label is what :func:`grid_cases.classify` says, and what the
  reference does: a call labelled ``raises`` raises and writes nothing;
  ``runs`` gives the oracle's bits; ``casts``, ``widens`` and ``converts``
  give the bits of the converted call, and what is written into a converted
  array is lost; a padded ``undefined`` call reads or writes the padding of
  its parents; a ``misaligned`` call's oracle is the aligned call.
* The subset rule (gpu takes => fast takes => the reference runs it as
  given) lets both take the empty calls (no rows, channels or polarizations)
  except the two that read ``delta_lm`` or ``frequency_coord`` past their
  ends first, and finds a GPU that takes a misaligned grid (P3) or a longer
  ``frequency_coord`` that fast declines.
"""

import numpy as np
import pytest

from astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp import (
    _anti_alias_grid_ext as reference,
)
from tests.unit.kernels import grid_cases as gc

REFERENCE = {entry: getattr(reference, entry) for entry in gc.ENTRIES}
C64, C128 = np.complex64, np.complex128
#: (grid dtype, visibility dtype) of each entry: every pair the binding takes
#: as given (anti_alias_grid's complex64 visibilities are the corpus's).
DTYPES = {
    "anti_alias_grid": [(C128, C128), (C64, C128)],
    "anti_alias_grid_uv_sampling": [(C128, C128), (C64, C128)],
    "anti_alias_degrid": [(C128, C128), (C128, C64), (C64, C128), (C64, C64)],
}


def _assert_oracle(case):
    for entry, pairs in DTYPES.items():
        for grid_dtype, vis_dtype in pairs:
            expected = case.call(entry, grid_dtype, vis_dtype)
            oracle = case.call(entry, grid_dtype, vis_dtype)
            expected.run(REFERENCE[entry])
            gc.numpy_gridder(oracle)
            for name in gc.WRITTEN[entry]:
                assert gc.same_bits(
                    expected.values[name], oracle.values[name], nan_payload=False
                ), (
                    case.name,
                    entry,
                    np.dtype(grid_dtype).name,
                    np.dtype(vis_dtype).name,
                    name,
                )


@pytest.mark.parametrize("seed, kind", gc.FAST_EDGE_SUITE)
def test_the_oracle_is_the_reference_on_the_fast_edge_suite(seed, kind):
    _assert_oracle(gc.fast_edge_case(seed, kind))


@pytest.mark.parametrize("seed", range(24))
def test_the_oracle_is_the_reference_on_the_gpu_corpus(seed):
    _assert_oracle(gc.gpu_corpus_case(seed))


def test_the_oracle_is_the_reference_on_a_512_square_grid():
    _assert_oracle(
        gc.random_case(512, "mixed", support=9, oversampling=300, plane=(512, 512))
    )


@pytest.mark.parametrize("name", gc.EDGE_CASES)
def test_the_oracle_is_the_reference_on_the_edge_cases(name):
    _assert_oracle(gc.edge_case(name))


def _geometry(case):
    return gc.geometry(
        case.uvw,
        case.frequency_coord,
        case.delta_lm,
        case.grid.shape[3:],
        case.support,
        case.oversampling,
        case.interpolation,
        case.cgk_1D,
    )


def test_the_edge_cases_reach_what_they_are_built_for():
    g = _geometry(gc.edge_case("edges"))
    both = g.u_centre[g.placed], g.v_centre[g.placed]
    assert set(both[0]) == set(both[1]) == {3.0, 60.0, 32.0}
    assert set(g.u_centre[~g.placed]) >= {2.0, 61.0}
    for name in ("half_offsets_nearest_os1", "half_offsets_linear_os1"):
        case = gc.edge_case(name)
        g = _geometry(case)
        assert (g.offset_u == 0.5).sum() > 0 and (g.offset_v == 0.5).sum() > 0
        assert ((g.offset_u > 0.49) & (g.offset_u < 0.5)).any() and (
            g.offset_u < -0.49
        ).any()
        assert g.table_reads[1] == case.cgk_1D.size - 1
    g = _geometry(gc.edge_case("nonfinite_uv"))
    assert g.placed.sum() == 1
    assert gc.edge_case("hot_spot").samples == 20000


def test_calls_are_fresh_copies():
    first, second = gc.base_call("anti_alias_grid"), gc.base_call("anti_alias_grid")
    for name, array in first.arrays().items():
        assert not np.shares_memory(array, second.arrays()[name]), name


def test_the_int_limits():
    for name, grid_shape, vis_shape, uvw_shape, exceeds in gc.INT_LIMITS:
        assert gc.exceeds_int(grid_shape, vis_shape, uvw_shape) is exceeds, name


ROWS = [(row, entry) for row in gc.CORPUS for entry in row.labels]
IDS = [f"{row.name}-{entry}" for row, entry in ROWS]
RUN = [(row, entry) for row, entry in ROWS if row.run]
RUN_IDS = [f"{row.name}-{entry}" for row, entry in RUN]


def test_the_corpus_covers_every_label_and_entry():
    labels = {label for row in gc.CORPUS for label in row.labels.values()}
    assert labels == set(gc.LABELS)
    for entry in gc.ENTRIES:
        assert len(gc.corpus(entry)) >= 60


@pytest.mark.parametrize("row, entry", ROWS, ids=IDS)
def test_each_label_is_what_classify_says(row, entry):
    label, reason = gc.classify(row.call(entry))
    assert label == row.labels[entry], reason


def _same_arrays(a, b):
    return [
        name for name, x in a.arrays().items() if not gc.same_bits(x, b.arrays()[name])
    ]


@pytest.mark.parametrize("row, entry", RUN, ids=RUN_IDS)
def test_each_label_is_what_the_reference_does(row, entry):
    label, function = row.labels[entry], REFERENCE[entry]
    call, untouched = row.call(entry), row.call(entry)
    if label == gc.MISALIGNED:  # never run as given: its oracle is the aligned call
        call, oracle = gc.aligned(call), gc.aligned(untouched)
        assert gc.classify(call)[0] == gc.RUNS
        call.run(function)
        gc.numpy_gridder(oracle)
        assert not [
            n
            for n in gc.WRITTEN[entry]
            if not gc.same_bits(call.values[n], oracle.values[n], False)
        ]
        return
    error, _ = gc.outcome(function, call)
    if label == gc.RAISES:
        assert error is not None
        assert _same_arrays(call, untouched) == [], error
        return
    assert error is None, error
    threads = gc.bound(untouched)[0]["processing_function_threads"]
    if label == gc.RUNS and threads == 1:
        gc.numpy_gridder(untouched)
        assert [
            n
            for n, x in call.arrays().items()
            if not gc.same_bits(x, untouched.arrays()[n], False)
        ] == []
    elif label in (gc.CASTS, gc.WIDENS, gc.CONVERTS):
        values, conversions = gc.bound(untouched)
        as_converted = gc.Call(entry, values, 0)
        as_converted.run(function)
        for name in gc.WRITTEN[entry]:
            if name in conversions:  # written into a copy, and lost
                assert gc.same_bits(call.values[name], row.call(entry).values[name]), (
                    name
                )
            else:
                assert gc.same_bits(call.values[name], values[name]), name
    elif label == gc.UNDEFINED:
        assert row.pads
        first, second = row.call(entry, 0), row.call(entry, 1)
        before = {name: parent.copy() for name, parent in first.keep.items()}
        first.run(function)
        second.run(function)
        wrote = [
            name
            for name, parent in first.keep.items()
            if not gc.same_bits(parent, before[name])
        ]
        read = [
            n
            for n in gc.WRITTEN[entry]
            if not gc.same_bits(first.values[n], second.values[n])
        ]
        assert wrote or read, "the reference touched no padding"


def _takes_as_given(call):
    return gc.classify(call)[0] in gc.TAKEN_OK


@pytest.mark.parametrize("entry", gc.ENTRIES)
def test_the_subset_rule_lets_both_take_empty_calls(entry):
    """Both designs take a call without rows, channels or polarizations, and
    write nothing: the reference runs it as given, unless it first reads
    ``frequency_coord`` past its end, or refuses a ``delta_lm`` whose shape is
    not ``(2,)`` (main 3fc0a6e7; before it, it read ``delta_lm`` past its end)."""
    calls = [(n, make) for n, make in gc.corpus_calls(entry) if n.startswith("no_")]
    violations = gc.check_subset(entry, calls, lambda c: True, lambda c: True)
    assert sorted(v.partition(" (")[0] for v in violations) == [
        f"{name}: {impl} takes a call the reference {label}"
        for name, label in (
            ("no_rows_delta_lm_size_1", "raises"),
            ("no_rows_frequency_coord_short", "undefined"),
        )
        for impl in ("fast", "gpu")
    ]
    assert {n for n, _ in calls} == {
        "no_rows",
        "no_channels",
        "no_polarizations",
        "no_rows_delta_lm_size_1",
        "no_rows_frequency_coord_short",
    }


def test_the_subset_rule_finds_a_gpu_that_takes_a_misaligned_grid():
    def gpu(call):
        grid = call.values["grid"]
        return _takes_as_given(call) or (
            isinstance(grid, np.ndarray) and not grid.flags.aligned
        )

    violations = gc.check_subset(
        "anti_alias_grid", gc.corpus_calls("anti_alias_grid"), gpu, _takes_as_given
    )
    assert [v.partition(" (")[0] for v in violations] == [
        "grid_misaligned: gpu takes it and fast declines it",
        "grid_misaligned: gpu takes a call the reference undefined",
    ]


def test_the_subset_rule_finds_a_gpu_that_takes_what_fast_declines():
    def fast(call):  # grid-fast's rule 4: frequency_coord of length n_chan
        values = call.values
        return _takes_as_given(call) and np.size(values["frequency_coord"]) == np.size(
            values["frequency_map"]
        )

    violations = gc.check_subset(
        "anti_alias_degrid", gc.corpus_calls("anti_alias_degrid"), _takes_as_given, fast
    )
    assert violations == ["frequency_coord_longer: gpu takes it and fast declines it"]


def test_the_subset_rule_finds_a_fast_that_takes_a_conversion():
    def fast(call):
        return (
            _takes_as_given(call)
            or getattr(call.values["weight"], "dtype", None) == np.float32
        )

    violations = gc.check_subset(
        "anti_alias_grid", gc.corpus_calls("anti_alias_grid"), None, fast
    )
    assert [v.partition(" (")[0] for v in violations] == [
        "weight_float32: fast takes a call the reference converts"
    ]
