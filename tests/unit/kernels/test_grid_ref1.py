"""``grid=ref1``: the reference gridder at one thread, bit for bit.

Each entry of ``astroviper._kernels.fast.grid_ref1`` is compared with the
reference binding called with ``processing_function_threads=1``, byte for byte
on every argument afterwards (the grid, normalization and visibilities it
writes, and the inputs it reads), with the thread count given by position, by
keyword or not at all, as an integer or as a number that the binding converts
by ``int()``, for every grid and visibility dtype the binding takes.
A spy shows the arguments the reference receives. Calls that the reference
refuses raise its own exception, type and message, and write nothing. Through
the switch (the entries that ``resolve`` gives for ``"grid=ref1"`` with a
trace, in a subprocess that takes the value from its arguments) the calls give
the same bytes and are traced on path ``"ref1"``.
"""

import inspect
import json
from decimal import Decimal

import numpy as np
import pytest

from astroviper._kernels.fast import grid_ref1
from astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp import (
    _anti_alias_grid_ext as reference,
)

ENTRIES = ("anti_alias_grid", "anti_alias_grid_uv_sampling", "anti_alias_degrid")
#: The position of ``processing_function_threads`` in each entry.
POSITION = dict(zip(ENTRIES, (15, 14, 13), strict=True))
THREADS = "processing_function_threads"


def gridder_arguments(entry, grid_dtype="complex128", vis_dtype="complex128"):
    """The positional arguments of ``entry`` up to ``interpolation`` (linear),
    for a 48 x 48 grid of 3 channels and 2 polarizations that already holds
    values, and 2 x 40 rows whose samples all fall within two cells of its
    centre, so that many of them add to each grid word."""
    import numpy as np

    rng = np.random.default_rng(0)
    rows = (2, 40, 3, 2)  # times, baselines, channels, polarizations
    planes = (1, 3, 2, 48, 48)
    grid = rng.standard_normal(planes) + 1j * rng.standard_normal(planes)
    normalization = rng.uniform(0.0, 2.0, planes[:3])
    vis = rng.standard_normal(rows) + 1j * rng.standard_normal(rows)
    # uvw, the frequencies, their map, and the time and polarization maps
    axes = (
        rng.uniform(-30.0, 30.0, (2, 40, 3)),
        np.linspace(1.0e9, 1.5e9, 3),
        np.arange(3, dtype=np.int64),
        np.zeros(2, np.int64),
        np.arange(2, dtype=np.int64),
    )
    weight = rng.uniform(0.1, 1.0, rows)
    kernel = np.cos(np.linspace(0.0, 1.5, 100 * (7 // 2 + 1)))
    # n_uv, delta_lm, support, oversampling and interpolation
    plane = (np.array([48, 48]), np.array([2.0e-4, 2.0e-4]), 7, 100, 1)
    grid, vis = grid.astype(grid_dtype), vis.astype(vis_dtype)
    if entry == "anti_alias_grid":
        return [grid, normalization, vis, *axes, weight, kernel, *plane]
    if entry == "anti_alias_grid_uv_sampling":
        return [grid, normalization, *axes, weight, kernel, *plane]
    return [grid, vis, *axes, kernel, *plane]


def _same(a, b):
    """Whether two argument lists hold the same values, arrays byte for byte."""
    return all(
        type(x) is type(y)
        and (
            x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
            if isinstance(x, np.ndarray)
            else x == y
        )
        for x, y in zip(a, b, strict=True)
    )


C64, C128 = "complex64", "complex128"
#: (entry, grid dtype, visibility dtype): each type the binding takes (a
#: complex64 ``vis_data`` of ``anti_alias_grid`` by its own conversion).
DTYPES = [
    ("anti_alias_grid", C128, C128),
    ("anti_alias_grid", C64, C128),
    ("anti_alias_grid", C128, C64),
    ("anti_alias_grid_uv_sampling", C128, C128),
    ("anti_alias_grid_uv_sampling", C64, C128),
    ("anti_alias_degrid", C128, C128),
    ("anti_alias_degrid", C128, C64),
    ("anti_alias_degrid", C64, C128),
    ("anti_alias_degrid", C64, C64),
]
#: How the thread count is given, and its value.
WAYS = [
    ("positional", 6),
    ("positional", 0),
    ("positional", -1),
    ("positional", np.int64(3)),
    ("positional", True),
    ("keyword", 6),
    ("keyword", np.int32(2)),
    ("keyword", 1),
    ("absent", None),
    # counts that the binding converts by int()
    ("positional", np.float32(4.0)),
    ("keyword", Decimal("3")),
]
#: Counts that the binding takes by ``int()``, pybind11's fallback for a
#: number that is neither a ``float`` nor an integer.
CONVERTED = [np.float32(2.0), np.float32(2.5), np.float16(3.0), np.True_, Decimal("2")]
NAN32 = np.float32("nan")
ONE_ELEMENT = np.array([3])


def _call(function, args, way, threads):
    """``function`` on ``args`` with the thread count given ``way``; by keyword,
    ``interpolation`` (the last of ``args``) is given by keyword too."""
    if way == "positional":
        return function(*args, threads)
    if way == "keyword":
        return function(*args[:-1], interpolation=args[-1], **{THREADS: threads})
    return function(*args)


@pytest.mark.parametrize("way, threads", WAYS)
@pytest.mark.parametrize("entry, grid_dtype, vis_dtype", DTYPES)
def test_bits_are_the_reference_at_one_thread(
    entry, grid_dtype, vis_dtype, way, threads
):
    expected = gridder_arguments(entry, grid_dtype, vis_dtype)
    assert getattr(reference, entry)(*expected, 1) is None
    given = gridder_arguments(entry, grid_dtype, vis_dtype)
    assert _call(getattr(grid_ref1, entry), given, way, threads) is None
    assert _same(given, expected)
    assert not _same(given, gridder_arguments(entry, grid_dtype, vis_dtype))


class _Spy:
    """Stands for the reference binding: records each call's arguments."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, entry):
        return lambda *args, **kwargs: self.calls.append((entry, args, kwargs))


#: (the positional arguments after the entry's first ``POSITION`` ones, and the
#: keywords) given -> those the reference receives.
REWRITES = [
    (((6,), {}), ((1,), {})),
    (((0,), {}), ((1,), {})),
    (((-(2**31),), {}), ((1,), {})),
    (((2**31 - 1,), {}), ((1,), {})),
    (((np.int16(5),), {}), ((1,), {})),
    (((), {THREADS: 6}), ((), {THREADS: 1})),
    (((), {THREADS: -3, "other": 7}), ((), {THREADS: 1, "other": 7})),
    (((), {}), ((), {THREADS: 1})),
    (((), {"other": 0}), ((), {"other": 0, THREADS: 1})),
    # The reference refuses these: they reach it as given.
    ((("x",), {}), (("x",), {})),
    (((2.0,), {}), ((2.0,), {})),
    (((2**31,), {}), ((2**31,), {})),
    (((), {THREADS: -(2**31) - 1}), ((), {THREADS: -(2**31) - 1})),
    (((), {THREADS: None}), ((), {THREADS: None})),
    (((6,), {THREADS: 6}), ((6,), {THREADS: 6})),
    (((6, 6), {}), ((6, 6), {})),
    (((NAN32,), {}), ((NAN32,), {})),
    (((np.float32(3e9),), {}), ((np.float32(3e9),), {})),
    (((ONE_ELEMENT,), {}), ((ONE_ELEMENT,), {})),
    # Counts the binding converts by int(): one thread too.
    *((((value,), {}), ((1,), {})) for value in CONVERTED),
    (((), {THREADS: np.float32(6.0)}), ((), {THREADS: 1})),
]


@pytest.mark.parametrize("given, received", REWRITES)
@pytest.mark.parametrize("entry", ENTRIES)
def test_the_reference_receives_one_thread(monkeypatch, entry, given, received):
    spy = _Spy()
    monkeypatch.setattr(grid_ref1, "_reference", spy)
    head = tuple(f"argument {i}" for i in range(POSITION[entry]))
    assert getattr(grid_ref1, entry)(*head, *given[0], **given[1]) is None
    ((name, args, kwargs),) = spy.calls
    assert name == entry and args == head + received[0] and kwargs == received[1]
    assert [type(a) for a in args] == [type(a) for a in head + received[0]]


@pytest.mark.parametrize("threads", CONVERTED, ids=repr)
@pytest.mark.parametrize("entry", ENTRIES)
def test_the_reference_takes_the_converted_counts(entry, threads):
    """So that giving it 1 instead cannot change what the call raises."""
    assert getattr(reference, entry)(*gridder_arguments(entry), threads) is None


def _refused_support(args, position):
    args[position - 3] = "7"  # support, which the binding takes as an int
    return args


def _grid_of_four_axes(args, position):
    args[0] = args[0][0]
    return args


#: (arguments, keywords) of calls that the reference refuses, from an entry's
#: arguments up to ``interpolation`` and the position of its thread count.
REFUSED = {
    "count given both ways": lambda a, p: (a + [6], {THREADS: 6}),
    "too many positionals": lambda a, p: (a + [6, 6], {}),
    "string count": lambda a, p: (a + ["x"], {}),
    "string count by keyword": lambda a, p: (a, {THREADS: "x"}),
    "float count": lambda a, p: (a + [2.0], {}),
    "float count by keyword": lambda a, p: (a, {THREADS: 2.5}),
    "count above int": lambda a, p: (a + [2**31], {}),
    "count below int by keyword": lambda a, p: (a, {THREADS: -(2**31) - 1}),
    "infinite float32 count": lambda a, p: (a + [np.float32("inf")], {}),
    "float32 count above int by keyword": lambda a, p: (a, {THREADS: np.float32(3e9)}),
    "one-element array count": lambda a, p: (a + [np.array([3])], {}),
    "refused support, count given": lambda a, p: (_refused_support(a, p) + [6], {}),
    "refused support, count absent": lambda a, p: (_refused_support(a, p), {}),
    "unknown keyword, count absent": lambda a, p: (a, {"threads": 2}),
    "binding check, count given": lambda a, p: (_grid_of_four_axes(a, p) + [6], {}),
}


@pytest.mark.parametrize("case", REFUSED)
@pytest.mark.parametrize("entry", ENTRIES)
def test_refused_calls_raise_the_references_exception(entry, case):
    def arguments():
        return REFUSED[case](gridder_arguments(entry), POSITION[entry])

    def outcome(function):
        """The exception's type and message; the call wrote nothing."""
        args, kwargs = arguments()
        with pytest.raises((TypeError, RuntimeError)) as caught:
            function(*args, **kwargs)
        assert _same(args, arguments()[0])
        return type(caught.value), str(caught.value)

    expected = outcome(getattr(reference, entry))
    assert outcome(getattr(grid_ref1, entry)) == expected


def test_imports_no_fast_extension(run_python):
    code = (
        "import json, sys\n"
        "import astroviper._kernels.fast.grid_ref1\n"
        "print(json.dumps(sorted(m for m in sys.modules if 'astroviper._kernels' in m)))"
    )
    assert json.loads(run_python("-c", code)) == [
        "astroviper._kernels",
        "astroviper._kernels._switch",
        "astroviper._kernels.fast",
        "astroviper._kernels.fast.grid_ref1",
    ]


SELECTED = (
    inspect.getsource(_same)
    + inspect.getsource(gridder_arguments)
    + f"""
import json
import sys

import numpy as np

from astroviper._kernels import resolve
from astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp import (
    _anti_alias_grid_ext as ext,
)

kernels = json.loads(sys.argv[1])
same = {{}}
for entry in {ENTRIES!r}:
    expected, given = gridder_arguments(entry), gridder_arguments(entry)
    getattr(ext, entry)(*expected, 1)
    resolve(kernels, "grid", entry)(*given, 6)
    same[entry] = _same(given, expected)
print(json.dumps(same))
"""
)


def test_a_selected_call_runs_ref1_on_its_path(run_python, tmp_path):
    trace = tmp_path / "trace"
    kernels = {"selection": "grid=ref1", "trace": str(trace)}
    out = run_python("-c", SELECTED, json.dumps(kernels))
    assert json.loads(out.strip().splitlines()[-1]) == dict.fromkeys(ENTRIES, True)
    (path,) = trace.iterdir()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [
        (r["kernel"], r["entry"], r["impl"], r["path"], r["error"]) for r in records
    ] == [("grid", entry, "ref1", "ref1", None) for entry in ENTRIES]
