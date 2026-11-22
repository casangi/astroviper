"""Tests of the host side of ``dft=gpu`` (``astroviper._kernels.gpu.dft``).

The module is reached through ``gpu.bind("dft_predict", ...)`` and its entry
only. The reference is the extension ``_direct_fourier_transform_ext`` (never
the shim), and ``dft=fast``'s bytes are those of
``astroviper._kernels.fast.dft.dft_predict``. The calls are the builders of
``test_dft_fast`` (``fc``), used read only. No test reaches the device: the
GPU route, ``_on_gpu``, is replaced by a recorder that writes nothing.
Results are compared as bytes, of every array argument (``fc._outcome``,
which also compares the exception) or of ``vis_data`` as unsigned integers
(``fc._words``).

1. Options. Each invalid value of each option raises its exception type and
   message from ``bind``. The default bind is the module's entry; any other is
   a wrapper of it.
2. ``_cpu_isa="generic"``. In an AVX2 process it raises the interim
   ``ValueError``. In a generic process (G5's generic session) the call binds,
   and its CPU routes give ``dft=fast``'s bytes.
3. The mirror of the fast binding. On every case of ``fc.DECIDE_CASES``, by
   position and by name, ``_bind`` takes the call exactly when ``decide()``
   does not decline it. The exceptions are five value-level declines, which
   ``_domain`` declines (``"values"`` or ``"range"``). Each case's reason is
   pinned, nothing is written, and a ``vis_data`` that overlaps the model gives
   ``"overlap"``.
4. Routes, on every case of ``fc.DECIDE_CASES`` at each CPU ISA with
   ``gpu_min_size=0``. S goes to ``gpu_s`` (the recorder of ``_on_gpu_s``,
   once, with decide()'s S planes; an empty S call is ``"routed"``,
   ``"empty"``; ``test_dft_gpu_s.py`` tests ``gpu_s`` itself). B within the
   domain goes to the GPU (the recorder, once), with the plans and chains of
   some cases pinned. A
   declined call gives the reference's outcome. B outside the domain is
   ``"routed"`` with its reason. Extra cases: five chains, a value of 1e300, an
   ndarray subclass, the keywords ``isa`` and ``_variant``, a stub ``decide``
   that names engine O, and an overlap. The thread counts {1, 3, 0, -1, True,
   numpy 3} give the same routes. Every CPU route gives ``dft=fast``'s bytes
   (C1).
5. The floor and the fill rule at their boundaries. The default floor by the
   shape bound runs without ``decide()``; the floor by the terms runs after
   it, at the floor - 1 and at the floor; 512 T - 1 and 512 T samples per
   plane, for one and two planes and T in {1, 3}; ``gpu_min_size=0`` disables
   both.
6. Without the fast extension (``_fast_ext`` patched to None): the w = 0 and B
   calls reach the GPU, the declined ones give the reference's outcome, and a
   floor call runs the reference (``"routed"``, ``cpu_path`` ``"ref"``).
7. A fresh interpreter, values through argv: importing the module imports
   neither CuPy nor the fast extension. With CuPy refused, a call below the
   default floor, an S call that the fill rule routes (``gpu_min_size=1``)
   and a declined call attempt no import of CuPy from AstroVIPER's code and
   open no device.
8. A fresh interpreter without CuPy: ``available()`` is False and
   ``check_environment()`` raises ``RuntimeError`` naming CuPy.
9. The trace line of each path (S routed by the fill rule, the B of a stub's
   engine O, declined, and routed by floor, fill, empty, range, chains and
   types) through
   ``_switch._call_traced``.
10. No environment read in the new files.
"""

import functools
import importlib
import json
import os
import types
from pathlib import Path

import numpy as np
import pytest

from astroviper._kernels import _switch
from astroviper._kernels.gpu import dft as gpu
from tests.unit.kernels import test_dft_fast as fc

ext = pytest.importorskip(
    "astroviper._kernels.fast.dft._dft_fast_ext", reason="fast DFT module not built"
)
fastdft = importlib.import_module("astroviper._kernels.fast.dft")
REFERENCE = (
    "astroviper.processing_functions.imaging.gridders.direct_fourier_transform_cpp"
    "._direct_fourier_transform_ext"
)
reference = importlib.import_module(REFERENCE).dft_predict

#: The CPU ISAs of the routes this process can run (``_cpu_isa``).
CPU_ISAS = ("best", "generic") if ext.ISA == "generic" else ("best",)
#: The route of a call that the recorder ran (nothing reported).
ON_GPU = "gpu"

#: The mirror's reason for each case of DECIDE_CASES that it declines; every
#: other case is taken (None).
BIND_REASONS = {
    "declined-beyond_the_horizon": "lm",
    "declined-nan_l": "lm",
    "declined-2d_map": "maps",
    "declined-pol_map_out_of_range": "maps",
    "declined-float32_uvw": "types",
    "declined-fortran_uvw": "types",
    "declined-int32_maps": "types",
    "declined-list_maps": "types",
    "declined-float32_l": "types",
    "declined-big_endian_model": "types",
    "declined-int_model": "types",
    "declined-fortran_model": "shapes",
    "declined-read_only_vis": "shapes",
    "declined-float_vis": "types",
    # the model is a strided view (the real parts of a complex buffer)
    "declined-vis_sharing_memory_with_the_model": "shapes",
    "declined-bad_keyword": "arguments",
    "declined-threads_not_an_int": "types",
    "declined-too_many_arguments": "arguments",
    "declined-missing_argument": "arguments",
    "declined-positional_and_keyword": "arguments",
}
#: The cases that the mirror takes and ``_domain`` declines, with its reason:
#: the value-level declines of decide(), and one that decide() takes (B).
DOMAIN_REASONS = {
    "declined-nan_model_in_a_late_plane": "values",
    "declined-infinite_scaled_u": "range",
    "routing-scaled_w_2^51": "range",
    "routing-nan_frequency": "range",
    "routing-nan_referenced_model_value": "values",
}
OUTSIDE_THE_DOMAIN = {"routing-scaled_w_below_2^51": "range"}
#: The calls with nothing to compute (no sample, pixel or polarization).
EMPTY_CALLS = {
    "routing-no_channels_with_w",
    "S-trivial_no_polarization",
    "S-trivial_no_rows",
    "S-trivial_no_channels",
    "S-trivial_empty_image",
}


def _expected(name, path):
    """The route of case ``name`` (whose decide() path is ``path``) at
    ``gpu_min_size=0``: ``ON_GPU`` or the call's last ``(path, fields)``."""
    if name in EMPTY_CALLS and path in ("B", "S"):
        return ("routed", {"reason": "empty", "cpu_path": path})
    if name in OUTSIDE_THE_DOMAIN:
        return ("routed", {"reason": OUTSIDE_THE_DOMAIN[name], "cpu_path": "B"})
    if path == "S":
        return ON_GPU  # gpu_s
    if path == "B":
        return ON_GPU
    return ("declined", {"reason": BIND_REASONS.get(name) or "fast"})


def _expected_without_fast(name):
    """The route of case ``name`` at ``gpu_min_size=0`` without the fast
    extension."""
    if BIND_REASONS.get(name):
        return ("declined", {"reason": BIND_REASONS[name]})
    domain = DOMAIN_REASONS | OUTSIDE_THE_DOMAIN
    if name in domain:
        return ("declined", {"reason": domain[name]})
    if name in EMPTY_CALLS:
        return ("routed", {"reason": "empty", "cpu_path": "ref"})
    return ON_GPU


# ---------------------------------------------------------------------------------------------- fixtures
@pytest.fixture
def reports(monkeypatch):
    """The module's reports, ``(kernel, path, fields)`` in order."""
    seen = []
    monkeypatch.setattr(
        gpu, "report_path", lambda kernel, path, **f: seen.append((kernel, path, f))
    )
    return seen


@pytest.fixture
def recorder(monkeypatch):
    """The GPU routes replaced: each call records ``(call, plan, chains,
    options)`` (``_on_gpu_s``: ``(call, plan, "S", options)``), writes nothing
    and returns None (the GPU ran it)."""
    calls = []

    def record(fast, call, plan, chains, options, args, kwargs):
        calls.append((call, plan, chains, options))

    def record_s(fast, call, plan, planes, options, args, kwargs):
        calls.append((call, plan, "S", options))

    monkeypatch.setattr(gpu, "_on_gpu", record)
    monkeypatch.setattr(gpu, "_on_gpu_s", record_s)
    return calls


def _routed(function, make, reports, recorder):
    """``(route, outcome)`` of one call: ``ON_GPU`` when the recorder ran it
    (nothing reported), else its last report ``(path, fields)``."""
    reports.clear()
    count = len(recorder)
    outcome = fc._outcome(function, make)
    if len(recorder) > count:
        assert len(recorder) == count + 1 and reports == []
        return ON_GPU, outcome
    assert reports and {k for k, _, _ in reports} == {"dft"}
    return reports[-1][1:], outcome


def _untouched(make):
    """The outcome of a call that writes nothing and raises nothing."""
    args, kwargs = make()
    arrays = [a for a in [*args, *kwargs.values()] if isinstance(a, np.ndarray)]
    return [a.tobytes() for a in arrays], None


def _check_bytes(route, outcome, make):
    """C1: the GPU route (the recorder) wrote nothing; every other route gives
    dft=fast's bytes and exception, and a declined call the reference's."""
    if route == ON_GPU:
        assert outcome == _untouched(make)
        return
    assert outcome == fc._outcome(fastdft.dft_predict, make)
    if route[0] == "declined":
        assert outcome == fc._outcome(reference, make)


def _fast_with(decide):
    """The fast extension with another ``decide``."""
    return types.SimpleNamespace(
        DECLINED=ext.DECLINED, ISA=ext.ISA, dft_predict=ext.dft_predict, decide=decide
    )


# ---------------------------------------------------------------------------------------------- extra calls
def _five_chains():
    return fc._b_call(5, m_pol=5, pol_map=(0, 1, 2, 3, 4), relation="none")


def _large_value():
    call = fc._b_call(6, n_l=16, n_m=16)
    call["model"][0, 0, 0, 3, 4] = 1e300
    return call


class _Subclass(np.ndarray):
    pass


def _subclass_model():
    call = fc._b_call(7)
    call["model"] = call["model"].view(_Subclass)
    return call


def _overlapping():
    """vis_data's last value shares its bytes with the model's first one, both
    C-contiguous views of one buffer."""
    call = fc._b_call(8)
    vis, model = call["vis_data"], call["model"]
    buffer = np.zeros(2 * vis.size + model.size - 1)
    call["vis_data"] = buffer[: 2 * vis.size].view(np.complex128).reshape(vis.shape)
    call["model"] = buffer[2 * vis.size - 1 :].reshape(model.shape)
    call["model"][...] = model
    return call


def _keywords(**extra):
    def make():
        args, kwargs = fc._given(fc.B_CASES["xx_eq_yy"])()
        return args, kwargs | extra

    return make


EXTRA = {  # name: (factory of (args, kwargs), the route at gpu_min_size=0)
    "five_chains": (
        fc._given(_five_chains),
        ("routed", {"reason": "chains", "cpu_path": "B"}),
    ),
    "subclass_model": (
        fc._given(_subclass_model),
        ("routed", {"reason": "types", "cpu_path": "B"}),
    ),
    "keyword_isa": (_keywords(isa="best"), ("declined", {"reason": "arguments"})),
    "keyword_variant": (
        _keywords(_variant="g2"),
        ("declined", {"reason": "arguments"}),
    ),
    "overlap": (fc._given(_overlapping), ("declined", {"reason": "overlap"})),
}


# ---------------------------------------------------------------------------------------------- 1. options
@pytest.mark.parametrize(
    "options, error, text",
    [
        (
            {"gpu_min_size": -1},
            ValueError,
            "gpu_min_size=-1: expected a term count >= 0",
        ),
        (
            {"gpu_min_size": True},
            TypeError,
            "gpu_min_size=True: expected a term count >= 0, not bool",
        ),
        (
            {"gpu_min_size": 1.5},
            TypeError,
            "gpu_min_size=1.5: expected a term count >= 0, not float",
        ),
    ]
    + [
        (
            {"gpu_memory_limit": value},
            ValueError,
            f"gpu_memory_limit={value!r}: expected a byte count > 0 (such as "
            "6442450944) or a percentage of the device memory (such as '25%')",
        )
        for value in ("4GiB", 0, -1, "0%", "101%")
    ]
    + [
        (
            {"gpu_memory_limit": value},
            TypeError,
            f"gpu_memory_limit must be None, an int or a str, not {type(value).__name__}",
        )
        for value in (True, 1.5)
    ]
    + [
        (
            {"_variant": value},
            ValueError,
            f"_variant={value!r}: expected 'auto', or 'g1' or 'g2' with an optional "
            "',emu<mask>' (mask 0 to 15) (only mask 0 is built yet)",
        )
        for value in ("g3", "G2", "g2,emu3", 2)
    ]
    + [
        (
            {"_cpu_isa": value},
            ValueError,
            f"_cpu_isa={value!r}: expected 'best' (the best instruction set of the "
            "CPU) or 'generic' (the baseline routines)",
        )
        for value in ("avx2", None)
    ],
)
def test_bind_validates_its_options(options, error, text):
    with pytest.raises(error) as e:
        gpu.bind("dft_predict", **options)
    assert type(e.value) is error and str(e.value) == text


def test_bind_names_its_entry_and_wraps_it():
    with pytest.raises(ValueError) as e:
        gpu.bind("dft_image")
    assert type(e.value) is ValueError
    assert str(e.value) == (
        "'dft_image' is not an entry of astroviper._kernels.gpu.dft: dft_predict"
    )
    assert gpu.bind("dft_predict") is gpu.dft_predict
    assert gpu.bind("dft_predict", gpu_min_size=gpu.DEFAULT_MIN_SIZE) is gpu.dft_predict
    for options in (
        {"gpu_min_size": 0},
        {"gpu_memory_limit": 6442450944},
        {"gpu_memory_limit": "25%"},
        {"gpu_memory_limit": "100%"},
        {"_variant": "g1"},
        {"_variant": "g2,emu0"},
    ):
        bound = gpu.bind("dft_predict", **options)
        assert bound is not gpu.dft_predict and bound.__wrapped__ is gpu.dft_predict
        assert bound.__name__ == "dft_predict"


# ---------------------------------------------------------------------------------------------- 2. _cpu_isa
@pytest.mark.parametrize("process", ("avx2", "generic"))
def test_cpu_isa_generic(process, reports, recorder):
    if (ext.ISA == "generic") != (process == "generic"):
        pytest.skip(f"a {process} process; this one's dft=fast ISA is {ext.ISA!r}")
    if process == "avx2":
        with pytest.raises(ValueError) as e:
            gpu.bind("dft_predict", _cpu_isa="generic")
        assert type(e.value) is ValueError
        assert str(e.value) == (
            "_cpu_isa='generic': this build's dft=fast selects its instruction set "
            f"at its import ({ext.ISA!r} here); per call it is selected with the "
            "kernels parameter"
        )
        return
    routes = {
        "S-invariance": ({"gpu_min_size": 0}, ON_GPU),
        "routing-scaled_w_below_2^51": (
            {"gpu_min_size": 0},
            ("routed", {"reason": "range", "cpu_path": "B"}),
        ),
        "B-planes_and_maps": ({}, ("routed", {"reason": "floor", "cpu_path": "B"})),
        "declined-pol_map_out_of_range": (
            {"gpu_min_size": 0},
            ("declined", {"reason": "maps"}),
        ),
    }
    for name, (options, expected) in routes.items():
        make = fc.DECIDE_CASES[name][0]
        bound = gpu.bind("dft_predict", _cpu_isa="generic", **options)
        route, outcome = _routed(bound, make, reports, recorder)
        assert route == expected, name
        _check_bytes(route, outcome, make)


# ---------------------------------------------------------------------------------------------- 3. the mirror
@pytest.mark.parametrize("name", fc.DECIDE_CASES)
def test_bind_mirrors_the_fast_binding(name):
    make, path = fc.DECIDE_CASES[name]
    for by_name in (False, True):
        args, kwargs = make()
        if by_name:
            named = fc._by_name(args, kwargs)
            if named is None:  # too many arguments, or one given both ways
                continue
            args, kwargs = [], dict(reversed(named.items()))
        arrays = [a for a in [*args, *kwargs.values()] if isinstance(a, np.ndarray)]
        before = [a.tobytes() for a in arrays]
        decided = ext.decide(*args, **kwargs)[0]
        assert decided == path
        call, reason = gpu._bind(args, kwargs)
        assert reason == BIND_REASONS.get(name)
        assert (call is None) == (reason is not None)
        if name in DOMAIN_REASONS:
            assert decided == "declined" and call is not None
            assert gpu._domain(call, gpu._plan(call))[0] == DOMAIN_REASONS[name]
        else:
            assert (call is not None) == (decided != "declined")
        assert [a.tobytes() for a in arrays] == before


def test_bind_declines_a_vis_data_that_overlaps_an_input():
    args, kwargs = EXTRA["overlap"][0]()
    assert ext.decide(*args, **kwargs)[0] == "declined"
    assert gpu._bind(args, kwargs) == (None, "overlap")


# ---------------------------------------------------------------------------------------------- 4. routes
def _check_record(name, record, cpu_isa):
    """The recorded plan and chains of a call that the GPU takes."""
    call, plan, chains, options = record
    assert options.min_size == 0 and options.cpu_isa == cpu_isa
    if chains == "S":  # _on_gpu_s: the planes of decide()'s path S
        engines = fc._engines(call._asdict(), "S")
        assert plan.planes == tuple(p for p, e in enumerate(engines) if e is not None)
        return
    # the planes with samples: those of the file's model of decide() and of decide()
    engines = fc._engines(call._asdict(), "B")
    planes = tuple(p for p, e in enumerate(engines) if e is not None)
    arrays = (call.model, call.vis, call.uvw, call.frequency, call.frequency_map)
    arrays += (call.time_map, call.pol_map, call.l, call.m)
    decided = ext.decide(*arrays)
    assert plan.planes == planes
    assert decided[0] == "B" and decided[1] == engines
    # each chain a distinct plane of values; each polarization's chain its values
    assert len(chains) == len(plan.planes)
    pol_map = tuple(call.pol_map.tolist())
    m_chan = call.model.shape[1]
    for p, plane in zip(plan.planes, chains, strict=True):
        values = call.model[p // m_chan, p % m_chan]
        assert len(plane.chain_of) == len(pol_map) and 1 <= len(plane.chains) <= 4
        assert len({values[q].tobytes() for q in plane.chains}) == len(plane.chains)
        for h, pol in zip(plane.chain_of, pol_map, strict=True):
            assert values[plane.chains[h]].tobytes() == values[pol].tobytes()
        if call.model.dtype.kind != "c":
            assert plane.cplx is False
    pins = {
        "B-xx_eq_yy": ((0,), (0, 0), False),
        "B-pol4_duplicated": ((0, 3, 1), (0, 1, 1, 2), False),
        "B-pol6_of_4": ((0, 1, 2, 3), (0, 1, 2, 3, 1, 0), False),
        "B-dtype_float64_complex128": ((0,), (0, 0), False),
        "B-complex_negated": ((0, 1), (0, 1), True),
    }
    if name in pins:
        assert chains == (gpu._Chains(*pins[name]),)
    if name == "B-skipped_rows":
        assert plan.used_rows == 46 and plan.total == 46


@pytest.mark.parametrize("cpu_isa", CPU_ISAS)
@pytest.mark.parametrize("name", fc.DECIDE_CASES)
def test_routes(name, cpu_isa, reports, recorder):
    make, path = fc.DECIDE_CASES[name]
    bound = gpu.bind("dft_predict", gpu_min_size=0, _cpu_isa=cpu_isa)
    route, outcome = _routed(bound, make, reports, recorder)
    assert route == _expected(name, path)
    _check_bytes(route, outcome, make)
    if route == ON_GPU:
        _check_record(name, recorder[-1], cpu_isa)


@pytest.mark.parametrize("cpu_isa", CPU_ISAS)
@pytest.mark.parametrize("name", [*EXTRA, "large_value"])
def test_routes_of_the_extra_calls(name, cpu_isa, reports, recorder):
    if name == "large_value":
        make = fc._given(_large_value)
        if ext.decide(*make()[0])[0] == "B":
            expected = ("routed", {"reason": "values", "cpu_path": "B"})
        else:
            expected = ("declined", {"reason": "fast"})
    else:
        make, expected = EXTRA[name]
    bound = gpu.bind("dft_predict", gpu_min_size=0, _cpu_isa=cpu_isa)
    route, outcome = _routed(bound, make, reports, recorder)
    assert route == expected
    _check_bytes(route, outcome, make)
    if name.startswith("keyword"):
        assert outcome[1][0] is TypeError


def test_a_plane_on_another_engine_runs_on_dft_fast(monkeypatch, reports, recorder):
    decided = []

    def decide(*args, **kwargs):
        decided.append(ext.decide(*args, **kwargs))
        return "B", ("O", "R")

    monkeypatch.setattr(gpu, "_fast_ext", lambda: _fast_with(decide))
    make = fc.DECIDE_CASES["B-xx_eq_yy"][0]
    route, outcome = _routed(
        gpu.bind("dft_predict", gpu_min_size=0), make, reports, recorder
    )
    assert route == ("B", {}) and recorder == [] and decided[0][0] == "B"
    _check_bytes(route, outcome, make)


def _with_threads(make, threads):
    def made():
        args, kwargs = make()
        if len(args) == 10:
            return [*args[:9], threads], kwargs
        return args, kwargs | {"processing_function_threads": threads}

    return made


@pytest.mark.parametrize(
    "threads", [1, 3, 0, -1, True, np.int64(3)], ids=lambda t: f"{type(t).__name__}{t}"
)
@pytest.mark.parametrize(
    "name",
    [
        "B-xx_eq_yy",
        "B-planes_and_maps",
        "S-invariance",
        "routing-scaled_w_below_2^51",
        "routing-no_channels_with_w",
        "declined-pol_map_out_of_range",
        "declined-nan_model_in_a_late_plane",
    ],
)
def test_the_thread_count_changes_no_route(name, threads, reports, recorder):
    make, path = fc.DECIDE_CASES[name]
    make = _with_threads(make, threads)
    bound = gpu.bind("dft_predict", gpu_min_size=0)
    route, outcome = _routed(bound, make, reports, recorder)
    assert route == _expected(name, path)
    _check_bytes(route, outcome, make)
    if route == ON_GPU:
        call, plan = recorder[-1][:2]
        cores = os.cpu_count() or 1
        want = {1: 1, 3: 3, 0: cores, -1: cores}[int(threads)]
        assert call.threads == int(threads)
        assert plan.threads == min(want, plan.used_rows)


# ---------------------------------------------------------------------------------------------- 5. floor and fill
def _counting(monkeypatch):
    """decide() calls, counted through a patched fast extension."""
    calls = []

    def decide(*args, **kwargs):
        calls.append(1)
        return ext.decide(*args, **kwargs)

    monkeypatch.setattr(gpu, "_fast_ext", lambda: _fast_with(decide))
    return calls


def _floor(cpu_path="B"):
    return ("routed", {"reason": "floor", "cpu_path": cpu_path})


def test_the_default_floor_by_the_shape_bound_asks_no_decide(
    monkeypatch, reports, recorder
):
    decided = _counting(monkeypatch)
    make = fc.DECIDE_CASES["B-xx_eq_yy"][0]
    route, outcome = _routed(gpu.dft_predict, make, reports, recorder)
    assert route == _floor() and decided == []
    _check_bytes(route, outcome, make)


def _mostly_unused():
    """2 x 24 rows of which 8 are used, 24 x 20 pixels, one channel."""
    call = fc._b_call(11)
    call["uvw"][:, 4:, 0] = np.nan
    return call


@pytest.mark.parametrize("above", (0, 1), ids=("at_the_bound", "above_the_bound"))
def test_the_floor_by_the_terms_asks_decide(monkeypatch, reports, recorder, above):
    decided = _counting(monkeypatch)
    make = fc._given(_mostly_unused)
    bound = 2 * 24 * 1 * 24 * 20  # n_time n_baseline n_chan n_l n_m; terms 8 x 480
    route, outcome = _routed(
        gpu.bind("dft_predict", gpu_min_size=bound + above), make, reports, recorder
    )
    assert route == _floor() and len(decided) == 1 - above
    _check_bytes(route, outcome, make)


def _fill_call(rows, unused=0, planes=1):
    """A B call of ``rows`` rows (two times), the first ``unused`` of time 0
    not used, 24 x 20 pixels, one channel per model plane."""
    call = fc._b_call(12, n_baseline=rows // 2, m_chan=planes, n_chan=planes)
    call["frequency_map"] = np.arange(planes, dtype=np.int64)
    call["uvw"][0, :unused, 0] = np.nan
    return call


@pytest.mark.parametrize("delta", (1, 0), ids=("floor_minus_1", "floor"))
def test_the_terms_at_the_floor(monkeypatch, reports, recorder, delta):
    decided = _counting(monkeypatch)
    make = fc._given(functools.partial(_fill_call, 514, unused=1), threads=1)
    terms = 513 * 24 * 20
    bound = gpu.bind("dft_predict", gpu_min_size=terms + delta)
    route, outcome = _routed(bound, make, reports, recorder)
    assert len(decided) == 1
    assert route == (_floor() if delta else ON_GPU)
    _check_bytes(route, outcome, make)
    if not delta:
        assert recorder[-1][1].terms == terms


@pytest.mark.parametrize("planes", (1, 2))
@pytest.mark.parametrize("threads", (1, 3))
@pytest.mark.parametrize("unused", (1, 0), ids=("fill_minus_1", "fill"))
def test_the_fill_rule(reports, recorder, planes, threads, unused):
    rows = 512 * threads
    make = fc._given(
        functools.partial(_fill_call, rows, unused=unused, planes=planes),
        threads=threads,
    )
    route, outcome = _routed(
        gpu.bind("dft_predict", gpu_min_size=1), make, reports, recorder
    )
    if unused:
        assert route == ("routed", {"reason": "fill", "cpu_path": "B"})
    else:
        assert route == ON_GPU
        plan = recorder[-1][1]
        assert plan.threads == threads and len(plan.planes) == planes
        assert plan.total == rows * planes
    _check_bytes(route, outcome, make)


def test_gpu_min_size_0_disables_the_floor_and_the_fill_rule(reports, recorder):
    make = fc.DECIDE_CASES["B-one_row"][0]
    assert _routed(gpu.bind("dft_predict", gpu_min_size=1), make, reports, recorder)[
        0
    ] == ("routed", {"reason": "fill", "cpu_path": "B"})
    route, outcome = _routed(
        gpu.bind("dft_predict", gpu_min_size=0), make, reports, recorder
    )
    assert route == ON_GPU
    _check_bytes(route, outcome, make)


# ---------------------------------------------------------------------------------------------- 6. no fast extension
@pytest.fixture
def no_fast(monkeypatch):
    monkeypatch.setattr(gpu, "_fast_ext", lambda: None)


@pytest.mark.parametrize("name", fc.DECIDE_CASES)
def test_reference_bytes_mode(no_fast, name, reports, recorder):
    make = fc.DECIDE_CASES[name][0]
    route, outcome = _routed(
        gpu.bind("dft_predict", gpu_min_size=0), make, reports, recorder
    )
    assert route == _expected_without_fast(name)
    if route == ON_GPU:
        assert outcome == _untouched(make)
    else:
        assert outcome == fc._outcome(reference, make)


def test_reference_bytes_mode_runs_a_floor_call_on_the_reference(
    no_fast, reports, recorder
):
    make = fc.DECIDE_CASES["B-planes_and_maps"][0]
    route, outcome = _routed(gpu.dft_predict, make, reports, recorder)
    assert route == _floor("ref")
    assert outcome == fc._outcome(reference, make)
    got, expected = make()[0], make()[0]
    gpu.dft_predict(*got)
    reference(*expected)
    np.testing.assert_array_equal(fc._words(got[1]), fc._words(expected[1]))


# ---------------------------------------------------------------------------------------------- 7-8. no CuPy
#: Refuses every import of a ``cupy*`` package and records the file of the
#: frame that attempted it (past the import machinery).
REFUSE = r"""
import importlib
import importlib.abc
import importlib.util
import json
import os
import os
import sys

import numpy as np

PACKAGE = os.path.dirname(importlib.util.find_spec("astroviper").origin) + os.sep
MACHINERY = ("<frozen importlib", importlib.__file__)
attempts = []


class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0].startswith("cupy"):
            frame = sys._getframe(1)
            while frame and frame.f_code.co_filename.startswith(MACHINERY):
                frame = frame.f_back
            attempts.append(frame.f_code.co_filename if frame else "?")
            raise ModuleNotFoundError(f"refused: {name}")
        return None


sys.meta_path.insert(0, Refuse())
from astroviper._kernels.gpu import _runtime
from astroviper._kernels.gpu import dft as gpu

after_import = {"cupy": "cupy" in sys.modules, "fast": gpu._FAST_EXT in sys.modules}
reports = []
gpu.report_path = lambda kernel, path, **fields: reports.append([path, fields])
n, seed = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
l = np.array([(i - n // 2) * -2e-5 for i in range(n)])
model = np.full((1, 1, 2, n, n), 1e-3)
uvw = rng.uniform(-1e3, 1e3, (2, 9, 3))
rest = (np.array([1e11]), np.zeros(1, np.int64), np.zeros(2, np.int64))
vis = np.zeros((2, 9, 1, 2), np.complex128)
errors = []
gpu.dft_predict(model, vis, uvw, *rest, np.arange(2), l, -l)  # w != 0, below the floor
uvw[..., 2] = 0.0
gpu.bind("dft_predict", gpu_min_size=1)(model, vis, uvw, *rest, np.arange(2), l, -l)
try:
    gpu.bind("dft_predict", gpu_min_size=0)(model, vis, uvw, *rest, np.array([0, 5]), l, -l)
except Exception as e:  # the reference's
    errors.append(type(e).__name__)
print("RESULT", json.dumps({
    "after_import": after_import,
    "reports": reports,
    "errors": errors,
    "astroviper_attempts": [a for a in attempts if a.startswith(PACKAGE)],
    "device": _runtime._device is not None,
    "cupy": "cupy" in sys.modules,
}))
"""


def _result(output):
    return json.loads(output.rpartition("RESULT ")[2])


def test_importing_and_cpu_routes_import_no_cupy(run_python):
    result = _result(run_python("-c", REFUSE, "16", "20261121"))
    assert result["after_import"] == {"cupy": False, "fast": False}
    assert result["reports"] == [
        ["routed", {"reason": "floor", "cpu_path": "B"}],
        ["routed", {"reason": "fill", "cpu_path": "S"}],
        ["declined", {"reason": "maps"}],
    ]
    assert result["errors"] == ["RuntimeError"]
    assert result["astroviper_attempts"] == []
    assert result["device"] is False and result["cupy"] is False


WITHOUT_CUPY = r"""
import json
import os
import sys

sys.modules[sys.argv[1]] = None  # an import of it raises ModuleNotFoundError
from astroviper._kernels.gpu import dft as gpu

result = {"available": gpu.available(), "check": None}
try:
    gpu.check_environment()
except RuntimeError as e:
    result["check"] = str(e)
print("RESULT", json.dumps(result))
"""


def test_available_and_check_environment_without_cupy(run_python):
    result = _result(run_python("-c", WITHOUT_CUPY, "cupy"))
    assert result["available"] is False
    assert result["check"] is not None and "CuPy is not available" in result["check"]


# ---------------------------------------------------------------------------------------------- 9. trace
TRACE = {  # name: (factory, options, stub decide, (path, reason, cpu_path))
    "S": (
        fc.DECIDE_CASES["S-invariance"][0],
        {"gpu_min_size": 1},
        None,
        ("routed", "fill", "S"),
    ),
    "B_of_engine_O": (
        fc.DECIDE_CASES["B-xx_eq_yy"][0],
        {"gpu_min_size": 0},
        lambda *a, **k: ("B", ("O",)),
        ("B", None, None),
    ),
    "declined": (
        fc.DECIDE_CASES["declined-nan_model_in_a_late_plane"][0],
        {"gpu_min_size": 0},
        None,
        ("declined", "fast", None),
    ),
    "floor": (fc.DECIDE_CASES["B-xx_eq_yy"][0], {}, None, ("routed", "floor", "B")),
    "fill": (
        fc.DECIDE_CASES["B-xx_eq_yy"][0],
        {"gpu_min_size": 1},
        None,
        ("routed", "fill", "B"),
    ),
    "empty": (
        fc.DECIDE_CASES["routing-no_channels_with_w"][0],
        {"gpu_min_size": 0},
        None,
        ("routed", "empty", "B"),
    ),
    "range": (
        fc.DECIDE_CASES["routing-scaled_w_below_2^51"][0],
        {"gpu_min_size": 0},
        None,
        ("routed", "range", "B"),
    ),
    "chains": (
        EXTRA["five_chains"][0],
        {"gpu_min_size": 0},
        None,
        ("routed", "chains", "B"),
    ),
    "types": (
        EXTRA["subclass_model"][0],
        {"gpu_min_size": 0},
        None,
        ("routed", "types", "B"),
    ),
}


@pytest.mark.parametrize("name", TRACE)
def test_the_trace(monkeypatch, tmp_path, recorder, name):
    make, options, decide, expected = TRACE[name]
    if decide is not None:
        monkeypatch.setattr(gpu, "_fast_ext", lambda: _fast_with(decide))
    args, kwargs = make()
    target = gpu.bind("dft_predict", **options)
    _switch._call_traced(
        str(tmp_path), "dft", "dft_predict", "gpu", target, args, kwargs
    )
    (trace,) = tmp_path.glob("kernels-*.jsonl")
    (line,) = trace.read_text().splitlines()
    record = json.loads(line)
    assert (record["kernel"], record["entry"], record["impl"]) == (
        "dft",
        "dft_predict",
        "gpu",
    )
    assert record["error"] is None and recorder == []
    assert (record["path"], record.get("reason"), record.get("cpu_path")) == expected


# ---------------------------------------------------------------------------------------------- 10. no environment
def test_no_environment_read_in_the_new_files():
    banned = (
        "os." + "environ",
        "get" + "env",
        "environ" + ".get",
        "set" + "env",
        "put" + "env",
    )
    for path in (Path(gpu.__file__), Path(__file__)):
        text = path.read_text(encoding="utf-8")
        for name in banned:
            assert name not in text, (path.name, name)
