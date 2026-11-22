"""Tests of ``dft=gpu`` (``astroviper._kernels.gpu.dft``).

The module is reached through ``gpu.bind("dft_predict", ...)`` and its entry
only. The reference is the extension ``_direct_fourier_transform_ext`` (never
the shim), and ``dft=fast``'s bytes are those of
``astroviper._kernels.fast.dft.dft_predict``. The calls are the builders of
``test_dft_fast`` (``fc``), used read only. Results are compared as bytes, of
every array argument (``fc._outcome``, which also compares the exception; as
unsigned bytes, counting the differing ones) or of ``vis_data`` as unsigned
integers (``fc._words``).

Tests 1-10 check the host side without a device: the GPU route,
``_on_gpu``, is replaced by a recorder that writes nothing. Tests 11-23 run
the device path (``cuda/dft_direct.cu`` after the preludes ``exact_fp.cuh``
and ``dft_phasor.cuh``); they skip without CuPy or a device (the PTX audit
without NVRTC). Their calls go through ``bind("dft_predict", gpu_min_size=0,
gpu_memory_limit=6442450944)``.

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
   ``gpu_min_size=0``. S goes to ``"S"``. B within the domain goes to the GPU
   (the recorder, once), with the plans and chains of some cases pinned. A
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
   default floor, an S call and a declined call attempt no import of CuPy from
   AstroVIPER's code and open no device.
8. A fresh interpreter without CuPy: ``available()`` is False and
   ``check_environment()`` raises ``RuntimeError`` naming CuPy.
9. The trace line of each path (S, the B of a stub's engine O, declined, and
   routed by floor, fill, empty, range, chains and types) through
   ``_switch._call_traced``.
10. No environment read in the new files (``cuda/dft_direct.cu`` among
    them).
11. The kernel's cos/sin: ``_cos_sin_turns(t, "g1")`` and ``(t, "g2")``
    (``dft_cos_sin_turns<VAR>``) are the reference's ``cos_sin_turns`` bit for
    bit on ``test_dft_phasor``'s 2^18 turns; infinite and NaN turns give NaN
    in both.
12. The source keeps the rules of the exact kernels (no contraction, no
    rounding-mode intrinsic, no single precision, no bit casts but the
    prelude's, no shared memory or atomics, no constants of its own), and its
    operations are the reference's in its order, pinned against the
    reference's lines, as are the host's scaling, pixel list and write.
13. The PTX of every instance (1-4 chains, real or complex, G1 or G2, W0 or
    not) and of the test kernels passes the audit at compute_75, 86, 100 and
    120.
14. Bitwise grid: 8 dtype pairs x 5 polarization maps (1 to 4 chains) x
    2 x 2 model planes x 3 channels, NaN visibilities kept, at w != 0 and
    w = 0, at G1 and G2, with bands of one image row, 37 pixels a launch and
    7 samples a block. w != 0: path ``"gpu"``, the reference's bytes =
    ``dft=fast``'s. w = 0 without the fast extension: ``"gpu"`` with the W0
    kernel, the reference's bytes; with it, ``"S"`` and ``dft=fast``'s bytes.
15. Edge cases: every B case of ``test_dft_fast`` and the cases it lacks
    (subnormal and 1e30 pixels, all-subnormal single-precision models, the
    horizon, imaginary parts all -0.0, a w = 0 call that path S's cost rule
    leaves to B, run by the W0 kernel) at G1, G2 and auto: ``"gpu"``, the
    reference's bytes = ``dft=fast``'s.
16. C1 on every case of ``fc.DECIDE_CASES`` at threads {1, 3, 0, -1}: the
    bytes (and the outcome of a decline) are ``dft=fast``'s, on the expected
    path.
17. The host's pack and write do not depend on NumPy's SIMD dispatch: a
    fresh interpreter with every dispatched feature of this CPU disabled
    (``NPY_DISABLE_CPU_FEATURES``) writes the same bytes, at w != 0 and with
    the W0 kernel.
18. A medium case (256 x 256, 2 polarizations, 5,000 samples, w != 0) with
    the default bands and launches: the reference's bytes.
19. Every array misaligned and NaN initial values: the aligned call's bytes,
    which are the reference's.
20. A device held by another thread: ``"routed"``/``"device_busy"`` at
    once, with ``dft=fast``'s bytes.
21. A fresh interpreter without the fast extension: one warning for two
    calls, and w = 0 and w != 0 calls on ``"gpu"`` with the reference's bytes.
22. The trace line of a GPU call has the GPU's fields.
23. ``prewarm_call()`` compiles its four instances, all of them audited, and
    writes only its own arrays.
"""

import functools
import importlib
import importlib.resources
import inspect
import json
import os
import re
import threading
import time
import types
import zlib
from pathlib import Path

import numpy as np
import pytest

from astroviper._kernels import _switch
from astroviper._kernels.gpu import _runtime
from astroviper._kernels.gpu import dft as gpu
from tests.unit.kernels import ptx_audit
from tests.unit.kernels import test_dft_fast as fc
from tests.unit.kernels import test_dft_phasor as phasor_tests

ext = pytest.importorskip(
    "astroviper._kernels.fast.dft._dft_fast_ext", reason="fast DFT module not built"
)
fastdft = importlib.import_module("astroviper._kernels.fast.dft")
REFERENCE = (
    "astroviper.processing_functions.imaging.gridders.direct_fourier_transform_cpp"
    "._direct_fourier_transform_ext"
)
reference = importlib.import_module(REFERENCE).dft_predict
cos_sin_turns = importlib.import_module(REFERENCE).cos_sin_turns
CUDA = importlib.resources.files("astroviper._kernels.gpu").joinpath("cuda")
REFERENCE_SOURCE = (
    Path(__file__).parents[3] / "src/astroviper/processing_functions/imaging"
    "/gridders/direct_fourier_transform_cpp/src/direct_fourier_transform.cpp"
)
#: The device memory that every GPU call of these tests may use (and CuPy's
#: pool limit in the gates' sessions).
LIMIT = 6442450944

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
    if name in EMPTY_CALLS and path == "B":
        return ("routed", {"reason": "empty", "cpu_path": "B"})
    if name in OUTSIDE_THE_DOMAIN:
        return ("routed", {"reason": OUTSIDE_THE_DOMAIN[name], "cpu_path": "B"})
    if path == "S":
        return ("S", {})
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
    """The GPU route replaced: each call records ``(call, plan, chains,
    options)``, writes nothing and returns None (the GPU ran it)."""
    calls = []

    def record(fast, call, plan, chains, options, args, kwargs):
        calls.append((call, plan, chains, options))

    monkeypatch.setattr(gpu, "_on_gpu", record)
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
        "S-invariance": ({"gpu_min_size": 0}, ("S", {})),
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
gpu.bind("dft_predict", gpu_min_size=0)(model, vis, uvw, *rest, np.arange(2), l, -l)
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
        ["S", {}],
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
        {"gpu_min_size": 0},
        None,
        ("S", None, None),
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
    files = (
        Path(gpu.__file__),
        Path(str(CUDA.joinpath("dft_direct.cu"))),
        Path(__file__),
    )
    for path in files:
        text = path.read_text(encoding="utf-8")
        for name in banned:
            assert name not in text, (path.name, name)


# ---------------------------------------------------------------------------------------------- the device
@pytest.fixture(scope="module")
def device():
    try:
        return _runtime.require_device()
    except RuntimeError as e:
        pytest.skip(f"no GPU: {e}")


def _on_device(**options):
    """The entry bound as the device tests call it: ``gpu_min_size=0`` and
    the tests' device memory limit, with ``options``."""
    return gpu.bind(
        "dft_predict", **({"gpu_min_size": 0, "gpu_memory_limit": LIMIT} | options)
    )


@pytest.fixture
def instances(monkeypatch):
    """The direct kernel's instances that the blocks of the calls ask for, as
    ``(nc, cplx, var, w0)`` in order."""
    seen = []
    names = gpu._names

    def spy(nc, cplx, var, w0):
        seen.append((nc, bool(cplx), var, bool(w0)))
        return names(nc, cplx, var, w0)

    monkeypatch.setattr(gpu, "_names", spy)
    return seen


def _ran(function, make, reports):
    """``(path, fields, outcome)`` of one call: its last report and its
    outcome (``fc._outcome``)."""
    reports.clear()
    outcome = fc._outcome(function, make)
    assert reports and {k for k, _, _ in reports} == {"dft"}
    path, fields = reports[-1][1:]
    return path, fields, outcome


def _check_same(got, want):
    """Two outcomes are equal: the same exception, and the same bytes in each
    array argument, compared as unsigned bytes (the differing ones counted)."""
    assert got[1] == want[1]
    assert [len(a) for a in got[0]] == [len(b) for b in want[0]]
    differ = [
        int(np.count_nonzero(np.frombuffer(a, np.uint8) != np.frombuffer(b, np.uint8)))
        for a, b in zip(got[0], want[0], strict=True)
    ]
    assert differ == [0] * len(differ), f"differing bytes per argument: {differ}"


def _code(text):
    """``text`` without its comments."""
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)


def _source():
    return CUDA.joinpath("dft_direct.cu").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------- 11. cos/sin
@pytest.mark.parametrize("variant", ("g1", "g2"))
def test_the_kernels_cos_sin_is_the_references(device, variant):
    classes = phasor_tests._turn_classes()
    t = np.concatenate(list(classes.values()))
    assert t.size == 1 << 18
    c, s = gpu._cos_sin_turns(t, variant)
    want_c, want_s = cos_sin_turns(t)
    got = np.stack([c, s], axis=1).view(np.uint64)
    want = np.stack([want_c, want_s], axis=1).view(np.uint64)
    differ, start = {}, 0
    for name, part in classes.items():
        rows = slice(start, start + part.size)
        start += part.size
        differ[name] = int((got[rows] != want[rows]).any(axis=1).sum())
    assert differ == dict.fromkeys(classes, 0)
    special = np.array([np.inf, -np.inf, np.nan])
    c, s = gpu._cos_sin_turns(special, variant)
    want_c, want_s = cos_sin_turns(special)
    assert np.isnan(c).all() and np.isnan(s).all()
    assert np.isnan(want_c).all() and np.isnan(want_s).all()


# ---------------------------------------------------------------------------------------------- 12. source
#: What the source of an exact kernel never holds (comments stripped).
NOT_IN_THE_SOURCE = (
    "fma",
    "__fma",
    "_ru(",
    "_rd(",
    "_rz(",
    "float",
    "__double_as_longlong",
    "__longlong_as_double",
    "__double2hiint",
    "__double2loint",
    "__shared__",
    "atomic",
    "fabs",
    "get" + "env",
    "constexpr double",
)


def test_the_source_keeps_the_rules():
    code = _code(_source())
    for name in NOT_IN_THE_SOURCE:
        assert name not in code, name
    assert "--fmad=false" in _runtime.OPTIONS
    assert gpu._PRELUDE == ptx_audit.DFT_PRELUDES
    assert not re.search(r"\d\.\d|\d[eE][-+]?\d", code)  # no constant of its own
    for kernel in ("dft_direct", "dft_cos_sin_turns"):
        assert "__global__ void" in code and f" {kernel}(" in code


#: The reference's lines (``direct_fourier_transform.cpp``) and the lines of
#: the kernel (comments stripped) and of the host (``gpu.dft``) that do the
#: same operations in the same order.
ORDER = {
    "turns": (
        "const double turns = u * l_block[j] + v * m_block[j] + w * n_minus_one_block[j];",
        ("return add(add(mul(u, l), mul(v, m)), mul(w, n_minus_one));",),
        (),
    ),
    "cos_sin": ("cos_sin_of_turns(turns, c, s);", ("dft_phasor::cos_sin<VAR>(",), ()),
    "chains": (
        "re[p] += model_re * cos_block[j] - model_im * sin_block[j];\n"
        "            im[p] += model_re * sin_block[j] + model_im * cos_block[j];",
        (
            "re[h] = add(re[h], sub(mul(mr, c), mul(mi, s)));\n"
            "            im[h] = add(im[h], add(mul(mr, s), mul(mi, c)));",
            "re[h] = add(re[h], mul(mr, c));\n"
            "            im[h] = add(im[h], mul(mr, s));",
        ),
        (),
    ),
    "pixels_in_order": (
        "for (std::int64_t j = 0; j < count; ++j) {",
        (
            "for (; p + 1 < p_end; p += 2) {",
            "add_pixel<NC, CPLX>(val + p * width, c0, s0, re, im);\n"
            "        dft_direct_ops::add_pixel<NC, CPLX>(val + (p + 1) * width, c1, s1, re, im);",
        ),
        (),
    ),
    "chains_from_zero": (
        "std::fill(sum_re.begin(), sum_re.end(), 0.0);",
        (),
        ("d_sums = cp.zeros((n, len(chains.chains), 2))",),
    ),
    "direction_n": (
        "const double r2 = l * l + m * m;\n    n = std::sqrt(1.0 - r2);\n"
        "    n_minus_one = -r2 / (1.0 + n);",
        (),
        (
            "r2 = np.add(np.multiply(l, l), np.multiply(m, m))",
            "n = np.sqrt(np.subtract(1.0, r2))",
            "np.divide(np.negative(r2), np.add(1.0, n), out=px[:, 2])",
        ),
    ),
    "model_over_n": (
        "model_over_n[(q * m_pol + a_pol) * 2 + 0] = re / n;",
        (),
        ("np.divide(x.real.astype(np.float64), n, out=val[:, h, 0])",),
    ),
    "scale": (
        "scale[c] = frequency_coord[c] / kSpeedOfLight;",
        (),
        ("scale = np.divide(call.frequency[chans], _SPEED_OF_LIGHT)",),
    ),
    "uvw": (
        "const double u = uvw_b[0] * scale[c];",
        (),
        ("np.multiply(uvw[:, None, :], scale[None, :, None])",),
    ),
    "write": (
        "if (std::isnan(static_cast<double>(current.real())) ||\n"
        "                        std::isnan(static_cast<double>(current.imag())))\n"
        "                        continue;\n"
        "                    out[p] = VisT(static_cast<VisElement>(sum_re[p]),",
        (),
        (
            "keep = ~(np.isnan(current.real) | np.isnan(current.imag))",
            "value.real = sums[:, h, 0].astype(real)",
            "vis[rows[keep], chans[keep], p] = value[keep]",
        ),
    ),
}


@pytest.mark.parametrize("step", ORDER)
def test_the_operation_order_is_the_references(step):
    """The kernel's and the host's operations follow the reference's lines
    (GD4 §3.1-3.2 and §3.4 prove that their bytes are the reference's)."""
    if not REFERENCE_SOURCE.is_file():
        pytest.skip(f"no reference source at {REFERENCE_SOURCE}")
    reference_line, kernel_lines, host_lines = ORDER[step]
    assert reference_line in REFERENCE_SOURCE.read_text(encoding="utf-8")
    code = _code(_source())
    for line in kernel_lines:
        assert line in code, line
    host = inspect.getsource(gpu)
    for line in host_lines:
        assert line in host, line


# ---------------------------------------------------------------------------------------------- 13. PTX audit
def _audited():
    """Every instance of the direct kernel (1-4 chains, real or complex, G1 or
    G2, W0 or not) and the test kernels."""
    names = [
        gpu._names(nc, cplx, var, w0)[0]
        for nc in (1, 2, 3, 4)
        for cplx in (False, True)
        for var in (1, 2)
        for w0 in (False, True)
    ]
    return (*names, "dft_cos_sin_turns<1>", "dft_cos_sin_turns<2>")


@pytest.mark.parametrize("arch", ptx_audit.ARCHS)
def test_the_kernels_pass_the_ptx_audit(arch):
    assert len(set(_audited())) == 34
    ptx = ptx_audit.module_ptx("dft_direct", _audited(), arch, ptx_audit.DFT_PRELUDES)
    ops = {".".join(op) for op in ptx_audit.float_ops(ptx)}
    assert {"add.rn.f64", "sub.rn.f64", "mul.rn.f64"} <= ops
    assert not any(op.endswith((".f32", ".f16")) for op in ops), ops
    assert ptx_audit.violations(ptx, cvt=()) == []


# ---------------------------------------------------------------------------------------------- 14. bitwise grid
#: The grid's polarization maps: m_pol, pol_map, the relation of the sky's
#: second polarization to its first (``fc._b_call``), and the chains.
GRID_MAPS = {
    "01_equal": (2, (0, 1), "equal", 1),
    "10": (2, (1, 0), "none", 2),
    "300": (4, (3, 0, 0), "none", 2),
    "213": (4, (2, 1, 3), "none", 3),
    "0123": (4, (0, 1, 2, 3), "none", 4),
}
GRID_DTYPES = [
    (model, vis)
    for model in ("float32", "float64", "complex64", "complex128")
    for vis in ("complex64", "complex128")
]


def _grid_call(model_dtype, vis_dtype, maps, w):
    """A 40 x 48 call of 2 model times x 2 model channels, 48 rows (two
    times), 3 channels, NaN initial values, at w != 0 or w = 0."""
    m_pol, pol_map, relation, _ = GRID_MAPS[maps]
    call = fc._b_call(
        zlib.crc32(f"{model_dtype}-{vis_dtype}-{maps}".encode()),
        model_dtype=np.dtype(model_dtype),
        vis_dtype=np.dtype(vis_dtype),
        n_l=40,
        n_m=48,
        m_pol=m_pol,
        pol_map=pol_map,
        m_time=2,
        m_chan=2,
        n_chan=3,
        relation=relation,
        nan_out=True,
    )
    call["time_map"] = np.array([0, 1], np.int64)
    call["frequency_map"] = np.array([1, 0, 1], np.int64)
    if w == "w0":
        call["uvw"][..., 2] = 0.0
    return call


@pytest.fixture
def small_runs(monkeypatch):
    """Bands of one image row of the grid's models, 37 pixels a launch and 7
    samples a block."""
    monkeypatch.setattr(gpu, "_B_PX", 48)
    monkeypatch.setattr(gpu, "_P_LAUNCH", 37)
    monkeypatch.setattr(gpu, "_S_BLK", 7)


@pytest.mark.parametrize("variant", ("g1", "g2"))
@pytest.mark.parametrize("w", ("w", "w0"))
@pytest.mark.parametrize("maps", GRID_MAPS)
@pytest.mark.parametrize("dtypes", GRID_DTYPES, ids="-".join)
def test_bitwise_grid(
    device, monkeypatch, small_runs, reports, instances, dtypes, maps, w, variant
):
    make = fc._given(functools.partial(_grid_call, *dtypes, maps, w))
    want = fc._outcome(reference, make)
    function = _on_device(_variant=variant)
    var = int(variant[1])
    chains = GRID_MAPS[maps][3]
    with monkeypatch.context() as patch:
        if w == "w0":  # the reference-bytes mode
            patch.setattr(gpu, "_fast_ext", lambda: None)
        path, fields, got = _ran(function, make, reports)
    assert path == "gpu"
    _check_same(got, want)
    assert {(v, w0) for _, _, v, w0 in instances} == {(var, w == "w0")}
    assert fields["planes"] == 4 and fields["chains"] == [chains] * 4
    assert fields["bands"] == 40 and fields["variant"] == f"{variant},emu0"
    if w == "w":
        _check_same(fc._outcome(fastdft.dft_predict, make), want)
    else:  # with the fast extension: path S, dft=fast's bytes (C1)
        instances.clear()
        path, fields, got = _ran(function, make, reports)
        assert (path, fields, instances) == ("S", {}, [])
        _check_same(got, fc._outcome(fastdft.dft_predict, make))


# ---------------------------------------------------------------------------------------------- 15. edge cases
def _subnormal_and_large_pixels():
    call = fc._b_call(31, relation="none")
    model = call["model"]
    model[0, 0, :, 2, ::3] = 5e-324
    model[0, 0, 1, 7, ::4] = -2.2250738585072014e-308 / 3
    model[0, 0, 0, 5, 7] = 1e30
    model[0, 0, 1, 11, 2] = -1e30
    return call


def _all_subnormal(model_dtype, vis_dtype):
    """Every model value a float32 subnormal (or zero)."""
    call = fc._b_call(32, model_dtype=model_dtype, vis_dtype=vis_dtype)
    rng = np.random.default_rng(32)
    shape = call["model"].shape
    values = (rng.uniform(-1.0, 1.0, shape) * 1e-39).astype(np.float32)
    if np.dtype(model_dtype).kind == "c":
        imaginary = (rng.uniform(-1.0, 1.0, shape) * 1e-39).astype(np.float32)
        values = values + 1j * imaginary.astype(np.complex64)
    call["model"] = np.ascontiguousarray(values.astype(model_dtype))
    small = np.abs(call["model"].view(np.float32)) < np.finfo(np.float32).tiny
    assert small.all()
    return call


def _near_the_horizon():
    """l^2 + m^2 up to 0.98."""
    call = fc._b_call(33, relation="none")
    call["l"] = np.linspace(-0.7, 0.7, call["l"].size)
    call["m"] = np.linspace(-0.7, 0.7, call["m"].size)
    return call


def _imaginary_parts_minus_zero():
    """A complex model whose (referenced) imaginary parts are all -0.0."""
    call = fc._b_call(34, model_dtype=np.complex128, relation="none")
    call["model"].imag[...] = -0.0
    return call


#: The J cases that B_CASES lacks: name -> (builder, (cplx, w0) of every
#: block, or None).
J_CASES = {
    "subnormal_and_1e30_pixels": (_subnormal_and_large_pixels, None),
    **{
        f"all_subnormal_{m}_{v}": (
            functools.partial(_all_subnormal, np.dtype(m), np.dtype(v)),
            None,
        )
        for m in ("float32", "complex64")
        for v in ("complex64", "complex128")
    },
    "near_the_horizon": (_near_the_horizon, None),
    "imaginary_parts_minus_zero": (_imaginary_parts_minus_zero, (False, False)),
    "d_b2_w0": (fc._with_vis(fc._d_b2_call), (False, True)),
}
EDGE = {f"B-{name}": (make, None) for name, make in fc.B_CASES.items()}
EDGE |= {f"J-{name}": case for name, case in J_CASES.items()}


@pytest.mark.parametrize("variant", ("g1", "g2", "auto"))
@pytest.mark.parametrize("name", EDGE)
def test_edge_cases(device, reports, instances, name, variant):
    build, kinds = EDGE[name]
    make = fc._given(build)
    want = fc._outcome(reference, make)
    path, fields, got = _ran(_on_device(_variant=variant), make, reports)
    assert path == "gpu"
    _check_same(got, want)
    _check_same(fc._outcome(fastdft.dft_predict, make), want)
    assert instances
    if variant != "auto":
        assert {v for _, _, v, _ in instances} == {int(variant[1])}
    if kinds is not None:
        assert {(cplx, w0) for _, cplx, _, w0 in instances} == {kinds}


# ---------------------------------------------------------------------------------------------- 16. C1
@pytest.mark.parametrize("threads", (1, 3, 0, -1))
@pytest.mark.parametrize("name", fc.DECIDE_CASES)
def test_c1_on_every_decide_case(device, reports, name, threads):
    make, path = fc.DECIDE_CASES[name]
    if name != "declined-threads_not_an_int":  # its threads are the case
        make = _with_threads(make, threads)
    route, fields, got = _ran(_on_device(), make, reports)
    expected = _expected(name, path)
    assert (route if expected == ON_GPU else (route, fields)) == expected
    _check_same(got, fc._outcome(fastdft.dft_predict, make))


# ---------------------------------------------------------------------------------------------- 17. NumPy's SIMD
#: The parameters of the reference, the order of the saved arrays.
SAVED = fc.PARAMETERS
#: Runs the calls saved in the directories ``argv[4:]`` through ``bind`` (the
#: limit ``argv[1]``), saves each vis_data in ``argv[2]`` and prints the
#: paths, the instances and the features of ``argv[3]`` (JSON) still on.
SAVED_CALLS = r"""
import json
import sys
from pathlib import Path

import numpy as np
from numpy._core._multiarray_umath import __cpu_features__

from astroviper._kernels.gpu import dft as gpu

NAMES = tuple(sys.argv[3].split(","))
paths, instances = [], []
gpu.report_path = lambda kernel, path, **fields: paths.append(path)
names = gpu._names


def spy(nc, cplx, var, w0):
    instances.append([nc, bool(cplx), var, bool(w0)])
    return names(nc, cplx, var, w0)


gpu._names = spy
function = gpu.bind("dft_predict", gpu_min_size=0, gpu_memory_limit=int(sys.argv[1]))
out = Path(sys.argv[2])
for case in sys.argv[5:]:
    arrays = [np.load(Path(case) / f"{name}.npy") for name in NAMES]
    function(*arrays)
    np.save(out / f"{Path(case).name}.npy", arrays[1])
features = json.loads(sys.argv[4])
print("RESULT", json.dumps({
    "paths": paths,
    "instances": instances,
    "still_on": [f for f in features if __cpu_features__.get(f)],
}))
"""


def _save(make, directory):
    """The arrays of a fresh call of ``make`` saved in ``directory``."""
    directory.mkdir()
    args = make()[0]
    for name, array in zip(SAVED, args, strict=False):
        np.save(directory / f"{name}.npy", array)
    return directory


def test_host_pack_is_independent_of_numpys_simd(device, run_python, tmp_path, reports):
    from numpy._core._multiarray_umath import __cpu_dispatch__, __cpu_features__

    features = [f for f in __cpu_dispatch__ if __cpu_features__.get(f)]
    assert features  # this CPU has dispatched features to disable
    cases = {
        "w": fc._given(fc.B_CASES["dtype_complex64_complex64"]),
        "w0": fc._given(fc._with_vis(fc._d_b2_call)),
    }
    mine = {}
    for name, make in cases.items():
        args = make()[0]
        reports.clear()
        _on_device()(*args)
        assert reports[-1][1] == "gpu"
        expected = make()[0]
        reference(*expected)
        np.testing.assert_array_equal(fc._words(args[1]), fc._words(expected[1]))
        mine[name] = args[1]
    out = tmp_path / "out"
    out.mkdir()
    saved = [str(_save(make, tmp_path / name)) for name, make in cases.items()]
    output = run_python(
        "-c",
        SAVED_CALLS,
        str(LIMIT),
        str(out),
        ",".join(SAVED),
        json.dumps(features),
        *saved,
        NPY_DISABLE_CPU_FEATURES=",".join(features),
    )
    result = json.loads(output.rpartition("RESULT ")[2])
    assert result["paths"] == ["gpu", "gpu"] and result["still_on"] == []
    assert {w0 for *_, w0 in result["instances"]} == {False, True}
    for name, vis in mine.items():
        theirs = np.load(out / f"{name}.npy")
        np.testing.assert_array_equal(fc._words(theirs), fc._words(vis))


# ---------------------------------------------------------------------------------------------- 18. medium case
def test_medium_case(device, reports, record_property):
    """GD4 test 12: 256 x 256 pixels, 2 polarizations, 5,000 samples, w != 0,
    the default bands and launches (one band, about 25 ms a launch)."""
    make = fc._given(
        functools.partial(
            fc._b_call, 41, n_l=256, n_m=256, relation="none", n_baseline=2500
        ),
        threads=6,
    )
    want = fc._outcome(reference, make)
    t0 = time.perf_counter()
    path, fields, got = _ran(_on_device(), make, reports)
    record_property("gpu_wall_s", round(time.perf_counter() - t0, 4))
    record_property("gpu_fields", json.dumps(fields))
    assert path == "gpu" and fields["samples"] == 5000 and fields["bands"] == 1
    assert fields["pixels"] == 256 * 256 and fields["chains"] == [2]
    _check_same(got, want)


# ---------------------------------------------------------------------------------------------- 19. misaligned
def test_misaligned_arrays(device, reports):
    call = fc.B_CASES["planes_and_maps"]()
    vis = call["vis_data"]
    vis[...] = 3.0 - 2.0j
    vis[0, 5, 1, 0] = np.nan
    vis[1, 7, 2, 1] = complex(0.5, np.nan)
    vis[1, 9, 3, 0] = complex(np.nan, 1.0)
    aligned = {k: v.copy() for k, v in call.items()}
    expected = {k: v.copy() for k, v in call.items()}
    misaligned = {k: fc._misaligned(v) for k, v in call.items()}
    assert not any(a.flags.aligned for a in misaligned.values())
    function = _on_device()
    for arrays in (aligned, misaligned):
        reports.clear()
        function(*[arrays[k] for k in fc.PARAMETERS], processing_function_threads=3)
        assert reports[-1][1] == "gpu"
    reference(*[expected[k] for k in fc.PARAMETERS], processing_function_threads=3)
    for k in fc.PARAMETERS:
        assert misaligned[k].tobytes() == aligned[k].tobytes() == expected[k].tobytes()
    assert np.isnan(misaligned["vis_data"][0, 5, 1, 0].real)


# ---------------------------------------------------------------------------------------------- 20. device busy
class _Held:
    """The device claimed by another thread within the ``with`` block."""

    def __init__(self, device):
        self.device = device
        self.held, self.release = threading.Event(), threading.Event()
        self.thread = threading.Thread(target=self._hold)

    def _hold(self):
        with _runtime.claim(self.device, gpu.KERNEL) as held:
            assert held
            self.held.set()
            self.release.wait(60)

    def __enter__(self):
        self.thread.start()
        assert self.held.wait(60)
        return self

    def __exit__(self, *exc):
        self.release.set()
        self.thread.join()


def test_device_busy(device, reports):
    make = fc.DECIDE_CASES["B-xx_eq_yy"][0]
    with _Held(device) as held:
        path, fields, got = _ran(_on_device(), make, reports)
        assert not held.release.is_set()  # the call did not wait for the device
    assert (path, fields) == ("routed", {"reason": "device_busy", "cpu_path": "B"})
    _check_same(got, fc._outcome(fastdft.dft_predict, make))


# ---------------------------------------------------------------------------------------------- 21. no fast extension
#: SAVED_CALLS in an interpreter whose import of the fast extension fails; it
#: also prints the warnings of ``astroviper.kernels`` about it.
WITHOUT_FAST = r"""
import importlib.abc
import logging
import sys


class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "astroviper._kernels.fast.dft._dft_fast_ext":
            raise ImportError(f"refused: {name}")
        return None


sys.meta_path.insert(0, Refuse())


class Warnings(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


warnings = Warnings()
logging.getLogger("astroviper.kernels").addHandler(warnings)
""" + SAVED_CALLS.replace(
    '"still_on":',
    '"warnings": [w for w in warnings.messages if w.startswith("dft=gpu")],'
    ' "fast": sys.modules.get("astroviper._kernels.fast.dft._dft_fast_ext") is not None,'
    ' "still_on":',
)


def test_reference_bytes_mode_without_fast(device, run_python, tmp_path):
    w_call = fc.B_CASES["pol4_duplicated"]

    def w0_call():
        call = fc.B_CASES["planes_and_maps"]()
        call["uvw"][..., 2] = 0.0
        return call

    cases = {"w": fc._given(w_call), "w0": fc._given(w0_call)}
    expected = {}
    for name, make in cases.items():
        args = make()[0]
        reference(*args)
        expected[name] = args[1]
    out = tmp_path / "out"
    out.mkdir()
    saved = [str(_save(make, tmp_path / name)) for name, make in cases.items()]
    output = run_python(
        "-c", WITHOUT_FAST, str(LIMIT), str(out), ",".join(SAVED), "[]", *saved
    )
    result = json.loads(output.rpartition("RESULT ")[2])
    assert result["fast"] is False and result["paths"] == ["gpu", "gpu"]
    (warning,) = result["warnings"]
    assert "every call writes the reference's bytes" in warning
    assert [w0 for *_, w0 in result["instances"]][0] is False
    assert {w0 for *_, w0 in result["instances"]} == {False, True}
    for name, vis in expected.items():
        theirs = np.load(out / f"{name}.npy")
        np.testing.assert_array_equal(fc._words(theirs), fc._words(vis))


# ---------------------------------------------------------------------------------------------- 22. trace
#: The fields of a GPU call's trace line.
GPU_FIELDS = {
    "variant",
    "samples",
    "pixels",
    "planes",
    "chains",
    "bands",
    "launches",
    "init_s",
    "device_s",
    "host_s",
    "versions",
}


def test_trace_of_a_gpu_call(device, tmp_path):
    make = fc.DECIDE_CASES["B-planes_and_maps"][0]
    args, kwargs = make()
    call = gpu._bind(args, kwargs)[0]
    plan = gpu._plan(call)
    _switch._call_traced(
        str(tmp_path), "dft", "dft_predict", "gpu", _on_device(), args, kwargs
    )
    (trace,) = tmp_path.glob("kernels-*.jsonl")
    (line,) = trace.read_text().splitlines()
    record = json.loads(line)
    assert (record["kernel"], record["impl"], record["path"]) == ("dft", "gpu", "gpu")
    assert record["error"] is None and GPU_FIELDS <= set(record)
    assert "reason" not in record and "cpu_path" not in record
    assert record["variant"] in ("g1,emu0", "g2,emu0")
    assert record["samples"] == plan.total and record["planes"] == len(plan.planes)
    assert len(record["chains"]) == len(plan.planes)
    assert record["bands"] == 1 and record["launches"] >= len(plan.planes)
    assert 0 < record["pixels"] <= len(plan.planes) * call.l.size * call.m.size
    assert record["init_s"] > 0 and record["device_s"] > 0 and record["host_s"] > 0
    assert set(record["versions"]) == {"driver", "runtime", "nvrtc"}


# ---------------------------------------------------------------------------------------------- 23. prewarm
def test_prewarm_call(device, monkeypatch, reports):
    asked = []
    module = device.module

    def spy(name, name_expressions, *args, **kwargs):
        if name == "dft_direct":
            asked.extend(name_expressions)
        return module(name, name_expressions, *args, **kwargs)

    monkeypatch.setattr(device, "module", spy)
    writes = []
    write = gpu._write

    def recorded(vis, *args):
        writes.append(vis)
        return write(vis, *args)

    monkeypatch.setattr(gpu, "_write", recorded)
    gpu.prewarm_call()
    expected = [
        gpu._names(nc, cplx, var, False)[0]
        for var in (1, 2)
        for nc, cplx in ((1, False), (2, True))
    ]
    assert list(dict.fromkeys(asked)) == expected
    assert [(k, p, f["chains"]) for k, p, f in reports] == [
        ("dft", "gpu", [1, 1]),
        ("dft", "gpu", [2, 2]),
    ] * 2
    compiled = {e for key in device._modules if key[0] == "dft_direct" for e in key[1]}
    assert set(expected) <= compiled <= set(_audited())
    # its writes: two planes into each of its four vis_data, all of them
    targets = list({id(w.base): w.base for w in writes}.values())
    assert len(writes) == 8 and len(targets) == 4
    for target in targets:
        assert target.shape == (2, 64, 1, 2) and target.dtype == np.complex128
        assert np.all(target != 0) and np.isfinite(target).all()
