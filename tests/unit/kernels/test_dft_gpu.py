"""Tests of ``dft=gpu`` (``astroviper._kernels.gpu.dft``).

The module is reached through ``gpu.bind("dft_predict", ...)`` and its entry
only (the kernel switch's rows of ``dft=gpu``: ``test_switch`` and
``test_no_cupy_import``; its Dask workers: ``test_dft_gpu_dask``). The reference is the extension ``_direct_fourier_transform_ext`` (never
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
gpu_memory_limit=6442450944, _cpu_isa=<the session's --kernels-isa>)``.

1. Options. Each invalid value of each option raises its exception type and
   message from ``bind`` (the two GPU options' those of ``_runtime.bind_options``;
   ``_variant``'s: test 40). The default bind is the module's entry; any other
   is a wrapper of it.
2. ``_cpu_isa``, in process at ``"best"`` and ``"generic"``: it is the ``isa``
   of every call of the fast extension (a spy that requires the keyword) on
   the routes S, floor, declined, routed and GPU, whose bytes are
   ``dft=fast``'s; a keyword ``isa`` of the call reaches no extension call
   (the reference runs it). The device tests' entries take the session's
   ``--kernels-isa`` (``conftest.OPTIONS``).
3. The mirror of the fast binding. On every case of ``fc.DECIDE_CASES``, by
   position and by name, ``_bind`` takes the call exactly when ``decide()``
   does not decline it. The exceptions are seven value-level declines, which
   ``_domain`` declines (``"values"`` or ``"range"``; the range is the
   reference's ``large_phases``, which decide() declines since main #480).
   Each case's reason is pinned, nothing is written, and a ``vis_data`` that
   overlaps the model gives ``"overlap"``.
4. Routes, on every case of ``fc.DECIDE_CASES`` at each CPU ISA with
   ``gpu_min_size=0``. S goes to ``gpu_s`` (the recorder of ``_on_gpu_s``,
   once, with decide()'s S planes; an empty S call is ``"routed"``,
   ``"empty"``; ``test_dft_gpu_s.py`` tests ``gpu_s`` itself). B with a plane
   on engine O (decide()'s, L3b) runs on dft=fast's own path B (``"B"``;
   test_dft_gpu_s.py 26 is its C1). B within the domain goes to the GPU (the
   recorder, once), with the plans and chains of some cases pinned. A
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
8. A fresh interpreter without CuPy: ``available()`` is False,
   ``check_environment()`` raises ``RuntimeError`` naming CuPy, and so does a
   call bound for the GPU (``samples_written`` 0, the note), which writes
   nothing (GD4 §4.7).
9. The trace line of each path (S routed by the fill rule, the B of a stub's
   engine O, declined, routed by floor, fill, empty, chains and types, and,
   without the fast extension, declined by range) through
   ``_switch._call_traced``.
10. No environment read in the new files (``cuda/dft_direct.cu`` and
    ``test_dft_gpu_dask.py`` among them).
11. The kernel's cos/sin: ``_cos_sin_turns(t, "g1")`` and ``(t, "g2")``
    (``dft_cos_sin_turns<VAR, 0>``) are the reference's ``cos_sin_turns`` bit
    for bit on ``test_dft_phasor``'s 2^18 turns; infinite and NaN turns give
    NaN in both.
12. The source keeps the rules of the exact kernels (no contraction, no
    rounding-mode intrinsic, no single precision, no bit casts but the
    prelude's, no shared memory or atomics, no constants of its own but the
    literals of its copy of the prelude's cos/sin, test 37), and its
    operations are the reference's in its order, pinned against the
    reference's lines, as are the host's scaling, pixel list and write, and
    the "range" route's bound, the reference's ``large_phases`` (main #480).
13. The PTX of every instance that the "auto" variant can choose (1-4
    chains, real or complex, G1 or G2, W0 or not, the EMU masks 0, 3 and 15:
    96) and of the test kernels of tests 11 and 36 passes the audit at
    compute_75, 86, 100 and 120. A mask puts its classes' products on the
    integer pipe: a test kernel has four integer products more per product
    of its mask's classes than at mask 0 (three for a square whose two middle
    products the back end merges), and a direct kernel with a mask has more
    than at mask 0.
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
23. ``prewarm_call()`` compiles its four instances (eight on a device whose
    FP64 rate is at most 1/32 of its FP32 rate: G2 with the masks 3 and 15,
    which the "auto" rule can choose there), all of them audited, and writes
    only its own arrays; within a ``limit`` that its call does not fit it
    raises ``RuntimeError``.

Tests 24-35 check the CPU+GPU sharing of engine-R calls (INTEGRATION P1),
the errors (GD4 §4.7), the fit route and the memory bounds (GD4 §8) and the
concurrency (GD4 test 9). Each test gets a fresh calibration of the "auto"
share.

24. A forced share (``_share`` 0, 0.3, 1 and ``"off"``) at threads {1, 6, 0}
    and each CPU ISA, on a call of one model time (the rows of the flattened
    n_time x n_baseline axis as the unit), one of two model times and one of
    a non-injective time_map (whole times as the unit), and one with NaN
    initial values and skipped rows: the unshared call's bytes, which are
    ``dft=fast``'s and the reference's; ``cpu_rows`` and ``cpu_share``
    follow the unit's rounding.
25. A share that ``decide()`` routes otherwise never runs on the CPU: one
    made only of w = 0 rows (path S), one that a stub gives engine O on a
    plane with samples, and one that a stub declines: ``cpu_rows`` 0 and
    ``share_refused``, the reference's bytes, and the fast extension's entry
    never called.
26. The "auto" rule with the rates given: the CPU's fractions 0.1 and 0.9
    are shared, one ulp outside them not (at 39, 40 and 41 rows); a part one
    ulp of the terms short of 0.2 s is not; the calibration factors of the
    walls.
27. The calibration on the device, the rates patched: a shared call's walls
    (a clock that gives each side its wall) set the factors of its kind,
    which the next "auto" call's split uses.
28. A share that the fast extension declines (a stub) is computed by the
    GPU: the reference's bytes and ``cpu_share_declined``. A share that
    raises gives ``RuntimeError`` after the GPU's part, with
    ``samples_written``, the note, and the share's rows unchanged.
29. An injected launch failure (``_fail_plane=2`` of 3 planes; GD4 test 10),
    with and without a share: ``RuntimeError`` with ``samples_written`` the
    GPU's samples of plane 1, which are the reference's, the later planes'
    GPU rows unchanged (the share's rows the reference's), and the note; the
    pool holds no more than before while the caller keeps the exception. A
    CUDA error or an out-of-memory error in a launch is a ``RuntimeError``
    naming it, as is a kernel that does not compile; nothing is written.
30. A child forked after its parent opened the device: its call bound for
    the GPU raises ``RuntimeError`` naming the fork and writes nothing; the
    parent's calls run on the GPU before and after.
31. The fit route: ``gpu_memory_limit`` 4096 and ``"0.00001%"`` give
    ``"routed"``/``"fit"`` with ``dft=fast``'s bytes and no GPU write; a need
    above the memory available is checked again after ``reclaim()``: it then
    runs on the GPU if it fits, else it is routed. The process's first call
    that does not fit is logged once, with its bytes and the limit.
32. The memory of a call (GD4 test 10: 2 polarizations, 512 x 512 pixels,
    3,000 samples, w != 0, no share): the pool's high-water mark <= the
    trace's ``device_bytes`` (``_need``) <= GD4 §8's device bound D + 512 B
    per allocation (CuPy's rounding), and the host's tracemalloc peak <= GD4
    §8's host bound H + 512 B.
33. Two threads at once give the serial calls' bytes: one on the GPU, the
    other ``"routed"``/``"device_busy"`` (GD4 test 9).
34. Another thread runs Python code while a GPU call waits for the device
    (GD4 test 9).
35. The trace line of a shared call has the share's fields.

Tests 36-40 check phase 1b (GD4 §5): the cos/sin's products on the integer
pipe (``dft_phasor::mulx<true>``, which ``test_dft_phasor``'s
``test_dmul_emu_is_dmul_rn`` checks against ``__dmul_rn`` and NumPy) by the
EMU masks, and the "auto" variant's choice by the device's FP64 rate.

36. ``_cos_sin_turns(t, v)`` for v in ``"g1,emu15"`` and ``"g2,emu<m>"``, m
    in {1, 2, 3, 4, 8, 15}: the reference's ``cos_sin_turns`` bit for bit on
    ``test_dft_phasor``'s 2^18 turns (test 11's check).
37. A text test: the copy's statements (``cos_sin_g1x``, ``cos_sin_g2x``) are
    ``dft_phasor.cuh``'s ``cos_sin_g1`` and ``cos_sin_g2``, with ``mul(``
    changed to ``mulx<E_k>(`` on exactly each class's products (5, 5, 4 and
    2 of the classes 1, 2, 4 and 8) and nothing else; its names are the
    prelude's, and bit k of EMU is E_k.
38. Every B case at ``"g2,emu3"``, ``"g2,emu15"`` and ``"g1,emu15"``, test
    14's grid at w != 0 and the D-B2 case (the W0 kernel) at ``"g2,emu15"``:
    the reference's bytes = ``dft=fast``'s.
39. The "auto" variant at 2, 6 and 16 warps per multiprocessor +- 1 sample,
    for full-rate FP64 devices (compute capabilities 60, 70, 80, 90, 100) and
    others (61, 75, 86, 89, 120), at 82, 28 and 132 multiprocessors; on the
    device, a call's trace variant is the table's at 1, 3, 8 and 17 warps.
40. ``_variant``: "g3", "g2,emu16", "G2", "g2,emu" and 2 raise L10's
    ``ValueError``; each part of a valid spelling left out is the "auto"
    rule's.

Tests from 41 on (review round 1):

41. A text test: every call of the fast extension's ``decide`` or
    ``dft_predict`` (five) passes ``isa=`` the call's ``_cpu_isa``
    (``options.cpu_isa``).
42. Test 12's pins are each inside the body of the function that runs them,
    and a change of one inside its function is seen whatever copies the rest
    of the file holds.
43. The overflow half of "values" (1e300, the bound A = 2^987 n_min and one
    ulp on each side of it): in reference-bytes mode "declined"/"values"
    above A and the GPU at A and below (test 6); on the device, every one
    the reference's bytes.
44. "auto" on a device of an FP64 class without measured rates (only the
    RTX 3090's, 8.6, has them): the GPU alone (``share_reason``
    ``"unrated"``) until a GPU call of the kind has measured its rate,
    which the next call's split then uses; a forced share runs anyway. The
    tables are read at the call's warps per multiprocessor (test 26).
45. The calibration: an unshared GPU call measures the GPU's factor; one
    wall moves a factor by at most 2, so that a CPU share slowed six times
    does not switch the share off; ``_split``'s reasons.
46. The pinned upload buffers: allocated once per slot at the call's largest
    band, outside CuPy's pinned memory pool (whose free blocks stay), kept
    for the next call, and not kept above ``_PINNED_KEEP``. Test 32 runs at
    ``_share="off"`` and at the default ``"auto"`` (sharing half the rows)
    and counts the pinned buffers against 2 x 8 (3 + c NC) B f.
47. The "auto" rule's seconds and the calibration count kept terms (a
    sample x a kept pixel of its plane: the rates' unit), not samples x
    n_l n_m: a half-empty call is "short" where n_l n_m would share it, and
    an unshared call's wall measures its kept terms' rate.

Tests from 48 on (the conversion to the kernels parameter):

48. A forced share's ``decide`` and ``dft_predict`` take the call's
    ``_cpu_isa`` as their ``isa`` (test 2's spy), at both values.
49. ``Device.reclaim`` (the GPU kernels' cache-release path) frees the kept
    pinned upload buffers (this module's ``_runtime.register_cache`` entry,
    which reports no device memory freed); the next call allocates them
    again, with the same bytes.
50. D-M28: the calibration factors are keyed by the kind and the threads,
    and the CPU-rate model holds to the physical cores: after two "auto"
    calls at 24 threads (L4's G9 extra's Cygnus walls), a 2-thread call of
    the same kind (its HL Tau task) still shares, where the 24-thread factors
    gave it the GPU alone; ``_physical_cores`` and ``_cpu_threads``.
51. The cost model of path B (step 5 D2): B2's points go to their faster
    route, the GPU only when predicted 10 % faster, the CPU calibration of
    the call's key read once measured, else the prior of its threads; the
    model routes on the RTX 3090's FP64 class only; ``_kept_pixels`` gives
    the footprint's kept terms; a floor brings the model in (a small call:
    ``"fill"``), and ``gpu_min_size=0`` forces the GPU, with the same bytes.
"""

import ast
import contextlib
import functools
import importlib
import importlib.resources
import inspect
import json
import logging
import math
import operator
import os
import re
import sys
import threading
import time
import tracemalloc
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
from tests.unit.kernels.conftest import OPTIONS

ext = pytest.importorskip(
    "astroviper._kernels.fast.dft._dft_fast_ext", reason="fast DFT module not built"
)
fastdft = importlib.import_module("astroviper._kernels.fast.dft")
#: The fast extension and dft=fast as imported (the fixture ``engine_r`` rebinds
#: ``ext`` and ``fastdft``).
EXT, FASTDFT = ext, fastdft


class _EngineR:
    """The fast extension with path B by engine R on every plane
    (``_engine="R"``: the reference's bits, which the GPU's are, C2); path S
    unchanged. The world that this file's tests of the path ``"gpu"`` were
    written for: L3b's engine rule (merged at L4b's step 4) gives engine O to
    most of their dense planes, and dft=gpu leaves a call with an engine-O
    plane to dft=fast (C1; test_dft_gpu_s.py 26)."""

    DECLINED, ISA, _Decision = EXT.DECLINED, EXT.ISA, EXT._Decision
    _analyse, _pack = staticmethod(EXT._analyse), staticmethod(EXT._pack)

    def decide(*args, **kwargs):
        return EXT.decide(*args, _engine="R", **kwargs)

    def dft_predict(*args, **kwargs):
        return EXT.dft_predict(*args, _engine="R", **kwargs)


#: The tests that take the extension's own engine rule: the mirror, and the
#: routes and C1 over fc.DECIDE_CASES (engine-O cases to dft=fast, the others
#: to the GPU). Every other test runs in :class:`_EngineR`'s world.
ENGINE_RULE_TESTS = frozenset(
    {
        "test_bind_mirrors_the_fast_binding",
        "test_bind_declines_a_vis_data_that_overlaps_an_input",
        "test_routes",
        "test_the_thread_count_changes_no_route",
        "test_a_plane_on_another_engine_runs_on_dft_fast",
        "test_c1_on_every_decide_case",
    }
)


@pytest.fixture(autouse=True)
def engine_r(request, monkeypatch):
    """Outside :data:`ENGINE_RULE_TESTS`: ``ext`` and dft=gpu's fast extension
    are :class:`_EngineR`, and dft=fast's bytes (``fastdft.dft_predict``) are
    those of ``bind("dft_predict", _engine="R")``, the reference's on path B."""
    if request.node.originalname in ENGINE_RULE_TESTS:
        return
    module = sys.modules[__name__]
    fast_r = FASTDFT.bind("dft_predict", _engine="R")
    monkeypatch.setattr(module, "ext", _EngineR)
    monkeypatch.setattr(module, "fastdft", types.SimpleNamespace(dft_predict=fast_r))
    monkeypatch.setattr(gpu, "_fast_ext", lambda: _EngineR)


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

#: The ``_cpu_isa`` of the device tests' entries (the session's ``--kernels-isa``),
#: and the two that the routes are tested at in process.
ISA = OPTIONS["isa"]
CPU_ISAS = ("best", "generic")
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
#: the value-level declines of decide(), among them (main #480, L3's choice) the
#: samples whose (|u| + |v|) + |w| reaches 2^50 turns, the reference's
#: large_phases, which decide() declines too.
DOMAIN_REASONS = {
    "declined-nan_model_in_a_late_plane": "values",
    "declined-infinite_scaled_u": "range",
    "routing-scaled_w_2^51": "range",
    "routing-scaled_w_below_2^51": "range",
    "routing-scaled_uvw_sum_2^50": "range",
    "routing-nan_frequency": "range",
    "routing-nan_referenced_model_value": "values",
}
#: The cases that decide() takes (B) and ``_domain`` declines: none, since the
#: fast extension declines every sample of the "range" route (main #480).
OUTSIDE_THE_DOMAIN = {}
#: The calls with nothing to compute (no sample, pixel or polarization).
EMPTY_CALLS = {
    "routing-no_channels_with_w",
    "S-trivial_no_polarization",
    "S-trivial_no_rows",
    "S-trivial_no_channels",
    "S-trivial_empty_image",
}


def _engine_o(make):
    """Whether decide() names engine O for a plane of the call ``make`` makes."""
    args, kwargs = make()
    return "O" in ext.decide(*args, **kwargs)[1]


#: The cases that decide() sends to path B with a plane on engine O (L3b,
#: merged at L4b's step 4): dft=fast runs them, on its own path B.
ENGINE_O = frozenset(
    name
    for name, (make, path) in fc.DECIDE_CASES.items()
    if path == "B" and _engine_o(make)
)


def _expected(name, path):
    """The route of case ``name`` (whose decide() path is ``path``) at
    ``gpu_min_size=0``: ``ON_GPU`` or the call's last ``(path, fields)``."""
    if name in EMPTY_CALLS and path in ("B", "S"):
        return ("routed", {"reason": "empty", "cpu_path": path})
    if name in ENGINE_O:
        return ("B", {})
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
def _patch_device(monkeypatch, device, name, value):
    """Patch ``device.<name>`` on the shared Device instance and leave nothing
    on it afterwards: ``monkeypatch.setattr``'s undo would set the class's
    bound method back as an instance attribute, which shadows every later
    class-level patch of ``Device`` (another test file's ``type(device)``);
    the instance dict's key is deleted instead."""
    monkeypatch.setitem(vars(device), name, value)


@pytest.fixture
def reports(monkeypatch):
    """The module's reports, ``(kernel, path, fields)`` in order."""
    seen = []
    monkeypatch.setattr(
        gpu, "report_path", lambda kernel, path, **f: seen.append((kernel, path, f))
    )
    return seen


@pytest.fixture(autouse=True)
def calibration(monkeypatch):
    """A fresh calibration of the "auto" share for each test (process state
    that only the timing reads)."""
    fresh = gpu._Calibration()
    monkeypatch.setattr(gpu, "_calibration", fresh)
    return fresh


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
            "gpu_min_size=-1: expected an integer >= 0",
        ),
        (
            {"gpu_min_size": True},
            TypeError,
            "gpu_min_size=True: expected an integer >= 0, not bool",
        ),
        (
            {"gpu_min_size": 1.5},
            TypeError,
            "gpu_min_size=1.5: expected an integer >= 0, not float",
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
            {"_cpu_isa": value},
            ValueError,
            f"_cpu_isa={value!r}: expected 'best' (the best instruction set of the "
            "CPU) or 'generic' (the baseline routines)",
        )
        for value in ("avx2", None)
    ]
    + [
        (
            {"_share": value},
            ValueError,
            f"_share={value!r}: expected 'auto', 'off' or the GPU's fraction of the "
            "rows, in [0, 1]",
        )
        for value in (1.5, -0.1, math.nan, math.inf, True, False, "on", "Auto", None)
    ]
    + [
        (
            {"_fail_plane": 0},
            ValueError,
            "_fail_plane=0: expected a plane position >= 1",
        ),
        (
            {"_fail_plane": True},
            TypeError,
            "_fail_plane=True: expected a plane position >= 1, not bool",
        ),
        (
            {"_fail_plane": 2.0},
            TypeError,
            "_fail_plane=2.0: expected a plane position >= 1, not float",
        ),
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
    assert gpu.bind("dft_predict", _share="auto", _fail_plane=None) is gpu.dft_predict
    for options in (
        {"gpu_min_size": 0},
        {"gpu_memory_limit": 6442450944},
        {"gpu_memory_limit": "25%"},
        {"gpu_memory_limit": "100%"},
        {"_variant": "g1"},
        {"_variant": "g2,emu0"},
        {"_variant": "g2,emu15"},
        {"_share": "off"},
        {"_share": 0},
        {"_share": 0.3},
        {"_share": 1},
        {"_share": np.float64(0.5)},
        {"_fail_plane": 1},
    ):
        bound = gpu.bind("dft_predict", **options)
        assert bound is not gpu.dft_predict and bound.__wrapped__ is gpu.dft_predict
        assert bound.__name__ == "dft_predict"
    assert list(inspect.signature(gpu.bind).parameters) == [
        "entry",
        "gpu_min_size",
        "gpu_memory_limit",
        "_variant",
        "_share",
        "_cpu_isa",
        "_fail_plane",
    ]


# ---------------------------------------------------------------------------------------------- 2. _cpu_isa
def _isa_spy(calls):
    """The fast extension, its ``decide`` and ``dft_predict`` and path S's
    private entries ``_analyse`` and ``_pack`` recording the ``isa`` that each
    call gives them (a keyword without a default here, so that a call
    without one raises)."""

    def decide(*args, isa, **kwargs):
        calls.append(("decide", isa))
        return ext.decide(*args, isa=isa, **kwargs)

    def dft_predict(*args, isa, **kwargs):
        calls.append(("dft_predict", isa))
        return ext.dft_predict(*args, isa=isa, **kwargs)

    def _analyse(*args, isa):
        calls.append(("_analyse", isa))
        return ext._analyse(*args, isa=isa)

    def _pack(*args, isa):
        calls.append(("_pack", isa))
        return ext._pack(*args, isa=isa)

    return types.SimpleNamespace(
        DECLINED=ext.DECLINED,
        ISA=ext.ISA,
        dft_predict=dft_predict,
        decide=decide,
        _analyse=_analyse,
        _pack=_pack,
    )


#: name: (factory, bind options, route, the calls of the extension in order)
ISA_ROUTES = {
    "S": (  # gpu_s (the recorder): the decision, whose layouts gpu_s takes
        fc.DECIDE_CASES["S-invariance"][0],
        {"gpu_min_size": 0},
        ON_GPU,
        ("decide",),
    ),
    "floor": (  # below the default floor by its shape: no decide
        fc.DECIDE_CASES["B-planes_and_maps"][0],
        {},
        ("routed", {"reason": "floor", "cpu_path": "B"}),
        ("dft_predict",),
    ),
    "declined": (
        fc.DECIDE_CASES["declined-pol_map_out_of_range"][0],
        {"gpu_min_size": 0},
        ("declined", {"reason": "maps"}),
        ("decide",),
    ),
    "chains": (
        EXTRA["five_chains"][0],
        {"gpu_min_size": 0},
        ("routed", {"reason": "chains", "cpu_path": "B"}),
        ("decide", "dft_predict"),
    ),
    "gpu": (
        fc.DECIDE_CASES["B-planes_and_maps"][0],
        {"gpu_min_size": 0},
        ON_GPU,
        ("decide",),
    ),
    "keyword_isa": (
        EXTRA["keyword_isa"][0],
        {"gpu_min_size": 0},
        ("declined", {"reason": "arguments"}),
        (),
    ),
}


@pytest.mark.parametrize("cpu_isa", CPU_ISAS)
@pytest.mark.parametrize("name", ISA_ROUTES)
def test_cpu_isa_reaches_every_call_of_the_fast_extension(
    name, cpu_isa, monkeypatch, reports, recorder
):
    """``_cpu_isa`` is the ``isa`` of each call of the fast extension (the
    call's decision, path S's analysis and its CPU route), in process at both
    values, and the bytes are ``dft=fast``'s. A keyword ``isa`` of the call
    itself (not a parameter of the reference) reaches no call of the
    extension: the reference runs it, as for ``dft=fast``. (The share's
    calls: test 48; gpu_s's packing and share: test_dft_gpu_s.py 38.)"""
    make, options, expected, entries = ISA_ROUTES[name]
    calls = []
    monkeypatch.setattr(gpu, "_fast_ext", lambda: _isa_spy(calls))
    bound = gpu.bind("dft_predict", _cpu_isa=cpu_isa, **options)
    route, outcome = _routed(bound, make, reports, recorder)
    assert route == expected
    assert calls == [(entry, cpu_isa) for entry in entries]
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
        return "B", ("O", "R"), None  # _keep: no decision kept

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


def _value_bound_call(value):
    """``_large_value``'s call (16 x 16 pixels, a float64 model) with its
    largest referenced value ``value(A)``, A the overflow bound of the values:
    32 A n_l n_m = 2^1000 n_min, i.e. A = 2^987 n_min, exactly (every factor a
    power of two)."""

    def build():
        call = fc._b_call(6, n_l=16, n_m=16)
        n_min = math.sqrt(1.0 - gpu._r2_max(call["l"], call["m"]))
        bound = math.ldexp(n_min, 987)
        assert 32.0 * bound * 16 * 16 == gpu._OVERFLOW * n_min
        call["model"][0, 0, 0, 3, 4] = value(bound)
        return call

    return fc._given(build)


#: name: (the largest value from the bound A, the route without the fast
#: extension at gpu_min_size=0): above the bound "values", at or below it the
#: GPU.
VALUE_BOUND = {
    "1e300": (lambda bound: 1e300, ("declined", {"reason": "values"})),
    "one_ulp_above": (
        lambda bound: float(np.nextafter(bound, np.inf)),
        ("declined", {"reason": "values"}),
    ),
    "at_the_bound": (lambda bound: bound, ON_GPU),
    "one_ulp_below": (lambda bound: float(np.nextafter(bound, 0.0)), ON_GPU),
}


@pytest.mark.parametrize("name", VALUE_BOUND)
def test_reference_bytes_mode_at_the_value_bound(no_fast, name, reports, recorder):
    """The overflow half of "values" (GD4 §2.3: it keeps inf - inf out of the
    GPU path), which only this mode reaches (dft=fast's own value bound
    declines first)."""
    value, expected = VALUE_BOUND[name]
    make = _value_bound_call(value)
    route, outcome = _routed(
        gpu.bind("dft_predict", gpu_min_size=0), make, reports, recorder
    )
    assert route == expected
    if route == ON_GPU:
        assert outcome == _untouched(make)
    else:
        assert outcome == fc._outcome(reference, make)


@pytest.mark.parametrize("name", VALUE_BOUND)
def test_values_at_the_bound_give_the_references_bytes(device, no_fast, name, reports):
    """On the device: the calls at the bound and one ulp below it run on the
    GPU, the others on the reference; every one gives the reference's bytes."""
    value, expected = VALUE_BOUND[name]
    make = _value_bound_call(value)
    path, fields, got = _ran(_on_device(), make, reports)
    assert path == ("gpu" if expected == ON_GPU else "declined")
    _check_same(got, fc._outcome(reference, make))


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


#: ``available()``, ``check_environment()`` and a call bound for the GPU (w !=
#: 0, ``gpu_min_size=0``, the limit ``argv[2]``) with ``argv[1]`` refused.
WITHOUT_CUPY = r"""
import json
import os
import sys

import numpy as np

sys.modules[sys.argv[1]] = None  # an import of it raises ModuleNotFoundError
from astroviper._kernels.gpu import _runtime
from astroviper._kernels.gpu import dft as gpu

result = {"available": gpu.available(), "check": None, "call": None}
try:
    gpu.check_environment()
except RuntimeError as e:
    result["check"] = str(e)
reports = []
gpu.report_path = lambda kernel, path, **fields: reports.append(path)
rng = np.random.default_rng(20261122)
n = 16
l = np.array([(i - n // 2) * -2e-5 for i in range(n)])
model = rng.uniform(-1e-3, 1e-3, (1, 1, 2, n, n))
model *= rng.uniform(size=model.shape) < 0.05  # sparse: engine R, the GPU's (L3b)
uvw = rng.uniform(-1e3, 1e3, (2, 9, 3))
vis = np.full((2, 9, 1, 2), 0.25 - 0.5j)
before = vis.tobytes()
rest = (np.array([1e11]), np.zeros(1, np.int64), np.zeros(2, np.int64), np.arange(2))
function = gpu.bind("dft_predict", gpu_min_size=0, gpu_memory_limit=int(sys.argv[2]))
try:
    function(model, vis, uvw, *rest, l, -l)
except RuntimeError as e:
    result["call"] = [str(e), e.samples_written, e.__notes__]
result["unchanged"] = vis.tobytes() == before
result["reports"] = reports
result["device"] = _runtime._device is not None
print("RESULT", json.dumps(result))
"""


def test_without_cupy(run_python):
    result = _result(run_python("-c", WITHOUT_CUPY, "cupy", str(LIMIT)))
    assert result["available"] is False
    assert result["check"] is not None and "CuPy is not available" in result["check"]
    message, written, notes = result["call"]
    assert message.startswith("CuPy is not available")
    assert written == 0 and notes == ["dft=gpu: the call wrote nothing"]
    assert result["unchanged"] is True
    assert result["reports"] == [] and result["device"] is False


# ---------------------------------------------------------------------------------------------- 9. trace
#: The stub decide of a case run without the fast extension (reference-bytes mode).
NO_FAST = object()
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
        lambda *a, **k: ("B", ("O",), None),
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
    "range": (  # without the fast extension only: it declines such calls (main #480)
        fc.DECIDE_CASES["routing-scaled_w_below_2^51"][0],
        {"gpu_min_size": 0},
        NO_FAST,
        ("declined", "range", None),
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
    if decide is NO_FAST:
        monkeypatch.setattr(gpu, "_fast_ext", lambda: None)
    elif decide is not None:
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
        Path(__file__).with_name("test_dft_gpu_dask.py"),
    )
    for path in files:
        text = path.read_text(encoding="utf-8")
        for name in banned:
            assert name not in text, (path.name, name)


# ---------------------------------------------------------------------------------------------- 41. the isa of every call
def test_every_call_of_the_fast_extension_passes_the_isa():
    """Every call of the fast extension's ``decide`` or ``dft_predict`` (the
    decision, the CPU routes and the share: five sites) passes the call's
    ``_cpu_isa`` as its ``isa`` (``options.cpu_isa``, a parameter
    ``options`` or a method of a class whose ``__init__`` takes them)."""
    source = inspect.getsource(gpu)
    tree = ast.parse(source)
    takes_options = {
        node.name
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        for item in node.body
        if isinstance(item, ast.FunctionDef)
        and item.name == "__init__"
        and "options" in {a.arg for a in item.args.args}
    }
    owner = {
        id(item): node.name
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        for item in node.body
    }
    sites = []
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef):
            continue
        for node in ast.walk(function):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("decide", "dft_predict")
                and ast.unparse(node.func.value) in ("fast", "self.fast")
            ):
                continue
            sites.append((function.name, node.func.attr))
            isa = [ast.unparse(k.value) for k in node.keywords if k.arg == "isa"]
            assert isa in (["options.cpu_isa"], ["self.options.cpu_isa"]), function.name
            parameters = {a.arg for a in function.args.args}
            assert (
                "options" in parameters or owner.get(id(function)) in takes_options
            ), function.name
    assert sorted(sites) == [
        ("_call", "decide"),
        ("_cpu", "dft_predict"),
        ("_fast", "dft_predict"),
        ("_run", "dft_predict"),
        ("_share", "decide"),
    ]


# ---------------------------------------------------------------------------------------------- the device
@pytest.fixture(scope="module")
def device():
    try:
        return _runtime.require_device()
    except RuntimeError as e:
        pytest.skip(f"no GPU: {e}")


def _on_device(**options):
    """The entry bound as the device tests call it: ``gpu_min_size=0``, the
    tests' device memory limit and the session's ``_cpu_isa``, with
    ``options``."""
    defaults = {"gpu_min_size": 0, "gpu_memory_limit": LIMIT, "_cpu_isa": ISA}
    return gpu.bind("dft_predict", **(defaults | options))


@pytest.fixture
def instances(monkeypatch):
    """The direct kernel's instances that the blocks of the calls ask for, as
    ``(nc, cplx, var, w0, emu)`` in order."""
    seen = []
    names = gpu._names

    def spy(nc, cplx, var, w0, emu):
        seen.append((nc, bool(cplx), var, bool(w0), emu))
        return names(nc, cplx, var, w0, emu)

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
    _check_cos_sin(variant)


def _check_cos_sin(variant):
    """``_cos_sin_turns(t, variant)`` is the reference's ``cos_sin_turns`` bit
    for bit on ``test_dft_phasor``'s 2^18 turns, class by class; infinite and
    NaN turns give NaN in both."""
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
    # no constant of its own: the literals of the copy of the prelude's cos/sin
    # are the prelude's (test 37)
    rest = code
    for name in EMU_COPY.values():
        rest = rest.replace(_body(code, name), "")
    assert not re.search(r"\d\.\d|\d[eE][-+]?\d", rest)
    for kernel in ("dft_direct", "dft_cos_sin_turns"):
        assert "__global__ void" in code and f" {kernel}(" in code


#: The prelude's cos/sin routines and their copies with the EMU masks.
EMU_COPY = {"cos_sin_g1": "cos_sin_g1x", "cos_sin_g2": "cos_sin_g2x"}


def _body(code, name):
    """The body of the function ``name`` defined in ``code`` (C++ or CUDA,
    comments stripped): the text between the braces after the parameter
    list of the first occurrence of `` name(`` that is a definition (its
    parameter list, parentheses balanced, followed by a brace), not a call."""
    start = 0
    while True:
        start = code.index(f" {name}(", start) + len(name) + 2  # ValueError: none
        depth, end = 1, start
        while depth:
            depth += {"(": 1, ")": -1}.get(code[end], 0)
            end += 1
        rest = code[end:]
        if rest.lstrip().startswith("{"):
            break
    open_brace = end + len(rest) - len(rest.lstrip())
    depth = 0
    for close in range(open_brace, len(code)):
        depth += {"{": 1, "}": -1}.get(code[close], 0)
        if depth == 0:
            return code[open_brace + 1 : close]
    raise AssertionError(f"no end of {name}")


#: The reference's lines (``direct_fourier_transform.cpp``) and the lines of
#: the kernel (comments stripped) and of the host (``gpu.dft``) that do the
#: same operations in the same order, each as ``(function, text)``: the text
#: is pinned inside the body of that function (the reference's functions of
#: the prediction, block_cos_sin, sum_pixels, direction_n and dft_predict,
#: so that a copy of a line elsewhere in the file, such as the imager's,
#: cannot stand in for it).
ORDER = {
    "turns": (
        (
            (
                "block_cos_sin",
                "const double turns = u * astroviper::scalar_load(l_block, j) + v * "
                "astroviper::scalar_load(m_block, j) + w * astroviper::scalar_load(n_minus_one_block, j);",
            ),
        ),
        (("turns_at", "return add(add(mul(u, l), mul(v, m)), mul(w, n_minus_one));"),),
        (),
    ),
    "cos_sin": (
        (("block_cos_sin", "cos_sin_of_turns<AnyTurns>(turns, c, s);"),),
        (
            ("cos_sin_x", "if (EMU == 0) dft_phasor::cos_sin<VAR>(t, c, s);"),
            (
                "dft_direct",
                "double c0, s0, c1, s1;\n"
                "        dft_direct_ops::cos_sin_x<VAR, EMU>(dft_direct_ops::turns_at<W0>(u, v, "
                "w, px + 3 * p), c0, s0);",
            ),
        ),
        (),
    ),
    "chains": (
        (
            (
                "sum_pixels",
                "re[p] += model_re * astroviper::scalar_load(cos_block, j) - model_im * "
                "astroviper::scalar_load(sin_block, j);\n"
                "            im[p] += model_re * astroviper::scalar_load(sin_block, j) + model_im * "
                "astroviper::scalar_load(cos_block, j);",
            ),
        ),
        (
            (
                "add_pixel",
                "re[h] = add(re[h], sub(mul(mr, c), mul(mi, s)));\n"
                "            im[h] = add(im[h], add(mul(mr, s), mul(mi, c)));",
            ),
            (
                "add_pixel",
                "re[h] = add(re[h], mul(mr, c));\n            im[h] = add(im[h], mul(mr, s));",
            ),
        ),
        (),
    ),
    "pixels_in_order": (
        (
            ("block_cos_sin", "for (std::int64_t j = 0; j < count; ++j) {"),
            ("sum_pixels", "for (std::int64_t j = 0; j < count; ++j) {"),
        ),
        (
            ("dft_direct", "for (; p + 1 < p_end; p += 2) {"),
            (
                "dft_direct",
                "add_pixel<NC, CPLX>(val + p * width, c0, s0, re, im);\n"
                "        dft_direct_ops::add_pixel<NC, CPLX>(val + (p + 1) * width, c1, s1, "
                "re, im);",
            ),
        ),
        (),
    ),
    "chains_from_zero": (
        (("dft_predict", "std::fill(sum_re.begin(), sum_re.end(), 0.0);"),),
        (),
        (("_Run._block", "d_sums = cp.zeros((n, len(chains.chains), 2))"),),
    ),
    "direction_n": (
        (
            (
                "direction_n",
                "const double r2 = l * l + m * m;\n    n = std::sqrt(1.0 - r2);\n"
                "    n_minus_one = -r2 / (1.0 + n);",
            ),
        ),
        (),
        (
            ("_pack_band", "r2 = np.add(np.multiply(l, l), np.multiply(m, m))"),
            ("_pack_band", "n = np.sqrt(np.subtract(1.0, r2))"),
            ("_pack_band", "np.divide(np.negative(r2), np.add(1.0, n), out=px[:, 2])"),
        ),
    ),
    "model_over_n": (
        (
            (
                "dft_predict",
                "astroviper::scalar_store(model_over_n, (q * m_pol + a_pol) * 2 + 0, re / n);",
            ),
        ),
        (),
        (("_pack_band", "np.divide(x.real.astype(np.float64), n, out=val[:, h, 0])"),),
    ),
    "scale": (
        (
            (
                "dft_predict",
                "scale[c] = astroviper::scalar_load(frequency_coord, c) / kSpeedOfLight;",
            ),
        ),
        (),
        (("_scaled", "scale = np.divide(call.frequency[chans], _SPEED_OF_LIGHT)"),),
    ),
    "uvw": (
        (
            (
                "dft_predict",
                "const double u = astroviper::scalar_load(uvw_b, 0) * scale[c];",
            ),
        ),
        (),
        (("_scaled", "np.multiply(uvw[:, None, :], scale[None, :, None])"),),
    ),
    "write": (
        (
            (
                "dft_predict",
                "if (std::isnan(static_cast<double>(current.real())) ||\n"
                "                        std::isnan(static_cast<double>(current.imag())))\n"
                "                        continue;\n"
                "                    astroviper::scalar_store(out, p, "
                "VisT(static_cast<VisElement>(astroviper::scalar_load(sum_re, p)),",
            ),
        ),
        (),
        (
            ("_write", "keep = ~(np.isnan(current.real) | np.isnan(current.imag))"),
            ("_write", "value.real = sums[:, h, 0].astype(real)"),
            ("_write", "vis[rows[keep], chans[keep], p] = value[keep]"),
        ),
    ),
    "range": (
        (
            (
                "large_phases",
                "return !(std::abs(u) + std::abs(v) + std::abs(w) < kTwoTo50);",
            ),
            ("dft_predict", "const bool large = large_phases(u, v, w);"),
            (
                "dft_predict",
                "if (large) {\n                        block_cos_sin<true>(u, v, w, ",
            ),
            (
                "dft_predict",
                "} else {\n                        block_cos_sin<false>(u, v, w, ",
            ),
        ),
        (),
        (
            ("_in_range", "turns = (part[:, 0] + part[:, 1]) + part[:, 2]"),
            ("_in_range", "if not np.all(turns < _RANGE):  # NaN fails too"),
        ),
    ),
}
ORDER_SIDES = ("reference", "kernel", "host")


def _order_sources():
    """The bodies of the functions of each side, ``{side: body(function)}``:
    the reference's and the kernel's C++ (comments stripped) and the host's
    Python (``inspect.getsource``)."""
    reference = _code(REFERENCE_SOURCE.read_text(encoding="utf-8"))
    kernel = _code(_source())
    return {
        "reference": lambda function: _body(reference, function),
        "kernel": lambda function: _body(kernel, function),
        "host": lambda function: inspect.getsource(operator.attrgetter(function)(gpu)),
    }


def _order_missing(step, sources):
    """The pins of ``step`` that are not in the body of their function:
    ``[(side, function, text)]``."""
    return [
        (side, function, text)
        for side, pins in zip(ORDER_SIDES, ORDER[step], strict=True)
        for function, text in pins
        if text not in sources[side](function)
    ]


@pytest.mark.parametrize("step", ORDER)
def test_the_operation_order_is_the_references(step):
    """The kernel's and the host's operations follow the reference's lines
    (GD4 §3.1-3.2 and §3.4 prove that their bytes are the reference's), each
    inside the function that runs it."""
    if not REFERENCE_SOURCE.is_file():
        pytest.skip(f"no reference source at {REFERENCE_SOURCE}")
    assert _order_missing(step, _order_sources()) == []


@pytest.mark.parametrize("step", ORDER)
def test_each_order_pin_sees_only_its_function(step):
    """A change of a pinned line inside its function is seen, whatever copies
    of it the rest of the file holds (the reference's "cos_sin", "pixels in
    order" and "scale" lines also stand in the imager and collect_samples):
    each pin, changed in its function's body alone, is reported missing."""
    if not REFERENCE_SOURCE.is_file():
        pytest.skip(f"no reference source at {REFERENCE_SOURCE}")
    sources = _order_sources()
    for side, pins in zip(ORDER_SIDES, ORDER[step], strict=True):
        for function, text in pins:
            body = sources[side](function)
            assert body.count(text) == 1, (side, function, text)
            half = len(text) // 2
            changed = body.replace(text, f"{text[:half]}@{text[half:]}")
            mutated = dict(sources)
            mutated[side] = lambda name, f=function, b=changed, s=sources[side]: (
                b if name == f else s(name)
            )
            assert (side, function, text) in _order_missing(step, mutated)


def test_the_range_is_the_references_large_phases():
    """The bound of the "range" route is the reference's ``large_phases``
    (main #480): 2^50 turns on (|u| + |v|) + |w| (the ORDER step "range"
    pins the sums), so that every sample the GPU computes is one whose phases
    the reference reduces with ``round_to_integer``
    (``block_cos_sin<false>``), as the GPU's G1 and G2 do below 2^51 turns."""
    if not REFERENCE_SOURCE.is_file():
        pytest.skip(f"no reference source at {REFERENCE_SOURCE}")
    code = _code(REFERENCE_SOURCE.read_text(encoding="utf-8"))
    assert code.count("constexpr double kTwoTo50 = 1125899906842624.0;") == 1
    assert gpu._RANGE == 1125899906842624.0 == 2.0**50


# ---------------------------------------------------------------------------------------------- 13. PTX audit
#: The EMU masks that the "auto" variant can choose (and test 38 forces).
AUTO_MASKS = (0, 3, 15)
#: The cos/sin variants of tests 11 and 36 (the test kernel's instances).
COS_SIN_VARIANTS = ("g1", "g2")
EMU_COS_SIN_VARIANTS = (
    "g1,emu15",
    "g2,emu1",
    "g2,emu2",
    "g2,emu3",
    "g2,emu4",
    "g2,emu8",
    "g2,emu15",
)


def _cos_sin_name(variant):
    var, _, emu = variant.partition(",emu")
    return f"dft_cos_sin_turns<{var[1]}, {emu or 0}>"


def _audited():
    """Every instance of the direct kernel that the "auto" variant can choose
    (1-4 chains, real or complex, G1 or G2, W0 or not, the masks 0, 3 and 15)
    and the test kernels of tests 11 and 36."""
    names = [
        gpu._names(nc, cplx, var, w0, emu)[0]
        for nc in (1, 2, 3, 4)
        for cplx in (False, True)
        for var in (1, 2)
        for w0 in (False, True)
        for emu in AUTO_MASKS
    ]
    turns = [_cos_sin_name(v) for v in COS_SIN_VARIANTS + EMU_COS_SIN_VARIANTS]
    return (*names, *turns)


#: The products of each EMU class (test 37 counts them in the source), and
#: its squares (z z, x x), whose two middle products the back end may merge
#: (compute_100 and 120 do in G1).
EMU_CLASS_PRODUCTS = {1: 5, 2: 5, 4: 4, 8: 2}
EMU_CLASS_SQUARES = {1: 0, 2: 0, 4: 1, 8: 1}
#: An integer product in PTX (dmul_emu forms each product from four).
INTEGER_PRODUCT = re.compile(r"\b(?:mul|mad)\.(?:lo|hi|wide)\.[su](?:32|64)\b")
MANGLED = {
    "turns": re.compile(r"_Z17dft_cos_sin_turnsILi(\d+)ELi(\d+)EE"),
    "direct": re.compile(r"_Z10dft_directILi(\d)ELb([01])ELi(\d)ELb([01])ELi(\d+)EE"),
}


def _integer_products(ptx):
    """The integer products of each kernel entry of ``ptx``, by its template
    arguments: ``{"turns": {(VAR, EMU): n}, "direct": {(NC, CPLX, VAR, W0,
    EMU): n}}``."""
    found = {kind: {} for kind in MANGLED}
    for piece in re.split(r"\.entry\s+", ptx)[1:]:
        name = piece.split("(", 1)[0].strip()
        for kind, pattern in MANGLED.items():
            if match := pattern.match(name):
                key = tuple(int(g) for g in match.groups())
                found[kind][key] = len(INTEGER_PRODUCT.findall(piece))
    return found


@pytest.mark.parametrize("arch", ptx_audit.ARCHS)
def test_the_kernels_pass_the_ptx_audit(arch):
    assert len(set(_audited())) == 96 + 9
    ptx = ptx_audit.module_ptx("dft_direct", _audited(), arch, ptx_audit.DFT_PRELUDES)
    ops = {".".join(op) for op in ptx_audit.float_ops(ptx)}
    assert {"add.rn.f64", "sub.rn.f64", "mul.rn.f64"} <= ops
    assert not any(op.endswith((".f32", ".f16")) for op in ops), ops
    assert ptx_audit.violations(ptx, cvt=()) == []
    # the masks: each product of the mask's classes on the integer pipe (four
    # integer products each, three for a square whose middle ones merge), and
    # no other
    products = _integer_products(ptx)
    turns, direct = products["turns"], products["direct"]
    assert len(turns) == 9 and len(direct) == 96
    for (var, emu), count in turns.items():
        emulated = sum(n for k, n in EMU_CLASS_PRODUCTS.items() if emu & k)
        squares = sum(n for k, n in EMU_CLASS_SQUARES.items() if emu & k)
        more = count - turns[var, 0]
        assert 4 * emulated - squares <= more <= 4 * emulated, (var, emu, more)
    for (*kind, emu), count in direct.items():
        assert (count > direct[(*kind, 0)]) == (emu != 0), (kind, emu)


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
    _small_runs(monkeypatch)


def _small_runs(monkeypatch):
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
    # 7 samples a block: the "auto" mask is 0
    assert {(v, w0, e) for _, _, v, w0, e in instances} == {(var, w == "w0", 0)}
    assert fields["planes"] == 4 and fields["chains"] == [chains] * 4
    assert fields["bands"] == 40 and fields["variant"] == f"{variant},emu0"
    if w == "w":
        _check_same(fc._outcome(fastdft.dft_predict, make), want)
    else:  # with the fast extension: path S on gpu_s (L4b), dft=fast's bytes (C1)
        instances.clear()
        path, fields, got = _ran(function, make, reports)
        assert (path, fields["planes"], instances) == (gpu.GPU_S, 4, [])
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
        assert {v for _, _, v, _, _ in instances} == {int(variant[1])}
    if kinds is not None:
        assert {(cplx, w0) for _, cplx, _, w0, _ in instances} == {kinds}


# ---------------------------------------------------------------------------------------------- 16. C1
@pytest.mark.parametrize("threads", (1, 3, 0, -1))
@pytest.mark.parametrize("name", fc.DECIDE_CASES)
def test_c1_on_every_decide_case(device, reports, name, threads):
    make, path = fc.DECIDE_CASES[name]
    if name != "declined-threads_not_an_int":  # its threads are the case
        make = _with_threads(make, threads)
    route, fields, got = _ran(_on_device(), make, reports)
    expected = _expected(name, path)
    if expected == ON_GPU and path == "S":
        expected = gpu.GPU_S
    assert (route if expected in (ON_GPU, gpu.GPU_S) else (route, fields)) == expected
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


def spy(nc, cplx, var, w0, emu):
    instances.append([nc, bool(cplx), var, bool(w0), emu])
    return names(nc, cplx, var, w0, emu)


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


def _sparse(build, seed=5):
    """``build``'s call with 95 % of its image's pixels zeroed (in every plane
    and polarization): engine R by L3b's rule, the GPU's path also in a
    process without this file's fixture ``engine_r``."""

    def made():
        call = build()
        keep = np.random.default_rng(seed).uniform(size=call["model"].shape[3:]) < 0.05
        call["model"] = np.ascontiguousarray(call["model"] * keep)
        return call

    return made


def test_host_pack_is_independent_of_numpys_simd(device, run_python, tmp_path, reports):
    from numpy._core._multiarray_umath import __cpu_dispatch__, __cpu_features__

    features = [f for f in __cpu_dispatch__ if __cpu_features__.get(f)]
    assert features  # this CPU has dispatched features to disable
    cases = {
        "w": fc._given(_sparse(fc.B_CASES["dtype_complex64_complex64"])),
        "w0": fc._given(fc._with_vis(fc._d_b2_call)),
    }
    assert set(EXT.decide(*cases["w"]()[0])[1]) - {None} == {
        "R"
    }  # the child's GPU path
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
    assert {w0 for _, _, _, w0, _ in result["instances"]} == {False, True}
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
    assert [w0 for _, _, _, w0, _ in result["instances"]][0] is False
    assert {w0 for _, _, _, w0, _ in result["instances"]} == {False, True}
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
    "device_bytes",
    "cpu_rows",
    "cpu_share",
    "cpu_s",
    "cpu_path",
    "share_refused",
    "cpu_share_declined",
    "share_reason",
}


def test_trace_of_a_gpu_call(device, tmp_path):
    make = fc.DECIDE_CASES["B-planes_and_maps"][0]
    args, kwargs = make()
    call = gpu._bind(args, kwargs)[0]
    plan = gpu._plan(call)
    if gpu._capability(device) in getattr(gpu, "_RATED_FP64", ()):
        units = gpu._unit(call, plan)[0]
        rates = gpu._rates(device, plan)
        chains = gpu._domain(call, plan)[1]
        terms = gpu._footprint(call, plan, chains, ((0, call.l.size),))[2]
        reason = gpu._split("auto", units, terms, rates)[1]
        assert reason is not None  # too small to share
    else:
        reason = "unrated"
    _switch._call_traced(
        str(tmp_path), "dft", "dft_predict", "gpu", _on_device(), args, kwargs
    )
    (trace,) = tmp_path.glob("kernels-*.jsonl")
    (line,) = trace.read_text().splitlines()
    record = json.loads(line)
    assert (record["kernel"], record["impl"], record["path"]) == ("dft", "gpu", "gpu")
    assert record["error"] is None and GPU_FIELDS <= set(record)
    assert "reason" not in record and record["device_bytes"] > 0
    assert (record["cpu_rows"], record["cpu_share"], record["cpu_s"]) == (0, 0.0, 0.0)
    assert record["cpu_path"] is None and record["share_refused"] is None
    assert record["cpu_share_declined"] is False and record["share_reason"] == reason
    assert gpu._VARIANT.fullmatch(record["variant"])  # "g<v>,emu<m>"
    assert "," in record["variant"]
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

    _patch_device(monkeypatch, device, "module", spy)
    writes = []
    write = gpu._write

    def recorded(vis, *args):
        writes.append(vis)
        return write(vis, *args)

    monkeypatch.setattr(gpu, "_write", recorded)
    gpu.prewarm_call()
    # G1 and G2, and where the "auto" rule can choose them the masks 3 and 15
    variants = [(1, 0), (2, 0)]
    if gpu._capability(device) not in gpu._FULL_RATE_FP64:
        variants += [(2, 3), (2, 15)]
    capability, sm_count = gpu._capability(device), device.sm_count
    chosen = {gpu._auto_variant(capability, sm_count, n << 5) for n in range(1 << 15)}
    assert chosen == set(variants)
    expected = [
        gpu._names(nc, cplx, var, False, emu)[0]
        for var, emu in variants
        for nc, cplx in ((1, False), (2, True))
    ]
    assert list(dict.fromkeys(asked)) == expected
    assert [(k, p, f["chains"]) for k, p, f in reports] == [
        ("dft", "gpu", [1, 1]),
        ("dft", "gpu", [2, 2]),
    ] * len(variants)
    assert [f["variant"] for *_, f in reports] == [
        f"g{var},emu{emu}" for var, emu in variants for _ in range(2)
    ]
    compiled = {e for key in device._modules if key[0] == "dft_direct" for e in key[1]}
    assert set(expected) <= compiled <= set(_audited())
    # within the prewarm's gpu_memory_limit: a call that does not fit fails the prewarm
    with pytest.raises(RuntimeError) as raised:
        gpu.prewarm_call(limit=("bytes", 4096))
    assert str(raised.value) == (
        "dft=gpu: the prewarm's call at 'g1,emu0' did not run on the GPU (fit)"
    )
    # its writes: two planes into each of its vis_data (two a variant), all of them
    targets = list({id(w.base): w.base for w in writes}.values())
    assert len(writes) == 4 * len(variants) and len(targets) == 2 * len(variants)
    for target in targets:
        assert target.shape == (2, 64, 1, 2) and target.dtype == np.complex128
        assert np.all(target != 0) and np.isfinite(target).all()


# ---------------------------------------------------------------------------------------------- 24. forced shares
def _two_model_times():
    """``planes_and_maps`` with its two times on two model times."""
    call = fc.B_CASES["planes_and_maps"]()
    if np.unique(call["time_map"]).size < 2:
        call["time_map"] = np.array([0, 1], np.int64)
    return call


def _non_injective_map():
    """Five times on two model times, ``time_map`` [1, 0, 1, 1, 0]."""
    call = fc._b_call(
        zlib.crc32(b"non_injective_map"),
        m_time=2,
        n_time=5,
        n_baseline=12,
        n_chan=2,
        relation="none",
    )
    call["time_map"] = np.array([1, 0, 1, 1, 0], np.int64)
    return call


def _nan_outputs_and_skipped_rows():
    return fc._b_call(
        zlib.crc32(b"nan_outputs_and_skipped_rows"),
        nan_out=True,
        nan_rows=True,
        n_chan=2,
    )


#: name: (builder, the share's unit)
SHARE_CASES = {
    "many_rows_96x2ch": (fc.B_CASES["many_rows_96x2ch"], "rows"),
    "planes_and_maps": (_two_model_times, "times"),
    "non_injective_map": (_non_injective_map, "times"),
    "nan_outputs_and_skipped_rows": (_nan_outputs_and_skipped_rows, "rows"),
}
FORCED_SHARES = (0, 0.3, 1, "off")


def _share_plan(make):
    """``(call, plan, chains, unit)`` of a call that the GPU takes."""
    args, kwargs = make()
    call, reason = gpu._bind(args, kwargs)
    assert reason is None
    plan = gpu._plan(call)
    reason, chains = gpu._domain(call, plan)
    assert reason is None
    return call, plan, chains, gpu._unit(call, plan)


@pytest.mark.parametrize("cpu_isa", CPU_ISAS)
@pytest.mark.parametrize("threads", (1, 6, 0))
@pytest.mark.parametrize("share", FORCED_SHARES, ids=str)
@pytest.mark.parametrize("name", SHARE_CASES)
def test_a_forced_share_is_the_unshared_call(
    device, reports, name, share, threads, cpu_isa
):
    build, kind = SHARE_CASES[name]
    make = fc._given(build, threads=threads)
    call, plan, _, (units, rows, _) = _share_plan(make)
    assert (rows == 1) == (kind == "rows")
    want = fc._outcome(reference, make)
    _check_same(fc._outcome(fastdft.dft_predict, make), want)
    path, _, unshared = _ran(_on_device(_share="off", _cpu_isa=cpu_isa), make, reports)
    assert path == "gpu"
    _check_same(unshared, want)
    path, fields, got = _ran(_on_device(_share=share, _cpu_isa=cpu_isa), make, reports)
    assert path == "gpu"
    _check_same(got, unshared)
    n = plan.used.size
    g = units if share == "off" else round(share * units)
    cpu_rows = n - g * rows
    assert (fields["cpu_rows"], fields["cpu_share"]) == (cpu_rows, cpu_rows / n)
    assert fields["share_refused"] is None and fields["cpu_share_declined"] is False
    assert fields["share_reason"] is None  # a forced share, or "off"
    if cpu_rows:
        assert fields["cpu_path"] == "B" and fields["cpu_s"] > 0.0
    else:
        assert fields["cpu_path"] is None and fields["cpu_s"] == 0.0
    if share == 0:  # the CPU computed every row
        assert fields["planes"] == 0 and fields["launches"] == 0


# ---------------------------------------------------------------------------------------------- 25. refused shares
def _second_half_w0():
    """A call of one model time whose second time (the second half of its
    rows) has w = 0 in every row."""
    call = fc._b_call(zlib.crc32(b"second_half_w0"), n_time=2, n_baseline=24)
    call["uvw"][1, :, 2] = 0.0
    return call


def _fast_spied(decide):
    """The fast extension with ``decide``, and the vis_data of each call of
    its ``dft_predict`` (which it then runs)."""
    calls = []

    def predict(*args, **kwargs):
        calls.append(kwargs.get("vis_data", args[1] if len(args) > 1 else None))
        return ext.dft_predict(*args, **kwargs)

    fast = types.SimpleNamespace(
        DECLINED=ext.DECLINED, ISA=ext.ISA, dft_predict=predict, decide=decide
    )
    return fast, calls


def _share_decide(change):
    """``decide``, with ``change(path, engines)`` applied for the share's calls
    (by keyword only; the call's own is by position)."""

    def decide(*args, **kwargs):
        decision = ext.decide(*args, **kwargs)
        return decision if args else change(*decision)

    return decide


REFUSED = {  # name: (decide, the share's refusal)
    "w0_rows_take_s": (lambda *args, **kwargs: ext.decide(*args, **kwargs), "S"),
    "engine_o": (
        _share_decide(lambda path, engines: (path, tuple(e and "O" for e in engines))),
        "O",
    ),
    "declined": (_share_decide(lambda path, engines: (ext.DECLINED, ())), "declined"),
}


@pytest.mark.parametrize("name", REFUSED)
def test_a_share_that_decide_routes_otherwise_never_runs_on_the_cpu(
    device, reports, monkeypatch, name
):
    decide, refused = REFUSED[name]
    build = (
        _second_half_w0 if name == "w0_rows_take_s" else fc.B_CASES["many_rows_96x2ch"]
    )
    make = fc._given(build)
    call, plan, _, unit = _share_plan(make)
    assert unit[1] == 1 and ext.decide(*make()[0])[0] == "B"
    if name == "w0_rows_take_s":
        assert ext.decide(**gpu._share_arguments(call, unit, unit[0] // 2))[0] == "S"
    fast, calls = _fast_spied(decide)
    monkeypatch.setattr(gpu, "_fast_ext", lambda: fast)
    path, fields, got = _ran(_on_device(_share=0.5), make, reports)
    assert path == "gpu" and calls == []
    assert (fields["cpu_rows"], fields["share_refused"]) == (0, refused)
    assert fields["cpu_path"] is None and fields["cpu_s"] == 0.0
    assert fields["share_reason"] is None
    _check_same(got, fc._outcome(reference, make))


# ---------------------------------------------------------------------------------------------- 26. the "auto" rule
def _cpu_fraction(rates):
    """The CPU's fraction R_cpu / (R_cpu + R_gpu) of ``(R_gpu, R_cpu)``."""
    return rates[1] / (rates[1] + rates[0])


def _nudged(rates, side, predicate):
    """``rates`` with the rate of ``side`` (0 the GPU's, 1 the CPU's) moved up
    by ulps until ``predicate`` holds for the CPU's fraction."""
    rates = list(rates)
    for _ in range(64):
        rates[side] = float(np.nextafter(rates[side], np.inf))
        if predicate(_cpu_fraction(rates)):
            return tuple(rates)
    raise AssertionError("no such rates")


@pytest.mark.parametrize("units", (39, 40, 41))
def test_auto_share_rule(units):
    """Parts of about 100 s; the CPU's units are f units rounded."""
    low, high = (9.0, 1.0), (1.0, 9.0)
    assert _cpu_fraction(low) == 0.1 and _cpu_fraction(high) == 0.9
    for rates in (low, high, (1.0, 1.0), (3.0, 1.0), (1.0, 4.0)):
        f = _cpu_fraction(rates)
        g = gpu._gpu_units("auto", units, 1e4, rates)
        assert g == round((1.0 - f) * units) and 0 < g < units
        assert abs((units - g) - f * units) <= 0.5
    below = _nudged(low, 0, lambda f: f < 0.1)
    above = _nudged(high, 1, lambda f: f > 0.9)
    assert gpu._gpu_units("auto", units, 1e4, below) == units
    assert gpu._gpu_units("auto", units, 1e4, above) == units


def test_auto_share_rule_needs_parts_of_a_fifth_of_a_second():
    # 16 units at equal rates: 8 and 8, each part terms / 2 seconds
    assert gpu._gpu_units("auto", 16, 0.4, (1.0, 1.0)) == 8
    assert gpu._gpu_units("auto", 16, float(np.nextafter(0.4, 0.0)), (1.0, 1.0)) == 16
    # 5 units: 2.5 to 2 on the GPU (ties to even), its part 2 terms / 5 the shorter
    assert gpu._gpu_units("auto", 5, 0.5, (1.0, 1.0)) == 2
    assert gpu._gpu_units("auto", 5, float(np.nextafter(0.5, 0.0)), (1.0, 1.0)) == 5
    # at least one unit on each side: 0.9 of 2 units is 2, 0.1 of them 0
    assert gpu._gpu_units("auto", 2, 1e9, (9.0, 1.0)) == 2
    assert gpu._gpu_units("auto", 2, 1e9, (1.0, 9.0)) == 2
    assert gpu._gpu_units("auto", 1, 1e9, (1.0, 1.0)) == 1  # one unit: never shared


@pytest.mark.parametrize(
    "share, units, g",
    [
        ("off", 13, 13),
        (0.0, 13, 0),
        (0.3, 13, 4),
        (0.5, 13, 6),  # 6.5: ties to even
        (0.5, 5, 2),
        (0.25, 2, 0),
        (1.0, 13, 13),
        (0.3, 96, 29),
        (0.3, 2, 1),
        (0.3, 5, 2),  # 1.5: ties to even
    ],
)
def test_a_forced_share_is_its_rounded_units(share, units, g):
    """The GPU's fraction (or ``"off"``) whatever the rates and the terms."""
    for terms, rates in ((1e-9, (1.0, 1.0)), (1e9, (1.0, 0.0))):
        assert gpu._gpu_units(share, units, terms, rates) == g


def test_auto_share_rule_takes_the_calibrated_rates():
    assert gpu._gpu_units("auto", 16, 1e6, (1.0, 1.0)) == 8
    assert gpu._gpu_units("auto", 16, 1e6, (1.0, 1.0), (1.0, 3.0)) == 4  # f = 3/4
    assert gpu._gpu_units("auto", 16, 1e6, (1.0, 1.0), (3.0, 1.0)) == 12  # f = 1/4
    assert gpu._gpu_units("auto", 16, 1e6, (1.0, 1.0), (1.0, 0.0)) == 16
    assert gpu._gpu_units("auto", 16, 1e6, (math.nan, 1.0)) == 16
    assert gpu._gpu_units("auto", 16, 1e6, (1.0, math.inf)) == 16
    # a part's measured rate over its estimate: its terms over its wall, from
    # a wall of 0.2 s on
    short = float(np.nextafter(0.2, 0.0))
    assert gpu._measured(10.0, 0.5, 2.0) == 10.0
    assert gpu._measured(10.0, 0.2, 2.0) == 25.0
    assert gpu._measured(10.0, short, 2.0) is None
    assert gpu._measured(0, 0.5, 2.0) is None
    assert gpu._measured(10.0, math.nan, 2.0) is None
    assert gpu._measured(10.0, 0.5, 0.0) is None


def test_the_reasons_of_the_auto_rule():
    """``_split``: the GPU's units and why "auto" gave it every unit."""
    assert gpu._split("auto", 16, 1e6, (1.0, 1.0)) == (8, None)
    assert gpu._split("auto", 16, 1e6, (9.0, 1.0)) == (14, None)  # f = 0.1
    assert gpu._split("auto", 16, 1e6, (1.0, 0.0)) == (16, "fraction")
    assert gpu._split("auto", 16, 1e6, (20.0, 1.0)) == (16, "fraction")
    assert gpu._split("auto", 16, 1e6, (1.0, 20.0)) == (16, "fraction")
    assert gpu._split("auto", 2, 1e9, (9.0, 1.0)) == (2, "units")  # 0.9 of 2 is 2
    assert gpu._split("auto", 16, 0.39, (1.0, 1.0)) == (16, "short")
    for share, units in (("off", 13), (0.3, 4), (0.0, 0), (1.0, 13)):
        assert gpu._split(share, 13, 1e9, (1.0, 1.0)) == (units, None)
    for args in ((16, 1e6, (1.0, 1.0)), (16, 0.39, (1.0, 1.0)), (2, 1e9, (9.0, 1.0))):
        assert gpu._gpu_units("auto", *args) == gpu._split("auto", *args)[0]


def test_a_calibration_factor_moves_by_at_most_a_step():
    """One wall moves a factor by at most _FACTOR_STEP (2) from its current
    value, 1 (the estimate's) before the first; but the first GPU rate of a
    kind measured on a device of an unrated FP64 class sets its factor."""
    assert gpu._FACTOR_STEP == 2.0
    assert gpu._stepped(None, 6.0) == 2.0 and gpu._stepped(None, 1 / 6) == 0.5
    assert gpu._stepped(None, 1.5) == 1.5 and gpu._stepped(None, 6.0, True) == 6.0
    assert gpu._stepped(2.0, 6.0) == 4.0 and gpu._stepped(2.0, 0.1) == 1.0
    assert gpu._stepped(2.0, 3.0) == 3.0 and gpu._stepped(2.0, 6.0, True) == 4.0
    calibration = gpu._Calibration()
    kind = (2, False)
    assert calibration.get(kind) == (1.0, 1.0) and not calibration.measured(kind)
    calibration.measure(kind, None, 1 / 6, rated=True)
    assert calibration.get(kind) == (1.0, 0.5) and not calibration.measured(kind)
    calibration.measure(kind, 6.0, None, rated=True)
    assert calibration.get(kind) == (2.0, 0.5) and calibration.measured(kind)
    unrated = gpu._Calibration()
    unrated.measure(kind, 6.0, 1 / 6, rated=False)
    assert unrated.get(kind) == (6.0, 0.5)
    unrated.measure(kind, 30.0, None, rated=False)
    assert unrated.get(kind) == (12.0, 0.5)


def test_the_rates_are_the_estimates(monkeypatch):
    for n, rate in gpu._GPU_RATE:
        assert gpu._gpu_rate(n) == pytest.approx(rate, rel=1e-12)
    assert gpu._gpu_rate(1) == 1.45e9 and gpu._gpu_rate(10**6) == 6.19e9
    middle = gpu._gpu_rate(math.sqrt(1024 * 2624))
    assert middle == pytest.approx((1.45e9 + 3.72e9) / 2, rel=1e-12)
    # the integer pipe's (GD4 §5, w != 0): from 6 warps per multiprocessor
    assert gpu._GPU_RATE_EMU == ((20992, 8.18e9), (70140, 7.83e9))
    assert gpu._gpu_rate(1, True) == 8.18e9 and gpu._gpu_rate(10**6, True) == 7.83e9
    # the tables are the RTX 3090's (82 multiprocessors), read at the call's
    # warps per multiprocessor: n samples on 41 multiprocessors as 2 n on 82
    plan = types.SimpleNamespace(total=6000, planes=(0, 1), threads=3)
    device = types.SimpleNamespace(sm_count=41)
    for capability in ("86", "80"):
        monkeypatch.setattr(gpu, "_capability", lambda device, c=capability: c)
        r_gpu, r_cpu = gpu._rates(device, plan)  # 2.3 warps per multiprocessor
        assert r_gpu == gpu._gpu_rate(3000 * 82 / 41) * 41 / 82
        assert r_cpu == gpu._CPU_RATE_R * min(3, os.cpu_count(), gpu._physical_cores())
    warp = 32 * 41
    for per_plane, emu in ((6 * warp - 1, False), (6 * warp, True), (2**20, True)):
        plan = types.SimpleNamespace(total=2 * per_plane, planes=(0, 1), threads=3)
        at = per_plane * 82 / 41
        monkeypatch.setattr(gpu, "_capability", lambda device: "86")
        assert gpu._rates(device, plan)[0] == gpu._gpu_rate(at, emu) * 41 / 82
        monkeypatch.setattr(gpu, "_capability", lambda device: "80")  # full rate
        assert gpu._rates(device, plan)[0] == gpu._gpu_rate(at) * 41 / 82
    # on 82 multiprocessors the table is read at the samples themselves
    device = types.SimpleNamespace(sm_count=82)
    plan = types.SimpleNamespace(total=6000, planes=(0, 1), threads=3)
    monkeypatch.setattr(gpu, "_capability", lambda device: "86")
    assert gpu._rates(device, plan)[0] == gpu._gpu_rate(3000)
    # only the RTX 3090's FP64 class (compute capability 8.6) has measured rates
    assert getattr(gpu, "_RATED_FP64", None) == frozenset({"86"})


# ---------------------------------------------------------------------------------------------- 27. calibration
class _Walls:
    """A clock for the shares' walls: the calls of the test's thread (the
    GPU's part) alternate between 0 and ``gpu_s``, those of another thread
    (the CPU's share) between 0 and ``cpu_s``."""

    def __init__(self, gpu_s, cpu_s):
        self.host = threading.current_thread()
        self.walls = {True: gpu_s, False: cpu_s}
        self.calls = {True: 0, False: 0}
        self.lock = threading.Lock()

    def __call__(self):
        host = threading.current_thread() is self.host
        with self.lock:
            k = self.calls[host]
            self.calls[host] += 1
        return self.walls[host] * (k % 2)


def _rated(monkeypatch, device, rated=True):
    """This device's FP64 class rated (its rates taken as measured) or not.
    Set even where the module has no such constant, so that a test of the
    rule fails on the rule, not on the patch."""
    classes = frozenset({gpu._capability(device)}) if rated else frozenset()
    monkeypatch.setattr(gpu, "_RATED_FP64", classes, raising=False)


def _warm(make):
    """One unshared call of ``make``, so that its kernels are loaded (a call
    that loads one measures no GPU rate) and its real wall, far below 0.2 s,
    measures none either."""
    fc._outcome(_on_device(_share="off"), make)


def test_auto_share_rule_calibrates_from_a_shared_calls_walls(
    device, reports, monkeypatch, calibration
):
    """The rates (1e5, 1e5) terms/s: "auto" shares 48 of 96 rows (parts of
    0.46 s); the walls 0.4608 s (GPU) and 0.9216 s (CPU) measure the factors
    1 and 1/2, under which the next call's split is 64 GPU rows to 32."""
    make = fc._given(fc.B_CASES["many_rows_96x2ch"])
    call, plan, chains, (units, _, _) = _share_plan(make)
    pixels = call.l.size * call.m.size
    rates = (1.0e5, 1.0e5)
    monkeypatch.setattr(gpu, "_rates", lambda device, plan: rates)
    _rated(monkeypatch, device)
    _warm(make)
    walls = _Walls(gpu_s=0.4608, cpu_s=0.9216)
    monkeypatch.setattr(gpu, "_clock", walls)
    want = fc._outcome(reference, make)
    path, fields, got = _ran(_on_device(), make, reports)
    assert path == "gpu" and fields["cpu_rows"] == 48 and fields["cpu_s"] == 0.9216
    _check_same(got, want)
    half = plan.total // 2 * pixels
    measured = (half / 0.4608 / rates[0], half / 0.9216 / rates[1])
    assert measured == (pytest.approx(1.0), pytest.approx(0.5))
    factors = calibration.get(gpu._key(gpu._kind(chains), plan.threads))
    assert factors == (pytest.approx(1.0), pytest.approx(0.5))
    g = gpu._gpu_units("auto", units, plan.terms, rates, factors)
    assert g == 64
    path, fields, got = _ran(_on_device(), make, reports)
    assert path == "gpu" and fields["cpu_rows"] == units - g
    _check_same(got, want)
    assert walls.calls == {True: 4, False: 4}


def test_the_calibration_learns_from_every_gpu_call_and_is_bounded(
    device, reports, monkeypatch, calibration
):
    """Rates (5e4, 5e4) terms/s, walls 0.4608 s (GPU) and 5.5296 s (CPU). An
    unshared call (``_share="off"``) measures the GPU factor 4, kept as 2 (one
    wall moves a factor by at most 2). A shared call (``_share=0.5``)
    measures the GPU factor 2 and the CPU factor 1/6 (a CPU share slowed six
    times, say by another task's threads), kept as 1/2. The next "auto"
    call still shares (f_cpu = 0.2: 19 of 96 rows); unbounded, the CPU factor
    1/6 would give f_cpu = 0.077, below 0.1, and no later call would share or
    measure it again."""
    make = fc._given(fc.B_CASES["many_rows_96x2ch"])
    call, plan, chains, (units, _, _) = _share_plan(make)
    kind = gpu._key(gpu._kind(chains), plan.threads)
    rates = (5.0e4, 5.0e4)
    monkeypatch.setattr(gpu, "_rates", lambda device, plan: rates)
    _rated(monkeypatch, device)
    _warm(make)
    monkeypatch.setattr(gpu, "_clock", _Walls(gpu_s=0.4608, cpu_s=5.5296))
    want = fc._outcome(reference, make)
    path, fields, got = _ran(_on_device(_share="off"), make, reports)
    assert path == "gpu" and fields["cpu_rows"] == 0
    assert plan.terms / 0.4608 / rates[0] == pytest.approx(4.0)
    assert calibration.get(kind) == (2.0, 1.0)
    path, fields, got = _ran(_on_device(_share=0.5), make, reports)
    assert path == "gpu" and fields["cpu_rows"] == 48
    measured = (plan.terms / 2 / 0.4608 / rates[0], plan.terms / 2 / 5.5296 / rates[1])
    assert measured == (pytest.approx(2.0), pytest.approx(1 / 6))
    assert calibration.get(kind) == (pytest.approx(2.0), 0.5)
    assert gpu._gpu_units("auto", units, plan.terms, rates, (2.0, 1 / 6)) == units
    path, fields, got = _ran(_on_device(), make, reports)
    assert path == "gpu" and fields["cpu_rows"] == 19 and fields["share_reason"] is None
    _check_same(got, want)


def test_auto_share_on_an_unrated_device_waits_for_a_measured_rate(
    device, reports, monkeypatch, calibration
):
    """On a device of an FP64 class whose rates were not measured, "auto"
    gives the GPU every row (``share_reason`` ``"unrated"``) until a GPU call
    of the kind has measured the GPU's rate there; that first measure (the
    factor 4, wall 0.4608 s at the rates (5e4, 5e4)) is taken as it is, and
    the next call shares by it (f_cpu = 0.2: 19 of 96 rows). A forced share
    runs on any device."""
    make = fc._given(fc.B_CASES["many_rows_96x2ch"])
    call, plan, chains, (units, _, _) = _share_plan(make)
    kind = gpu._key(gpu._kind(chains), plan.threads)
    rates = (5.0e4, 5.0e4)
    monkeypatch.setattr(gpu, "_rates", lambda device, plan: rates)
    _rated(monkeypatch, device, rated=False)
    _warm(make)
    monkeypatch.setattr(gpu, "_clock", _Walls(gpu_s=0.4608, cpu_s=0.9216))
    want = fc._outcome(reference, make)
    path, fields, got = _ran(_on_device(), make, reports)
    assert path == "gpu" and fields["cpu_rows"] == 0
    assert fields["share_reason"] == "unrated"
    _check_same(got, want)
    assert calibration.get(kind) == (pytest.approx(4.0), 1.0)
    assert calibration.measured(kind)
    path, fields, got = _ran(_on_device(), make, reports)
    assert path == "gpu" and fields["cpu_rows"] == 19 and fields["share_reason"] is None
    _check_same(got, want)
    fresh = gpu._Calibration()
    monkeypatch.setattr(gpu, "_calibration", fresh)
    path, fields, got = _ran(_on_device(_share=0.5), make, reports)
    assert fields["cpu_rows"] == 48 and fields["share_reason"] is None
    _check_same(got, want)


def _half_empty():
    """``many_rows_96x2ch`` (96 rows, 2 channels, one model plane of 24 x 20
    pixels) with about half its pixels zero in every polarization."""
    return fc._b_call(
        zlib.crc32(b"half_empty"), n_time=2, n_baseline=48, n_chan=2, sparsity=0.5
    )


def test_the_auto_share_counts_the_kept_pixels(
    device, reports, monkeypatch, calibration
):
    """The rates are in kept terms (a sample x a kept pixel: J's and L3's
    measures), so the "auto" rule's seconds and the calibration count the
    kept pixels' terms, not samples x n_l n_m: at the rates (2e5, 2e5) the
    half-empty call's parts take 0.12 s (no share, ``"short"``), where
    samples x n_l n_m would give 0.23 s; an unshared call whose wall is its
    kept terms over 1.5e5 measures the GPU factor 1.5 at the rate 1e5 (from
    samples x n_l n_m, 3.0, which the step bound would cut to 2)."""
    make = fc._given(_half_empty)
    call, plan, chains, (units, _, _) = _share_plan(make)
    kind = gpu._key(gpu._kind(chains), plan.threads)
    kept = int(np.count_nonzero(call.model[0, 0, 0]))
    terms = plan.total * kept
    assert 0.3 < kept / (call.l.size * call.m.size) < 0.7
    assert gpu._footprint(call, plan, chains, ((0, call.l.size),))[2] == terms
    _rated(monkeypatch, device)
    _warm(make)
    want = fc._outcome(reference, make)
    monkeypatch.setattr(gpu, "_rates", lambda device, plan: (2e5, 2e5))
    assert gpu._split("auto", units, plan.terms, (2e5, 2e5)) == (48, None)
    path, fields, got = _ran(_on_device(), make, reports)
    assert (
        path == "gpu" and fields["cpu_rows"] == 0 and fields["share_reason"] == "short"
    )
    _check_same(got, want)
    monkeypatch.setattr(gpu, "_rates", lambda device, plan: (1e5, 1e5))
    monkeypatch.setattr(gpu, "_clock", _Walls(gpu_s=terms / 1.5e5, cpu_s=1.0))
    path, fields, got = _ran(_on_device(_share="off"), make, reports)
    assert path == "gpu" and fields["pixels"] == kept
    assert calibration.get(kind) == (pytest.approx(1.5), 1.0)
    _check_same(got, want)


# ---------------------------------------------------------------------------------------------- 28. a share that fails
def _vis_rows(vis):
    """vis_data's words by flat row (n_time n_baseline, n_chan, n_pol)."""
    return fc._words(vis).reshape(vis.shape[0] * vis.shape[1], -1)


@pytest.mark.parametrize("outcome", ("declined", "raises"))
def test_a_cpu_share_that_declines_is_computed_by_the_gpu(
    device, reports, monkeypatch, outcome
):
    make = fc._given(fc.B_CASES["many_rows_96x2ch"])
    shares = []

    def predict(*args, **kwargs):  # the share's: nothing written
        shares.append(kwargs["vis_data"].shape)
        if outcome == "raises":
            raise ValueError("a stub share")
        return ext.DECLINED

    fast = types.SimpleNamespace(
        DECLINED=ext.DECLINED, ISA=ext.ISA, dft_predict=predict, decide=ext.decide
    )
    monkeypatch.setattr(gpu, "_fast_ext", lambda: fast)
    want = make()[0]
    reference(*want)
    if outcome == "declined":
        path, fields, got = _ran(_on_device(_share=0.5), make, reports)
        assert path == "gpu" and shares == [(1, 48, 2, 2)]
        assert fields["cpu_share_declined"] is True and fields["cpu_path"] == "declined"
        assert fields["cpu_rows"] == 48 and fields["planes"] == 1
        _check_same(got, fc._outcome(reference, make))
        return
    args, kwargs = make()
    initial = args[1].copy()
    reports.clear()
    with pytest.raises(RuntimeError) as e:
        _on_device(_share=0.5)(*args, **kwargs)
    assert str(e.value) == (
        "dft=gpu: the CPU share (rows 48 to 95) raised ValueError: a stub share"
    )
    assert isinstance(e.value.__cause__, ValueError) and shares == [(1, 48, 2, 2)]
    assert e.value.samples_written == 96
    assert e.value.__notes__ == [
        "dft=gpu: the GPU wrote 96 of the call's samples (its planes with samples in "
        "order, each in blocks of rows x channels), the later ones unchanged (but for "
        "the rows 48 to 95, which its CPU share, which raised, may have written in part)"
    ]
    got, ref, prior = _vis_rows(args[1]), _vis_rows(want[1]), _vis_rows(initial)
    np.testing.assert_array_equal(got[:48], ref[:48])
    np.testing.assert_array_equal(got[48:], prior[48:])
    ((_, path, fields),) = reports
    assert path == "gpu" and fields["cpu_path"] is None and fields["cpu_rows"] == 48


# ---------------------------------------------------------------------------------------------- 29. errors
def _three_planes():
    """Three planes with samples (one model time, three model channels, each
    of its own channel), 48 rows, initial values 0.25 - 0.5j."""
    call = fc._b_call(
        zlib.crc32(b"three_planes"),
        m_chan=3,
        n_chan=3,
        relation="none",
        vis_fill=0.25 - 0.5j,
    )
    call["frequency_map"] = np.arange(3, dtype=np.int64)
    return call


#: The note of a GPU failure after ``n`` samples, without a share.
WROTE = (
    "dft=gpu: the GPU wrote {} of the call's samples (its planes with samples in "
    "order, each in blocks of rows x channels), the later ones unchanged"
)


@pytest.mark.parametrize("share", ("off", 0.5), ids=str)
def test_an_injected_launch_failure(device, reports, share):
    args, kwargs = fc._given(_three_planes)()
    initial = args[1].copy()
    want = fc._given(_three_planes)()[0]
    reference(*want)
    used = device.pool.used_bytes()
    reports.clear()
    with pytest.raises(RuntimeError) as e:
        _on_device(_share=share, _fail_plane=2)(*args, **kwargs)
    assert type(e.value) is RuntimeError
    assert str(e.value) == "dft=gpu: injected launch failure at plane 2 (_fail_plane)"
    split = 48 if share == "off" else 24  # the GPU's rows [0, split)
    assert e.value.samples_written == split  # plane 1's, one channel a row
    note = WROTE.format(split)
    if share != "off":
        note += " (but for the rows 24 to 47, which its CPU share wrote)"
    assert e.value.__notes__ == [note]
    # the caller keeps the exception: no device memory with it
    assert device.pool.used_bytes() == used
    got, ref, prior = (
        x.reshape(48, 3, -1) for x in map(_vis_rows, (args[1], want[1], initial))
    )
    np.testing.assert_array_equal(got[:split, 0], ref[:split, 0])
    np.testing.assert_array_equal(got[:split, 1:], prior[:split, 1:])
    np.testing.assert_array_equal(got[split:], ref[split:])
    ((_, path, fields),) = reports
    assert path == "gpu" and fields["planes"] == 1 and fields["cpu_rows"] == 48 - split


@pytest.mark.parametrize("kind", ("cuda", "memory", "compile"))
def test_a_failure_on_the_device_is_a_runtime_error(device, reports, monkeypatch, kind):
    """A launch that raises CUDA's error or CuPy's out-of-memory error (a
    patched ``_launch``), or a kernel that does not compile (a patched
    ``Device.module``, which raises ``RuntimeError`` as the real one does)."""
    cp = device.cp
    causes = {
        "cuda": cp.cuda.runtime.CUDARuntimeError,
        "memory": cp.cuda.memory.OutOfMemoryError,
    }

    def fail(kernel, grid, block, args):
        if kind == "cuda":
            raise cp.cuda.runtime.CUDARuntimeError(719)  # cudaErrorLaunchFailure
        raise cp.cuda.memory.OutOfMemoryError(1 << 40, 1 << 30)

    def no_module(name, *args, **kwargs):
        raise RuntimeError(f"cannot compile or load cuda/{name}.cu: a stub")

    if kind == "compile":
        _patch_device(monkeypatch, device, "module", no_module)
    else:
        monkeypatch.setattr(gpu, "_launch", fail)
    args, kwargs = fc._given(_three_planes)()
    initial = args[1].copy()
    used = device.pool.used_bytes()
    with pytest.raises(RuntimeError) as e:
        _on_device(_share="off")(*args, **kwargs)
    assert type(e.value) is RuntimeError
    if kind == "compile":
        assert str(e.value) == "cannot compile or load cuda/dft_direct.cu: a stub"
    else:
        prefix = {"cuda": "CUDA error", "memory": "out of device memory"}[kind]
        assert str(e.value) == f"dft=gpu: {prefix}: {e.value.__cause__}"
        assert type(e.value.__cause__) is causes[kind]
    assert e.value.samples_written == 0
    assert e.value.__notes__ == ["dft=gpu: the call wrote nothing"]
    assert args[1].tobytes() == initial.tobytes()
    assert device.pool.used_bytes() == used


# ---------------------------------------------------------------------------------------------- 30. fork
#: A GPU call, a fork, the child's GPU call (its message, samples_written,
#: notes and whether it wrote nothing), the parent's next GPU call; the limit
#: is ``argv[1]``.
FORKED = r"""
import json
import os
import signal
import sys

import numpy as np

from astroviper._kernels.gpu import dft as gpu

function = gpu.bind("dft_predict", gpu_min_size=0, gpu_memory_limit=int(sys.argv[1]))
paths = []
gpu.report_path = lambda kernel, path, **fields: paths.append(path)


def call(seed):
    rng = np.random.default_rng(seed)
    n = 16
    l = np.array([(i - n // 2) * -2e-5 for i in range(n)])
    model = rng.uniform(-1e-3, 1e-3, (1, 1, 2, n, n))
    model *= rng.uniform(size=model.shape) < 0.05  # sparse: engine R, the GPU's (L3b)
    uvw = rng.uniform(-1e3, 1e3, (2, 9, 3))
    vis = np.full((2, 9, 1, 2), 0.25 - 0.5j)
    rest = (np.array([1e11]), np.zeros(1, np.int64), np.zeros(2, np.int64), np.arange(2))
    return (model, vis, uvw, *rest, l, -l)


function(*call(1))  # opens the device
read, write = os.pipe()
pid = os.fork()
if pid == 0:
    signal.alarm(60)
    args = call(2)
    before = args[1].tobytes()
    try:
        function(*args)
        child = ["ran", None, None]
    except RuntimeError as e:
        child = [str(e), e.samples_written, e.__notes__]
    child.append(args[1].tobytes() == before)
    os.write(write, json.dumps(child).encode())
    os._exit(0)
os.close(write)
status = os.waitpid(pid, 0)[1]
with os.fdopen(read) as pipe:
    child = json.loads(pipe.read())
function(*call(3))
print("RESULT", json.dumps({"paths": paths, "status": status, "child": child}))
"""


def test_a_forked_child_raises(device, run_python):
    result = _result(run_python("-c", FORKED, str(LIMIT)))
    assert result["status"] == 0 and result["paths"] == ["gpu", "gpu"]
    message, written, notes, unchanged = result["child"]
    assert message.startswith(
        "the CUDA device was opened before this process was forked from its parent"
    )
    assert written == 0 and notes == ["dft=gpu: the call wrote nothing"]
    assert unchanged is True


# ---------------------------------------------------------------------------------------------- 31. fit
@pytest.mark.parametrize("limit", (4096, "0.00001%"), ids=str)
def test_fit(device, reports, monkeypatch, limit):
    writes = []
    monkeypatch.setattr(gpu, "_write", lambda *args: writes.append(args))
    make = fc._given(fc.B_CASES["planes_and_maps"])
    function = gpu.bind("dft_predict", gpu_min_size=0, gpu_memory_limit=limit)
    path, fields, got = _ran(function, make, reports)
    assert (path, fields) == ("routed", {"reason": "fit", "cpu_path": "B"})
    assert writes == []
    _check_same(got, fc._outcome(fastdft.dft_predict, make))


def test_the_first_call_that_does_not_fit_is_logged(
    device, reports, monkeypatch, caplog
):
    """The process's first call that does not fit is logged once, with the
    bytes it needs, those available and the limit (B-L4)."""
    monkeypatch.setattr(gpu, "_warned", set())
    make = fc._given(fc.B_CASES["planes_and_maps"])
    function = gpu.bind("dft_predict", gpu_min_size=0, gpu_memory_limit=4096)
    with caplog.at_level(logging.WARNING, logger="astroviper.kernels"):
        for _ in range(2):
            path, fields, got = _ran(function, make, reports)
            assert (path, fields) == ("routed", {"reason": "fit", "cpu_path": "B"})
            _check_same(got, fc._outcome(fastdft.dft_predict, make))
    messages = [r.getMessage() for r in caplog.records]
    (warning,) = (m for m in messages if m.startswith("dft=gpu"))
    assert "bytes of device memory" in warning and "a limit of 4096 bytes" in warning


@pytest.mark.parametrize("after", ("fits", "does_not_fit"))
def test_a_call_that_does_not_fit_is_checked_again_after_reclaim(
    device, reports, monkeypatch, after
):
    reclaimed = []
    reclaim = device.reclaim

    def spy():
        reclaimed.append(True)
        return reclaim()

    _patch_device(monkeypatch, device, "reclaim", spy)
    if after == "fits":  # nothing available at first, then a terabyte
        available, limits = iter([(0, None), (1 << 40, None)]), []

        def given(limit=None):
            limits.append(limit)
            return next(available)

        _patch_device(monkeypatch, device, "available", given)
    else:
        monkeypatch.setattr(gpu, "_footprint", lambda *args: (1 << 62, 1, 1))
    make = fc._given(fc.B_CASES["planes_and_maps"])
    path, fields, got = _ran(_on_device(), make, reports)
    assert reclaimed == [True]
    if after == "fits":
        assert path == "gpu" and fields["device_bytes"] > 0
        assert limits == [("bytes", LIMIT)] * 2  # the call's gpu_memory_limit
    else:
        assert (path, fields) == ("routed", {"reason": "fit", "cpu_path": "B"})
    _check_same(got, fc._outcome(fastdft.dft_predict, make))


# ---------------------------------------------------------------------------------------------- 32. memory
def _high_water():
    """A CuPy memory hook: the high-water mark of the pool memory that the
    hooked thread's allocations hold (bytes, rounded as the pool rounds)."""
    from cupy.cuda import memory_hook

    class HighWater(memory_hook.MemoryHook):
        name = "dft_gpu_high_water"

        def __init__(self):
            self.live, self.used, self.high = {}, 0, 0

        def malloc_postprocess(self, **kwargs):
            self.live[kwargs["mem_ptr"]] = kwargs["mem_size"]
            self.used += kwargs["mem_size"]
            self.high = max(self.high, self.used)

        def free_postprocess(self, **kwargs):
            self.used -= self.live.pop(kwargs["mem_ptr"], 0)

    return HighWater()


def _memory_case():
    """GD4 test 10's size: 2 polarizations (two real chains) of 512 x 512
    pixels, 3,000 samples (one plane), w != 0."""
    return fc._b_call(
        zlib.crc32(b"memory_case"),
        n_l=512,
        n_m=512,
        relation="none",
        n_time=2,
        n_baseline=1500,
    )


@pytest.mark.parametrize("share", ("off", "auto"))
def test_memory_within_the_bounds(device, reports, request, monkeypatch, share):
    """At ``_share="off"`` and at the default, ``"auto"``, whose rates are
    patched so that it shares half the rows (the call is too small to share
    at the estimates). Device: the GPU part's pool high-water mark (the share
    uses no device memory). Host: tracemalloc's peak (NumPy's buffers and
    Python's, in every thread; the share's own buffers are dft=fast's C++
    allocations, which tracemalloc does not see: dft=fast's peak for those
    rows) and the pinned upload buffers, which tracemalloc does not see
    either: counted by the module (``_Pinned.nbytes``) against 2 x 8 (3 + c
    NC) B f."""
    make = fc._given(_memory_case, threads=6)
    function = _on_device(_share=share) if share == "off" else _on_device()
    if share == "auto":
        monkeypatch.setattr(gpu, "_rates", lambda device, plan: (1e9, 1e9))
        _rated(monkeypatch, device)
    fc._outcome(function, make)  # compiles the kernel, outside the measurement
    pinned = gpu._Pinned()  # the measured call's pinned buffers alone
    monkeypatch.setattr(gpu, "_pinned", pinned)
    # the measured call's split at the patched rates (not at the warm call's walls)
    monkeypatch.setattr(gpu, "_calibration", gpu._Calibration())
    args, kwargs = make()
    call, plan, chains, _ = _share_plan(lambda: (args, kwargs))
    hook = _high_water()
    reports.clear()
    tracemalloc.start()
    try:
        with hook:
            function(*args, **kwargs)
        host_peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    ((_, path, fields),) = reports
    assert path == "gpu" and fields["samples"] == 3000 and fields["bands"] == 1
    assert fields["chains"] == [2]
    assert fields["cpu_rows"] == (0 if share == "off" else 1500)
    # GD4 §8: B = min(2^19, n_l n_m), f the band's kept fraction, c = 1, NC = 2
    b, s, c, nc = 512 * 512, 3000, 1, 2
    kept = fields["pixels"]
    f = kept / b
    device_bound = 2 * kept * (24 + 8 * c * nc) + (24 + 16 * nc) * s
    host_bound = 2 * b * (1 + f * (104 + 16 * c * nc)) + 100 * s + 8 * min(2**21, 2 * b)
    pinned_bound = 2 * 8 * (3 + c * nc) * b * f
    need = gpu._need(call, plan, chains, ((0, 512),))
    measured = {
        "device_high_water": hook.high,
        "device_need": need,
        "device_gd4": device_bound,
        "host_peak": host_peak,
        "host_gd4": host_bound,
        "pinned": pinned.nbytes(),
        "pinned_bound": pinned_bound,
        "cpu_rows": fields["cpu_rows"],
    }
    for key, value in measured.items():
        request.node.user_properties.append((key, value))  # in a junit XML
    assert fields["device_bytes"] == need and kept == b
    # four allocations, each rounded up to 512 bytes by the pool
    assert 0 < hook.high <= need <= device_bound + 4 * 512, measured
    assert host_peak <= host_bound + 512, measured
    # one band, one block: one upload buffer of the band's kept pixels
    assert pinned.nbytes() == 8 * (3 + c * nc) * kept <= pinned_bound, measured


# ---------------------------------------------------------------------------------------------- 46. upload buffers
def _growing_bands():
    """8 x 8 pixels, one polarization, the k-th image row with k + 1 non-zero
    pixels: with one row a band, each band has more kept pixels than the one
    before."""
    call = fc._b_call(zlib.crc32(b"growing_bands"), n_l=8, n_m=8, m_pol=1, pol_map=(0,))
    for row in range(8):
        call["model"][0, 0, 0, row, row + 1 :] = 0.0
    return call


def test_the_upload_buffers_are_sized_once_and_kept(device, reports, monkeypatch):
    """Eight bands of one row, each with more kept pixels than the one before:
    the two pinned upload buffers are allocated once, at the largest band
    (4 values a pixel: l, m, n - 1 and one real chain), outside CuPy's pinned
    memory pool, whose free blocks (another user's) stay; a second call
    allocates none (kept); a call whose buffers would exceed _PINNED_KEEP
    keeps none."""
    cp = device.cp
    held = cp.cuda.alloc_pinned_memory(4096)  # another user's block, then freed
    del held
    pool = cp.get_default_pinned_memory_pool()
    free = pool.n_free_blocks()
    assert free >= 1
    allocations = []

    def spied(name):
        real = getattr(cp.cuda, name)

        def spy(size, *args):
            allocations.append((name, size))
            return real(size, *args)

        return spy

    for name in ("PinnedMemory", "alloc_pinned_memory"):
        monkeypatch.setattr(cp.cuda, name, spied(name))
    if hasattr(gpu, "_Pinned"):
        monkeypatch.setattr(gpu, "_pinned", gpu._Pinned())
    monkeypatch.setattr(gpu, "_B_PX", 8)  # one image row a band
    make = fc._given(_growing_bands)
    want = fc._outcome(reference, make)
    path, fields, got = _ran(_on_device(_share="off"), make, reports)
    assert path == "gpu" and fields["bands"] == 8 and fields["pixels"] == 36
    _check_same(got, want)
    largest = 8 * 4 * 8  # bytes: 8 kept pixels x 4 values
    assert allocations == [("PinnedMemory", largest)] * 2
    assert pool.n_free_blocks() == free
    path, fields, got = _ran(_on_device(_share="off"), make, reports)
    assert allocations == [("PinnedMemory", largest)] * 2  # kept
    assert gpu._pinned.nbytes() == 2 * largest
    assert pool.n_free_blocks() == free  # nothing staged through the pool either
    _check_same(got, want)
    monkeypatch.setattr(gpu, "_pinned", gpu._Pinned())
    monkeypatch.setattr(gpu, "_PINNED_KEEP", largest - 1)
    path, fields, got = _ran(_on_device(_share="off"), make, reports)
    assert allocations == [("PinnedMemory", largest)] * 4
    assert gpu._pinned.nbytes() == 0  # the call's own, freed at its end
    assert pool.n_free_blocks() == free
    _check_same(got, want)


# ---------------------------------------------------------------------------------------------- 33-34. concurrency
def test_two_threads_give_the_serial_bytes(device, reports, monkeypatch):
    """The first call holds the device (in its first wait) until the second
    one, started meanwhile, has run on the CPU."""
    makes = {
        "first": fc._given(fc.B_CASES["planes_and_maps"]),
        "second": fc._given(fc.B_CASES["pol4_duplicated"]),
    }
    serial = {name: fc._outcome(_on_device(), make) for name, make in makes.items()}
    for name, make in makes.items():
        _check_same(serial[name], fc._outcome(reference, make))
    entered, second_done = threading.Event(), threading.Event()
    wait = gpu._wait

    def held(event):
        if threading.current_thread().name == "first" and not entered.is_set():
            entered.set()
            second_done.wait(60)
        wait(event)

    monkeypatch.setattr(gpu, "_wait", held)
    outcomes = {}

    def work(name):
        try:
            outcomes[name] = fc._outcome(_on_device(), makes[name])
        finally:
            if name == "second":
                second_done.set()

    reports.clear()
    first = threading.Thread(target=work, args=("first",), name="first")
    second = threading.Thread(target=work, args=("second",), name="second")
    first.start()
    assert entered.wait(60)
    second.start()
    second.join()
    first.join()
    for name in makes:
        _check_same(outcomes[name], serial[name])
    paths = sorted((path, fields.get("reason")) for _, path, fields in reports)
    assert paths == [("gpu", None), ("routed", "device_busy")]


def test_the_gil_is_released_during_a_gpu_call(device, reports, monkeypatch):
    """With a switch interval far longer than the call, this thread runs
    Python code while the calling thread waits for the device."""
    make = fc._given(
        functools.partial(fc._b_call, 44, n_l=128, n_m=128, n_time=2, n_baseline=1500),
        threads=1,
    )
    function = _on_device(_share="off")
    fc._outcome(function, make)  # compiles the kernel
    inside, done = threading.Event(), threading.Event()
    wait = gpu._wait

    def polled(event):
        inside.set()
        try:
            wait(event)
        finally:
            inside.clear()

    monkeypatch.setattr(gpu, "_wait", polled)
    outcome = []

    def work():
        try:
            outcome.append(fc._outcome(function, make))
        finally:
            done.set()

    seen = 0
    interval = sys.getswitchinterval()
    sys.setswitchinterval(30.0)
    try:
        worker = threading.Thread(target=work)
        worker.start()
        while not done.is_set():
            seen += inside.is_set()
            time.sleep(0.0005)
        worker.join()
    finally:
        sys.setswitchinterval(interval)
    assert seen > 0 and outcome[0][1] is None
    assert reports[-1][1] == "gpu"


# ---------------------------------------------------------------------------------------------- 35. trace of a share
def test_trace_of_a_shared_call(device, tmp_path):
    make = fc._given(fc.B_CASES["many_rows_96x2ch"])
    args, kwargs = make()
    function = _on_device(_share=0.5)
    _switch._call_traced(
        str(tmp_path), "dft", "dft_predict", "gpu", function, args, kwargs
    )
    (trace,) = tmp_path.glob("kernels-*.jsonl")
    (line,) = trace.read_text().splitlines()
    record = json.loads(line)
    assert record["path"] == "gpu" and record["error"] is None
    assert GPU_FIELDS <= set(record) and "reason" not in record
    assert (record["cpu_rows"], record["cpu_share"], record["cpu_path"]) == (
        48,
        0.5,
        "B",
    )
    assert record["cpu_s"] > 0.0 and record["share_refused"] is None
    assert record["cpu_share_declined"] is False and record["share_reason"] is None
    assert record["samples"] == 192 and record["planes"] == 1


# ---------------------------------------------------------------------------------------------- 36. EMU cos/sin
@pytest.mark.parametrize("variant", EMU_COS_SIN_VARIANTS)
def test_emu_cos_sin_is_the_references(device, variant):
    _check_cos_sin(variant)


# ---------------------------------------------------------------------------------------------- 37. the copy
#: The product classes of the EMU mask (GD4 §5), by the operands of each
#: product of the prelude's cos/sin as written: 1 the sine's Horner products,
#: 2 the cosine's, 4 x z, (x z) ps, z z and (z z) pc, 8 2 pi y (G1: 2 pi (r -
#: 0.25 q)) and x x.
EMU_CLASSES = {
    1: (("kSin0", "z"), ("ps", "z")),
    2: (("kCos0", "z"), ("pc", "z")),
    4: (("x", "z"), ("mul(x, z)", "ps"), ("z", "z"), ("mul(z, z)", "pc")),
    8: (("kTwoPi", "sub(reduced, mul(0.25, quarter))"), ("kTwoPi", "y"), ("x", "x")),
}
#: The products that stay mul, by routine, in order: the exact products by
#: powers of two (4 r, 0.25 q, 0.5 z) and G1's quarter rotation.
EMU_KEPT = {
    "cos_sin_g1": [
        ("4.0", "reduced"),
        ("0.25", "quarter"),
        ("0.5", "z"),
        ("quarter", "sub(2.0, abs_quarter)"),
        ("cos_quarter", "cos_x"),
        ("sin_quarter", "sin_x"),
        ("sin_quarter", "cos_x"),
        ("cos_quarter", "sin_x"),
    ],
    "cos_sin_g2": [("0.5", "z")],
}


def _products(body):
    """Every product ``mul(a, b)`` of ``body`` in order, as ``(position, a,
    b)`` with the operands as written."""
    found = []
    for match in re.finditer(r"\bmul\(", body):
        depth, start, operands = 0, match.end(), []
        for k in range(match.end(), len(body)):
            if body[k] == "(":
                depth += 1
            elif body[k] == ")" and depth:
                depth -= 1
            elif body[k] in ",)" and depth == 0:
                operands.append(body[start:k].strip())
                start = k + 1
                if body[k] == ")":
                    break
        found.append((match.start(), *operands))
    return found


def _emu_class(a, b):
    """The EMU class of the product a b; 0: it stays mul."""
    return next((k for k, pairs in EMU_CLASSES.items() if (a, b) in pairs), 0)


def _parameters(code, name):
    start = code.index(f" {name}(") + len(name) + 2
    return code[start : code.index(")", start)]


@pytest.mark.parametrize("routine", EMU_COPY)
def test_the_emu_cos_sin_is_the_preludes_line_for_line(routine):
    """The copy's statements are the prelude's routine's, with ``mul(``
    changed to ``mulx<E_k>(`` on exactly the products of each class k and
    nothing else; its names are the prelude's, and bit k of EMU is E_k."""
    prelude = _code(CUDA.joinpath("dft_phasor.cuh").read_text(encoding="utf-8"))
    code = _code(_source())
    name = EMU_COPY[routine]
    original, copy = _body(prelude, routine), _body(code, name)
    products = _products(original)
    expected, counts = original, dict.fromkeys((1, 2, 4, 8), 0)
    for position, a, b in reversed(products):
        k = _emu_class(a, b)
        if k:
            counts[k] += 1
            expected = f"{expected[:position]}mulx<E{k}>({expected[position + 4 :]}"
    assert counts == {1: 5, 2: 5, 4: 4, 8: 2}
    assert [(a, b) for _, a, b in products if not _emu_class(a, b)] == EMU_KEPT[routine]
    assert " ".join(copy.split()) == " ".join(expected.split())
    assert _parameters(code, name) == _parameters(prelude, routine)
    head = (
        "template <bool E1, bool E2, bool E4, bool E8>\n__device__ __forceinline__ void"
    )
    assert f"{head} {name}(" in code
    names = set(re.findall(r"\bk[A-Z]\w*", copy)) | {"mulx"}
    names |= {
        n for n in ("round_to_integer", "reduce_turns", "cos_sin_g1") if f"{n}(" in copy
    }
    for used in names:
        assert f"using dft_phasor::{used};" in code, used
    assert (
        "constexpr bool E1 = (EMU & 1) != 0, E2 = (EMU & 2) != 0, E4 = (EMU & 4) != 0, "
        "E8 = (EMU & 8) != 0;\n"
        "    if (EMU == 0) dft_phasor::cos_sin<VAR>(t, c, s);\n"
        "    else if (VAR == 1) cos_sin_g1x<E1, E2, E4, E8>(t, c, s);\n"
        "    else cos_sin_g2x<E1, E2, E4, E8>(t, c, s);"
    ) in code


# ---------------------------------------------------------------------------------------------- 38. bitwise with EMU
#: name: (factory of (args, kwargs), the forced variant, the kind of case).
EMU_CASES = {
    **{
        f"B-{name}-{variant}": (fc._given(build), variant, "B")
        for name, build in fc.B_CASES.items()
        for variant in ("g2,emu3", "g2,emu15", "g1,emu15")
    },
    **{
        f"grid-{'-'.join(dtypes)}-{maps}-w-g2,emu15": (
            fc._given(functools.partial(_grid_call, *dtypes, maps, "w")),
            "g2,emu15",
            "grid",
        )
        for dtypes in GRID_DTYPES
        for maps in GRID_MAPS
    },
    "J-d_b2_w0-g2,emu15": (fc._given(fc._with_vis(fc._d_b2_call)), "g2,emu15", "w0"),
}


@pytest.mark.parametrize("case", EMU_CASES)
def test_bitwise_with_emu(device, monkeypatch, reports, instances, case):
    """Every B case at the masks 3 and 15 of G2 and 15 of G1, test 14's grid
    at w != 0 and the D-B2 case (the W0 kernel) at G2's mask 15: the
    reference's bytes = dft=fast's."""
    make, variant, kind = EMU_CASES[case]
    if kind == "grid":
        _small_runs(monkeypatch)
    want = fc._outcome(reference, make)
    path, fields, got = _ran(_on_device(_variant=variant), make, reports)
    assert path == "gpu" and fields["variant"] == variant
    _check_same(got, want)
    _check_same(fc._outcome(fastdft.dft_predict, make), want)
    var, emu = int(variant[1]), int(variant.partition(",emu")[2])
    assert {(v, e) for _, _, v, _, e in instances} == {(var, emu)}
    if kind == "grid":
        assert fields["bands"] == 40 and fields["planes"] == 4
        assert {w0 for _, _, _, w0, _ in instances} == {False}
    if kind == "w0":
        assert {(cplx, w0) for _, cplx, _, w0, _ in instances} == {(False, True)}


# ---------------------------------------------------------------------------------------------- 39. the auto variant
#: Compute capabilities with a full-rate FP64 unit, and some whose FP64 rate
#: is at most 1/32 of their FP32 rate.
FULL_RATE = ("60", "70", "80", "90", "100")
SLOW_FP64 = ("61", "75", "86", "89", "120")
#: The "auto" variant at 2, 6 and 16 warps per multiprocessor and one sample
#: less or more: (on a full-rate device, on the others).
AUTO_TABLE = {
    (2, -1): ((1, 0), (1, 0)),
    (2, 0): ((2, 0), (2, 0)),
    (2, 1): ((2, 0), (2, 0)),
    (6, -1): ((2, 0), (2, 0)),
    (6, 0): ((2, 0), (2, 3)),
    (6, 1): ((2, 0), (2, 3)),
    (16, -1): ((2, 0), (2, 3)),
    (16, 0): ((2, 0), (2, 15)),
    (16, 1): ((2, 0), (2, 15)),
}


@pytest.mark.parametrize("sm_count", (82, 28, 132))
def test_auto_variant_table(sm_count):
    assert gpu._FULL_RATE_FP64 == set(FULL_RATE)
    warp = 32 * sm_count
    for capability in FULL_RATE + SLOW_FP64:
        slow = capability in SLOW_FP64
        for (warps, offset), want in AUTO_TABLE.items():
            got = gpu._auto_variant(capability, sm_count, warps * warp + offset)
            assert got == want[slow], (capability, warps, offset)
        assert gpu._auto_variant(capability, sm_count, 0) == (1, 0)
        assert gpu._auto_variant(capability, sm_count, 1 << 18) == (
            2,
            15 if slow else 0,
        )


def test_auto_variant_table_on_the_device(device, reports):
    """A call of one plane of n samples (one block) at 1, 3, 8 and 17 warps
    per multiprocessor: its trace's variant is the table's for this device's
    compute capability and multiprocessors, and its bytes the reference's."""
    capability, sm_count = gpu._capability(device), device.sm_count
    assert capability == str(device.cp.cuda.Device(device.id).compute_capability)
    seen = set()
    for warps in (1, 3, 8, 17):
        n = warps * 32 * sm_count
        build = functools.partial(
            fc._b_call, 70 + warps, n_l=4, n_m=4, m_pol=1, pol_map=(0,), n_time=1
        )
        make = fc._given(functools.partial(build, n_baseline=n))
        want = fc._outcome(reference, make)
        path, fields, got = _ran(_on_device(), make, reports)
        var, emu = gpu._auto_variant(capability, sm_count, n)
        assert path == "gpu" and fields["samples"] == n
        assert fields["variant"] == f"g{var},emu{emu}"
        _check_same(got, want)
        seen.add((var, emu))
    slow = {(2, 3), (2, 15)} if capability not in gpu._FULL_RATE_FP64 else set()
    assert seen == {(1, 0), (2, 0)} | slow


# ---------------------------------------------------------------------------------------------- 40. variant options
@pytest.mark.parametrize("value", ("g3", "g2,emu16", "G2", "g2,emu", 2), ids=str)
def test_variant_options(value):
    with pytest.raises(ValueError) as e:
        gpu.bind("dft_predict", _variant=value)
    assert type(e.value) is ValueError
    assert str(e.value) == (
        f"_variant={value!r}: expected 'auto', or 'g1' or 'g2' with an optional "
        "',emu<mask>' (mask 0 to 15)"
    )


def test_variant_spellings(monkeypatch):
    """L10's grammar; each part left out is the "auto" rule's."""
    device = types.SimpleNamespace(sm_count=82)
    monkeypatch.setattr(gpu, "_capability", lambda device: "86")
    n = 16 * 32 * 82  # "auto": (2, 15)
    for value, var, emu, chosen in (
        ("auto", None, None, (2, 15)),
        ("g1", 1, None, (1, 15)),
        ("g2", 2, None, (2, 15)),
        ("g1,emu0", 1, 0, (1, 0)),
        ("g2,emu3", 2, 3, (2, 3)),
        ("g1,emu9", 1, 9, (1, 9)),
        ("g2,emu15", 2, 15, (2, 15)),
    ):
        options = gpu._options(None, None, value, "auto", "best", None)
        assert (options.var, options.emu) == (var, emu), value
        assert gpu._variant(device, options, n) == chosen, value
        bound = gpu.bind("dft_predict", _variant=value)
        assert (bound is gpu.dft_predict) == (value == "auto")
    options = gpu._options(None, None, "g2", "auto", "best", None)
    assert gpu._variant(device, options, 6 * 32 * 82 - 1) == (2, 0)
    assert gpu._variant(device, options, 1) == (2, 0)


# ---------------------------------------------------------------------------------------------- 48. the share's isa
@pytest.mark.parametrize("cpu_isa", CPU_ISAS)
def test_the_share_takes_the_cpu_isa(device, reports, monkeypatch, cpu_isa):
    """A forced share's decision and its ``dft_predict`` take the call's
    ``_cpu_isa`` as their ``isa`` too (test 2's spy), after the call's own
    decision; the bytes are the reference's (engine R's)."""
    calls = []
    monkeypatch.setattr(gpu, "_fast_ext", lambda: _isa_spy(calls))
    make = fc._given(SHARE_CASES["many_rows_96x2ch"][0])
    path, fields, got = _ran(_on_device(_share=0.5, _cpu_isa=cpu_isa), make, reports)
    assert path == "gpu" and fields["cpu_rows"] > 0 and fields["cpu_path"] == "B"
    assert calls == [("decide", cpu_isa)] * 2 + [("dft_predict", cpu_isa)]
    _check_same(got, fc._outcome(reference, make))


# ---------------------------------------------------------------------------------------------- 49. pinned release
def test_reclaim_frees_the_kept_pinned_buffers(device, reports, monkeypatch):
    """The kept pinned upload buffers (test 46) are this module's entry of the
    GPU kernels' cache-release path (``_runtime.register_cache``):
    ``Device.reclaim``, which a call of any GPU kernel that would not fit
    otherwise runs under the device lock, frees them, and the entry reports
    no device memory freed (they are host memory); the next call allocates
    them again and writes the same bytes."""
    assert _runtime._caches[gpu.KERNEL] is gpu._evict_pinned
    monkeypatch.setattr(gpu, "_pinned", gpu._Pinned())
    make = fc._given(fc.B_CASES["planes_and_maps"])
    want = fc._outcome(reference, make)
    path, _, got = _ran(_on_device(_share="off"), make, reports)
    kept = gpu._pinned.nbytes()
    assert path == "gpu" and kept > 0
    _check_same(got, want)
    assert gpu._evict_pinned() is False and gpu._pinned.nbytes() == 0
    path, _, got = _ran(_on_device(_share="off"), make, reports)
    assert path == "gpu" and gpu._pinned.nbytes() == kept
    _check_same(got, want)
    with device.lock:
        device.reclaim()
    assert gpu._pinned.nbytes() == 0
    path, _, got = _ran(_on_device(_share="off"), make, reports)
    assert path == "gpu" and gpu._pinned.nbytes() == kept
    _check_same(got, want)


# ---------------------------------------------------------------------------------------------- 50. D-M28
#: L4's G9 extra at dbc5f899 (M, ``l4/conv/g9_dbc5f899/extra.json``), one plane each, of the kind (1, real): the
#: Cygnus true-w call (70,140 rows x 5,309,352 kept pixels, at threads 0 = the 24 logical CPUs of 12 cores) and the HL
#: Tau task (12,250 rows x 4,194,304 kept pixels, 2 threads); engine R's measured rate at 24 threads, 6.9 G kept
#: terms/s, and the GPU's measured factor, 0.9.
D_M28_CALLS = {"cygnus_24": (70140, 5309352, 24), "hltau_2": (12250, 4194304, 2)}
D_M28_CPU_RATE_24, D_M28_GPU_FACTOR = 6.9e9, 0.9


def _stub_share(device, rows, threads, terms):
    """``(share, stats)`` of ``gpu._share`` for a one-plane call of ``rows``
    used flat rows of one model time at ``threads`` threads and ``terms``
    kept terms, the default options, a fast extension whose ``decide`` gives
    every share path B with engine R (no array is read: the rule only)."""
    plan = types.SimpleNamespace(
        used=np.ones((1, rows), bool), total=rows, planes=(0,), threads=threads
    )
    call = types.SimpleNamespace(
        vis=np.zeros((1, rows, 1, 1), np.complex128),
        uvw=np.zeros((1, rows, 3)),
        time_map=np.zeros(1, np.int64),
        model=None,
        frequency=None,
        frequency_map=None,
        pol_map=None,
        l=None,
        m=None,
        threads=threads,
    )
    fast = types.SimpleNamespace(decide=lambda **kwargs: ("B", ("R",)))
    chains = (types.SimpleNamespace(chains=(0,), cplx=False),)
    stats = {}
    share = gpu._share(fast, device, call, plan, chains, gpu._DEFAULT, stats, terms)
    return share, stats, plan, chains


@pytest.mark.parametrize("cores", (12, 24), ids=("cores_12", "cores_24"))
def test_a_24_thread_call_leaves_a_2_thread_call_its_share(
    monkeypatch, calibration, cores
):
    """D-M28 (L4's G9 extra): after two "auto" Cygnus calls at threads 0 (24
    logical CPUs) whose CPU shares ran at engine R's measured 6.9 G kept
    terms/s, the 2-thread HL Tau task of the same kind went GPU-alone
    (``"fraction"``: the 24-thread CPU factor 0.383 on 2 threads' estimate,
    f_cpu 0.09; x1.21 lost). The factors are keyed by the kind and the
    threads, so the HL Tau task keeps its own (none yet) and shares; and the
    CPU-rate model holds to the physical cores (``cores_12``, this machine:
    the 24-thread factor 0.767; ``cores_24``, the linear model of before:
    0.383, which on the kind alone would still lock HL Tau to the GPU)."""
    monkeypatch.setattr(os, "cpu_count", lambda: 24)
    monkeypatch.setattr(gpu, "_physical_cores", lambda: cores)
    monkeypatch.setattr(gpu, "_capability", lambda device: "86")
    device = types.SimpleNamespace(sm_count=82)
    rows, pixels, threads = D_M28_CALLS["cygnus_24"]
    terms = rows * pixels
    for _ in range(2):
        share, stats, plan, chains = _stub_share(device, rows, threads, terms)
        assert share is not None and stats["cpu_rows"] > 0
        r_gpu, r_cpu = gpu._rates(device, plan)
        assert r_cpu == gpu._CPU_RATE_R * min(threads, cores)
        gpu_terms = terms * share.split / rows
        cpu_terms = terms - gpu_terms
        gpu._calibrate(
            device,
            plan,
            chains,
            gpu._DEFAULT,
            gpu_terms,
            gpu_terms / (D_M28_GPU_FACTOR * r_gpu),
            cpu_terms,
            cpu_terms / D_M28_CPU_RATE_24,
            False,
        )
    kind = (1, False)
    factors_24 = calibration.get(gpu._key(kind, 24))
    cpu_factor = D_M28_CPU_RATE_24 / (gpu._CPU_RATE_R * cores)
    assert factors_24 == (pytest.approx(D_M28_GPU_FACTOR), pytest.approx(cpu_factor))
    assert calibration.get(gpu._key(kind, 2)) == (1.0, 1.0)
    assert not calibration.measured(gpu._key(kind, 2))
    rows, pixels, threads = D_M28_CALLS["hltau_2"]
    share, stats, plan, _ = _stub_share(device, rows, threads, rows * pixels)
    assert share is not None and stats["cpu_rows"] > 0 and "share_reason" not in stats
    rates = gpu._rates(device, plan)
    if cores == 24:  # the defect: the 24-thread factors on the HL Tau task's rates
        assert gpu._split("auto", rows, rows * pixels, rates, factors_24) == (
            rows,
            "fraction",
        )


def test_the_cpu_rate_model_holds_to_the_physical_cores(monkeypatch):
    """``_physical_cores`` counts the distinct (package, core) pairs of the
    logical CPUs in sysfs, at most the logical CPUs (which it is without
    sysfs); ``_cpu_threads`` caps a call's threads there."""
    cores = gpu._physical_cores()
    assert 1 <= cores <= (os.cpu_count() or 1)
    gpu._physical_cores.cache_clear()
    monkeypatch.setattr(gpu, "_CPU_SYSFS", "/nonexistent/cpu")
    try:
        assert gpu._physical_cores() == (os.cpu_count() or 1)
    finally:
        gpu._physical_cores.cache_clear()
    monkeypatch.setattr(gpu, "_physical_cores", lambda: 12)
    assert [gpu._cpu_threads(t) for t in (1, 6, 12, 13, 24)] == [1, 6, 12, 12, 12]


# ---------------------------------------------------------------------------------------------- 51. cost model
#: B2's points (``impl/l4b/b2/``, M: median walls of 3 fresh processes, the GPU route vs dft=fast): name: (kept
#: pixels of the plane, samples per plane, threads, the faster route and the measured GPU/CPU ratio).
COST_POINTS = {
    "hltau1024_T1_r768": (275732, 768, 1, "gpu", 0.92),
    "hltau1024_T6_r3072": (275732, 3072, 6, "cpu", 1.71),
    "hltau1024_T12_r9216": (275732, 9216, 12, "cpu", 1.25),
    "hltau1024_T12_r12288": (275732, 12288, 12, "gpu", 0.71),
    "hltau128_T1_r12250": (4273, 12250, 1, "gpu", 0.21),
    "hltau128_T12_r12250": (4273, 12250, 12, "cpu", 1.29),
    "hltau512_T12_r12250": (68943, 12250, 12, "cpu", 1.20),
    "cygnus_T6_r3072": (5309352, 3072, 6, "cpu", 1.25),
    "cygnus_T6_r4608": (5309352, 4608, 6, "gpu", 0.85),
}


def _cost_stubs(monkeypatch, kept, samples, threads):
    """A one-plane call of ``samples`` used rows (one model time, one
    channel) with ``kept`` kept pixels at ``threads`` threads, on the RTX
    3090 (82 multiprocessors, 8.6) of a machine of 24 logical CPUs on 12
    cores: ``(device, call, plan, chains)`` for ``gpu._cpu_is_faster``."""
    monkeypatch.setattr(os, "cpu_count", lambda: 24)
    monkeypatch.setattr(gpu, "_physical_cores", lambda: 12)
    monkeypatch.setattr(gpu, "_capability", lambda device: "86")
    monkeypatch.setattr(gpu, "_kept_pixels", lambda call, plan, chains: [kept])
    device = types.SimpleNamespace(sm_count=82)
    plan = types.SimpleNamespace(
        used=np.ones((1, samples), bool),
        total=samples,
        samples=(samples,),
        planes=(0,),
        threads=threads,
    )
    call = types.SimpleNamespace(time_map=np.zeros(1, np.int64))
    chains = (types.SimpleNamespace(chains=(0,), cplx=False),)
    return device, call, plan, chains


@pytest.mark.parametrize("name", COST_POINTS)
def test_the_cost_model_routes_b2s_points(monkeypatch, calibration, name):
    """The cost model (fresh calibration, the default "auto" share) sends
    each of these B2 points to the route that was faster there, by margins
    from x0.71 to x1.71 (the points the old rule misrouted among them)."""
    kept, samples, threads, faster, _ = COST_POINTS[name]
    stubs = _cost_stubs(monkeypatch, kept, samples, threads)
    cpu = gpu._cpu_is_faster(*stubs, gpu._DEFAULT)
    assert ("cpu" if cpu else "gpu") == faster


@pytest.mark.parametrize("ratio, cpu", ((0.90, False), (0.91, True), (1.0, True)))
def test_the_cost_model_s_hysteresis(monkeypatch, calibration, ratio, cpu):
    """The GPU takes a call only when its route is predicted at least
    ``_HYSTERESIS`` (10 %) faster than the CPU."""
    assert gpu._HYSTERESIS == 0.1
    stubs = _cost_stubs(monkeypatch, 1000, 4096, 6)
    monkeypatch.setattr(gpu, "_cpu_seconds", lambda plan, kept, rate, scale=1.0: 1.0)
    monkeypatch.setattr(
        gpu, "_gpu_seconds", lambda device, plan, kept, scale=1.0: ratio
    )
    assert (
        gpu._cpu_is_faster(*stubs, gpu._options(1, None, "auto", "off", "best", None))
        is cpu
    )


def test_the_cost_model_follows_the_calibration(monkeypatch, calibration):
    """The model reads the CPU calibration of the call's key: Cygnus's plane
    at 6 threads and 3,072 samples per plane goes to the CPU by the prior
    (1 / (1 + _CPU_SCALING (T - 1))), to the GPU once a share has measured
    the CPU factor of its key at a third (a CPU three times slower than
    engine R's estimate); a call at other threads (its own key, unmeasured)
    is routed as with a fresh calibration."""
    kept, samples, threads, _, _ = COST_POINTS["cygnus_T6_r3072"]
    stubs = _cost_stubs(monkeypatch, kept, samples, threads)
    key = gpu._key((1, False), threads)
    assert gpu._cpu_is_faster(*stubs, gpu._DEFAULT)
    calibration.measure(key, None, 1 / 3, rated=True)
    calibration.measure(key, None, 1 / 3, rated=True)
    assert calibration.cpu_measured(key) and not calibration.measured(key)
    assert calibration.get(key)[1] == pytest.approx(1 / 3)
    assert not gpu._cpu_is_faster(*stubs, gpu._DEFAULT)
    other = _cost_stubs(monkeypatch, kept, samples, 5)
    measured = gpu._cpu_is_faster(*other, gpu._DEFAULT)
    monkeypatch.setattr(gpu, "_calibration", gpu._Calibration())
    assert gpu._cpu_is_faster(*other, gpu._DEFAULT) is measured


def test_the_cost_model_s_cpu_prior_and_device(monkeypatch, calibration):
    """The CPU's prior factor falls with the threads, at most the physical
    cores (1 at one thread, 1 / 1.2 at 6, 1 / 1.44 at 12 and at 24 logical
    CPUs of 12 cores); the model routes only on the RTX 3090's FP64 class
    (elsewhere the floor and the fill rule alone: _on_gpu does not call it)."""
    assert gpu._CPU_SCALING == 0.04
    seen = []
    monkeypatch.setattr(
        gpu,
        "_cpu_seconds",
        lambda plan, kept, rate, scale=1.0: seen.append(rate) or 1.0,
    )
    rates = {}
    for threads in (1, 6, 12, 24):
        stubs = _cost_stubs(monkeypatch, 10**6, 10**5, threads)
        seen.clear()
        gpu._cpu_is_faster(*stubs, gpu._options(1, None, "auto", "off", "best", None))
        rates[threads] = seen[0]
    r = gpu._CPU_RATE_R
    assert rates[1] == pytest.approx(r) and rates[6] == pytest.approx(r * 6 / 1.2)
    assert rates[12] == pytest.approx(r * 12 / 1.44) == pytest.approx(rates[24])
    device, call, plan, chains = _cost_stubs(monkeypatch, 10**6, 10**5, 6)
    monkeypatch.setattr(gpu, "_capability", lambda device: "75")
    monkeypatch.setattr(gpu, "_cpu_is_faster", lambda *a: pytest.fail("the model ran"))
    monkeypatch.setattr(gpu, "_device", lambda: device)

    @contextlib.contextmanager
    def busy(device, kernel):
        yield False  # another call holds the device: nothing runs

    monkeypatch.setattr(gpu._runtime, "claim", busy)
    options = gpu._options(1, None, "auto", "auto", "best", None)
    route = gpu._on_gpu(object(), call, plan, chains, options, (), {})
    assert route == gpu._runtime.DEVICE_BUSY


def test_the_kept_pixels_are_the_footprints():
    """``_kept_pixels`` counts each plane's kept pixels as the GPU's
    footprint does band by band: the same kept terms."""
    for name in ("planes_and_maps", "many_rows_96x2ch", "complex_negated", "yy_zero"):
        args, kwargs = fc._given(fc.B_CASES[name])()
        call = gpu._bind(args, kwargs)[0]
        plan = gpu._plan(call)
        chains = gpu._domain(call, plan)[1]
        kept = gpu._kept_pixels(call, plan, chains)
        terms = sum(plan.samples[p] * k for p, k in zip(plan.planes, kept, strict=True))
        bands = ((0, call.l.size),)
        assert terms == gpu._footprint(call, plan, chains, bands)[2], name


def test_a_floor_brings_in_the_cost_model(device, reports):
    """With a floor (here ``gpu_min_size=1``) a small call that passes the
    fill rule runs on the CPU by the cost model (``"fill"``, dft=fast's
    bytes); at ``gpu_min_size=0`` (no floor, no fill rule, no cost model) it
    runs on the GPU, the same bytes."""
    make = fc._given(functools.partial(_fill_call, 512), threads=1)
    want = fc._outcome(fastdft.dft_predict, make)
    path, fields, got = _ran(_on_device(gpu_min_size=1), make, reports)
    assert (path, fields["reason"], fields["cpu_path"]) == ("routed", "fill", "B")
    _check_same(got, want)
    path, _, got = _ran(_on_device(gpu_min_size=0), make, reports)
    assert path == "gpu"
    _check_same(got, want)
