"""``grid=fast``: the fast gridder and degridder against the reference at one thread, bit for bit.

The oracle is the reference binding called with the same arguments and
``processing_function_threads=1`` in the same process. Results are compared
NaN-aware bitwise (the contract's NaN rule): the same NaN elements (parts), and
every other element equal as unsigned integers; every input array is
compared byte for byte (neither writes one).

The three entries run, with the routines of the session's ``--kernels-isa``
(``conftest.OPTIONS``), through the extension's private test entry
``_grid_blocked`` (the public entries' rules and drivers), which takes the
block length R of the gridders' records (0: the design's formula), so that
one call spans many blocks, or, where said, through the public entries; the
degrid takes its samples in chunks of 1,024 and groups of 4. The decline
rules are tested in ``test_grid_fast_decline.py``.

* ``test_bitwise_cases``: grid-fast's edge suite (70 cases of every kind:
  zero, -0.0 and NaN weights, NaN-heavy uvw, infinite visibilities and
  weights, a NaN in the kernel table, non-injective polarization maps; S in
  {7, 8, 9, 13}, os in {3, 10, 100, 300}, nearest and linear; random initial
  grids with -0.0 cells, nonzero initial normalizations, degrid visibilities
  with 5 % NaN current values, 1 to 4 polarizations) and the named edge cases
  of the shared corpus: ``anti_alias_grid`` and
  ``anti_alias_grid_uv_sampling`` on complex64 and complex128 grids with R in
  {64, 100, 1000} and the formula's, ``anti_alias_grid`` with complex64
  visibilities too (user decision U3: the reference converts them into a
  complex128 copy, the fast path widens each one exactly as it reads it), and
  ``anti_alias_degrid`` on every grid x visibility dtype pair; and the same
  calls through the extension's public entries (which the selected wrapper
  calls: the decline rules, then the drivers);
* ``test_threads_bitwise``: the same suite on T threads, T in {1, 2, 3, 5,
  8, 0, -1} (0 and -1: the hardware concurrency; the degrid at T = 6 too),
  the gridders with R in {64, 100, 1000}, the thread count not capped by the
  work so that the small calls run on T threads: the bits of the reference
  at one thread, and the threads, bands and scratch of the design;
* ``test_wide_stencils``: live stencils of support 64, 127 and 128 (the
  fast path's limit, which sizes its stack buffers), each interpolation,
  every entry and dtype pair, on 1 and 5 threads: the reference's bits;
* ``test_threads_and_cap``: the thread count with its cap by work (a call
  of 24 x 2^21 cell updates on up to 24 threads, a 300-sample call on one),
  the same bits, and no thread left after a call;
* ``test_pages``: a fresh 32 MB zero grid (freshly mapped, as ``np.zeros``
  gives it) has the same resident pages (``mincore``) after the fast path as
  after the reference;
* ``test_scratch_formula``: the scratch bytes are DESIGN section 8's formula
  at T in {1, 3, 6} and k in {1, 2, 4}, histogram bins of several rows
  included;
* ``test_scratch_is_not_kept_between_calls``: a scratch of about 1 MB is
  freed at the end of each call, so that four calls leave the process's
  resident anonymous memory where the first left it (glibc's malloc may keep
  one freed scratch in its heap);
* ``test_misaligned_inputs``: every array the fast path reads at any
  alignment (all but a gridder's grid and normalization; the degrid's
  vis_data, which it writes, and grid too) at byte offsets 1 to 7 of a
  buffer: the public entries take the call and give the reference's bits on
  the aligned arrays;
* ``test_complex64_vis_widened`` (U3): complex64 visibilities with quiet and
  signalling NaN parts, signed zeros, subnormals and extremes: the bits of the
  reference called with the same complex64 array, which are those of the
  reference called with its exact complex128 widening; the array is not
  written;
* ``test_degrid_groups``: 1 to 5 polarizations (pairs of polarizations, then
  a single one) over three chunks whose last groups are partial, on 1 and
  on 3 threads;
* ``test_uv_imag_bits``: uv sampling never changes the bits of an imaginary
  part, whatever they are (random bit patterns, quiet and signalling NaN
  payloads, infinities, -0.0, subnormals);
* ``test_signed_zero_untouched``: a grid of -0.0 keeps -0.0 in every cell
  that no live stencil touches (uv sampling: in every imaginary part);
* ``test_normalization_nan_inf``: NaN and infinite normalizations (a zero
  table with infinite weights, a NaN table entry, weights of +-inf) exactly
  where the reference has them, for both gridder entries;
* ``test_isa_invariance``: the same calls with ``isa="best"`` and with
  ``isa="generic"``, in this process, give the same bits; each runs the
  routines it names, ``ISA`` names those of ``"best"``, and another ``isa``
  raises ``ValueError``;
* ``test_floating_point_state_of_the_calling_thread``: flush-to-zero and
  denormals-are-zero, or rounding toward zero, set on the calling thread:
  the fast path on 1 and on 4 threads gives the reference's bits at one
  thread in the same state (its threads inherit the caller's).
"""

import ctypes
import functools
import hashlib
import json
import mmap
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from tests.unit.kernels import fp_env
from tests.unit.kernels import grid_cases as gc
from tests.unit.kernels.conftest import OPTIONS

ext = pytest.importorskip(
    "astroviper._kernels.fast.grid._grid_fast_ext",
    reason="fast gridder module not built",
    exc_type=ModuleNotFoundError,
)

from astroviper._kernels.fast import grid as fast_grid  # noqa: E402
from astroviper.processing_functions.imaging.gridders.anti_alias_grid_cpp import (  # noqa: E402
    _anti_alias_grid_ext as reference,
)

#: The routines that the fast calls here run: the session's ``--kernels-isa``.
ISA = OPTIONS["isa"]


def run_blocked(entry, *args, **kwargs):
    """``_grid_blocked`` of the extension, with the routines of ``ISA``."""
    return ext._grid_blocked(entry, *args, isa=ISA, **kwargs)


def fast_entry(entry):
    """The extension's public entry ``entry``, with the routines of ``ISA``."""
    return functools.partial(getattr(ext, entry), isa=ISA)


GRID, UV, DEGRID = gc.ENTRIES
DTYPES = {"c64": np.complex64, "c128": np.complex128}
#: The block lengths of the gridders: 0 is the formula of DESIGN section 4.1.
BLOCKS = {"R64": 64, "R100": 100, "R1000": 1000, "Rformula": 0}
#: The samples of a degrid chunk and of a degrid group (DESIGN section 4.2).
CHUNK, GROUP = 1024, 4

#: The calls of ``test_bitwise_cases``: (entry, grid dtype, vis dtype, block,
#: through the public entry rather than ``_grid_blocked``).
VARIANTS = [
    pytest.param((GRID, g, "c128", BLOCKS[b], False), id=f"grid-{g}-{b}")
    for g in DTYPES
    for b in BLOCKS
]
VARIANTS += [
    pytest.param((GRID, g, "c64", BLOCKS[b], False), id=f"grid-{g}-vis_c64-{b}")
    for g in DTYPES
    for b in BLOCKS
]
VARIANTS += [
    pytest.param((UV, g, None, BLOCKS[b], False), id=f"uv-{g}-{b}")
    for g in DTYPES
    for b in BLOCKS
]
VARIANTS += [
    pytest.param((DEGRID, g, v, None, False), id=f"degrid-{g}-vis_{v}")
    for g in DTYPES
    for v in DTYPES
]
VARIANTS += [
    pytest.param((entry, g, v, None, True), id=f"public-{name}-{g}-vis_{v}")
    for entry, name in ((GRID, "grid"), (DEGRID, "degrid"))
    for g in DTYPES
    for v in DTYPES
]
VARIANTS += [
    pytest.param((UV, g, None, None, True), id=f"public-uv-{g}") for g in DTYPES
]

CASES = [
    pytest.param(("suite", seed, kind), id=f"{kind}-{seed}")
    for seed, kind in gc.FAST_EDGE_SUITE
]
CASES += [pytest.param(("edge", name), id=name) for name in gc.EDGE_CASES]


def _case(spec):
    if spec[0] == "suite":
        return gc.fast_edge_case(spec[1], spec[2])
    return gc.edge_case(spec[1])


def expected_block(n, support, n_pol, block):
    """The block length the gridders take: ``min(n, block)``, or the formula
    ``min(n, clamp(2^20 // b, 256, 65,536))`` with b bytes per record."""
    if block:
        return min(n, block)
    b = 16 + 16 * support + 25 * n_pol
    return min(n, min(max(2**20 // b, 256), 65536))


def run_both(case, entry, grid_dtype, vis_dtype=np.complex128, block=0):
    """The reference call (at one thread) and the fast one of ``case``:
    ``(reference call, fast call, path, stats)``."""
    ref_call = case.call(entry, grid_dtype, vis_dtype)
    fast_call = case.call(entry, grid_dtype, vis_dtype)
    return run_calls(ref_call, fast_call, block)


def run_calls(ref_call, fast_call, block=0):
    """Runs ``ref_call`` on the reference and ``fast_call`` through
    ``_grid_blocked``: ``(ref_call, fast_call, path, stats)``."""
    entry = ref_call.entry
    with np.errstate(all="ignore"):
        ref_call.run(getattr(reference, entry))
    path, stats = run_blocked(entry, *fast_call.args, block=block, **fast_call.kwargs)
    return ref_call, fast_call, path, stats


def assert_same(ref_call, fast_call, label=""):
    """The written arrays NaN-aware bitwise, every other array byte for
    byte."""
    written = gc.WRITTEN[ref_call.entry]
    for name in written:
        a, b = ref_call.values[name], fast_call.values[name]
        assert gc.same_bits(a, b, nan_payload=False), label + name
    for name, a in ref_call.arrays().items():
        if name not in written:
            assert gc.same_bits(a, fast_call.arrays()[name]), label + name


def grid_scratch(n_chan, block, support, n_pol, m_u, threads, k=2):
    """DESIGN section 8's scratch of a gridder call: the uv scales, the
    records of a block, the threads' centre histograms of m' bins of gb rows
    (gb = ceil(T m_u / 65,536)), the cumulative row work and the cuts."""
    gb = max(1, -(-threads * m_u // 65536))
    bins = -(-m_u // gb)
    return (
        16 * n_chan
        + block * (16 + 16 * support + 25 * n_pol)
        + threads * 4 * bins
        + 8 * (bins + 1)
        + 16 * (k * threads + 1)
    )


def degrid_scratch(n_chan, support, n_pol, threads):
    """DESIGN section 8's scratch of a degrid call: the uv scales and each
    thread's group of 4 slots."""
    return 16 * n_chan + threads * GROUP * (16 * support + n_pol + 64)


def _cpus():
    """The CPUs of this process's affinity mask."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def expected_threads(requested, updates=None):
    """The thread count of a call (DESIGN section 4.3): ``requested`` (0 or
    less: the hardware concurrency), at most the CPUs of the affinity mask
    and, given the call's cell ``updates`` (n * n_pol * S^2), at most one
    thread per 2^21 of them."""
    threads = requested if requested > 0 else (os.cpu_count() or 1)
    threads = min(threads, _cpus())
    if updates is not None:
        threads = min(threads, max(1, updates >> 21))
    return threads


def assert_stats(case, entry, block, stats, threads=1, k=2):
    """The stats of a call on ``threads`` threads: the gridders' block
    length, blocks, bands (1 at one thread, else k per thread) and scratch, or
    the degrid's chunks and scratch."""
    n, n_pol, S = case.samples, case.pol_map.size, case.support
    n_chan = case.frequency_map.size
    assert stats["threads"] == threads
    if entry == DEGRID:
        assert stats["R"] == CHUNK and stats["blocks"] == -(-n // CHUNK)
        assert stats["bands"] == 0
        assert stats["scratch_bytes"] == degrid_scratch(n_chan, S, n_pol, threads)
        return
    R = expected_block(n, S, n_pol, block)
    assert stats["bands"] == (1 if threads == 1 else k * threads)
    assert stats["R"] == R and stats["blocks"] == -(-n // R)
    m_u = case.grid.shape[3]
    assert stats["scratch_bytes"] == grid_scratch(n_chan, R, S, n_pol, m_u, threads, k)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("spec", CASES)
def test_bitwise_cases(spec, variant):
    entry, grid, vis, block, public = variant
    case = _case(spec)
    if public:  # the extension's entry, which the selected wrapper calls
        dtypes = DTYPES[grid], DTYPES[vis or "c128"]
        ref_call, fast_call = case.call(entry, *dtypes), case.call(entry, *dtypes)
        with np.errstate(all="ignore"):
            ref_call.run(getattr(reference, entry))
            assert fast_call.run(fast_entry(entry)) == "fast"
        assert_same(ref_call, fast_call)
        return
    ref_call, fast_call, path, stats = run_both(
        case, entry, DTYPES[grid], DTYPES[vis or "c128"], block or 0
    )
    assert path == "fast"
    assert_same(ref_call, fast_call)
    assert_stats(case, entry, block or 0, stats)


# ------------------------------------------------------------------ threads
#: processing_function_threads of the threaded suite (0 and -1: the hardware
#: concurrency), and the gridders' block lengths at each.
THREADS = (1, 2, 3, 5, 8, 0, -1)
THREAD_BLOCKS = (64, 100, 1000)
THREAD_VARIANTS = [
    pytest.param((GRID, g, v, T), id=f"grid-{g}-vis_{v}-T{T}")
    for g in DTYPES
    for v in DTYPES
    for T in THREADS
]
THREAD_VARIANTS += [
    pytest.param((UV, g, "c128", T), id=f"uv-{g}-T{T}") for g in DTYPES for T in THREADS
]
THREAD_VARIANTS += [
    pytest.param((DEGRID, g, v, T), id=f"degrid-{g}-vis_{v}-T{T}")
    for g in DTYPES
    for v in DTYPES
    for T in (*THREADS, 6)
]


@pytest.mark.parametrize("variant", THREAD_VARIANTS)
@pytest.mark.parametrize("spec", CASES)
def test_threads_bitwise(spec, variant):
    """Every case of ``test_bitwise_cases`` through every entry and dtype pair
    at ``processing_function_threads`` T (the degrid at T = 6 too), the
    gridders with R in {64, 100, 1000} and 2 bands per thread, the thread
    count not capped by the work (``work_cap=False``) so that these small
    calls run on T threads: the bits of the reference at one thread, and the
    threads, bands and scratch of DESIGN sections 4.3 and 8."""
    entry, grid, vis, requested = variant
    case = _case(spec)
    dtypes = DTYPES[grid], DTYPES[vis]
    ref_call = case.call(entry, *dtypes)
    with np.errstate(all="ignore"):
        ref_call.run(getattr(reference, entry))
    threads = expected_threads(requested)
    for block in (0,) if entry == DEGRID else THREAD_BLOCKS:
        fast_call = case.call(entry, *dtypes, threads=requested)
        path, stats = run_blocked(
            entry, *fast_call.args, block=block, work_cap=False, **fast_call.kwargs
        )
        assert path == "fast", block
        assert_same(ref_call, fast_call, f"R={block}: ")
        assert_stats(case, entry, block, stats, threads)


#: Supports above the suites' largest (32), up to the fast path's limit of
#: 128 (``kMaxSupport``, which sizes the kernels' stack buffers: full at 128),
#: with each interpolation: (support, oversampling, interpolation).
WIDE_STENCILS = [(64, 10, 1), (127, 2, 0), (128, 10, 1), (128, 3, 2)]
WIDE_VARIANTS = (
    [(GRID, g, v) for g in DTYPES for v in DTYPES]
    + [(UV, g, "c128") for g in DTYPES]
    + [(DEGRID, g, v) for g in DTYPES for v in DTYPES]
)


@pytest.mark.parametrize("requested", [1, 5])
@pytest.mark.parametrize(
    "entry, grid, vis",
    WIDE_VARIANTS,
    ids=[f"{e}-{g}-vis_{v}" for e, g, v in WIDE_VARIANTS],
)
@pytest.mark.parametrize(
    "stencil", WIDE_STENCILS, ids=[f"S{s}-os{o}-i{i}" for s, o, i in WIDE_STENCILS]
)
def test_wide_stencils(stencil, entry, grid, vis, requested):
    """Live stencils of support 64, 127 and 128 (the edge suite reaches 32):
    a 300 x 300 plane, 160 samples of 3 polarizations (zero, NaN and infinite
    data among them), most stencils inside the plane, R = 64, on 1 and on 5
    threads (not capped by the work): the bits of the reference at one
    thread, and the call adds to (or writes) its output."""
    support, oversampling, interpolation = stencil
    case = gc.random_case(
        9000 + support,
        "mixed",
        support=support,
        oversampling=oversampling,
        interpolation=interpolation,
        plane=(300, 300),
        rows=(2, 40, 2, 3),
    )
    case.uvw = case.uvw * np.array([0.25, 0.25, 1.0])  # most stencils inside the plane
    dtypes = DTYPES[grid], DTYPES[vis]
    ref_call = case.call(entry, *dtypes)
    fast_call = case.call(entry, *dtypes, threads=requested)
    with np.errstate(all="ignore"):
        ref_call.run(getattr(reference, entry))
    path, stats = run_blocked(
        entry, *fast_call.args, block=64, work_cap=False, **fast_call.kwargs
    )
    assert (path, stats["threads"]) == ("fast", expected_threads(requested))
    assert_same(ref_call, fast_call)
    written = gc.WRITTEN[entry][0]
    initial = case.call(entry, *dtypes).values[written]
    changed = gc.bits(fast_call.values[written]) != gc.bits(initial)
    assert changed.sum() > 100, changed.sum()  # the stencils were live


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


THREAD_DTYPES = {
    GRID: (np.complex64, np.complex128),
    UV: (np.complex128, np.complex128),
    DEGRID: (np.complex128, np.complex64),
}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
@pytest.mark.parametrize("requested", [1, 2, 24, 0, -1])
@pytest.mark.parametrize("entry", gc.ENTRIES, ids=["grid", "uv", "degrid"])
def test_threads_and_cap(entry, requested):
    """The thread count with its cap by work (DESIGN section 4.3): a call of
    12,288 samples x 4 polarizations at S = 32 (24 x 2^21 cell updates) runs on
    min(T, CPUs, 24) threads (T <= 0: the hardware concurrency), a call of 300
    samples on one; each gives the reference's bits at one thread, and no
    thread that the call started outlives it."""
    big = gc.random_case(
        20261126,
        "mixed",
        support=32,
        oversampling=100,
        interpolation=1,
        plane=(96, 96),
        rows=(4, 1024, 3, 4),
    )
    small = gc.random_case(
        20261127,
        "mixed",
        support=7,
        oversampling=100,
        interpolation=1,
        plane=(64, 64),
        rows=(1, 100, 3, 2),
    )
    for case, cap in ((big, 24), (small, 1)):
        updates = case.samples * case.pol_map.size * case.support**2
        assert max(1, updates >> 21) == cap
        ref_call = case.call(entry, *THREAD_DTYPES[entry])
        fast_call = case.call(entry, *THREAD_DTYPES[entry], threads=requested)
        with np.errstate(all="ignore"):
            ref_call.run(getattr(reference, entry))
        before = _tasks()
        path, stats = run_blocked(entry, *fast_call.args, **fast_call.kwargs)
        assert _new_live_threads(before) == []
        assert path == "fast"
        assert stats["threads"] == expected_threads(requested, updates), cap
        assert_same(ref_call, fast_call)


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
    libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    return libc


def _pages(array):
    """``(first page address, bytes)`` of the pages ``array`` spans."""
    page = os.sysconf("SC_PAGE_SIZE")
    start = array.ctypes.data - array.ctypes.data % page
    return start, array.ctypes.data + array.nbytes - start


def _fresh_zeros(shape, dtype):
    """Zeros on memory mapped fresh, untouched, as ``np.zeros`` gives when
    malloc maps the block: mapped here directly (private, anonymous), so that a
    large free block that earlier tests left in malloc's heap, which
    ``calloc`` would clear and so commit, cannot serve it; transparent huge
    pages off for it (``MADV_NOHUGEPAGE``), so that its residency is per
    page."""
    dtype = np.dtype(dtype)
    memory = mmap.mmap(-1, int(np.prod(shape)) * dtype.itemsize, flags=mmap.MAP_PRIVATE)
    array = np.frombuffer(memory, dtype).reshape(shape)
    if _libc().madvise(*_pages(array), 15) != 0:
        raise OSError(ctypes.get_errno(), "madvise")
    return array


def _resident(array):
    """``mincore``'s resident flag of each page that ``array`` spans."""
    start, length = _pages(array)
    vector = np.zeros(-(-length // os.sysconf("SC_PAGE_SIZE")), np.uint8)
    if _libc().mincore(start, length, vector.ctypes.data) != 0:
        raise OSError(ctypes.get_errno(), "mincore")
    return vector & 1


def _pages_case():
    """5,000 samples (2,500 baselines x 2 channels x 2 polarizations) within
    60 cells of the centre of a (1, 1, 2, 1024, 1024) grid, S = 7."""
    m, n_bl, n_chan, n_pol = 1024, 2500, 2, 2
    rng = np.random.default_rng(20261128)
    freq, delta_lm = gc.exact_geometry(m, m, n_chan)  # channel k: k + 1 cells per metre
    uvw = np.zeros((1, n_bl, 3))
    uvw[0, :, :2] = rng.uniform(-30.0, 30.0, (n_bl, 2))
    shape = (1, n_bl, n_chan, n_pol)
    return gc.Case(
        name="pages",
        grid=np.zeros((1, 1, n_pol, m, m), complex),
        normalization=np.zeros((1, 1, n_pol)),
        vis=rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        model_vis=np.zeros(shape, complex),
        uvw=uvw,
        frequency_coord=freq,
        frequency_map=np.zeros(n_chan, np.int64),
        time_map=np.zeros(1, np.int64),
        pol_map=np.arange(n_pol, dtype=np.int64),
        weight=rng.uniform(0.1, 2.0, shape),
        cgk_1D=gc.kernel_table(7, 100, 1),
        delta_lm=delta_lm,
        support=7,
        oversampling=100,
        interpolation=1,
    )


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="mincore")
@pytest.mark.parametrize("requested", [1, 6])
@pytest.mark.parametrize("entry", [GRID, UV], ids=["grid", "uv"])
def test_pages(entry, requested):
    """A fresh zero ``(1, 1, 2, 1024, 1024)`` complex128 grid (32 MB, as
    ``np.zeros`` maps it, :func:`_fresh_zeros`) and 5,000 samples: the fast
    path (at T = 1 and 6) commits exactly the pages the reference does
    (``mincore``), no zeroing and no private grid, and gives its bits."""
    case = _pages_case()
    ref_call, fast_call = case.call(entry), case.call(entry, threads=requested)
    ref_call.values["grid"] = _fresh_zeros(case.grid.shape, np.complex128)
    fast_call.values["grid"] = _fresh_zeros(case.grid.shape, np.complex128)
    page = os.sysconf("SC_PAGE_SIZE")
    assert ref_call.values["grid"].ctypes.data % page == (
        fast_call.values["grid"].ctypes.data % page
    )
    with np.errstate(all="ignore"):
        ref_call.run(getattr(reference, entry))
    ref_pages = _resident(ref_call.values["grid"])
    path, stats = run_blocked(
        entry, *fast_call.args, work_cap=False, **fast_call.kwargs
    )
    fast_pages = _resident(fast_call.values["grid"])
    assert path == "fast" and stats["threads"] == expected_threads(requested)
    assert np.array_equal(ref_pages, fast_pages)
    assert 0 < fast_pages.sum() < fast_pages.size // 4
    assert_same(ref_call, fast_call)


def _plain_case(seed, plane, rows, support=7):
    """A random case on one (time, channel) plane per polarization: ``rows``
    ``(n_time, n_baseline, n_chan, n_pol)`` spread over most of the ``plane``
    ``(m_u, m_v)``, os 100, linear."""
    rng = np.random.default_rng(seed)
    m_u, m_v = plane
    n_time, n_bl, n_chan, n_pol = rows
    freq = rng.uniform(0.9e9, 1.1e9, n_chan)
    uvw = rng.uniform(-0.45, 0.45, (n_time, n_bl, 3)) * (
        np.array([m_u, m_v, 1.0]) * gc.C / freq.mean()
    )
    shape, planes = (n_time, n_bl, n_chan, n_pol), (1, 1, n_pol, m_u, m_v)
    return gc.Case(
        name=f"plain-{seed}",
        grid=rng.standard_normal(planes) + 1j * rng.standard_normal(planes),
        normalization=rng.standard_normal(planes[:3]),
        vis=rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        model_vis=rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        uvw=uvw,
        frequency_coord=freq,
        frequency_map=np.zeros(n_chan, np.int64),
        time_map=np.zeros(n_time, np.int64),
        pol_map=np.arange(n_pol, dtype=np.int64),
        weight=rng.uniform(0.1, 2.0, shape),
        cgk_1D=gc.kernel_table(support, 100, 1),
        delta_lm=np.array([-1.0 / m_u, 1.0 / m_v]),
        support=support,
        oversampling=100,
        interpolation=1,
    )


#: The planes of ``test_scratch_formula``: one histogram bin per row, and a
#: 24,000-row grid whose bins hold 2 rows at T = 3 and 3 at T = 6 (the
#: histograms at most about 65,536 counts in all).
SCRATCH_CASES = {
    "64x64": ((64, 64), (2, 40, 3, 2), np.complex128),
    "24000x16": ((24000, 16), (2, 60, 2, 1), np.complex64),
}


@pytest.mark.parametrize("requested", [1, 3, 6])
@pytest.mark.parametrize("plane", list(SCRATCH_CASES))
@pytest.mark.parametrize("entry", gc.ENTRIES, ids=["grid", "uv", "degrid"])
def test_scratch_formula(entry, plane, requested):
    """``stats["scratch_bytes"]`` is DESIGN section 8's formula on T threads
    (T in {1, 3, 6}; the gridders with k in {1, 2, 4} bands per thread), the
    same at every block length, and the calls give the reference's bits."""
    shape, rows, grid_dtype = SCRATCH_CASES[plane]
    case = _plain_case(20261129, shape, rows)
    ref_call = case.call(entry, grid_dtype)
    with np.errstate(all="ignore"):
        ref_call.run(getattr(reference, entry))
    threads = expected_threads(requested)
    n_chan, S, n_pol = rows[2], case.support, rows[3]
    for k in (2,) if entry == DEGRID else (1, 2, 4):
        for block in (0,) if entry == DEGRID else (0, 64):
            fast_call = case.call(entry, grid_dtype, threads=requested)
            path, stats = run_blocked(
                entry,
                *fast_call.args,
                block=block,
                bands_per_thread=k,
                work_cap=False,
                **fast_call.kwargs,
            )
            assert path == "fast"
            if entry == DEGRID:
                expected = degrid_scratch(n_chan, S, n_pol, threads)
            else:
                R = expected_block(case.samples, S, n_pol, block)
                expected = grid_scratch(n_chan, R, S, n_pol, shape[0], threads, k)
            assert stats["scratch_bytes"] == expected, (k, block)
            assert_stats(case, entry, block, stats, threads, k)
            assert_same(ref_call, fast_call, f"k={k} R={block}: ")


def test_scratch_formula_at_cygnus():
    """A check of this file's oracle formula (``grid_scratch``, which
    ``test_scratch_formula`` holds the extension to), not of the extension:
    at the Cygnus calls (631,260 samples, 2 polarizations, 1 channel, a
    4800-row grid, S = 13, R = 3,826) it gives the judge's measured
    1,105,932 B at T = 1 and 1,201,932 B at T = 6 (``judge_graft_cyg.json``)
    plus the cuts' and uv scales' 16 (k T + 1) + 16 n_chan bytes, which its
    prototype did not count."""
    assert expected_block(631260, 13, 2, 0) == 3826
    for threads, judge in ((1, 1105932), (6, 1201932)):
        total = grid_scratch(1, 3826, 13, 2, 4800, threads)
        assert total - 16 * (2 * threads + 1) - 16 == judge


HEAP_RUN = """
import ctypes, json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from tests.unit.kernels import grid_cases as gc
from astroviper._kernels.fast.grid import _grid_fast_ext as ext


def rss_anon_kb():
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith("RssAnon:"):
                return int(line.split()[1])
    raise AssertionError("no RssAnon line in /proc/self/status")


libc = ctypes.CDLL(None)
libc.malloc_trim.argtypes = (ctypes.c_size_t,)
# Base pages only (prctl PR_SET_THP_DISABLE = 41). Where transparent huge pages
# back the heap (THP "always", or "madvise" with glibc.malloc.hugetlb=1), the
# first touch of an empty 2 MB-aligned range (never touched, or a whole huge
# page that malloc_trim gave back) maps a 2 MB page, and RssAnon counts it
# all. The arm64 CI runner's first call rose 2.4 MB, then the next three not
# at all: the pattern x86-64 shows with glibc.malloc.hugetlb=1 (2.2 to 2.6 MB
# in 3 runs of 10, as the heap falls), and never with THP off (1.0 MB, the
# scratch; 8 runs of 8 with glibc.malloc.hugetlb=1 and this prctl).
assert libc.prctl(41, *(ctypes.c_ulong(v) for v in (1, 0, 0, 0))) == 0
case = gc.random_case(
    20261130, "base", support=13, oversampling=100, interpolation=1,
    plane=(256, 256), rows=(4, 2500, 2, 2),
)
calls = {entry: case.call(entry) for entry in gc.ENTRIES[:2]}
# 4 MB that malloc maps and unmaps: its mmap threshold rises to 4 MB, as in a
# process that has freed a large NumPy array, so that it serves a 1 MB block
# from its heap and may keep it there, resident, once it is freed
big = np.ones(1 << 19)
del big
out = {}
for entry, call in calls.items():
    libc.malloc_trim(0)  # the heaps' free pages given back: not resident
    rss, scratch = [rss_anon_kb()], []
    for _ in range(4):
        path, stats = ext._grid_blocked(entry, *call.args, isa=sys.argv[2], **call.kwargs)
        assert path == "fast", path
        scratch.append(stats["scratch_bytes"])
        rss.append(rss_anon_kb())
    out[entry] = {"rss_kb": rss, "scratch": scratch}
print("RESULT", json.dumps(out))
"""


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or platform.libc_ver()[0] != "glibc",
    reason="glibc's malloc and /proc/self/status",
)
def test_scratch_is_not_kept_between_calls(run_python):
    """The gridders' scratch of about 1 MB (20,000 samples, S = 13, 2
    polarizations, at one thread) is allocated per call and freed at its end:
    in a fresh process whose malloc has raised its mmap threshold above that
    size (so that it serves the scratch from its heap and may keep it there,
    resident, as free memory once it is freed), with transparent huge pages
    off (so that the resident memory grows by the pages a call touches), and
    whose heaps' free pages were given back (``malloc_trim``), the first of
    four calls of each gridder entry leaves the resident anonymous memory
    (``RssAnon``) at most the scratch's size (plus 256 kB) above where it was,
    and the next three leave it within 256 kB of where the first left it:
    nothing accumulates from one call to the next."""
    root = str(Path(__file__).parents[3])
    result = json.loads(run_python("-c", HEAP_RUN, root, ISA).rpartition("RESULT ")[2])
    for entry, run in result.items():
        rss, scratch = run["rss_kb"], max(run["scratch"])
        assert min(run["scratch"]) > 2**20, entry
        assert rss[1] - rss[0] < scratch // 1024 + 256, (entry, run)
        assert max(rss[1:]) - rss[1] < 256, (entry, run)


# ------------------------------------------------------------------- U3 vis
def _c64_vis(case):
    """``case.vis`` as complex64, with float32 specials in its parts: quiet
    and signalling NaNs (either sign, with payloads), +-0, subnormals, the
    largest finite values and +-inf."""
    with np.errstate(all="ignore"):
        vis = case.vis.astype(np.complex64)
    specials = np.array(
        [
            0x7FC00000,  # quiet NaN
            0xFFC00123,  # negative quiet NaN with a payload
            0x7F800001,  # signalling NaN
            0xFFA00ABC,  # negative signalling NaN with a payload
            0x00000000,
            0x80000000,  # -0.0
            0x00000001,  # the smallest subnormal
            0x807FFFFF,  # the largest negative subnormal
            0x7F7FFFFF,  # the largest float
            0xFF800000,  # -inf
        ],
        np.uint32,
    )
    parts = vis.view(np.uint32).reshape(-1)
    for i, value in enumerate(specials):
        parts[3 * i :: 3 * len(specials)] = value  # real and imaginary parts in turn
    return vis


@pytest.mark.parametrize("block", [64, 0], ids=["R64", "Rformula"])
@pytest.mark.parametrize("grid_dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("kind", ["base", "mixed", "nan_heavy"])
def test_complex64_vis_widened(kind, grid_dtype, block):
    """U3: a complex64 ``vis_data`` of ``anti_alias_grid`` gives the bits of
    the reference called with the same array (which pybind11 converts into a
    complex128 copy), which are those of the reference called with the exact
    widening ``vis.astype(complex128)``; the fast path reads the array in
    place and does not write it."""
    case = gc.random_case(
        20261122,
        kind,
        support=9,
        oversampling=300,
        interpolation=1,
        plane=(64, 64),
        rows=(3, 40, 3, 3),
    )
    vis = _c64_vis(case)
    calls = [case.call(GRID, grid_dtype, np.complex64) for _ in range(3)]
    for call in calls:
        call.values["vis_data"] = vis.copy()
    with np.errstate(all="ignore"):
        calls[2].values["vis_data"] = vis.astype(np.complex128)
        calls[2].run(reference.anti_alias_grid)
    ref_call, fast_call, path, _ = run_calls(calls[0], calls[1], block)
    assert path == "fast"
    assert_same(ref_call, fast_call)
    assert gc.same_bits(fast_call.values["vis_data"], vis)
    for name in gc.WRITTEN[GRID]:
        assert gc.same_bits(ref_call.values[name], calls[2].values[name]), name
    added = gc.bits(fast_call.values["grid"]) != gc.bits(case.grid.astype(grid_dtype))
    assert added.sum() > 100


# --------------------------------------------------------------- alignment
def _at_offset(array, offset):
    """A copy of ``array`` at byte ``offset`` of a uint8 buffer: C-contiguous
    and writeable, misaligned unless ``offset`` is a multiple of its
    alignment (as Dask hands its workers arrays at arbitrary offsets of the
    frames it received)."""
    buffer = np.zeros(array.nbytes + 8, np.uint8)
    copy = buffer[offset : offset + array.nbytes].view(array.dtype).reshape(array.shape)
    copy[...] = array
    return copy


_INPUTS = ("uvw", "frequency_coord", "frequency_map", "time_map", "pol_map", "cgk_1D")
#: The arrays of each entry that the fast path reads (the degrid's vis_data:
#: also writes) at any alignment: all but a gridder's grid and normalization.
MISALIGNABLE = {
    GRID: ("vis_data", *_INPUTS, "weight", "n_uv", "delta_lm"),
    UV: (*_INPUTS, "weight", "n_uv", "delta_lm"),
    DEGRID: ("grid", "vis_data", *_INPUTS, "n_uv", "delta_lm"),
}
MISALIGNED_VARIANTS = [
    (GRID, "c128", "c128"),
    (GRID, "c64", "c64"),
    (UV, "c128", "c128"),
    (UV, "c64", "c128"),
    (DEGRID, "c128", "c128"),
    (DEGRID, "c64", "c128"),
    (DEGRID, "c64", "c64"),
]


@pytest.mark.parametrize("offset", range(1, 8))
@pytest.mark.parametrize(
    "variant",
    MISALIGNED_VARIANTS,
    ids=[f"{e.split('_', 2)[-1]}-{g}-vis_{v}" for e, g, v in MISALIGNED_VARIANTS],
)
def test_misaligned_inputs(variant, offset):
    """Every array the fast path reads (and the degrid's vis_data and grid) at
    byte offsets 1 to 7 of a buffer: the extension's entry takes the call
    (path ``"fast"``, a misaligned cgk_1D read through an aligned copy) and
    gives the bits of the reference on the aligned arrays, at one thread; the
    inputs are not written."""
    entry, grid, vis = variant
    case = gc.random_case(
        20261125 + offset,
        "mixed",
        support=7,
        oversampling=100,
        interpolation=1,
        plane=(64, 64),
        rows=(2, 250, 4, 2),
    )
    assert case.samples == 2000
    ref_call = case.call(entry, DTYPES[grid], DTYPES[vis])
    fast_call = case.call(entry, DTYPES[grid], DTYPES[vis])
    for name in MISALIGNABLE[entry]:
        fast_call.values[name] = _at_offset(fast_call.values[name], offset)
        if fast_call.values[name].dtype.alignment == 8:
            assert not fast_call.values[name].flags.aligned, name
    with np.errstate(all="ignore"):
        ref_call.run(getattr(reference, entry))
        assert fast_call.run(fast_entry(entry)) == "fast"
    assert_same(ref_call, fast_call)


# ------------------------------------------------------------------ degrid
@pytest.mark.parametrize(
    "pair",
    [(g, v) for g in DTYPES for v in DTYPES],
    ids=[f"{g}-vis_{v}" for g in DTYPES for v in DTYPES],
)
@pytest.mark.parametrize("n_pol", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("kind", ["base", "nan_heavy"])
@pytest.mark.parametrize("requested", [1, 3])
def test_degrid_groups(requested, kind, n_pol, pair):
    """1 to 5 polarizations (passes over pairs, then a single one) over
    2,700 samples, three chunks of at most 1,024 (on 1 and on 3 threads, the
    cap by work off, which claim the chunks from one counter): groups of 4
    samples and the partial last group of each chunk, its padded slots never
    written."""
    case = gc.random_case(
        20261123 + n_pol,
        kind,
        support=7,
        oversampling=100,
        interpolation=1,
        plane=(64, 64),
        rows=(3, 300, 3, n_pol),
    )
    dtypes = DTYPES[pair[0]], DTYPES[pair[1]]
    ref_call = case.call(DEGRID, *dtypes)
    fast_call = case.call(DEGRID, *dtypes, threads=requested)
    with np.errstate(all="ignore"):
        ref_call.run(reference.anti_alias_degrid)
    path, stats = run_blocked(
        DEGRID, *fast_call.args, work_cap=False, **fast_call.kwargs
    )
    assert path == "fast"
    assert_same(ref_call, fast_call)
    assert_stats(case, DEGRID, 0, stats, expected_threads(requested))
    assert stats["blocks"] == 3
    vis = fast_call.values["vis_data"]
    initial = case.model_vis.astype(vis.dtype)
    written = gc.bits(vis) != gc.bits(initial)
    assert written.any() and not written.all()


# ----------------------------------------------------------- uv imaginary bits
#: Imaginary parts with special bits: quiet and signalling NaNs (either sign,
#: with payloads), +-inf, -0.0 and subnormals.
SPECIAL_BITS = {
    np.float64: [
        0x7FF8000000000000,
        0x7FF8DEADBEEF0001,
        0xFFF8000000000123,
        0x7FF0000000000001,
        0x7FF4000000000000,
        0xFFF0000000000ABC,
        0x7FF0000000000000,
        0xFFF0000000000000,
        0x8000000000000000,
        0x0000000000000001,
        0x800FFFFFFFFFFFFF,
    ],
    np.float32: [
        0x7FC00000,
        0x7FC0BEEF,
        0xFFC00123,
        0x7F800001,
        0x7FA00000,
        0xFF800ABC,
        0x7F800000,
        0xFF800000,
        0x80000000,
        0x00000001,
        0x807FFFFF,
    ],
}


@pytest.mark.parametrize("block", [64, 0], ids=["R64", "Rformula"])
@pytest.mark.parametrize("grid_dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("kind", ["base", "mixed"])
def test_uv_imag_bits(kind, grid_dtype, block):
    """A 32 x 32 grid whose imaginary parts hold random bit patterns and, in
    every third cell, quiet or signalling NaNs, infinities, -0.0 or
    subnormals: after uv sampling every imaginary part has its bits, in the
    reference and in the fast path, and the real parts and normalizations are
    the reference's."""
    case = gc.random_case(
        20261121,
        kind,
        support=7,
        oversampling=100,
        interpolation=1,
        plane=(32, 32),
        rows=(2, 40, 3, 2),
    )
    part = np.dtype(grid_dtype).type(0).real.dtype.type
    uint = {np.float64: np.uint64, np.float32: np.uint32}[part]
    rng = np.random.default_rng(31)
    shape = case.grid.shape
    imag = rng.integers(0, np.iinfo(uint).max, shape, dtype=uint, endpoint=True)
    specials = np.array(SPECIAL_BITS[part], uint)
    flat = imag.reshape(-1)
    flat[::3] = np.resize(specials, flat[::3].size)
    grid = np.empty(shape, grid_dtype)
    parts = grid.view(uint).reshape(*shape, 2)
    parts[..., 0] = rng.standard_normal(shape).astype(part).view(uint)
    parts[..., 1] = imag
    ref_call, fast_call = case.call(UV, grid_dtype), case.call(UV, grid_dtype)
    ref_call.values["grid"], fast_call.values["grid"] = grid.copy(), grid.copy()
    ref_call, fast_call, path, _ = run_calls(ref_call, fast_call, block)
    assert path == "fast"
    assert_same(ref_call, fast_call)
    for call in (ref_call, fast_call):
        after = call.values["grid"].view(uint).reshape(*shape, 2)
        assert np.array_equal(after[..., 1], imag)
    changed = (
        fast_call.values["grid"].view(uint).reshape(*shape, 2)[..., 0] != parts[..., 0]
    )
    assert changed.sum() > 100


# --------------------------------------------------------------- signed zero
def _touched(case, entry):
    """Whether each grid cell lies in the stencil of a live (sample,
    polarization) of the gridder ``entry`` (the geometry oracle)."""
    m_time, m_chan, m_pol, m_u, m_v = case.grid.shape
    S = case.support
    g = gc.geometry(
        case.uvw,
        case.frequency_coord,
        case.delta_lm,
        (m_u, m_v),
        S,
        case.oversampling,
        case.interpolation,
        case.cgk_1D,
    )
    n_pol = case.pol_map.size
    pairs, pols = np.nonzero(gc.live(entry, g, n_pol, case.vis, case.weight))
    samples = g.index[pairs]
    t = samples // (g.n_baseline * g.n_chan)
    ch = samples % g.n_chan
    plane = (case.time_map[t] * m_chan + case.frequency_map[ch]) * m_pol + case.pol_map[
        pols
    ]
    du = np.arange(S) - S // 2
    rows = g.u_centre[samples].astype(np.int64)[:, None] + du[None, :]
    cols = g.v_centre[samples].astype(np.int64)[:, None] + du[None, :]
    cells = (
        plane[:, None, None] * (m_u * m_v) + rows[:, :, None] * m_v + cols[:, None, :]
    )
    touched = np.zeros(case.grid.size, bool)
    touched[cells.reshape(-1)] = True
    return touched.reshape(case.grid.shape)


@pytest.mark.parametrize("block", [64, 0], ids=["R64", "Rformula"])
@pytest.mark.parametrize("grid_dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("kind", ["base", "zero_weights", "mixed"])
@pytest.mark.parametrize("entry", [GRID, UV], ids=["grid", "uv"])
def test_signed_zero_untouched(entry, kind, grid_dtype, block):
    """A grid and normalization of -0.0: the cells outside every live stencil
    keep -0.0 in both parts (uv sampling: every imaginary part keeps it), and
    the others are the reference's."""
    case = gc.random_case(
        20261120,
        kind,
        support=7,
        oversampling=100,
        interpolation=1,
        plane=(64, 64),
        rows=(2, 40, 3, 2),
    )
    case.grid[...] = complex(-0.0, -0.0)
    case.normalization[...] = -0.0
    ref_call, fast_call, path, _ = run_both(case, entry, grid_dtype, block=block)
    assert path == "fast"
    assert_same(ref_call, fast_call)
    touched = _touched(case, entry)
    assert touched.any() and not touched.all()
    grid = fast_call.values["grid"]
    negative_zero = gc.bits(np.array([-0.0], grid.real.dtype))[0]
    for part in (grid.real, grid.imag):
        assert np.all(gc.bits(part[~touched]) == negative_zero)
    if entry == UV:
        assert np.all(gc.bits(grid.imag) == negative_zero)


def _nonfinite_case(name):
    """50 baselines x 4 channels (each channel its own normalization plane)
    within a few cells of the centre of a 32 x 32 grid, one polarization,
    vis = 1 + 1j, with the table and weights of ``name``."""
    m, n_bl, n_chan = 32, 50, 4
    rng = np.random.default_rng(sum(map(ord, name)))
    freq, delta_lm = gc.exact_geometry(m, m, n_chan)
    uvw = np.zeros((1, n_bl, 3))
    uvw[0, :, :2] = rng.uniform(-2.5, 2.5, (n_bl, 2))
    shape = (1, n_bl, n_chan, 1)
    weight = rng.uniform(0.1, 2.0, shape)
    table = gc.kernel_table(7, 10, 1)
    if name == "zero_table":  # norm = 0: inf * 0 = NaN in channel 1
        table[...] = 0.0
        weight[:, :, 1] = np.inf
    elif name == "nan_table":  # NaN kernel values where a stencil reads index 12
        table[12] = np.nan
    else:  # +inf in channel 1, -inf in 2, both in 3 (inf + -inf = NaN)
        weight[:, :, 1] = np.inf
        weight[:, :, 2] = -np.inf
        weight[:, ::2, 3] = np.inf
        weight[:, 1::2, 3] = -np.inf
    planes = (1, n_chan, 1, m, m)
    return gc.Case(
        name=name,
        grid=rng.standard_normal(planes) + 1j * rng.standard_normal(planes),
        normalization=rng.standard_normal(planes[:3]),
        vis=np.full(shape, 1.0 + 1.0j),
        model_vis=np.zeros(shape, complex),
        uvw=uvw,
        frequency_coord=freq,
        frequency_map=np.arange(n_chan, dtype=np.int64),
        time_map=np.zeros(1, np.int64),
        pol_map=np.zeros(1, np.int64),
        weight=weight,
        cgk_1D=table,
        delta_lm=delta_lm,
        support=7,
        oversampling=10,
        interpolation=1,
    )


@pytest.mark.parametrize("block", [64, 0], ids=["R64", "Rformula"])
@pytest.mark.parametrize("grid_dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("name", ["zero_table", "nan_table", "inf_weights"])
@pytest.mark.parametrize("entry", [GRID, UV], ids=["grid", "uv"])
def test_normalization_nan_inf(entry, name, grid_dtype, block):
    """The normalization terms weight * norm are added for every live sample,
    NaN or infinite: NaN and +-inf exactly where the reference has them."""
    case = _nonfinite_case(name)
    ref_call, fast_call, path, _ = run_both(case, entry, grid_dtype, block=block)
    assert path == "fast"
    assert_same(ref_call, fast_call)
    norm = fast_call.values["normalization"][0, :, 0]
    grid = fast_call.values["grid"]
    if name == "zero_table":
        assert np.isnan(norm[1]) and np.isfinite(norm[[0, 2, 3]]).all()
        assert np.isnan(grid[0, 1]).any() and not np.isnan(grid[0, [0, 2, 3]]).any()
    elif name == "nan_table":
        assert np.isnan(norm).any() and np.isnan(grid).any()
    else:
        assert norm[1] == np.inf and norm[2] == -np.inf and np.isnan(norm[3])
        assert np.isfinite(norm[0])


# ---------------------------------------------------------------- invariance
#: The entry and dtype pairs of ``test_bitwise_cases``: (entry, grid, vis).
ISA_VARIANTS = [
    (GRID, g, v) for g in (np.complex64, np.complex128) for v in DTYPES.values()
]
ISA_VARIANTS += [(UV, g, np.complex128) for g in (np.complex64, np.complex128)]
ISA_VARIANTS += [
    (DEGRID, g, v) for g in (np.complex64, np.complex128) for v in DTYPES.values()
]


def _digest(a):
    """The bits of ``a`` (of its parts), NaN elements as 0, hashed."""
    parts = np.ascontiguousarray(a)
    parts = parts.view(parts.real.dtype) if parts.dtype.kind == "c" else parts
    bits = gc.bits(parts).copy()
    bits[np.isnan(parts)] = 0
    return hashlib.sha256(bits.tobytes()).hexdigest()


def _isa_digests(isa):
    """Every suite case and named edge case at R = 100 through every pair of
    ``ISA_VARIANTS``, with the routines of ``isa``: the digests of the written
    arrays by call, and the instruction sets the calls' routines named."""
    out, names = {}, set()
    for spec in (p.values[0] for p in CASES):
        case = _case(spec)
        for entry, grid_dtype, vis_dtype in ISA_VARIANTS:
            call = case.call(entry, grid_dtype, vis_dtype)
            with np.errstate(all="ignore"):
                path, stats = ext._grid_blocked(
                    entry, *call.args, block=100, isa=isa, **call.kwargs
                )
            assert path == "fast"
            names.add(stats["isa"])
            dtypes = (np.dtype(grid_dtype).name, np.dtype(vis_dtype).name)
            key = "/".join(map(str, [*spec, entry, *dtypes]))
            out[key] = [_digest(call.values[name]) for name in gc.WRITTEN[entry]]
    return out, names


def _has_avx2():
    """Whether this CPU announces AVX2 (Linux x86-64; False elsewhere)."""
    try:
        flags = Path("/proc/cpuinfo").read_text()
    except OSError:
        return False
    return platform.machine().lower() in ("x86_64", "amd64") and " avx2" in flags


def test_isa_invariance():
    """Every suite case and named edge case at R = 100, through every entry
    and dtype of ``test_bitwise_cases``: the bits (NaN-aware) of
    ``isa="best"`` equal those of ``isa="generic"``, in this process; the
    calls run the routines their ``isa`` names (``"generic"``, and ``ISA``,
    which is ``"avx2"`` where the CPU has it and ``"generic"`` else)."""
    best, best_names = _isa_digests("best")
    generic, generic_names = _isa_digests("generic")
    assert ext.ISA == fast_grid.ISA == ("avx2" if _has_avx2() else "generic")
    assert best_names == {ext.ISA}
    assert generic_names == {"generic"}
    assert len(best) == 10 * len(CASES)
    assert best == generic


def test_the_isa_option():
    """``bind(entry)`` and ``bind(entry, isa="best")`` are the module's
    entries; another ``isa`` raises ``ValueError``, there and in the
    extension's entries; a call with an ``isa`` keyword, which the reference
    does not take, runs the reference and raises its error."""
    for entry in gc.ENTRIES:
        assert fast_grid.bind(entry) is fast_grid.bind(entry, isa="best")
        assert fast_grid.bind(entry) is getattr(fast_grid, entry)
    message = (
        r"^isa='avx512': expected 'best' \(the best instruction set of the CPU\) "
        r"or 'generic' \(the baseline routines\)$"
    )
    with pytest.raises(ValueError, match=message):
        fast_grid.bind(GRID, isa="avx512")
    with pytest.raises(ValueError, match=message):
        ext.anti_alias_grid(isa="avx512")
    with pytest.raises(ValueError, match=message):
        ext._grid_blocked(GRID, isa="avx512")
    with pytest.raises(ValueError, match="is not an entry of"):
        fast_grid.bind("dft_predict")
    assert ext.anti_alias_grid(isa="generic") == "declined"  # no arguments
    case = _case(CASES[0].values[0])
    for entry in gc.ENTRIES:
        for isa in ("best", "generic"):
            ref_call, fast_call = case.call(entry), case.call(entry)
            error, arrays = gc.outcome(
                functools.partial(getattr(reference, entry), isa=isa), ref_call
            )
            assert error is not None and error[0] == "TypeError"
            fast = functools.partial(fast_grid.bind(entry, isa=isa), isa=isa)
            fast_error, fast_arrays = gc.outcome(fast, fast_call)
            assert fast_error == error
            assert fast_arrays.keys() == arrays.keys()
            for name, array in arrays.items():
                assert gc.same_bits(fast_arrays[name], array), (entry, isa, name)


FP_STATE_RUN = (
    """
import ctypes, json, os, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from tests.unit.kernels import grid_cases as gc
from astroviper._kernels.fast.grid import _grid_fast_ext as ext
from astroviper.processing_functions.imaging.gridders.anti_alias_grid_cpp import (
    _anti_alias_grid_ext as reference,
)

"""
    + fp_env.SOURCE
    + """


def in_state(state, function, call):
    mxcsr(state)
    try:
        return function(call)
    finally:
        mxcsr(default)


def same(a, b, entry):
    return all(gc.same_bits(a.values[w], b.values[w], nan_payload=False) for w in gc.WRITTEN[entry])


default = mxcsr()
states = {"default": default, "ftz_daz": default | FLUSH, "toward_zero": default | TOWARD_ZERO}
cpus = len(os.sched_getaffinity(0))
c64, c128 = np.complex64, np.complex128
GRID, UV, DEGRID = gc.ENTRIES
variants = [(GRID, c128, c128), (GRID, c64, c64), (UV, c128, c128), (DEGRID, c128, c128),
            (DEGRID, c64, c64)]
mismatches, sensitive, rows = [], dict.fromkeys(states, 0), 0
with np.errstate(all="ignore"):
    for seed in range(3):
        case = gc.random_case(
            20261131 + seed, "base", support=7 + 2 * seed, oversampling=100,
            interpolation=seed % 2, plane=(64, 64), rows=(3, 40, 3, 2),
        )
        rng = np.random.default_rng(seed)
        # weights and grid cells down to 1e-320: subnormal terms, sums and products
        case.weight = case.weight * 10.0 ** rng.uniform(-320, 0, case.weight.shape)
        case.grid = case.grid * 10.0 ** rng.uniform(-315, 0, case.grid.shape)
        for entry, grid_dtype, vis_dtype in variants:
            oracle = {}
            for name, state in states.items():
                oracle[name] = case.call(entry, grid_dtype, vis_dtype)
                in_state(state, lambda c: c.run(getattr(reference, entry)), oracle[name])
                sensitive[name] += not same(oracle[name], oracle["default"], entry)
                for threads in (1, 4):
                    fast = case.call(entry, grid_dtype, vis_dtype, threads=threads)
                    path, stats = in_state(
                        state,
                        lambda c: ext._grid_blocked(
                            entry, *c.args, work_cap=False, isa=sys.argv[2], **c.kwargs
                        ),
                        fast,
                    )
                    rows += 1
                    if (path, stats["threads"]) != ("fast", min(threads, cpus)) or not same(
                        fast, oracle[name], entry
                    ):
                        mismatches.append(f"{seed} {entry} {grid_dtype.__name__} {name} {threads}")
print("RESULT", json.dumps({"mismatches": mismatches, "sensitive": sensitive, "rows": rows}))
"""
)


@pytest.mark.skipif(not fp_env.SUPPORTED, reason=fp_env.SKIP_REASON)
def test_floating_point_state_of_the_calling_thread(run_python):
    """The contract's floating-point control state: flush-to-zero with
    denormals-are-zero, or rounding toward zero, set on the calling thread
    only. The fast path at T = 1 and on a team of 4 threads (started for the
    call, so they inherit the caller's state) gives the bits of the reference
    at one thread in the same state, for the three entries on data with
    subnormal weights and grid cells; and each state changes the reference's
    bits somewhere (the test sees it)."""
    root = str(Path(__file__).parents[3])
    out = run_python("-c", FP_STATE_RUN, root, ISA)
    result = json.loads(out.rpartition("RESULT ")[2])
    assert result["rows"] == 3 * 5 * 3 * 2
    assert result["mismatches"] == []
    assert result["sensitive"]["default"] == 0
    assert result["sensitive"]["ftz_daz"] > 0
    assert result["sensitive"]["toward_zero"] > 0
