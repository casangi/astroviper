"""Tests of ``gpu_s``, ``dft=gpu``'s path S on the GPU
(``astroviper._kernels.gpu._dft_s``, reached through ``gpu.bind``).

This file is the home of every ``gpu_s`` test. The calls are the builders
of ``test_dft_fast`` (``fc``), used read only, and this file's own; sizes at
most 256 x 256 pixels and 5,000 samples. The oracle is ``dft=fast``
(``astroviper._kernels.fast.dft.dft_predict``), whose path S writes the
bytes that ``gpu_s`` must write (C3). Results are compared as bytes: of
every array argument and the exception (``fc._outcome``), or of
``vis_data`` as unsigned integers (``fc._words``).

Tests 1-7 touch no device. Their device side is :class:`Twin`, a NumPy
executor with one ufunc per IEEE operation (``np.add``, ``np.subtract``,
``np.multiply``; NumPy never fuses two of them), the oracle of the device
kernels (``cuda/dft_separable.cu``); the fixture ``twin`` puts it in place
of ``_dft_s.executor``, a stub device in place of
``_runtime.require_device`` and a large ``_dft_s._available``. Tests 8-13
run on the device (``_runtime.require_device()``, or they skip), the entry
bound as ``gpu.bind("dft_predict", gpu_min_size=0,
gpu_memory_limit=6442450944, _cpu_isa=<the session's --kernels-isa>)``;
14-16 need no device. Tests 17-25 are the
shares of path S's rows with ``dft=fast`` (``_share``) and the zero-tile skip:
17 and 25 need no device (25 uses the twin), 18-24 run on it. Tests 26-31 are
step 4's, after the merges of L3b (engine O) and L4 (the path ``"gpu"``):
26, 27, 29 and the first of 30 need no device (29 uses the twin), nor the
first of 28 (the twin); the second of 28, the second of 30 and 31 run on
it. Tests 32-37 are fix round 1's (review r1): 32-36 need no device (33, 36
and the second of 35 use the twin); the second of 37 runs on it. Test 38
is the kernels parameter's conversion (the twin), 39 D-M28's and 40 B2's (no
device); of step 5's follow-up D2, 41 runs on it, 42 needs none.

1. Twin's cosine and sine are the fast extension's ``cos_sin_turns`` bit for
   bit on 2^16 structured turns: +-0, ties at k/8, one ulp either side of
   k/4 and k + 1/2, 2^47 to 2^51, subnormals, random.
2. ``_dft_s.plan`` follows ``decide()``: its planes are decide()'s S planes
   by index, each with its samples (summing to the call's), its layout that
   of ``_analyse`` at threads 1 and 0, and its multiply-adds; on a call of
   several model times and channels, with unused rows interleaved and
   permuted maps, the rows, the channels and the blocks' samples are in path
   S's order.
3. C3 with the twin, through ``gpu.bind("dft_predict", gpu_min_size=0)``:
   every case of ``fc.S_CASES`` gives ``dft=fast``'s bytes, on the path
   ``"gpu_s"`` with its trace fields (the empty trivial cases are routed,
   ``"empty"``), at threads 1, 3, 0 and -1, both ``_cpu_isa`` values (in
   process), blocks of 8 and 256 samples, bands of 6 and 64 packed rows and
   both cos/sin variants.
4. Extra path S calls, each with ``dft=fast``'s bytes: an all-zero model
   plane (no components: +0.0 written, NaN kept), NaN visibilities kept and
   rows with a non-finite uvw untouched, -0.0 pixels, unpaired columns,
   2 x 2 model planes, a misaligned vis_data and a misaligned model.
5. Routes, each with ``dft=fast``'s bytes: below the default floor (no
   ``_on_gpu_s``), the fill rule (and its boundary), empty, an ndarray
   subclass, a stub ``_analyse`` without a layout, ``"fit"`` (nothing
   written before ``dft=fast`` runs; the block size halved to fit), and a
   device held by another thread.
6. Errors: a failure of the device side in a block raises ``RuntimeError``
   naming the plane and the block, with ``samples_written``; those samples
   have ``dft=fast``'s bytes and the others are untouched.
7. No environment read in ``_dft_s.py``, ``cuda/dft_separable.cu`` or in
   this file.
8. The device's kernels bit for bit the twin's (uint64 views):
   ``s_column_phasors`` on 256 x 256 structured (v, m) pairs (+-0, k/8 and
   one ulp either side, |v m| up to 2^51 - 1, subnormal m, random) at both
   cos/sin variants, also with the columns strided over the grid;
   ``s_gemm`` on random P (+-0, subnormals, both signs) and B in [-1, 1],
   R, F and n not multiples of the tiles, at the EMU masks 0, 1, 7 and 15;
   ``s_accumulate`` and ``s_finalize`` with 1, 2, 3 and 8 components over
   every correlation pattern (those of fc.S_CASES' planes among them).
9. C3 on the device: every case of ``fc.S_CASES`` at threads 1, 3, 0 and
   -1 and every ``_cpu_isa`` gives dft=fast's bytes, which are the twin's,
   on the path ``"gpu_s"`` with its fields (the empty trivial cases routed,
   ``"empty"``); and on four of them at blocks of 8, 256 and 4096 samples,
   bands of 6 and 64 packed rows, the cos/sin variants g1, g2 and auto and
   the GEMM's EMU masks 0 and 15 (``_variant`` ``"g<v>,emu<m>"``, and the
   "auto" rule with its warp bounds patched to 0).
10. C1 on every case of ``fc.DECIDE_CASES`` whose path is S.
11. Test 4's calls on the device, dft=fast's bytes.
12. A medium call (256 x 256 pixels, 2 polarizations, 5,000 samples, w =
    0, the default sizes): dft=fast's bytes; device_s and host_s recorded
    (informational).
13. A failed launch (the 3rd, or the first of the 8th block): RuntimeError
    with ``samples_written``, the blocks before with dft=fast's bytes, the
    rest untouched, and no device memory left in the pool.
14. The PTX audit at ``ptx_audit.ARCHS`` of every kernel instance (cos/sin
    variants 1 and 2 x EMU masks 0 to 15): its only float arithmetic is
    ``add``, ``sub`` and ``mul`` ``.rn.f64``, and it has no violation.
15. Source rules: the kernels' code has no fma, no rounding-mode intrinsic,
    no single precision, no square root and one division, of integers;
    ``--fmad=false``; and the CPU lines of path S that ``gpu_s`` performs,
    read from the worktree, are pinned with the kernels' and the host's.
16. No CuPy below the floor or the fill: a process that refuses CuPy runs
    path S calls at the default options and at ``gpu_min_size=1``, routed
    to the CPU (cpu_path S), with no CuPy import tried by AstroVIPER and no
    device opened; one bound for ``gpu_s`` (``gpu_min_size=0``) then raises
    RuntimeError with ``samples_written`` 0 and the note, as on the path
    ``"gpu"``, writing nothing.
17. ``_share``: ``"auto"``, ``"off"`` and the fractions in [0, 1] bind; any
    other value (``"x"``, -0.1, 1.5, True, None, NaN) raises ``ValueError``
    naming it.
18. Shares 0, 0.3, 1, ``"off"`` and ``"auto"`` give the unshared call's
    bytes, dft=fast's, on every case of fc.S_CASES whose used rows map to one
    model time and on the medium case, at threads 1, 6 and 0 and every
    ``_cpu_isa``; the trace's rows of the two sides sum to the used rows, and
    a forced share gives the CPU the used rows from round(f n_rows) on.
19. A call whose used rows map to two model times is not shared
    (``share_rule`` ``"times"``).
20. A share that ``decide()`` would not send to path S on the call's planes
    (a stub giving ``("B", ("R",))``, ``("S", (None,))`` or ``"declined"``
    for the share's arguments) never runs on the CPU: the GPU computes every
    row (``"decide"``).
21. A share that declines (a stub ``dft_predict``, nothing written) is
    computed by the GPU after its own rows (``cpu_share_declined``); one that
    raises is raised as ``RuntimeError`` after the GPU's rows, which have
    dft=fast's bytes, the share's rows untouched.
22. Zero tiles: ``s_tile_flags`` is the twin's (+-0 tiles flagged, one
    non-zero or subnormal value not) and ``s_gemm`` with the flags is the
    twin's sums, with and without them; calls with whole zero 64 x 16 tiles
    of P and Q (+0.0 and -0.0 ones, and one of a single non-zero value), a
    4 x 4 plane symmetric in m (Q zero: half its multiply-adds skipped),
    sparse_crop_40x40 and a dense call give the same bytes with the skip on
    and off, dft=fast's, ``zero_tiles`` and ``skipped_mac`` as NumPy counts
    them from ``_pack``'s P and Q, element by element (never above
    ``mac``).
23. Errors and memory: a launch failure in plane 2 of 3, shared and
    unshared (RuntimeError, ``samples_written`` with the share's samples,
    plane 1 with dft=fast's bytes, the later planes' GPU rows untouched, the
    share's thread joined); ``gpu_memory_limit=1`` routes ``"fit"`` (the
    process's first such call logged once); a limit
    between two block sizes' needs gives the smaller block; the pool's
    high-water and the host's tracemalloc peak within GD4 §8 for 2 x 512 x 512
    pixels and 3,000 samples; a forked child raises RuntimeError.
24. Two threads at once give the serial calls' bytes, one of them routed
    ``"device_busy"``.
25. The ``"auto"`` rule (no device): the bounds of the CPU's fraction, the
    0.2 s sides, the calibration (dft.py's, L4's rule, by the call's kind);
    through the twin, an ``"auto"`` share, a calibrated one (its r_s moved),
    the CPU alone (``"share"``) and the GPU alone, and weights that do not
    fit together (``"memory"``), all with dft=fast's bytes.
26. Engine O (L3b): every call with a plane on engine O (the B cases of
    ``fc.DECIDE_CASES`` that ``decide()`` gives one, test_dft_fast_o's O
    grids, its O call and its call of an O and an R plane, a complex64 one)
    runs on dft=fast's own path B, never on a GPU route: C1 at threads 1, 3
    and 0, every ``_cpu_isa``, at ``gpu_min_size=0`` and at the default
    floor. A keyword of the fast extension's options (``isa``, ``_core``,
    ``_engine``, ``_keep``, ``_decision``) is declined (``"arguments"``), the
    reference's TypeError, as dft=fast does: at ``gpu_min_size=0``, at the
    default floor (the decline before the floor's route) and without the
    fast extension.
27. One count: a CPU route after ``decide()`` (engine O, an O and an R
    plane, B and S routed by the fill rule) gives the extension's
    ``dft_predict`` the decision that ``decide(..., _keep=True)`` kept, one
    ``decide()`` a call; below the default floor no ``decide()`` runs.
    dft=fast's bytes.
28. The variant: each block's (VAR, EMU) is dft.py's ``_variant``; on the
    device, blocks of 1, 2, 6 and 16 warps per multiprocessor take the
    "auto" rule's G1, G2, masks 3 and 15 (``"g1"`` forces the variant only,
    ``"g2,emu7"`` both), with dft=fast's bytes.
29. On an FP64 class without measured rates, ``"auto"`` gives the GPU every
    row (``"unrated"``) until a GPU call of the kind, an unshared one too,
    has measured the GPU's rate (L4's rule), that first measure taken as it
    is; a forced share runs on any class.
30. ``_dft_s._available`` is the device's ``available``
    (``_runtime.Device.available``, as dft.py's fit check); a fraction below
    one byte routes ``"fit"``.
31. gpu_s allocates no pinned memory and leaves CuPy's pinned pool's free
    blocks alone (L4's R3), with dft=fast's bytes.
32. The share's bounds and least seconds, its clock, the poll, the pool's
    rounding, the speed of light and the preludes are dft.py's (no copy in
    ``_dft_s``), and a patch of dft.py's reaches gpu_s.
33. L4's calibration rule (review r1's R1 and R2), through the twin: one
    slow wall moves a factor by at most 2, so that it cannot leave "auto" on
    the CPU alone (the review's stub probe: six calls on ``"share"``); a call
    that compiled or loaded a kernel measures no GPU rate; a forced
    ``_variant`` measures nothing; an unshared GPU call measures the GPU's
    rate, keyed by the call's kind. dft=fast's bytes in every call.
34. ``_dft_s.plan`` keeps one array of used rows per model time, read only,
    which the time's planes share.
35. The fill rule tests the shapes' bound of the multiply-adds first: over
    path S's route cases, at fill bounds about the call's multiply-adds and
    the bound, the route of the rule on the analysed planes, with no
    analysis where the bound is below the fill bound; a fill-routed call
    through ``gpu.bind`` analyses no plane.
36. Every exit keeps the count: an error in the share's rule is gpu_s's
    ``RuntimeError`` (``samples_written`` 0, the executor closed); a
    ``KeyboardInterrupt`` in the GPU's blocks is raised as it is, with
    ``samples_written`` and the executor closed, in a shared call once the
    share is joined and counted.
37. The real rule (no engine-R world): fc.DECIDE_CASES keep calls of the
    path ``"gpu"`` (engine R by L3b's rule, w != 0); B-sparse_95 on the
    device, shared with the CPU and at the EMU mask 15, dft=fast's bytes.
38. ``_cpu_isa`` is the ``isa`` of every call of the fast extension on
    gpu_s's route (the call's ``decide``, each plane's ``_pack``, the CPU
    share's ``decide`` and ``dft_predict``; no ``_analyse``, test 42), at
    both values in process, with dft=fast's bytes.
39. D-M28: the CPU-rate model holds to the physical cores and the factors
    are keyed by the kind and the threads: at 24 threads (24 logical CPUs, 12
    cores) one GPU wall at D2's warm factor 0.485 leaves the call shared
    (linear: CPU alone); a CPU-alone state is that of its threads only (a
    6-thread call of the kind shares).
40. B2: gpu_s's fill bound counts the call's threads at most the
    physical cores (24 threads on 24 logical CPUs of 12 cores: 12 threads'
    bound); a count below 1 is one thread.
41. ``_fail_plane`` on gpu_s: the k-th plane begun fails at its first
    launch (shared and unshared): gpu_s's error, ``samples_written``, the
    samples written dft=fast's bytes, the rest untouched; past the planes,
    nothing.
42. One analysis per gpu_s call: the kept decision's ``_layouts()`` are
    ``_analyse``'s (every route case), ``_dft_s.plan`` given it makes the same
    planes, and through ``gpu.bind`` gpu_s calls ``_analyse`` never (the
    twin), with dft=fast's bytes.
43. The GEMM's "auto" EMU mask counts the GEMM's own warps per
    multiprocessor: mask 15 from 6 on an FP64-starved device (3,905 samples
    on the RTX 3090), 0 below and on a full-rate one.
"""

import functools
import importlib
import importlib.resources
import itertools
import json
import logging
import os
import re
import threading
import tracemalloc
import types
from pathlib import Path

import numpy as np
import pytest

from astroviper._kernels.gpu import _dft_s, _runtime
from astroviper._kernels.gpu import dft as gpu
from tests.unit.kernels import ptx_audit
from tests.unit.kernels import test_dft_fast as fc
from tests.unit.kernels import test_dft_fast_o as fo
from tests.unit.kernels.conftest import OPTIONS

ext = pytest.importorskip(
    "astroviper._kernels.fast.dft._dft_fast_ext",
    reason="fast DFT module not built",
    exc_type=ModuleNotFoundError,
)
fastdft = importlib.import_module("astroviper._kernels.fast.dft")

#: The device kernels' source, as installed, and the worktree's CPU sources
#: of path S that they mirror (test 15).
CU = importlib.resources.files("astroviper._kernels.gpu").joinpath(
    "cuda", "dft_separable.cu"
)
FAST_SOURCES = Path(__file__).parents[3] / "src/astroviper/_kernels/fast/dft"
#: The device memory that every GPU call of these tests may use (and CuPy's
#: pool limit in the gates' sessions).
LIMIT = 6442450944

#: The ``_cpu_isa`` of the device tests' entries (the session's
#: ``--kernels-isa``), and the two that the routes are tested at in process.
ISA = OPTIONS["isa"]
CPU_ISAS = ("best", "generic")
#: The cases of fc.S_CASES with nothing to compute.
EMPTY = {
    "trivial_no_polarization",
    "trivial_no_rows",
    "trivial_no_channels",
    "trivial_empty_image",
}
#: (threads, _N_B, _B_R, _variant) of test 3: every value of each, every
#: pair of _N_B and _B_R.
CONFIGS = {
    "t1_b8_r6_g1": (1, 8, 6, "g1"),
    "t3_b256_r64_g2": (3, 256, 64, "g2"),
    "t0_b8_r64_g2": (0, 8, 64, "g2"),
    "tm1_b256_r6_g1": (-1, 256, 6, "g1"),
}
STATS = {"planes", "samples", "mac", "n_b", "band_rows", "var", "emu", "host_s"}
STATS |= {"device_s", "init_s", "compile_s", "samples_written"}
STATS |= {"cpu_share", "gpu_rows", "cpu_rows", "cpu_s", "share_rule"}
STATS |= {"cpu_share_declined", "zero_tiles", "skipped_mac"}


# ---------------------------------------------------------------------------------------------- the twin
_SPLITTER = 134217729.0  # 2^27 + 1
_ROUND_MAGIC = 6755399441055744.0  # 1.5 * 2^52
_TWO_PI = 6.28318530717958647692528676655900577
_SIN = (
    1.58962301576546568060e-10,
    -2.50507477628578072866e-8,
    2.75573136213857245213e-6,
    -1.98412698295895385996e-4,
    8.33333333332211858878e-3,
    -1.66666666666666307295e-1,
)
_COS = (
    -1.13585365213876817300e-11,
    2.08757008419747316778e-9,
    -2.75573141792967388112e-7,
    2.48015872888517045348e-5,
    -1.38888888888730564116e-3,
    4.16666666666665929218e-2,
)


def _round(x):
    """``dft_s_kernels.inc``'s ``round_to_integer``."""
    return np.subtract(np.add(x, _ROUND_MAGIC), _ROUND_MAGIC)


def _horner(z, coefficients):
    """((((c0 z + c1) z + c2) z + c3) z + c4) z + c5, in that order."""
    p = np.multiply(coefficients[0], z)
    for c in coefficients[1:-1]:
        p = np.multiply(np.add(p, c), z)
    return np.add(p, coefficients[-1])


def cos_sin(turns):
    """``dft_s_kernels.inc``'s ``cos_sin_of_turns``, one ufunc per
    operation in its order."""
    reduced = np.subtract(turns, _round(turns))
    quarter = _round(np.multiply(4.0, reduced))
    x = np.multiply(_TWO_PI, np.subtract(reduced, np.multiply(0.25, quarter)))
    z = np.multiply(x, x)
    sin_x = np.add(x, np.multiply(np.multiply(x, z), _horner(z, _SIN)))
    cos_x = np.add(
        np.subtract(1.0, np.multiply(0.5, z)),
        np.multiply(np.multiply(z, z), _horner(z, _COS)),
    )
    abs_quarter = np.abs(quarter)
    cos_quarter = np.subtract(1.0, abs_quarter)
    sin_quarter = np.multiply(quarter, np.subtract(2.0, abs_quarter))
    return (
        np.subtract(np.multiply(cos_quarter, cos_x), np.multiply(sin_quarter, sin_x)),
        np.add(np.multiply(sin_quarter, cos_x), np.multiply(cos_quarter, sin_x)),
    )


def _split(x):
    """Veltkamp's split (``dft_s_kernels.inc``'s ``split``)."""
    t = np.multiply(_SPLITTER, x)
    hi = np.subtract(t, np.subtract(t, x))
    return hi, np.subtract(x, hi)


def reduced_turns(a, b):
    """The turns a b reduced exactly before one rounding
    (``dft_s_kernels.inc``'s ``reduced_turns``)."""
    a_hi, a_lo = _split(a)
    b_hi, b_lo = _split(b)
    p = np.multiply(a, b)
    e = np.subtract(np.multiply(a_hi, b_hi), p)
    e = np.add(np.add(e, np.multiply(a_hi, b_lo)), np.multiply(a_lo, b_hi))
    e = np.add(e, np.multiply(a_lo, b_lo))
    return np.add(np.subtract(p, _round(p)), e)


class Twin:
    """The device side of ``gpu_s`` in NumPy: path S's operations element by
    element, one ufunc per IEEE operation (``_dft_s``'s executor
    interface)."""

    def __init__(self, device):
        self.device = device
        self.compile_s = self.device_s = 0.0
        self.blocks = []  # each block's v (column_phasors)
        self.closed = False

    def put(self, array):
        return np.array(array, copy=True)

    def zeros(self, shape, dtype=np.float64):
        return np.zeros(shape, dtype)

    def get(self, array):
        return np.array(array, copy=True)

    def wait(self):
        pass

    def close(self):
        self.closed = True

    def column_phasors(self, v, m_a, n, F, var, emu):
        """(cos, sin), each (F, n): of v_k m_f (a = v, b = m); the block's
        variant (var, emu) changes no bit."""
        assert v.shape == (n,) and m_a.shape == (F,) and var in (1, 2)
        assert 0 <= emu <= 15
        self.blocks.append(v.copy())
        return cos_sin(reduced_turns(v[None, :], m_a[:, None]))

    def tile_flags(self, A, F, r0, r1, flags):
        """In place on ``flags`` (tiles, k-steps), uint8: 1 where every
        A(r, f) of the 64-row tile of [r0, r1) and the k-step of 16 columns
        has its bits but the sign zero, else 0."""
        tiles, n_k = flags.shape
        assert flags.dtype == np.uint8 and (tiles, n_k) == (
            -(-(r1 - r0) // 64),
            -(-F // 16),
        )
        r = np.arange(r0, r1)
        bits = np.ascontiguousarray(A[r // 6, :, r % 6]).view(np.uint64)
        nonzero = np.zeros((tiles * 64, n_k * 16), bool)
        nonzero[: r1 - r0, :F] = (bits & np.uint64(0x7FFFFFFFFFFFFFFF)) != 0
        flags[...] = ~nonzero.reshape(tiles, 64, n_k, 16).any(axis=(1, 3))

    def gemm(self, A, B, r0, r1, n, F, emu, flags=None):
        """T (r1 - r0, n): the sequential sum from +0.0 over f of RN(A(r, f)
        B[f][k]), A(r, f) at ``[r // 6, f, r % 6]`` (every EMU mask:
        ``dmul_emu`` is ``__dmul_rn`` bit for bit); with ``flags``
        (:meth:`tile_flags`'), a flagged k-step adds nothing to its tile's
        rows, as ``s_gemm`` skips it."""
        assert 0 <= emu <= 15 and B.shape == (F, n)
        r = np.arange(r0, r1)
        a = A[r // 6, :, r % 6]  # (r1 - r0, F)
        t = np.zeros((r1 - r0, n))
        keep = np.ones((r1 - r0, F), bool)
        if flags is not None:
            assert flags.shape == (-(-(r1 - r0) // 64), -(-F // 16))
            keep = flags[(r - r0) // 64][:, np.arange(F) // 16] == 0
        for f in range(F):
            k = keep[:, f]
            t[k] = np.add(t[k], np.multiply(a[k, f : f + 1], B[f][None, :]))
        return t

    def accumulate(self, u, l_kept, t_re, t_im, r0, r1, C, x_re, x_im, n, var):
        """For r in [r0, r1) in order: the row phasor of u_k l_i (a = u, b =
        l), then x_re += c t_re - s t_im and x_im += c t_im + s t_re of
        component r % C."""
        assert u.shape == (n,) and x_re.shape == x_im.shape == (C, n)
        row = None
        for r in range(r0, r1):
            i, c = divmod(r, C)
            if i != row:
                cs, sn = cos_sin(reduced_turns(u, l_kept[i]))
                row = i
            tr, ti = t_re[r - r0], t_im[r - r0]
            x_re[c] = np.add(
                x_re[c], np.subtract(np.multiply(cs, tr), np.multiply(sn, ti))
            )
            x_im[c] = np.add(x_im[c], np.add(np.multiply(cs, ti), np.multiply(sn, tr)))

    def finalize(self, x_re, x_im, corr, n, C, n_pol):
        """The values (n, n_pol, 2): the arithmetic of ``dft_call.hpp``'s
        ``write_samples``; ``corr`` = (components, signs)."""
        idx, sign = corr
        assert idx.dtype == np.int64 and idx.shape == sign.shape == (n_pol, 2)
        out = np.empty((n, n_pol, 2))
        for p in range(n_pol):
            (i_re, i_im), (re_sign, im_sign) = idx[p], sign[p]
            re, im = np.zeros(n), np.zeros(n)
            if i_re >= 0:
                re = np.multiply(re_sign, x_re[i_re])
                im = np.multiply(re_sign, x_im[i_re])
            if i_im >= 0:
                re = np.subtract(re, np.multiply(im_sign, x_im[i_im]))
                im = np.add(im, np.multiply(im_sign, x_re[i_im]))
            out[:, p, 0], out[:, p, 1] = re, im
        return out


class _Device:
    """A stub of ``_runtime.Device`` for the twin."""

    def __init__(self):
        self.id, self.sm_count, self.init_s = 0, 82, 0.0
        self.lock = threading.Lock()
        self.reclaims = 0

    def reclaim(self):
        self.reclaims += 1
        return False


@pytest.fixture
def twin(monkeypatch):
    """The twin in place of the device: ``.device`` (the stub) and
    ``.executors`` (the Twin of each call), ``.kind`` (the executor's class,
    which a test may replace)."""
    state = types.SimpleNamespace(device=_Device(), executors=[], kind=Twin)

    def executor(device):
        assert device is state.device
        state.executors.append(state.kind(device))
        return state.executors[-1]

    monkeypatch.setattr(_dft_s, "executor", executor)
    monkeypatch.setattr(_runtime, "require_device", lambda: state.device)
    monkeypatch.setattr(gpu, "_capability", lambda device: "86")  # the RTX 3090's
    monkeypatch.setattr(_dft_s, "_available", lambda device, limit: (1 << 62, 0))
    return state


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
    """A fresh calibration of the "auto" shares (dft.py's, which gpu_s keys
    by its own kinds) for each test: process state that only the timing
    reads."""
    fresh = gpu._Calibration()
    monkeypatch.setattr(gpu, "_calibration", fresh)
    return fresh


def _sizes(monkeypatch, n_b, b_r):
    monkeypatch.setattr(_dft_s, "_N_B", n_b)
    monkeypatch.setattr(_dft_s, "_B_R", b_r)


def _route(function, make, reports):
    """``(route, outcome)`` of one call: its last report ``(path, fields)``."""
    reports.clear()
    outcome = fc._outcome(function, make)
    assert reports and {k for k, _, _ in reports} == {"dft"}
    return reports[-1][1:], outcome


def _fast(make):
    """dft=fast's outcome of the call ``make`` makes."""
    return fc._outcome(fastdft.dft_predict, make)


def _plan(args, kwargs, threads=None, options=None):
    """``(call, plan, planes)`` of a path S call: dft.py's _bind and _plan,
    then _dft_s.plan with gpu_min_size=0."""
    call, reason = gpu._bind(args, kwargs)
    assert reason is None
    if threads is not None:
        call = call._replace(threads=threads)
    plan = gpu._plan(call)
    options = options or gpu._options(0, None, "auto", "auto", "best", None)
    reason, planes = _dft_s.plan(ext, call, plan, options)
    assert reason is None
    return call, plan, planes


# ---------------------------------------------------------------------------------------------- 1. cos, sin
def _structured_turns():
    """2^16 turns: +-0, ties at k/8, one ulp either side of k/4 and of k +
    1/2, 2^47 to 2^51, subnormals, random."""
    k = np.arange(-64, 65, dtype=np.float64)
    parts = [np.array([0.0, -0.0]), k / 8.0]
    for x in (k / 4.0, k + 0.5):
        parts += [np.nextafter(x, np.inf), np.nextafter(x, -np.inf)]
    big = np.ldexp(1.0, np.arange(47, 52))
    parts += [big, -big, np.nextafter(big, 0.0), big + 0.5, -(big - 0.25)]
    parts += [np.array([5e-324, -5e-324, 2.2250738585072014e-308 / 3, -1e-310])]
    rng = np.random.default_rng(20261122)
    head = np.concatenate(parts)
    tail = 65536 - head.size
    scale = np.ldexp(1.0, rng.integers(-60, 51, tail))
    turns = np.concatenate([head, rng.uniform(-1.0, 1.0, tail) * scale])
    assert turns.size == 65536 and np.isfinite(turns).all()
    return turns


def test_the_twins_cos_sin_is_the_fast_extensions():
    turns = _structured_turns()
    cos, sin = cos_sin(turns)
    cos_ext, sin_ext = ext.cos_sin_turns(turns)
    np.testing.assert_array_equal(
        cos.view(np.uint64), np.asarray(cos_ext).view(np.uint64)
    )
    np.testing.assert_array_equal(
        sin.view(np.uint64), np.asarray(sin_ext).view(np.uint64)
    )


# ---------------------------------------------------------------------------------------------- 2. plan
def _same_layout(a, b):
    """Two layouts of _analyse, the arrays compared bitwise."""
    assert a.keys() == b.keys()
    for key, value in a.items():
        if isinstance(value, np.ndarray):
            assert (
                value.dtype == b[key].dtype and value.tobytes() == b[key].tobytes()
            ), key
        else:
            assert value == b[key], key


def _order_call():
    """2 model times x 3 model channels; 4 times of 7 baselines with
    time_map [1, 0, 1, 0] and five rows with a non-finite uvw interleaved; 5
    channels with frequency_map [2, 0, 2, 1, 0]."""
    call = fc._call(
        fc._sky(40, (2, 3, 2, 10, 12)),
        n_time=4,
        n_baseline=7,
        frequency=(1e11, 1.05e11, 1.1e11, 1.15e11, 1.2e11),
        frequency_map=[2, 0, 2, 1, 0],
        time_map=[1, 0, 1, 0],
    )
    uvw = call["uvw"]
    uvw[0, 1, 0], uvw[1, 3, 1], uvw[2, 0, 2] = np.nan, np.inf, np.nan
    uvw[3, 6, 0], uvw[2, 4, 1] = -np.inf, np.nan
    return call | {"vis_data": fc._vis(call)}


S_PLAN_CASES = [n for n in fc.S_CASES if n not in EMPTY] + ["order"]


def _s_make(name, threads=3):
    if name == "order":
        return fc._given(_order_call, threads=threads)
    return fc._given(fc.S_CASES[name], threads=threads)


@pytest.mark.parametrize("name", S_PLAN_CASES)
def test_the_plan_follows_decide(name):
    args, kwargs = _s_make(name)()
    path, engines = ext.decide(*args, **kwargs)
    assert path == "S"
    layouts = {}
    for threads in (1, 0):
        call, plan, planes = _plan(args, kwargs, threads)
        assert tuple(q.index for q in planes) == tuple(
            p for p, e in enumerate(engines) if e == "S"
        )
        assert sum(q.n for q in planes) == plan.total
        m_chan = call.model.shape[1]
        for q in planes:
            assert (q.a_time, q.a_chan) == divmod(q.index, m_chan)
            assert q.n == plan.samples[q.index] == q.rows.size * q.chans.size
            layout = ext._analyse(
                np.ascontiguousarray(call.model[q.a_time, q.a_chan]),
                call.pol_map,
                call.m,
                threads,
            )
            _same_layout(q.layout, layout)
            _same_layout(q.layout, layouts.setdefault(q.index, q.layout))
            C, R, F = (len(layout[k]) for k in ("components", "rows", "column_a"))
            assert (q.C, q.R, q.F, q.n_packed) == (C, R, F, R * C)
            assert q.mac == 2 * q.n * C * R * F


def test_the_rows_channels_and_samples_are_in_path_s_order(monkeypatch, twin, reports):
    """The rows of each plane are the used rows of its model time in order,
    its channels those of its model channel in order, and the blocks' v the
    scaled v of the samples (rows[s // n_chans], chans[s % n_chans]), with
    dft=fast's bytes."""
    _sizes(monkeypatch, 8, 6)
    make = _s_make("order")
    args, kwargs = make()
    call, plan, planes = _plan(args, kwargs)
    assert len(planes) == 6
    rows = call.uvw.reshape(-1, 3)
    n_baseline = call.uvw.shape[1]
    for q in planes:
        expected = [
            r
            for r in range(rows.shape[0])
            if np.isfinite(rows[r]).all() and call.time_map[r // n_baseline] == q.a_time
        ]
        assert q.rows.dtype == np.int64 and q.rows.tolist() == expected
        assert q.chans.tolist() == [
            c for c in range(call.frequency.size) if call.frequency_map[c] == q.a_chan
        ]
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert route[0] == "gpu_s" and outcome == _fast(make)
    (executor,) = twin.executors
    blocks = iter(executor.blocks)
    for q in planes:
        s = np.arange(q.n)
        r, c = q.rows[s // q.chans.size], q.chans[s % q.chans.size]
        v = np.multiply(rows[r, 1], np.divide(call.frequency[c], fc.C))
        got = np.concatenate([next(blocks) for _ in range(-(-q.n // 8))])
        np.testing.assert_array_equal(got.view(np.uint64), v.view(np.uint64))
    assert next(blocks, None) is None


# ---------------------------------------------------------------------------------------------- 3. C3
def _check_stats(fields, planes, n_b, b_r, var):
    assert set(fields) == STATS
    assert fields["planes"] == len(planes)
    assert fields["samples"] == fields["samples_written"] == sum(q.n for q in planes)
    assert fields["mac"] == sum(q.mac for q in planes)
    computed = any(q.C for q in planes)
    assert (fields["n_b"], fields["band_rows"]) == (n_b, b_r)
    assert (fields["var"], fields["emu"]) == ((var, 0) if computed else (None, None))
    assert fields["init_s"] == fields["compile_s"] == 0.0


@pytest.mark.parametrize("cpu_isa", CPU_ISAS)
@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("name", fc.S_CASES)
def test_gpu_s_writes_path_s_bytes(monkeypatch, twin, reports, name, config, cpu_isa):
    threads, n_b, b_r, variant = CONFIGS[config]
    _sizes(monkeypatch, n_b, b_r)
    make = _s_make(name, threads)
    assert ext.decide(*make()[0])[0] == "S"
    bound = gpu.bind("dft_predict", gpu_min_size=0, _variant=variant, _cpu_isa=cpu_isa)
    route, outcome = _route(bound, make, reports)
    assert outcome == _fast(make)
    if name in EMPTY:
        assert route == ("routed", {"reason": "empty", "cpu_path": "S"})
        assert twin.executors == []
        return
    assert route[0] == "gpu_s" and len(twin.executors) == 1 and twin.executors[0].closed
    planes = _plan(*make(), threads)[2]
    _check_stats(route[1], planes, n_b, b_r, int(variant[1]))


# ---------------------------------------------------------------------------------------------- 4. extra calls
def _initial(call, value=5.0 - 1.0j):
    """A vis_data of the call's shape, every value ``value``, a few with a
    NaN part (real, imaginary, both)."""
    vis = fc._vis(call) + value
    flat = vis.reshape(-1)
    flat[[1, 7, 12]] = [np.nan, complex(1.0, np.nan), complex(np.nan, np.nan)]
    return vis


def _zero_plane():
    """Model channel 1 all zero (no components) beside a dense channel 0."""
    model = fc._sky(31, (1, 2, 2, 12, 10))
    model[0, 1] = 0.0
    call = fc._call(model, frequency=(1e11, 1.1e11), frequency_map=[0, 1])
    return call | {"vis_data": _initial(call)}


def _nan_vis_and_unused_rows():
    call = fc._call(fc._stokes_i(32, 14, 16), n_baseline=20)
    uvw = call["uvw"]
    uvw[0, 2, 0], uvw[0, 5, 1], uvw[1, 9, 2], uvw[1, 11] = (
        np.nan,
        np.inf,
        np.nan,
        -np.inf,
    )
    return call | {"vis_data": _initial(call, 2.0 + 3.0j)}


def _minus_zero_pixels():
    model = fc._sky(33, (1, 1, 2, 16, 14), complex_values=True)
    model[0, 0, :, 3] = -0.0
    model[0, 0, :, :, 5] = complex(-0.0, -0.0)
    model[0, 0, 1, 7, 2] = complex(-0.0, 0.0)
    call = fc._call(model)
    return call | {"vis_data": fc._vis(call)}


def _unpaired():
    call = fc._call(fc._sky(34, (1, 1, 2, 12, 15)), m_offset=0.3)
    return call | {"vis_data": fc._vis(call, np.complex64)}


def _planes_2x2():
    call = fc._call(
        fc._sky(35, (2, 2, 2, 10, 12), complex_values=True),
        n_time=4,
        frequency=(1e11, 1.2e11, 1.1e11),
        frequency_map=[1, 0, 1],
        time_map=[0, 1, 1, 0],
    )
    return call | {"vis_data": fc._vis(call)}


def _misaligned():
    call = fc._call(fc._sky(36, (1, 2, 2, 12, 10)), frequency=(1e11, 1.1e11))
    call |= {"frequency_map": np.arange(2, dtype=np.int64)}
    call = call | {"vis_data": fc._misaligned(_initial(call))}
    return call | {"model": fc._misaligned(call["model"])}


EXTRA = {
    "zero_plane": _zero_plane,
    "nan_vis_and_unused_rows": _nan_vis_and_unused_rows,
    "minus_zero_pixels": _minus_zero_pixels,
    "unpaired_columns": _unpaired,
    "planes_2x2": _planes_2x2,
    "misaligned_vis_and_model": _misaligned,
}


@pytest.mark.parametrize(
    "sizes", ((8, 6, "g1"), (None, None, "auto")), ids=("b8", "default")
)
@pytest.mark.parametrize("name", EXTRA)
def test_extra_calls_write_path_s_bytes(monkeypatch, twin, reports, name, sizes):
    n_b, b_r, variant = sizes
    if n_b is not None:
        _sizes(monkeypatch, n_b, b_r)
    make = fc._given(EXTRA[name])
    assert ext.decide(*make()[0])[0] == "S"
    bound = gpu.bind("dft_predict", gpu_min_size=0, _variant=variant)
    route, outcome = _route(bound, make, reports)
    assert route[0] == "gpu_s" and outcome == _fast(make)
    args = make()[0]
    planes = _plan(args, {})[2]
    _check_stats(route[1], planes, _dft_s._N_B, _dft_s._B_R, 1)
    before = make()[0][1]
    after = np.frombuffer(outcome[0][1], before.dtype).reshape(before.shape)
    nan = np.isnan(before.real) | np.isnan(before.imag)
    assert fc._words(after[nan]).tobytes() == fc._words(before[nan]).tobytes()
    if name == "zero_plane":  # channel 1: model channel 1, without components
        assert [q.C for q in planes] == [2, 0] and nan[:, :, 1].any()
        assert not fc._words(after[:, :, 1][~nan[:, :, 1]]).any()  # +0.0, +0.0
        assert fc._words(after[:, :, 0][~nan[:, :, 0]]).any()
    if name == "nan_vis_and_unused_rows":
        unused = ~np.isfinite(args[2]).all(axis=2)
        assert unused.sum() == 4
        assert fc._words(after[unused]).tobytes() == fc._words(before[unused]).tobytes()


# ---------------------------------------------------------------------------------------------- 5. routes
def _routed(reason):
    return ("routed", {"reason": reason, "cpu_path": "S"})


def _fast_with(**entries):
    """The fast extension with some entries replaced."""
    names = ("DECLINED", "ISA", "dft_predict", "decide", "_analyse", "_pack")
    return types.SimpleNamespace(**{n: getattr(ext, n) for n in names} | entries)


def test_below_the_default_floor_no_gpu_s(monkeypatch, twin, reports):
    monkeypatch.setattr(gpu, "_on_gpu_s", lambda *a: pytest.fail("_on_gpu_s"))
    make = _s_make("invariance")
    route, outcome = _route(gpu.dft_predict, make, reports)
    assert route == _routed("floor") and outcome == _fast(make)


def test_the_fill_rule(twin, reports):
    make = _s_make("invariance")
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=1), make, reports)
    assert route == _routed("fill") and outcome == _fast(make)
    assert twin.executors == []


@pytest.mark.parametrize("above", (0, 1), ids=("at_the_bound", "above_the_bound"))
def test_the_fill_rule_at_its_bound(monkeypatch, twin, reports, above):
    """With _MIN_SECONDS 1 and one thread, the CPU's work is _CPU_MAC_RATE:
    gpu_s from multiply-adds equal to it, the CPU below."""
    make = _s_make("invariance", threads=1)
    mac = sum(q.mac for q in _plan(*make())[2])
    monkeypatch.setattr(_dft_s, "_MIN_SECONDS", 1.0)
    monkeypatch.setattr(_dft_s, "_CPU_MAC_RATE", float(mac + above))
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=1), make, reports)
    assert outcome == _fast(make)
    if above:
        assert route == _routed("fill")
    else:
        assert route[0] == "gpu_s"


def test_an_empty_call(twin, reports):
    make = _s_make("trivial_no_channels")
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert route == _routed("empty") and outcome == _fast(make)


class _Subclass(np.ndarray):
    pass


def test_an_ndarray_subclass(twin, reports):
    def subclass_model():
        call = fc.S_CASES["invariance"]()
        return call | {"model": call["model"].view(_Subclass)}

    make = fc._given(subclass_model)
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert route == _routed("types") and outcome == _fast(make)


def test_no_layout(monkeypatch, twin, reports):
    """Without a kept decision (a decide that keeps none: gpu_s then analyses
    the planes itself), ``_analyse`` giving no layout routes ``"layout"``,
    dft=fast's bytes. (With the decision gpu_s takes its layouts: test 42.)"""

    def decide(*args, _keep=False, **kwargs):
        path, engines = ext.decide(*args, **kwargs)
        return (path, engines, None) if _keep else (path, engines)

    fast = _fast_with(_analyse=lambda *a, **k: None, decide=decide)
    monkeypatch.setattr(gpu, "_fast_ext", lambda: fast)
    make = _s_make("invariance")
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert route == _routed("layout") and outcome == _fast(make)
    assert twin.executors == []


def test_a_call_that_does_not_fit(monkeypatch, twin, reports):
    """No plane fits in blocks of 8 samples: one reclaim, nothing written,
    then dft=fast runs the call."""
    seen = []

    def predict(*args, **kwargs):
        seen.append(args[1].tobytes())
        return ext.dft_predict(*args, **kwargs)

    monkeypatch.setattr(gpu, "_fast_ext", lambda: _fast_with(dft_predict=predict))
    make = _s_make("invariance")
    args, kwargs = make()
    planes = _plan(args, kwargs)[2]
    limit = min(_dft_s.need(q, 8, 3) for q in planes) - 1
    monkeypatch.setattr(_dft_s, "_available", lambda device, l: (limit, 0))
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert route == _routed("fit") and outcome == _fast(make)
    assert seen == [make()[0][1].tobytes()] and twin.device.reclaims == 1


def test_the_block_size_halves_to_fit(monkeypatch, twin, reports):
    _sizes(monkeypatch, 256, 64)
    make = _s_make("invariance")
    planes = _plan(*make())[2]
    available = max(_dft_s.need(q, 64, 3) for q in planes)
    assert available < min(_dft_s.need(q, 128, 3) for q in planes)
    monkeypatch.setattr(_dft_s, "_available", lambda device, limit: (available, 0))
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert route[0] == "gpu_s" and route[1]["n_b"] == 64 and outcome == _fast(make)
    assert twin.device.reclaims == 1


def test_a_device_held_by_another_thread(twin, reports):
    held, release = threading.Event(), threading.Event()

    def hold():
        with twin.device.lock:
            held.set()
            release.wait()

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait()
    try:
        make = _s_make("invariance")
        route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    finally:
        release.set()
        thread.join()
    assert route == _routed("device_busy") and outcome == _fast(make)
    assert twin.executors == []


# ---------------------------------------------------------------------------------------------- 6. errors
class _Failing(Twin):
    """A twin whose column phasors fail at the block ``fail_at`` of the
    call (counted from 0 over the planes with components)."""

    fail_at = None

    def column_phasors(self, v, m_a, n, F, var, emu):
        if len(self.blocks) == self.fail_at:
            raise RuntimeError("injected")
        return super().column_phasors(v, m_a, n, F, var, emu)


def _two_planes(first_empty):
    """Two model channels of 40 samples each (2 x 20 rows, one channel
    each), or (``first_empty``) model channel 0 without a channel."""
    call = fc._call(
        fc._sky(37, (1, 2, 2, 12, 10)),
        n_baseline=20,
        frequency=(1e11, 1.1e11),
        frequency_map=[1, 1] if first_empty else [0, 1],
    )
    return call | {"vis_data": _initial(call)}


@pytest.mark.parametrize(
    "first_empty, fail_at, where",
    [(True, 1, (1, 1)), (False, 7, (1, 2))],
    ids=("first_plane_block_1", "second_plane_block_2"),
)
def test_a_failure_keeps_the_blocks_written(
    monkeypatch, twin, reports, first_empty, fail_at, where
):
    _sizes(monkeypatch, 8, 6)
    monkeypatch.setattr(_Failing, "fail_at", fail_at)
    twin.kind = _Failing
    make = fc._given(functools.partial(_two_planes, first_empty))
    args, kwargs = make()
    call, plan, planes = _plan(args, kwargs)
    assert [q.index for q in planes] == ([1] if first_empty else [0, 1])
    with pytest.raises(RuntimeError) as e:
        gpu.bind("dft_predict", gpu_min_size=0)(*args, **kwargs)
    assert str(e.value) == (
        f"dft=gpu: gpu_s failed at plane {where[0]} block {where[1]}: injected"
    )
    assert (
        type(e.value.__cause__) is RuntimeError and str(e.value.__cause__) == "injected"
    )
    written = e.value.samples_written
    assert written == 8 * fail_at
    assert reports[-1][1] == "gpu_s" and reports[-1][2]["samples_written"] == written
    _assert_written(make, args[1], planes, written)


def _assert_written(make, vis, planes, written):
    """The first ``written`` samples of ``planes`` (in their order) in
    ``vis`` (vis_data after the call) have dft=fast's bytes; every other
    value is the initial one."""
    full = make()[0]
    fastdft.dft_predict(*full)
    expected, initial = full[1], make()[0][1]
    vis = vis.reshape(-1, vis.shape[2], vis.shape[3])
    want = initial.reshape(vis.shape).copy()
    left = written
    for q in planes:
        s = np.arange(min(left, q.n))
        r, c = q.rows[s // q.chans.size], q.chans[s % q.chans.size]
        want[r, c] = expected.reshape(vis.shape)[r, c]
        left -= s.size
    np.testing.assert_array_equal(fc._words(vis), fc._words(want))


# ---------------------------------------------------------------------------------------------- 7. no environment
def test_no_environment_read_in_the_new_files():
    banned = (
        "os." + "environ",
        "get" + "env",
        "environ" + ".get",
        "set" + "env",
        "put" + "env",
    )
    for path in (Path(_dft_s.__file__), Path(__file__), CU):
        text = path.read_text(encoding="utf-8")
        for name in banned:
            assert name not in text, (path.name, name)


# ==================================================================================================== the device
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


def _assert_bitwise(got, want):
    assert got.shape == want.shape
    np.testing.assert_array_equal(
        np.ascontiguousarray(got).view(np.uint64),
        np.ascontiguousarray(want).view(np.uint64),
    )


def _check_device_stats(device, fields, planes, n_b, b_r, emu):
    assert set(fields) == STATS
    assert fields["planes"] == len(planes)
    assert fields["samples"] == fields["samples_written"] == sum(q.n for q in planes)
    assert fields["mac"] == sum(q.mac for q in planes)
    computed = any(q.C for q in planes)
    assert (fields["n_b"], fields["band_rows"]) == (n_b, b_r)
    assert fields["emu"] == (emu if computed else None)
    assert (fields["var"] in (1, 2)) == computed
    assert fields["init_s"] == device.init_s and fields["compile_s"] >= 0.0
    assert (fields["device_s"] > 0.0) == computed


# ---------------------------------------------------------------------------------------------- 8. element kernels
def _column_inputs():
    """256 v and 256 m whose 65,536 products v m hold +-0, k/8 and one ulp
    either side of it (v = +-1), |v m| up to 2^51 - 1 (v = 2^51 - 1, m = 1),
    subnormal m (and subnormal products), and random values."""
    rng = np.random.default_rng(20261123)
    k = np.arange(-7, 8, dtype=np.float64) / 8.0
    m = [
        np.array([0.0, -0.0, 1.0, -1.0]),
        k,
        np.nextafter(k, 1.0),
        np.nextafter(k, -1.0),
    ]
    m += [np.array([5e-324, -5e-324, 2.2250738585072014e-308 / 3, -1e-310])]
    m = np.concatenate(m)
    m = np.concatenate([m, rng.uniform(-1.0, 1.0, 256 - m.size)])
    big = 2.0**51 - 1.0
    v = [np.array([0.0, -0.0, 1.0, -1.0, 0.5, -2.0, big, -big])]
    v = np.concatenate([*v, np.ldexp(1.0, np.arange(-20, 51, 10))])
    tail = 256 - v.size
    scale = np.ldexp(1.0, rng.integers(-30, 50, tail))
    v = np.concatenate([v, rng.uniform(-1.0, 1.0, tail) * scale])
    assert v.size == m.size == 256 and np.isfinite(v).all() and np.isfinite(m).all()
    assert np.abs(m).max() == 1.0 and np.abs(v).max() == big
    return v, m


@pytest.mark.parametrize("grid_y", (None, 7), ids=("one_column_a_block", "strided"))
@pytest.mark.parametrize("var", (1, 2))
def test_the_column_phasors_are_the_twins(device, monkeypatch, var, grid_y):
    """``s_column_phasors<VAR>`` on the 256 x 256 (v, m) pairs, bitwise the
    twin's; also with 7 blocks along y striding over the 256 columns."""
    if grid_y is not None:
        monkeypatch.setattr(_dft_s, "_GRID_Y", grid_y)
    v, m = _column_inputs()
    cuda = _dft_s._Cuda(device)
    try:
        cos, sin = cuda.column_phasors(cuda.put(v), cuda.put(m), v.size, m.size, var, 0)
        cuda.wait()
        got = cuda.get(cos), cuda.get(sin)
    finally:
        cuda.close()
    want = Twin(device).column_phasors(v, m, v.size, m.size, var, 0)
    for g, w in zip(got, want, strict=True):
        _assert_bitwise(g, w)


def _gemm_inputs(R=77, F=37, n=133):
    """P (R rows padded to 6, F columns, in _pack's order) of values with
    exponents from the subnormals to 2^1000 or of 1e-3, both signs, +-0 among
    them; B (F, n) in [-1, 1] with 0, -0 and +-1."""
    rng = np.random.default_rng(20261124)
    shape = (-(-R // 6), F, 6)
    wide = rng.standard_normal(shape) * np.ldexp(1.0, rng.integers(-1074, 1000, shape))
    P = np.where(rng.random(shape) < 0.5, wide, rng.standard_normal(shape) * 1e-3)
    P[rng.random(shape) < 0.05] = 0.0
    P[rng.random(shape) < 0.05] = -0.0
    assert (np.abs(P[P != 0]) < 2.2250738585072014e-308).any()  # subnormals
    B = rng.uniform(-1.0, 1.0, (F, n))
    B.reshape(-1)[:4] = [0.0, -0.0, 1.0, -1.0]
    return P, B, R


@pytest.mark.parametrize("emu", (0, 1, 7, 15))
def test_the_gemm_is_the_twins(device, emu):
    """``s_gemm<EMU>`` with R = 77 packed rows (not a multiple of 6 or 64),
    F = 37 (not a multiple of 16) and n = 133 (not a multiple of 64), on
    bands from row 0, from inside a micro-panel and across two row tiles:
    bitwise the twin's sequential sums, whatever columns form their products
    on the integer pipe."""
    P, B, R = _gemm_inputs()
    F, n = B.shape
    cuda, twin = _dft_s._Cuda(device), Twin(device)
    try:
        d_p, d_b = cuda.put(P), cuda.put(B)
        for r0, r1 in ((0, R), (5, 70), (64, R), (6, 12)):
            t = cuda.gemm(d_p, d_b, r0, r1, n, F, emu)
            cuda.wait()
            _assert_bitwise(cuda.get(t), twin.gemm(P, B, r0, r1, n, F, emu))
    finally:
        cuda.close()


def _patterns(C):
    """Every correlation of C components: (re, im, re_sign, im_sign), each
    part a component or none (-1), each sign +-1."""
    parts = range(-1, C)
    return list(itertools.product(parts, parts, (1.0, -1.0), (1.0, -1.0)))


def test_the_patterns_cover_the_correlations_of_the_cases():
    """The correlations of every plane of fc.S_CASES, by their parts and
    signs, are among :func:`_patterns`' (those of test 8's finalize)."""
    covered = {(a >= 0, b >= 0, s, t) for a, b, s, t in _patterns(8)}
    seen = set()
    for name in S_PLAN_CASES:
        for q in _plan(*_s_make(name)())[2]:
            for a, b, s, t in q.layout["correlations"]:
                assert a < 8 and b < 8
                seen.add((a >= 0, b >= 0, s, t))
    assert seen <= covered and len(seen) >= 3


@pytest.mark.parametrize("var", (1, 2))
@pytest.mark.parametrize("C", (1, 2, 3, 8))
def test_the_sums_and_correlations_are_the_twins(device, C, var):
    """``s_accumulate<VAR>`` over 5 kept rows of C components in three bands
    (the second starting inside a kept row when C > 1), onto non-zero sums,
    then ``s_finalize`` with every correlation of C components: bitwise the
    twin's."""
    rng = np.random.default_rng(1000 + C)
    n, R = 133, 5
    head = [0.0, -0.0, 2.0**51 - 1.0, -(2.0**50), 1.0]
    tail = rng.uniform(-1.0, 1.0, n - 5) * 10.0 ** rng.uniform(-3, 7, n - 5)
    u = np.concatenate([head, tail])
    l_kept = np.array([0.0, -3e-3, 5e-324, 0.25, -0.999])
    n_packed = R * C
    t_re, t_im = rng.standard_normal((2, n_packed, n)) * 1e-3
    x0 = rng.standard_normal((2, C, n))
    bands = ((0, 1), (1, n_packed - 1), (n_packed - 1, n_packed))
    corr = _patterns(C)
    idx = np.array([c[:2] for c in corr], np.int64)
    sign = np.array([c[2:] for c in corr], np.float64)
    cuda, twin = _dft_s._Cuda(device), Twin(device)
    x_re, x_im = x0[0].copy(), x0[1].copy()
    try:
        d_u, d_l = cuda.put(u), cuda.put(l_kept)
        d_re, d_im = cuda.put(x_re), cuda.put(x_im)
        for r0, r1 in bands:
            args = (cuda.put(t_re[r0:r1]), cuda.put(t_im[r0:r1]), r0, r1, C)
            cuda.accumulate(d_u, d_l, *args, d_re, d_im, n, var)
            twin.accumulate(
                u, l_kept, t_re[r0:r1], t_im[r0:r1], r0, r1, C, x_re, x_im, n, var
            )
        d_out = cuda.finalize(
            d_re, d_im, (cuda.put(idx), cuda.put(sign)), n, C, len(corr)
        )
        cuda.wait()
        got = cuda.get(d_re), cuda.get(d_im), cuda.get(d_out)
    finally:
        cuda.close()
    want = x_re, x_im, twin.finalize(x_re, x_im, (idx, sign), n, C, len(corr))
    for g, w in zip(got, want, strict=True):
        _assert_bitwise(g, w)


# ---------------------------------------------------------------------------------------------- 9. C3 on the device
@pytest.mark.parametrize("cpu_isa", CPU_ISAS)
@pytest.mark.parametrize("threads", (1, 3, 0, -1))
@pytest.mark.parametrize("name", fc.S_CASES)
def test_gpu_s_on_the_device_writes_path_s_bytes(
    device, monkeypatch, reports, name, threads, cpu_isa
):
    """dft=fast's bytes, which the twin's are; the path ``"gpu_s"`` with its
    fields (the empty trivial cases routed, ``"empty"``)."""
    make = _s_make(name, threads)
    bound = _on_device(_cpu_isa=cpu_isa)
    route, outcome = _route(bound, make, reports)
    assert outcome == _fast(make)
    if name in EMPTY:
        assert route == _routed("empty")
        return
    assert route[0] == "gpu_s"
    planes = _plan(*make(), threads)[2]
    _check_device_stats(device, route[1], planes, _dft_s._N_B, _dft_s._B_R, 0)
    with monkeypatch.context() as patch:
        patch.setattr(_dft_s, "executor", Twin)
        twin_route, twin_outcome = _route(bound, make, reports)
    assert twin_route[0] == "gpu_s" and twin_outcome == outcome


KNOB_CASES = (
    "dtype_complex128_complex64",
    "pol_map_permuted",
    "depth_blocked",
    "sparse_crop_40x40",
)


@pytest.mark.parametrize("emu", (0, 15))
@pytest.mark.parametrize("variant", ("g1", "g2", "auto"))
@pytest.mark.parametrize("b_r", (6, 64))
@pytest.mark.parametrize("n_b", (8, 256, 4096))
@pytest.mark.parametrize("name", KNOB_CASES)
def test_no_knob_changes_a_byte(
    device, monkeypatch, reports, name, n_b, b_r, variant, emu
):
    """The block size, the band, the cos/sin variant and the GEMM's EMU mask:
    dft=fast's bytes at every value. ``_variant`` forces the variant and the
    mask (``"g1,emu15"``, ...); ``"auto"`` takes dft.py's rule for the
    variant, its warp bound patched to 0 so that every block takes G2, and
    ``_dft_s._gemm_emu`` (patched to the mask) for the GEMM's."""
    _sizes(monkeypatch, n_b, b_r)
    if variant == "auto":
        monkeypatch.setattr(gpu, "_G2_WARPS", 0)
        monkeypatch.setattr(_dft_s, "_gemm_emu", lambda device, n: emu)
        option = "auto"
    else:
        option = f"{variant},emu{emu}"
    make = _s_make(name)
    route, outcome = _route(_on_device(_variant=option), make, reports)
    assert route[0] == "gpu_s" and outcome == _fast(make)
    planes = _plan(*make())[2]
    _check_device_stats(device, route[1], planes, n_b, b_r, emu)
    assert route[1]["var"] == (2 if variant == "auto" else int(variant[1]))


# ---------------------------------------------------------------------------------------------- 10. C1, path S cases
S_DECIDE = tuple(name for name, (_, path) in fc.DECIDE_CASES.items() if path == "S")


@pytest.mark.parametrize("name", S_DECIDE)
def test_c1_on_every_path_s_case(device, reports, name):
    make = fc.DECIDE_CASES[name][0]
    route, outcome = _route(_on_device(), make, reports)
    assert outcome == _fast(make)
    assert route[0] == "gpu_s" or route == _routed("empty")


# ---------------------------------------------------------------------------------------------- 11. extra calls
@pytest.mark.parametrize(
    "sizes", ((8, 6, "g1"), (None, None, "auto")), ids=("b8", "default")
)
@pytest.mark.parametrize("name", EXTRA)
def test_extra_calls_on_the_device(device, monkeypatch, reports, name, sizes):
    """Test 4's calls (no components, NaN kept, rows skipped, -0.0, unpaired
    columns, 2 x 2 planes, misaligned arrays): dft=fast's bytes."""
    n_b, b_r, variant = sizes
    if n_b is not None:
        _sizes(monkeypatch, n_b, b_r)
    make = fc._given(EXTRA[name])
    route, outcome = _route(_on_device(_variant=variant), make, reports)
    assert route[0] == "gpu_s" and outcome == _fast(make)
    planes = _plan(make()[0], {})[2]
    _check_device_stats(device, route[1], planes, _dft_s._N_B, _dft_s._B_R, 0)


# ---------------------------------------------------------------------------------------------- 12. medium case
def _medium():
    """256 x 256 pixels, 2 polarizations, 2 x 2500 rows of one channel at
    w = 0: 5,000 samples."""
    call = fc._call(fc._sky(42, (1, 1, 2, 256, 256)), n_time=2, n_baseline=2500)
    return call | {"vis_data": fc._vis(call)}


def test_the_medium_case(device, reports, record_property):
    make = fc._given(_medium)
    route, outcome = _route(_on_device(), make, reports)
    assert route[0] == "gpu_s" and outcome == _fast(make)
    fields = route[1]
    assert (fields["planes"], fields["samples"]) == (1, 5000)
    record_property("device_s", fields["device_s"])  # informational
    record_property("host_s", fields["host_s"])
    record_property("fields", json.dumps(fields))


# ---------------------------------------------------------------------------------------------- 13. failed launch
@pytest.mark.parametrize(
    "fail_at, where, written",
    [(3, (0, 0), 0), (28, (1, 0), 40), (40, (1, 2), 56)],
    ids=("launch_3", "launch_28_tile_flags", "launch_40"),
)
def test_a_failed_launch(device, monkeypatch, reports, fail_at, where, written):
    """Two planes of 40 samples, blocks of 8 with one band: per plane 2
    launches of the zero-tile flags (P, Q), then 5 launches a block. A launch
    that raises CUDA's error: RuntimeError naming the plane and the block,
    ``samples_written`` = the samples of the blocks before, which have
    dft=fast's bytes, the rest untouched; the pool keeps no memory of the
    call."""
    _sizes(monkeypatch, 8, 64)
    make = fc._given(functools.partial(_two_planes, False))
    args, kwargs = make()
    planes = _plan(args, kwargs)[2]
    assert [(q.index, q.n, q.n_packed) for q in planes] == [(0, 40, 24), (1, 40, 24)]
    errors = device.cp.cuda.runtime.CUDARuntimeError
    launch, launches = _dft_s._launch, []

    def failing(kernel, grid, block, kernel_args):
        launches.append(grid)
        if len(launches) == fail_at:
            raise errors(719)  # cudaErrorLaunchFailure
        launch(kernel, grid, block, kernel_args)

    monkeypatch.setattr(_dft_s, "_launch", failing)
    used = device.pool.used_bytes()
    with pytest.raises(RuntimeError) as e:
        _on_device()(*args, **kwargs)
    cause = e.value.__cause__
    assert type(e.value) is RuntimeError and type(cause) is errors
    assert str(e.value) == (
        f"dft=gpu: gpu_s failed at plane {where[0]} block {where[1]}: {cause}"
    )
    assert e.value.samples_written == written and len(launches) == fail_at
    assert reports[-1][1] == "gpu_s" and reports[-1][2]["samples_written"] == written
    _assert_written(make, args[1], planes, written)
    assert device.pool.used_bytes() == used and device.pool.free_bytes() == 0


# ---------------------------------------------------------------------------------------------- 14. PTX audit
def _audited():
    """Every name of :func:`_dft_s._names` (the cos/sin variants 1 and 2 x
    the EMU masks 0 to 15; ``s_gemm<EMU>`` with its zero-tile skip) and
    ``s_tile_flags``."""
    names = (n for var in (1, 2) for emu in range(16) for n in _dft_s._names(var, emu))
    return tuple(dict.fromkeys((*names, *_dft_s._FLAG_NAMES)))


@pytest.mark.parametrize("arch", ptx_audit.ARCHS)
def test_the_kernels_pass_the_ptx_audit(arch):
    """Only ``.rn`` double additions, subtractions and multiplications among
    the float instructions (beside loads, stores and moves), nothing flushed,
    fused, approximate or a sign operation, no conversion."""
    assert gpu._PRELUDE == ptx_audit.DFT_PRELUDES and len(_audited()) == 22
    ptx = ptx_audit.module_ptx(
        "dft_separable", _audited(), arch, ptx_audit.DFT_PRELUDES
    )
    ops = {".".join(op) for op in ptx_audit.float_ops(ptx)}
    arithmetic = {op for op in ops if op.partition(".")[0] not in ("ld", "st", "mov")}
    assert arithmetic == {"add.rn.f64", "sub.rn.f64", "mul.rn.f64"}, ops
    assert ptx_audit.violations(ptx, cvt=()) == []


# ---------------------------------------------------------------------------------------------- 15. source rules
def _code(text):
    """``text`` without its comments."""
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)


#: The one line of cuda/dft_separable.cu with a division: of integers.
DIVISION = "__device__ __forceinline__ long long idiv(long long a, long long b) { return a / b; }"


def test_the_source_has_only_path_s_operations():
    code = _code(CU.read_text(encoding="utf-8"))
    for word in ("fma", "__fma", "_ru(", "_rd(", "_rz(", "float", "sqrt"):
        assert word not in code, word
    assert [line.strip() for line in code.splitlines() if "/" in line] == [DIVISION]
    assert "--fmad=false" in _runtime.OPTIONS


#: Path S's CPU lines that gpu_s performs (files of FAST_SOURCES), each with the
#: lines of cuda/dft_separable.cu (comments removed) and of _dft_s that perform
#: them: a change of path S's arithmetic fails here until gpu_s follows.
PINS = {
    "split": (
        "src/dft_s_kernels.inc",
        (
            "constexpr double kSplitter = 134217729.0;",
            "inline void split(double x, double& hi, double& lo) {\n"
            "    const double t = kSplitter * x;\n"
            "    hi = t - (t - x);\n"
            "    lo = x - hi;\n"
            "}\n",
        ),
        (
            "constexpr double kSplitter = 134217729.0;",
            "const double t = mul(kSplitter, x);",
            "hi = sub(t, sub(t, x));",
            "lo = sub(x, hi);",
        ),
        (),
    ),
    "reduced_turns": (
        "src/dft_s_kernels.inc",
        (
            "inline double reduced_turns(double a, double a_hi, double a_lo, double b, double b_hi,\n"
            "                            double b_lo) {\n"
            "    const double p = a * b;\n"
            "    const double e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;\n"
            "    return (p - round_to_integer(p)) + e;\n"
            "}\n",
        ),
        (
            "const double p = mul(a, b);",
            "const double e = add(add(add(sub(mul(a_hi, b_hi), p), mul(a_hi, b_lo)), "
            "mul(a_lo, b_hi)), mul(a_lo, b_lo));",
            "return add(sub(p, dft_phasor::round_to_integer(p)), e);",
        ),
        (),
    ),
    "column_phasors": (
        "src/dft_s_kernels.inc",
        (
            "split(lane_v[s], lane_hi[s], lane_lo[s]);",
            "split(m_f, m_hi, m_lo);",
            "reduced_turns(lane_v[s], lane_hi[s], lane_lo[s], m_f, m_hi, m_lo), c, sn);",
        ),
        (
            "dft_s::split(v_k, v_hi, v_lo);",
            "dft_s::split(m_f, m_hi, m_lo);",
            "dft_phasor::cos_sin<VAR>(dft_s::reduced_turns(v_k, v_hi, v_lo, m_f, m_hi, "
            "m_lo), c, s);",
            "cos_out[f * n + k] = c;",
            "sin_out[f * n + k] = s;",
        ),
        (),
    ),
    "row_phasors_and_add_row": (
        "src/dft_s_kernels.inc",
        (
            "    split(l, l_hi, l_lo);\n"
            "    for (i64 k = 0; k < count; ++k) {\n"
            "        double u_hi, u_lo, c, s;\n"
            "        split(u[k], u_hi, u_lo);\n"
            "        cos_sin_of_turns(reduced_turns(u[k], u_hi, u_lo, l, l_hi, l_lo), c, s);\n",
            "    for (i64 k = 0; k < count; ++k) {\n"
            "        x_re[k] += cos_values[k] * t_re[k] - sin_values[k] * t_im[k];\n"
            "        x_im[k] += cos_values[k] * t_im[k] + sin_values[k] * t_re[k];\n"
            "    }\n",
        ),
        (
            "dft_s::split(u_k, u_hi, u_lo);",
            "dft_s::split(l_i, l_hi, l_lo);",
            "dft_phasor::cos_sin<VAR>(dft_s::reduced_turns(u_k, u_hi, u_lo, l_i, l_hi, "
            "l_lo), cs, sn);",
            "X_re[x] = dft_s::add(X_re[x], dft_s::sub(dft_s::mul(cs, tre), "
            "dft_s::mul(sn, tim)));",
            "X_im[x] = dft_s::add(X_im[x], dft_s::add(dft_s::mul(cs, tim), "
            "dft_s::mul(sn, tre)));",
        ),
        (),
    ),
    "the_bands_and_kept_rows": (
        "src/dft_separable.cpp",
        (
            "routines.column_phasors(v, count, layout.m_a.data(), n_columns, column_cos, "
            "column_sin);",
            "width, f0 > 0);",
            "for (i64 r = band; r < band_end; r += n_components) {",
            "const double l = call.l[layout.rows[r / n_components]];",
            "routines.row_phasors(u, count, l, row_cos, row_sin);",
            "routines.add_row(row_cos, row_sin, t_re + local, t_im + local, count,\n"
            "                                     x_re + c * width, x_im + c * width);",
        ),
        (
            "long long i = dft_s::idiv(r0, C), c = r0 - i * C, row = -1;",
            "for (long long r = r0; r < r1; ++r) {",
            "const double l_i = l_kept[i];",
        ),
        (
            "cos, sin = executor.column_phasors(d_v, d_m, n, F, var, emu)",
            "t_re = executor.gemm(d_p, cos, r0, r1, n, F, emu, f_p)",
            "t_im = executor.gemm(d_q, sin, r0, r1, n, F, emu, f_q)",
            "executor.accumulate(d_u, d_l, t_re, t_im, r0, r1, C, x_re, x_im, n, var)",
            'd_l = executor.put(np.ascontiguousarray(call.l[layout["rows"]], np.float64))',
        ),
    ),
    "gemm": (
        "src/dft_s_generic.cpp",
        (
            "tile[r][s] = accumulate ? c[r * ldc + s] : 0.0;",
            "tile[r][s] = tile[r][s] + a_r * b_k[s];",
        ),
        (
            "for (int j = 0; j < 4; ++j) acc[i][j] = 0.0;",
            "acc[i][J] = add(acc[i][J], dft_phasor::mulx<kEmu>(a[i], b));",
            "a_tile[ff][t & 63] = (ff < depth && r_in) ? "
            "A[(panel * F + f) * dft_s::kTileRows + lane] : 0.0;",
            "b_tile[ff][t & 63] = (ff < depth && k_in) ? B[f * n + k_load] : 0.0;",
            "for (int ff = 0; ff < depth; ++ff) {",
            "if (r < r1 && k < n) T[(r - r0) * n + k] = acc[i][j];",
        ),
        (),
    ),
    "write_samples": (
        "include/dft_call.hpp",
        (
            "double re = 0.0, im = 0.0;",
            "if (correlation.re >= 0) {",
            "re = correlation.re_sign * x_re[correlation.re * width + k];",
            "im = correlation.re_sign * x_im[correlation.re * width + k];",
            "if (correlation.im >= 0) {  // i X = -X_im + i X_re",
            "re = re - correlation.im_sign * x_im[correlation.im * width + k];",
            "im = im + correlation.im_sign * x_re[correlation.im * width + k];",
        ),
        (
            "double re = 0.0, im = 0.0;",
            "if (i_re >= 0) {",
            "re = dft_s::mul(sign, X_re[i_re * n + k]);",
            "im = dft_s::mul(sign, X_im[i_re * n + k]);",
            "if (i_im >= 0) {",
            "re = dft_s::sub(re, dft_s::mul(sign, X_im[i_im * n + k]));",
            "im = dft_s::add(im, dft_s::mul(sign, X_re[i_im * n + k]));",
        ),
        (
            "executor.put(np.array([c[:2] for c in corr], np.int64).reshape(n_pol, 2)),",
            "executor.put(np.array([c[2:] for c in corr], np.float64).reshape(n_pol, 2)),",
        ),
    ),
    "scale": (
        "src/dft_separable.cpp",
        (
            "scale[c] = call.frequency[c] / kSpeedOfLight;",
            "u[k] = uvw[0] * factor;",
            "v[k] = uvw[1] * factor;",
        ),
        (),
        (
            "scale = np.divide(call.frequency[chans_k], _dft()._SPEED_OF_LIGHT)",
            "return np.multiply(uvw[rows_k, 0], scale), np.multiply(uvw[rows_k, 1], scale)",
        ),
    ),
}


@pytest.mark.parametrize("step", PINS)
def test_gpu_s_follows_path_s_lines(step):
    path, cpu_lines, cu_lines, host_lines = PINS[step]
    source = FAST_SOURCES / path
    if not source.is_file():
        pytest.skip(f"no fast DFT source at {source}")
    cpu = source.read_text(encoding="utf-8")
    for line in cpu_lines:
        assert line in cpu, line
    code = _code(CU.read_text(encoding="utf-8"))
    for line in cu_lines:
        assert line in code, line
    host = Path(_dft_s.__file__).read_text(encoding="utf-8")
    for line in host_lines:
        assert line in host, line


# ---------------------------------------------------------------------------------------------- 16. no CuPy
#: A process that refuses every CuPy import and records which file asked for
#: one; it runs two path S calls (n x n pixels, argv[2] baselines, seed
#: argv[3]): at the default options (below the floor) and with
#: gpu_min_size=1 (below the fill bound); then one bound for gpu_s
#: (gpu_min_size=0), which raises: no CuPy.
NO_CUPY = r"""
import importlib
import importlib.abc
import importlib.util
import json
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

reports = []
gpu.report_path = lambda kernel, path, **fields: reports.append([path, fields])
n, n_baseline, seed = (int(a) for a in sys.argv[1:4])
rng = np.random.default_rng(seed)
l = np.array([(i - n // 2) * -2e-5 for i in range(n)])
model = rng.uniform(0.0, 1e-3, (1, 1, 2, n, n))
uvw = rng.uniform(-1e3, 1e3, (2, n_baseline, 3))
uvw[..., 2] = 0.0
rest = (np.array([1e11]), np.zeros(1, np.int64), np.zeros(2, np.int64), np.arange(2), l, -l)
for function in (gpu.dft_predict, gpu.bind("dft_predict", gpu_min_size=1)):
    function(model, np.zeros((2, n_baseline, 1, 2), np.complex128), uvw, *rest)
floor_and_fill = [a for a in attempts if a.startswith(PACKAGE)]
vis = np.full((2, n_baseline, 1, 2), 0.25 - 0.5j)
before, error = vis.tobytes(), None
try:  # bound for gpu_s: no CuPy, no device
    gpu.bind("dft_predict", gpu_min_size=0)(model, vis, uvw, *rest)
except RuntimeError as e:
    error = [str(e), e.samples_written, e.__notes__]
print("RESULT", json.dumps({
    "reports": reports,
    "astroviper_attempts": floor_and_fill,
    "error": error,
    "unchanged": vis.tobytes() == before,
    "device": _runtime._device is not None,
    "cupy": "cupy" in sys.modules,
}))
"""


def test_no_cupy_below_the_floor_or_the_fill(run_python):
    output = run_python("-c", NO_CUPY, "16", "9", "20261125")
    result = json.loads(output.rpartition("RESULT ")[2])
    assert result["reports"] == [_routed_list("floor"), _routed_list("fill")]
    assert result["astroviper_attempts"] == []
    message, written, notes = result["error"]  # as on the path "gpu" (test_dft_gpu 8)
    assert message.startswith("CuPy is not available") and written == 0
    assert notes == ["dft=gpu: the call wrote nothing"] and result["unchanged"]
    assert result["device"] is False and result["cupy"] is False


def _routed_list(reason):
    return ["routed", {"reason": reason, "cpu_path": "S"}]


# ==================================================================================================== shares, zero tiles
# ---------------------------------------------------------------------------------------------- 17. _share
SHARE_TEXT = (
    "_share={!r}: expected 'auto', 'off' or the GPU's fraction of the rows, in [0, 1]"
)


@pytest.mark.parametrize("value", ("auto", "off", 0, 1, 0.3, 0.0, 1.0, np.float64(0.5)))
def test_the_share_values_bind(value):
    bound = gpu.bind("dft_predict", _share=value)
    if value == "auto":
        assert bound is gpu.dft_predict
    else:
        assert bound is not gpu.dft_predict and bound.__wrapped__ is gpu.dft_predict
    share = gpu._options(None, None, "auto", value, "best", None).share
    assert share == value and (share in ("auto", "off") or type(share) is float)


@pytest.mark.parametrize("value", ("x", -0.1, 1.5, True, None, float("nan")), ids=repr)
def test_another_share_value_raises(value):
    with pytest.raises(ValueError) as e:
        gpu.bind("dft_predict", _share=value)
    assert type(e.value) is ValueError and str(e.value) == SHARE_TEXT.format(value)


# ---------------------------------------------------------------------------------------------- 18. shares
def _model_times(call):
    """The model times of a call's used rows (a call as fc's builders make
    it)."""
    used = np.isfinite(call["uvw"]).all(axis=2).any(axis=1)
    return np.unique(call["time_map"][used])


#: The path S calls of one model time: fc.S_CASES' (but the empty ones) and
#: the medium case.
ONE_TIME = {
    name: build
    for name, build in fc.S_CASES.items()
    if name not in EMPTY and _model_times(build()).size == 1
} | {"medium": _medium}
SHARES = (0, 0.3, 1, "off", "auto")


def _flat_used(args):
    """The used flat rows of a call (by position), increasing."""
    return np.flatnonzero(np.isfinite(args[2]).all(axis=2).reshape(-1))


def _expected_rows(device, share, args, threads):
    """``(rule, cpu_rows)`` that a share should trace for a one-time call, or
    None when the "auto" rule sends it to the CPU."""
    used = _flat_used(args)
    n_rows = args[2].shape[0] * args[2].shape[1]
    if share == "off":
        return "off", 0
    planes = _plan(args, {})[2]
    mac = sum(q.mac for q in planes)
    rates = _dft_s._rates(device, threads)
    factors = gpu._calibration.get(_key(planes, threads))
    r_s = _dft_s.split_rows(share, n_rows, used, mac, rates, factors)
    if r_s is None:
        return None
    rule = "auto" if share == "auto" else "forced"
    return rule, int(used.size - np.searchsorted(used, r_s))


@pytest.mark.parametrize("cpu_isa", CPU_ISAS)
@pytest.mark.parametrize("threads", (1, 6, 0))
@pytest.mark.parametrize("name", ONE_TIME)
def test_a_share_is_the_unshared_call(device, reports, name, threads, cpu_isa):
    make = fc._given(ONE_TIME[name], threads=threads)
    args = make()[0]
    assert _model_times({"uvw": args[2], "time_map": args[5]}).size == 1
    want = _fast(make)
    route, unshared = _route(_on_device(_share="off", _cpu_isa=cpu_isa), make, reports)
    assert route[0] == "gpu_s" and unshared == want
    used = _flat_used(args)
    for share in SHARES:
        expected = _expected_rows(device, share, args, threads)
        route, got = _route(_on_device(_share=share, _cpu_isa=cpu_isa), make, reports)
        assert got == unshared, share
        if expected is None:  # the "auto" rule's CPU alone
            assert route == _routed("share")
            continue
        fields = route[1]
        assert route[0] == "gpu_s" and set(fields) == STATS
        assert (fields["share_rule"], fields["cpu_rows"]) == expected, share
        assert fields["gpu_rows"] + fields["cpu_rows"] == used.size
        assert fields["cpu_share"] == fields["cpu_rows"] / used.size
        assert fields["samples_written"] == fields["samples"]
        assert fields["cpu_share_declined"] is False
        if fields["cpu_rows"]:
            assert fields["cpu_s"] > 0.0
        else:
            assert fields["cpu_s"] == 0.0


# ---------------------------------------------------------------------------------------------- 19. two model times
@pytest.mark.parametrize("share", (0.5, 0, "auto"), ids=str)
def test_a_call_of_two_model_times_is_not_shared(device, reports, share):
    make = _s_make("order")
    assert _model_times(_order_call()).size == 2
    route, outcome = _route(_on_device(_share=share), make, reports)
    assert route[0] == "gpu_s" and outcome == _fast(make)
    fields = route[1]
    assert (fields["share_rule"], fields["cpu_rows"], fields["cpu_share"]) == (
        "times",
        0,
        0.0,
    )
    assert fields["gpu_rows"] == _flat_used(make()[0]).size


# ---------------------------------------------------------------------------------------------- 20. decide's rule
#: What a stub decide() says of the share's arguments.
SHARE_DECISIONS = {
    "path_b": ("B", ("R",)),
    "other_engines": ("S", (None,)),
    "declined": ("declined", ()),
}


@pytest.mark.parametrize("name", SHARE_DECISIONS)
def test_a_share_that_decide_routes_otherwise_never_runs_on_the_cpu(
    device, monkeypatch, reports, name
):
    make = _s_make("dtype_float64_complex128")
    args, kwargs = make()
    vis = args[1]
    call, plan, planes = _plan(args, kwargs)
    assert len(planes) == 1 and ext.decide(*args)[1] == ("S",)
    n_rows = plan.used.size
    r_s = round(0.5 * n_rows)
    assert ext.decide(*_dft_s._share_arguments(call, r_s, 0)) == ("S", ("S",))
    decided, predicted = [], []

    def decide(*a, **k):
        if a[1] is vis:  # the call's own decision
            return ext.decide(*a, **k)
        decided.append(a[1].shape)
        return SHARE_DECISIONS[name]

    def predict(*a, **k):
        predicted.append(a[1].shape)
        return ext.dft_predict(*a, **k)

    fast = _fast_with(decide=decide, dft_predict=predict)
    monkeypatch.setattr(gpu, "_fast_ext", lambda: fast)
    reports.clear()
    _on_device(_share=0.5)(*args, **kwargs)
    ((_, path, fields),) = reports
    assert path == "gpu_s" and predicted == []
    assert decided == [(1, n_rows - r_s, *vis.shape[2:])]
    assert (fields["share_rule"], fields["cpu_rows"]) == ("decide", 0)
    assert fields["gpu_rows"] == plan.used_rows and fields["cpu_s"] == 0.0
    want = make()[0]
    fastdft.dft_predict(*want)
    assert vis.tobytes() == want[1].tobytes()


# ---------------------------------------------------------------------------------------------- 21. declined, raised
@pytest.mark.parametrize("outcome", ("declined", "raises"))
def test_a_cpu_share_that_declines_is_computed_by_the_gpu(
    device, monkeypatch, reports, outcome
):
    """The invariance call (2 planes of 690 samples, 690 flat rows) in blocks
    of 256 samples, half its rows shared: a share that declines is computed
    by the GPU after its rows, in further blocks; one that raises is raised
    after the GPU's rows."""
    _sizes(monkeypatch, 256, 64)
    make = _s_make("invariance")
    args, kwargs = make()
    vis, initial = args[1], args[1].copy()
    planes = _plan(args, kwargs)[2]
    assert [q.n for q in planes] == [690, 690]
    shares = []

    def predict(*a, **k):  # the share's: nothing written
        assert a[1] is not vis
        shares.append(a[1].shape)
        if outcome == "raises":
            raise ValueError("a stub share")
        return ext.DECLINED

    monkeypatch.setattr(gpu, "_fast_ext", lambda: _fast_with(dft_predict=predict))
    want = make()[0]
    fastdft.dft_predict(*want)
    reports.clear()
    if outcome == "declined":
        _on_device(_share=0.5)(*args, **kwargs)
        ((_, path, fields),) = reports
        assert path == "gpu_s" and shares == [(1, 345, 2, 3)]
        assert fields["cpu_share_declined"] is True and fields["share_rule"] == "forced"
        assert (fields["gpu_rows"], fields["cpu_rows"], fields["cpu_share"]) == (
            690,
            0,
            0.0,
        )
        assert fields["samples_written"] == fields["samples"] == 1380
        assert vis.tobytes() == want[1].tobytes()
        return
    with pytest.raises(RuntimeError) as e:
        _on_device(_share=0.5)(*args, **kwargs)
    assert str(e.value) == (
        "dft=gpu: gpu_s's CPU share (flat rows 345 to 689) raised ValueError: "
        "a stub share"
    )
    assert type(e.value.__cause__) is ValueError and shares == [(1, 345, 2, 3)]
    assert e.value.samples_written == 690  # the GPU's: 345 rows x 2 channels
    got, ref, prior = (
        x.reshape(690, -1) for x in map(fc._words, (vis, want[1], initial))
    )
    np.testing.assert_array_equal(got[:345], ref[:345])
    np.testing.assert_array_equal(got[345:], prior[345:])
    ((_, path, fields),) = reports
    assert path == "gpu_s" and fields["samples_written"] == 690
    assert (fields["cpu_rows"], fields["cpu_share_declined"]) == (345, False)


# ---------------------------------------------------------------------------------------------- 22. zero tiles
def _flags(P, n_packed, F):
    """The zero-tile flags of a P (or Q) of _pack's layout, per band of
    ``_dft_s._B_R`` packed rows, as the twin computes them, and their
    count of tile-steps."""
    bands, tiles = _dft_s._bands(n_packed)
    flags = np.zeros((tiles, -(-F // 16)), np.uint8)
    for r0, r1, o, t in bands:
        Twin(None).tile_flags(P, F, r0, r1, flags[o : o + t])
    return flags


def _zero_tile_inputs():
    """P (R = 200 packed rows, F = 80): flagged tiles of +0.0 (row tile 1 x
    k-steps 1), of -0.0 (1 x 2 and 0 x 3) and (3 x 3, the band's last 8
    rows), unflagged ones of a single non-zero value (2 x 3), of a single
    subnormal (0 x 4) and of a single -5e-324 (3 x 0); B (F, n) in [-1,
    1]."""
    rng = np.random.default_rng(20261126)
    R, F, n = 200, 80, 133
    W = rng.uniform(-1e-3, 1e-3, (R, F))
    W[64:128, 16:32] = 0.0
    W[64:128, 32:48] = -0.0
    W[0:64, 48:64] = -0.0
    W[128:200, 48:64] = 0.0
    W[150, 50] = 2.5e-4
    W[0:64, 64:80] = 0.0
    W[5, 70] = 5e-324
    W[192:200, 0:16] = 0.0
    W[199, 3] = -5e-324
    P = np.zeros((-(-R // 6) * 6, F))
    P[:R] = W
    P = np.ascontiguousarray(
        P.reshape(-1, 6, F).transpose(0, 2, 1)
    )  # [r // 6, f, r % 6]
    return P, rng.uniform(-1.0, 1.0, (F, n)), R


@pytest.mark.parametrize("b_r", (64, 128))
def test_the_tile_flags_and_the_skip_are_the_twins(device, monkeypatch, b_r):
    """``s_tile_flags`` on bands of 64 and 128 rows (two row tiles a band),
    bitwise the twin's; ``s_gemm`` with those flags bitwise the twin's sums
    with and without them (the skip is exact), at EMU masks 0 and 15."""
    monkeypatch.setattr(_dft_s, "_B_R", b_r)
    P, B, R = _zero_tile_inputs()
    F, n = B.shape
    want = _flags(P, R, F)
    expected = np.zeros((4, 5), np.uint8)
    expected[1, 1] = expected[1, 2] = expected[0, 3] = expected[3, 3] = 1
    if b_r == 64:
        np.testing.assert_array_equal(want, expected)
    cuda, twin = _dft_s._Cuda(device), Twin(device)
    try:
        d_p, d_b = cuda.put(P), cuda.put(B)
        flags = cuda.zeros(want.shape, np.uint8)
        bands = _dft_s._bands(R)[0]
        for r0, r1, o, t in bands:
            cuda.tile_flags(d_p, F, r0, r1, flags[o : o + t])
        cuda.wait()
        np.testing.assert_array_equal(cuda.get(flags), want)
        for emu in (0, 15):
            for r0, r1, o, t in bands:
                t_dev = cuda.gemm(d_p, d_b, r0, r1, n, F, emu, flags[o : o + t])
                cuda.wait()
                skipped = twin.gemm(P, B, r0, r1, n, F, emu, want[o : o + t])
                _assert_bitwise(cuda.get(t_dev), skipped)
                _assert_bitwise(skipped, twin.gemm(P, B, r0, r1, n, F, emu))
    finally:
        cuda.close()


def _zero_tile_sky():
    """One real polarization of 200 x 80 pixels, m off the pixel grid (no
    folded pairs: the folded columns are the image columns), so that P = Q
    = W: whole zero 64 x 16 tiles, by rows (row tile 1 at k-steps 1 and 2)
    and by columns (k-step 3 but in row tile 2), of +0.0 and -0.0 (row tile 0
    at k-step 3, row tile 1 at k-step 2), and the tile 2 x 3 of a single
    non-zero value."""
    rng = np.random.default_rng(20261127)
    sky = rng.uniform(1e-4, 1e-3, (1, 1, 1, 200, 80))
    plane = sky[0, 0, 0]
    plane[64:128, 16:32] = 0.0
    plane[64:128, 32:48] = -0.0
    plane[0:64, 48:64] = -0.0
    plane[128:200, 48:64] = 0.0
    plane[150, 50] = 5e-4
    call = fc._call(sky, n_baseline=30, m_offset=0.3, pol_map=[0])
    return call | {"vis_data": fc._vis(call)}


def _symmetric_4x4():
    """One real polarization of 4 x 4 pixels, symmetric in m on mirror pairs
    only (m = (-1.5, -0.5, 0.5, 1.5) cells, no unpaired column): its two
    folded columns have Q = W_a - W_b = +0.0, one tile-step of 4 rows x 2
    columns that skips half of the plane's multiply-adds (review r1's C1:
    counted as 64 x 16 a tile-step, it was 64 times the plane's mac)."""
    sky = fc._sky(46, (1, 1, 1, 4, 4))
    plane = sky[0, 0, 0]
    plane[:, 2:] = plane[:, 1::-1]
    call = fc._call(sky, n_baseline=30, m_offset=0.5, pol_map=[0])
    return call | {"vis_data": fc._vis(call)}


ZERO_TILE_CASES = {
    "zero_tiles": _zero_tile_sky,
    "symmetric_4x4": _symmetric_4x4,
    "sparse_crop_40x40": fc.S_CASES["sparse_crop_40x40"],
    "dense": fc.S_CASES["dtype_float64_complex128"],
}


def _skipped_products(flags, n_packed, F):
    """The products of a P (or Q) of ``n_packed`` rows and F columns that its
    flags skip, element by element: (n_packed, F), True where the element's
    row tile of its band and its k-step are flagged."""
    skip = np.zeros((n_packed, F), bool)
    for r0, r1, o, _ in _dft_s._bands(n_packed)[0]:
        for r in range(r0, r1):
            skip[r] = np.repeat(flags[o + (r - r0) // 64], 16)[:F] != 0
    return skip


def _zero_tile_counts(args):
    """``(skipped, steps, skipped_mac)`` of a call's planes, counted in NumPy
    from ``_pack``'s P and Q (every sample on the GPU): the flagged
    tile-steps, all of them, and the multiply-adds that the flagged ones
    skip, element by element (a band's last row tile and the last k-step may
    hold fewer than 64 x 16)."""
    call, _, planes = _plan(args, {})
    skipped = steps = mac = 0
    for q in planes:
        values = np.ascontiguousarray(call.model[q.a_time, q.a_chan])
        for A in ext._pack(values, q.layout, call.l, call.m, 1):
            flags = _flags(A, q.n_packed, q.F)
            skipped += int(flags.sum())
            steps += flags.size
            mac += q.n * int(
                np.count_nonzero(_skipped_products(flags, q.n_packed, q.F))
            )
    return skipped, steps, mac


@pytest.mark.parametrize("b_r", (64, 128))
@pytest.mark.parametrize("name", ZERO_TILE_CASES)
def test_the_zero_tile_skip_changes_no_byte(device, monkeypatch, reports, name, b_r):
    monkeypatch.setattr(_dft_s, "_B_R", b_r)
    make = fc._given(ZERO_TILE_CASES[name])
    want = _fast(make)
    skipped, steps, skipped_mac = _zero_tile_counts(make()[0])
    if name == "zero_tiles":
        (q,) = _plan(*make())[2]
        assert (q.C, q.R, q.F) == (1, 200, 80)  # the folded columns are the image's
        assert skipped == {64: 8, 128: 8}[b_r] and steps == {64: 40, 128: 40}[b_r]
        # per P and Q: three tile-steps of 64 x 16 and one of the last 8 rows
        assert skipped_mac == 2 * (3 * 64 * 16 + 8 * 16) * q.n
    if name == "symmetric_4x4":
        (q,) = _plan(*make())[2]
        assert (q.C, q.R, q.F, skipped, steps) == (1, 4, 2, 1, 2)  # Q's one tile-step
        assert skipped_mac == 4 * 2 * q.n == q.mac // 2
        assert 64 * 16 * q.n * skipped > q.mac  # the old count
    if name == "dense":
        assert skipped == 0
    outcomes = {}
    for skip in (True, False):
        monkeypatch.setattr(_dft_s, "_ZERO_TILES", skip)
        route, outcomes[skip] = _route(_on_device(_share="off"), make, reports)
        fields = route[1]
        assert route[0] == "gpu_s"
        assert fields["skipped_mac"] <= fields["mac"]
        if skip:
            assert fields["zero_tiles"] == (skipped / steps if steps else 0.0)
            assert fields["skipped_mac"] == skipped_mac
        else:
            assert (fields["zero_tiles"], fields["skipped_mac"]) == (0.0, 0)
    assert outcomes[True] == outcomes[False] == want
    if name == "zero_tiles":
        assert skipped_mac > 0


# ---------------------------------------------------------------------------------------------- 23. errors, memory
def _three_planes():
    """One model time, three model channels of a channel each: 3 planes of
    48 samples (2 x 24 rows), initial values 0.25 - 0.5j."""
    call = fc._call(
        fc._sky(44, (1, 3, 2, 14, 12)),
        frequency=(1e11, 1.1e11, 1.2e11),
        frequency_map=[0, 1, 2],
    )
    return call | {"vis_data": fc._vis(call) + (0.25 - 0.5j)}


@pytest.mark.parametrize("share", ("off", 0.5), ids=str)
def test_a_launch_failure_in_plane_2_of_3(device, monkeypatch, reports, share):
    """The first column-phasor launch of plane 2 (index 1) raises CUDA's
    error; with a share (the flat rows 24 to 47 on the CPU), the share's
    thread is joined before the error is raised and its samples count."""
    make = fc._given(_three_planes)
    args, kwargs = make()
    planes = _plan(args, kwargs)[2]
    assert [(q.index, q.n) for q in planes] == [(0, 48), (1, 48), (2, 48)]
    names = _dft_s._names(1, 0)
    phasors = device.module("dft_separable", names, prelude=gpu._PRELUDE)[names[0]]
    errors = device.cp.cuda.runtime.CUDARuntimeError
    launch, seen = _dft_s._launch, []

    def failing(kernel, grid, block, kernel_args):
        if kernel is phasors:
            seen.append(grid)
            if len(seen) == 2:
                raise errors(719)  # cudaErrorLaunchFailure
        launch(kernel, grid, block, kernel_args)

    monkeypatch.setattr(_dft_s, "_launch", failing)
    want = make()[0]
    fastdft.dft_predict(*want)
    initial = make()[0][1]
    threads, used = threading.active_count(), device.pool.used_bytes()
    reports.clear()
    with pytest.raises(RuntimeError) as e:
        _on_device(_share=share, _variant="g1")(*args, **kwargs)
    cause = e.value.__cause__
    assert type(e.value) is RuntimeError and type(cause) is errors
    assert str(e.value) == f"dft=gpu: gpu_s failed at plane 1 block 0: {cause}"
    split = 48 if share == "off" else 24  # the GPU's flat rows [0, split)
    written = split + 3 * (48 - split)  # plane 1's GPU rows, the share's samples
    assert e.value.samples_written == written
    assert threading.active_count() == threads and device.pool.used_bytes() == used
    got, ref, prior = (
        x.reshape(48, 3, -1) for x in map(fc._words, (args[1], want[1], initial))
    )
    np.testing.assert_array_equal(got[:split, 0], ref[:split, 0])  # plane 1 (channel 0)
    np.testing.assert_array_equal(got[:split, 1:], prior[:split, 1:])  # planes 2 and 3
    np.testing.assert_array_equal(got[split:], ref[split:])  # the share's rows
    ((_, path, fields),) = reports
    assert path == "gpu_s" and fields["samples_written"] == written
    assert fields["cpu_rows"] == 48 - split
    assert fields["share_rule"] == ("off" if share == "off" else "forced")


def test_a_one_byte_limit_routes_fit(device, reports, monkeypatch, caplog):
    """The route ``"fit"``, dft=fast's bytes; the process's first such call
    is logged once (B-L4)."""
    monkeypatch.setattr(gpu, "_warned", set())
    make = _s_make("invariance")
    function = gpu.bind("dft_predict", gpu_min_size=0, gpu_memory_limit=1)
    with caplog.at_level(logging.WARNING, logger="astroviper.kernels"):
        for _ in range(2):
            route, outcome = _route(function, make, reports)
            assert route == _routed("fit") and outcome == _fast(make)
    messages = [r.getMessage() for r in caplog.records]
    (warning,) = (m for m in messages if m.startswith("dft=gpu"))
    assert "even in blocks of 8 samples" in warning


def test_a_limit_between_two_needs_gives_the_smaller_block(device, reports):
    """The medium call (5,000 samples): a limit of its need in blocks of
    1,024 samples, above the need at 8 and below those at 2,048 and at
    :data:`_dft_s._N_B`: blocks of 1,024."""
    make = fc._given(_medium)
    (q,) = _plan(*make())[2]
    limit = _dft_s.need(q, 1024, 2)
    assert _dft_s.need(q, 8, 2) < limit < _dft_s.need(q, 2048, 2)
    assert _dft_s.need(q, 2048, 2) <= _dft_s.need(q, min(_dft_s._N_B, q.n), 2)
    limit += device.pool.used_bytes()  # what the pool already holds counts too
    function = gpu.bind("dft_predict", gpu_min_size=0, gpu_memory_limit=limit)
    route, outcome = _route(function, make, reports)
    assert route[0] == "gpu_s" and route[1]["n_b"] == 1024 and outcome == _fast(make)


def _high_water():
    """A CuPy memory hook: the high-water mark of the pool memory that the
    hooked thread's allocations hold (bytes, rounded as the pool rounds)
    (L4's ``test_dft_gpu._high_water``)."""
    from cupy.cuda import memory_hook

    class HighWater(memory_hook.MemoryHook):
        name = "dft_gpu_s_high_water"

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
    """GD4 P5: 2 polarizations (two real components) of 512 x 512 pixels,
    3,000 samples (2 x 1,500 rows, one channel), w = 0."""
    call = fc._call(fc._sky(45, (1, 1, 2, 512, 512)), n_time=2, n_baseline=1500)
    return call | {"vis_data": fc._vis(call)}


def test_memory_within_the_bounds(device, reports, request):
    """GD4 §8, phase 2 (per plane): device 16 C R_pad F (P, Q) + 16 F n_b
    (column phasors) + 16 B_r C n_b (a T band) + 16 C n_b (X) + 24 n_b +
    R_pad F / 512 (flags), R_pad the kept rows rounded up to 6, each of its
    17 allocations rounded up to 512 bytes by the pool; host: P and Q (16 C
    R_pad F) between the packing and the upload, the layout (O(R + F + C):
    64 (R + F + C) bytes, E), a block's samples (v1's 100 S, plus 32 n_pol S
    for their values) and the rows (32 bytes a flat row, E), plus 64 KiB of
    Python objects (E)."""
    make = fc._given(_memory_case, threads=6)
    function = _on_device(_share="off")
    assert fc._outcome(function, make) == _fast(make)  # compiled outside the measure
    args, kwargs = make()
    (q,) = _plan(args, kwargs)[2]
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
    assert path == "gpu_s" and fields["samples"] == 3000 and fields["n_b"] == 8192
    s, n_pol, n_rows = 3000, 2, 3000
    C, R, F = q.C, q.R, q.F
    assert C == 2 and R == 512
    r_pad = -(-R // 6) * 6
    need = _dft_s.need(q, s, n_pol)
    device_gd4 = 16 * C * r_pad * F + 16 * F * s + 16 * 64 * C * s + 16 * C * s + 24 * s
    device_gd4 += r_pad * F / 512
    host_gd4 = 16 * C * r_pad * F + 64 * (R + F + C) + (100 + 32 * n_pol) * s
    host_gd4 += 32 * n_rows + 65536
    measured = {
        "device_high_water": hook.high,
        "device_need": need,
        "device_gd4": device_gd4,
        "host_peak": host_peak,
        "host_gd4": host_gd4,
        "host_pq": 16 * q.n_packed * F,
    }
    for key, value in measured.items():
        request.node.user_properties.append((key, value))  # in the junit XML
    assert 0 < hook.high <= need <= device_gd4 + 17 * 512, measured
    assert 16 * q.n_packed * F <= host_peak <= host_gd4 + 512, measured


#: A gpu_s call, a fork, the child's gpu_s call (its message, and whether it
#: wrote nothing), the parent's next gpu_s call; the limit is ``argv[1]``.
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
    uvw = rng.uniform(-1e3, 1e3, (2, 9, 3))
    uvw[..., 2] = 0.0
    vis = np.full((2, 9, 1, 2), 0.25 - 0.5j)
    rest = (np.array([1e11]), np.zeros(1, np.int64), np.zeros(2, np.int64), np.arange(2))
    return (model, vis, uvw, *rest, l, -l, 1)


function(*call(1))  # opens the device
read, write = os.pipe()
pid = os.fork()
if pid == 0:
    signal.alarm(60)
    args = call(2)
    before = args[1].tobytes()
    try:
        function(*args)
        child = ["ran"]
    except RuntimeError as e:
        child = [str(e)]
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
    output = run_python("-c", FORKED, str(LIMIT))
    result = json.loads(output.rpartition("RESULT ")[2])
    assert result["status"] == 0 and result["paths"] == ["gpu_s", "gpu_s"]
    message, unchanged = result["child"]
    assert message.startswith(
        "the CUDA device was opened before this process was forked from its parent"
    )
    assert unchanged is True


# ---------------------------------------------------------------------------------------------- 24. two threads
def test_two_threads_give_the_serial_bytes(device, reports, monkeypatch):
    """The first call holds the device (in its first wait) until the second
    one, started meanwhile, has run on the CPU."""
    makes = {"first": _s_make("invariance"), "second": _s_make("pol_map_permuted")}
    serial = {name: fc._outcome(_on_device(), make) for name, make in makes.items()}
    for name, make in makes.items():
        assert serial[name] == _fast(make)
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
    assert outcomes == serial
    paths = sorted((path, fields.get("reason")) for _, path, fields in reports)
    assert paths == [("gpu_s", None), ("routed", "device_busy")]


# ---------------------------------------------------------------------------------------------- 25. the "auto" rule
def _auto_split(f_cpu_rates, mac=1e12, n_rows=1000, used=None, factors=(1.0, 1.0)):
    used = np.arange(n_rows) if used is None else used
    return _dft_s.split_rows("auto", n_rows, used, mac, f_cpu_rates, factors)


def test_the_auto_rule_bounds():
    """f_cpu = R_cpu / (R_cpu + R_gpu): from 0.1 to 0.9 (both included) a
    share of round((1 - f_cpu) n_rows) GPU rows; below the GPU alone
    (n_rows), above the CPU alone (None)."""
    assert _auto_split((9.0e9, 1.0e9)) == 900  # f_cpu 0.1
    assert _auto_split((1.0e9, 9.0e9)) == 100  # 0.9
    assert _auto_split((6.0e9, 4.0e9)) == 600
    assert _auto_split((9.0e9, 0.99999e9)) == 1000  # below 0.1
    assert _auto_split((1.0e9, 9.00001e9)) is None  # above 0.9
    assert _auto_split((1.0e9, 0.0)) == _auto_split((0.0, 1.0e9)) == 1000  # no rate
    assert _auto_split((1.0e9, float("nan"))) == 1000
    for share, r_s in (("off", 1000), (0, 0), (0.3, 300), (1, 1000), (0.0005, 0)):
        assert _dft_s.split_rows(share, 1000, np.arange(1000), 1.0, (1.0, 1.0)) == r_s


def test_the_auto_rule_needs_sides_of_a_fifth_of_a_second():
    """Each side at its rate: its used rows' fraction of the multiply-adds;
    the used rows are counted, not the flat rows."""
    rates = (6.0e9, 4.0e9)  # f_cpu 0.4: 600 GPU rows of 1000, each side mac / 1e10 s
    mac = 2.0e9  # 0.2 s each
    assert _auto_split(rates, mac=mac) == 600
    assert _auto_split(rates, mac=mac * (1.0 - 1e-9)) == 1000
    used = np.arange(0, 1000, 2)  # every other row used: the same fractions
    assert _auto_split(rates, mac=mac, used=used) == 600
    used = np.arange(600, 1000)  # no used row below 600 on the GPU's side: 0 s
    assert _auto_split(rates, mac=1e15, used=used) == 1000


def test_the_calibration():
    """gpu_s's factors are dft.py's (L4's rule, ``gpu._calibrate_kind``): a
    part's measured rate over its estimate, only from walls of at least 0.2
    s, keyed by the call's kind, ``("S", the most components of its
    planes)``, apart from the path ``"gpu"``'s kinds; they move r_s."""
    rates = (6.0e9, 4.0e9)
    assert gpu._measured(6e9, 1.0, rates[0]) == 1.0
    assert gpu._measured(2e9, 1.0, rates[1]) == 0.5
    assert gpu._measured(6e9, 0.199, rates[0]) is None
    assert gpu._measured(0, 1.0, rates[1]) is None
    assert not hasattr(_dft_s, "_Calibration") and not hasattr(_dft_s, "_calibrated")
    planes = _plan(*_s_make("invariance")())[2]
    assert _dft_s._kind(planes) == ("S", max(q.C for q in planes))
    assert _dft_s._kind(()) == ("S", 0)
    assert _auto_split(rates) == 600 and _auto_split(rates, factors=(1.0, 0.5)) == 750


class _Walls:
    """A clock for ``gpu._clock`` (which gpu_s reads): each reading advances
    the reading thread's own time, by 1 s in a CPU share's thread and 2 s
    elsewhere."""

    def __init__(self):
        self.local = threading.local()

    def __call__(self):
        share = threading.current_thread().name == "dft=gpu gpu_s CPU share"
        self.local.t = getattr(self.local, "t", 0.0) + (1.0 if share else 2.0)
        return self.local.t


class _SetWalls:
    """A clock for ``gpu._clock``: the readings of the test's thread (the
    GPU's walls) alternate between 0 and the next of ``gpu_s``, those of any
    other thread (a CPU share's) between 0 and the next of ``cpu_s``; the
    last wall of each repeats (L4's ``test_dft_gpu._Walls`` with sequences)."""

    def __init__(self, gpu_s, cpu_s=(1.0,)):
        self.host = threading.current_thread()
        self.walls = {True: tuple(gpu_s), False: tuple(cpu_s)}
        self.calls = {True: 0, False: 0}
        self.lock = threading.Lock()

    def __call__(self):
        host = threading.current_thread() is self.host
        with self.lock:
            k = self.calls[host]
            self.calls[host] += 1
        walls = self.walls[host]
        return walls[min(k // 2, len(walls) - 1)] * (k % 2)


def _auto_rates(monkeypatch, mac, threads, f_cpu):
    """Rates that give the CPU the fraction ``f_cpu`` and each side mac /
    (rate sum) seconds: R_gpu + R_cpu = mac, R_cpu at the threads that the
    rate model counts for ``threads`` on this machine (at most its logical
    CPUs and its physical cores), so that the share is the same on any
    machine."""
    counted = gpu._cpu_threads(_dft_s._threads(threads))
    monkeypatch.setattr(_dft_s, "_GPU_MAC_RATE", (1.0 - f_cpu) * mac)
    monkeypatch.setattr(_dft_s, "_CPU_MAC_RATE", f_cpu * mac / counted)


def _key(planes, threads=3):
    """The calibration key of a path S call of ``planes`` at ``threads`` (the
    invariance call's 3 by default): its kind and threads, ``_dft_s._key``'s."""
    return gpu._key(_dft_s._kind(planes), _dft_s._threads(threads))


def _auto_call(monkeypatch, f_cpu=0.4):
    """``(make, planes, dft=fast's outcome)`` of the invariance call (690
    used flat rows, 3 threads) under rates that give the CPU the fraction
    ``f_cpu``: at 0.4 the "auto" share gives the GPU 414 rows, and each
    side's part takes 1 s at its rate."""
    make = _s_make("invariance")
    planes = _plan(*make())[2]
    _auto_rates(monkeypatch, sum(q.mac for q in planes), 3, f_cpu)
    return make, planes, _fast(make)


def test_an_auto_share_and_its_calibration_keep_the_bytes(
    monkeypatch, twin, reports, calibration
):
    """The invariance call (690 flat rows, all used; 3 threads) through the
    twin and the CPU: rates of f_cpu 0.4 share it at r_s = 414; walls of 2 s
    (GPU) and 1 s (CPU) calibrate the factors (0.5, 1), within the step of
    2, which move the next call's r_s; dft=fast's bytes every time."""
    monkeypatch.setattr(gpu, "_clock", _Walls())
    make = _s_make("invariance")
    want = _fast(make)
    planes = _plan(*make())[2]
    mac = sum(q.mac for q in planes)
    _auto_rates(monkeypatch, mac, 3, 0.4)
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert route[0] == "gpu_s" and outcome == want
    fields = route[1]
    assert (fields["share_rule"], fields["gpu_rows"], fields["cpu_rows"]) == (
        "auto",
        414,
        276,
    )
    assert fields["cpu_s"] == 1.0
    rates = _dft_s._rates(twin.device, 3)
    factors = (mac * 414 / 690 / 2.0 / rates[0], mac * 276 / 690 / 1.0 / rates[1])
    np.testing.assert_allclose(factors, (0.5, 1.0), rtol=1e-12)
    got = calibration.get(_key(planes))
    np.testing.assert_allclose(got, factors, rtol=1e-15)
    r_s = _dft_s.split_rows("auto", 690, np.arange(690), mac, rates, factors)
    assert r_s not in (414, 690)
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert route[0] == "gpu_s" and outcome == want
    assert (route[1]["gpu_rows"], route[1]["cpu_rows"]) == (r_s, 690 - r_s)


@pytest.mark.parametrize("f_cpu", (0.95, 0.05))
def test_the_auto_rule_outside_its_bounds(monkeypatch, twin, reports, f_cpu):
    """f_cpu above 0.9: the CPU runs the whole call (routed, ``"share"``);
    below 0.1: the GPU alone; dft=fast's bytes."""
    make = _s_make("invariance")
    mac = sum(q.mac for q in _plan(*make())[2])
    _auto_rates(monkeypatch, mac, 3, f_cpu)
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert outcome == _fast(make)
    if f_cpu > 0.9:
        assert route == _routed("share") and twin.executors[0].blocks == []
    else:
        assert route[0] == "gpu_s" and route[1]["share_rule"] == "auto"
        assert (route[1]["gpu_rows"], route[1]["cpu_rows"]) == (690, 0)


def test_weights_that_do_not_fit_together_are_not_shared(monkeypatch, twin, reports):
    """Each plane fits on its own with its blocks, not both planes' weights
    with them: the GPU computes every row (``"memory"``), dft=fast's bytes."""
    make = _s_make("invariance")
    planes = _plan(*make())[2]
    own = max(_dft_s.need(q, min(_dft_s._N_B, q.n), 3) for q in planes)
    together = sum(_dft_s._resident(q, 3) for q in planes) + max(
        _dft_s._block_bytes(q, min(_dft_s._N_B, q.n), 3) for q in planes
    )
    assert own < together
    monkeypatch.setattr(_dft_s, "_available", lambda device, limit: (own, 0))
    route, outcome = _route(
        gpu.bind("dft_predict", gpu_min_size=0, _share=0.5), make, reports
    )
    assert route[0] == "gpu_s" and outcome == _fast(make)
    assert (route[1]["share_rule"], route[1]["cpu_rows"]) == ("memory", 0)
    monkeypatch.setattr(_dft_s, "_available", lambda device, limit: (together, 0))
    route, outcome = _route(
        gpu.bind("dft_predict", gpu_min_size=0, _share=0.5), make, reports
    )
    assert route[0] == "gpu_s" and outcome == _fast(make)
    assert (route[1]["share_rule"], route[1]["cpu_rows"]) == ("forced", 345)


# ==================================================================================================== step 4: the merge
# ---------------------------------------------------------------------------------------------- 26. engine O
def _engine_o(make):
    """Whether decide() sends the call ``make`` makes to path B with a plane
    on engine O."""
    args, kwargs = make()
    path, engines = ext.decide(*args, **kwargs)
    return path == "B" and "O" in engines


#: Calls with a plane on engine O (L3b): every such case of fc.DECIDE_CASES,
#: test_dft_fast_o's grids (one time of 20 baselines, two channels), its
#: router's O call and its call of an O plane and an R plane, and the dense
#: grid in complex64 (model and vis_data).
O_CASES = (
    {name: make for name, (make, path) in fc.DECIDE_CASES.items() if path == "B"}
    | {
        f"grid-{name}": fc._given(
            functools.partial(fo._o_call, name, n_time=1, n_baseline=20, n_chan=2)
        )
        for name in fo.O_GRIDS
    }
    | {
        "router-o_plane": fc._given(lambda: fo.ROUTER_CASES["o_plane"]()[0]),
        "router-o_and_r_planes": fc._given(fo._mixed_call),
        "grid-complex64": fc._given(
            functools.partial(
                fo._o_call,
                "centred_64x64_dense",
                n_time=1,
                n_baseline=20,
                model_dtype=np.complex64,
                vis_dtype=np.complex64,
            )
        ),
    }
)
O_CASES = {name: make for name, make in O_CASES.items() if _engine_o(make)}


def _no_gpu(monkeypatch):
    """The two GPU routes replaced by a failure: a call that reaches one fails."""

    def reached(*args, **kwargs):
        raise AssertionError("an engine-O call reached a GPU route")

    monkeypatch.setattr(gpu, "_on_gpu", reached)
    monkeypatch.setattr(gpu, "_on_gpu_s", reached)


def test_the_engine_o_cases():
    """The O cases hold the mixed call (an O plane and an R plane), every
    O grid of test_dft_fast_o but those whose rule gives R, and at least ten
    cases of fc.DECIDE_CASES."""
    assert "router-o_and_r_planes" in O_CASES and "grid-complex64" in O_CASES
    assert ext.decide(*O_CASES["router-o_and_r_planes"]()[0])[1] == ("O", "R")
    assert sum(not name.startswith(("grid-", "router-")) for name in O_CASES) >= 10
    assert sum(name.startswith("grid-") for name in O_CASES) >= 5


@pytest.mark.parametrize("cpu_isa", CPU_ISAS)
@pytest.mark.parametrize("threads", (1, 3, 0))
@pytest.mark.parametrize("name", O_CASES)
def test_c1_on_every_engine_o_case(monkeypatch, reports, name, threads, cpu_isa):
    """A call with a plane on engine O runs on dft=fast, its own path B, on
    the CPU (neither the GPU nor gpu_s): dft=fast's bytes, at
    ``gpu_min_size=0`` (path ``"B"``) and at the default floor (routed,
    ``"floor"``, path B)."""
    _no_gpu(monkeypatch)

    def arrays():
        return dict(zip(fc.PARAMETERS, O_CASES[name]()[0][:9], strict=True))

    make = fc._given(arrays, threads)
    for options, expected in (
        ({"gpu_min_size": 0, "gpu_memory_limit": LIMIT}, ("B", {})),
        ({}, ("routed", {"reason": "floor", "cpu_path": "B"})),
    ):
        bound = gpu.bind("dft_predict", _cpu_isa=cpu_isa, **options)
        route, outcome = _route(bound, make, reports)
        assert route == expected
        assert outcome == _fast(make)


@pytest.mark.parametrize("binding", ("gpu_min_size_0", "default_floor", "no_fast"))
@pytest.mark.parametrize("keyword", ("isa", "_core", "_engine", "_keep", "_decision"))
@pytest.mark.parametrize("name", ("router-o_plane", "S-invariance"))
def test_a_keyword_of_the_fast_options_is_declined(
    monkeypatch, reports, name, keyword, binding
):
    """A keyword of the fast extension's options is not the reference's:
    the call is declined (``"arguments"``), the reference raises its
    TypeError, and dft=fast does the same (its bytes and exception); at
    ``gpu_min_size=0``, at the default floor (below it: the floor's route
    would hand the keyword to the extension's dft_predict, so the decline
    must come first, review r1's H1) and without the fast extension."""
    value = {"isa": "best", "_core": "auto", "_engine": "auto", "_keep": False}
    base = O_CASES.get(name) or fc.DECIDE_CASES[name][0]

    def make():
        args, kwargs = base()
        return args, kwargs | {keyword: value.get(keyword)}

    function = gpu.bind("dft_predict", gpu_min_size=0)
    if binding == "default_floor":
        function = gpu.dft_predict
        assert gpu._shape_bound(*base()) < gpu.DEFAULT_MIN_SIZE
    if binding == "no_fast":
        monkeypatch.setattr(gpu, "_fast_ext", lambda: None)
    route, outcome = _route(function, make, reports)
    assert route == ("declined", {"reason": "arguments"})
    assert outcome == _fast(make) and outcome[1][0] is TypeError


# ---------------------------------------------------------------------------------------------- 27. one count
class _Recording:
    """The fast extension, with its decide's results and dft_predict's
    ``_decision`` recorded."""

    def __init__(self):
        self.DECLINED, self.ISA = ext.DECLINED, ext.ISA
        self._analyse, self._pack = ext._analyse, ext._pack
        self.decided, self.given = [], []

    def decide(self, *args, **kwargs):
        result = ext.decide(*args, **kwargs)
        self.decided.append((kwargs.get("_keep", False), result))
        return result

    def dft_predict(self, *args, **kwargs):
        self.given.append(kwargs.get("_decision"))
        return ext.dft_predict(*args, **kwargs)


ONE_COUNT = {  # name: (factory, bind options, route)
    "engine_o": (O_CASES["router-o_plane"], {"gpu_min_size": 0}, ("B", {})),
    "mixed_o_r": (O_CASES["router-o_and_r_planes"], {"gpu_min_size": 0}, ("B", {})),
    "b_routed_fill": (
        fc.DECIDE_CASES["B-sparse_95"][0],
        {"gpu_min_size": 1},
        ("routed", {"reason": "fill", "cpu_path": "B"}),
    ),
    "s_routed_fill": (
        fc.DECIDE_CASES["S-invariance"][0],
        {"gpu_min_size": 1},
        _routed("fill"),
    ),
}


@pytest.mark.parametrize("name", ONE_COUNT)
def test_a_cpu_route_takes_the_decision_that_decide_kept(monkeypatch, reports, name):
    """After decide() (one call, ``_keep=True``) the CPU route gives its
    decision to the extension's dft_predict, which then decides and counts no
    plane again: dft=fast's bytes. Below the default floor decide() does not
    run and dft_predict decides alone (``_decision`` None)."""
    _no_gpu(monkeypatch)
    make, options, expected = ONE_COUNT[name]
    recording = _Recording()
    monkeypatch.setattr(gpu, "_fast_ext", lambda: recording)
    route, outcome = _route(gpu.bind("dft_predict", **options), make, reports)
    assert route == expected and outcome == _fast(make)
    ((keep, (path, engines, decision)),) = recording.decided
    assert keep is True and type(decision) is ext._Decision
    assert (path, engines) == ext.decide(*make()[0])
    assert len(recording.given) == 1 and recording.given[0] is decision
    recording.decided.clear(), recording.given.clear()
    route, outcome = _route(gpu.dft_predict, make, reports)
    assert route[1]["reason"] == "floor" and outcome == _fast(make)
    assert recording.decided == [] and recording.given == [None]


# ---------------------------------------------------------------------------------------------- 28. the variant
def test_each_block_takes_dft_s_variant(monkeypatch, twin, reports):
    """Each block's VAR is dft.py's ``_variant`` of its samples and its EMU,
    unless ``_variant`` forces one, ``_dft_s._gemm_emu``'s, given to the
    executor's first kernel and the GEMM; the trace's ``var`` and ``emu`` are
    the pair of the most samples."""
    _sizes(monkeypatch, 8, 64)
    seen = []

    def variant(device, options, n):
        seen.append(n)
        return (2, 0) if n == 8 else (1, 0)

    monkeypatch.setattr(gpu, "_variant", variant)
    monkeypatch.setattr(_dft_s, "_gemm_emu", lambda device, n: 7 if n == 8 else 3)
    make = _s_make("invariance")
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert route[0] == "gpu_s" and outcome == _fast(make)
    assert (route[1]["var"], route[1]["emu"]) == (2, 7)
    assert seen and all(1 <= n <= 8 for n in seen)


def _long_s_call(n):
    """One time of ``n`` baselines at w = 0, one channel, one polarization of
    a 4 x 4 model: n samples, path S."""
    call = fc._call(fc._sky(91, (1, 1, 1, 4, 4)), n_time=1, n_baseline=n)
    return call | {"vis_data": fc._vis(call)}


@pytest.mark.parametrize("variant", ("auto", "g1", "g2,emu7"))
@pytest.mark.parametrize("warps", (1, 2, 6, 16))
def test_the_auto_emu_rule_on_the_device(device, monkeypatch, reports, warps, variant):
    """Blocks of 1, 2, 6 and 16 warps per multiprocessor (one block a call):
    the "auto" VAR, dft.py's rule, on the RTX 3090's class G1 below 2 warps,
    else G2; the "auto" EMU, the GEMM's (``_dft_s._gemm_emu``: 4 GEMM warps
    per sample warp, mask 15 from 6 GEMM warps), 0 at 1 warp and 15 from 2;
    ``"g1"`` forces the variant only, ``"g2,emu7"`` both. dft=fast's bytes
    at every one."""
    n = warps * 32 * device.sm_count
    monkeypatch.setattr(_dft_s, "_N_B", n)
    make = fc._given(functools.partial(_long_s_call, n))
    assert ext.decide(*make()[0])[0] == "S"
    route, outcome = _route(_on_device(_variant=variant), make, reports)
    assert route[0] == "gpu_s" and outcome == _fast(make)
    var = gpu._auto_variant(gpu._capability(device), device.sm_count, n)[0]
    auto = (var, _dft_s._gemm_emu(device, n))
    if gpu._capability(device) not in gpu._FULL_RATE_FP64:
        assert auto == {1: (1, 0), 2: (2, 15), 6: (2, 15), 16: (2, 15)}[warps]
    want = {"auto": auto, "g1": (1, auto[1]), "g2,emu7": (2, 7)}[variant]
    assert (route[1]["var"], route[1]["emu"], route[1]["n_b"]) == (*want, n)


# ---------------------------------------------------------------------------------------------- 29. unrated
def test_auto_shares_on_an_unrated_class_once_a_gpu_call_measured_the_rate(
    monkeypatch, twin, reports, calibration
):
    """On a device of an FP64 class without measured rates (7.5 here) the
    "auto" share gives the GPU every row (``share_rule`` ``"unrated"``) until
    a GPU call of the kind has measured the GPU's rate there (L4's rule;
    review r1's R2): that first "auto" call, unshared, measures it from its
    walls (the factor 1/4, taken as it is: on such a class no estimate bounds
    it), and the next "auto" call shares by it (188 GPU rows of 690, not
    414). A forced share runs on any class. dft=fast's bytes in every
    call."""
    monkeypatch.setattr(gpu, "_capability", lambda device: "75")
    make, planes, want = _auto_call(monkeypatch)
    mac = sum(q.mac for q in planes)
    rates = _dft_s._rates(twin.device, 3)
    alone = mac / (0.25 * rates[0])  # every row on the GPU at a quarter of its rate
    monkeypatch.setattr(gpu, "_clock", _SetWalls(gpu_s=(alone / len(planes),)))
    used = _flat_used(make()[0])
    auto = gpu.bind("dft_predict", gpu_min_size=0)
    route, outcome = _route(auto, make, reports)
    assert route[0] == "gpu_s" and outcome == want
    assert (route[1]["share_rule"], route[1]["gpu_rows"]) == ("unrated", used.size)
    route, outcome = _route(auto, make, reports)
    assert route[0] == "gpu_s" and outcome == want
    r_s = _dft_s.split_rows("auto", 690, used, mac, rates, (0.25, 1.0))
    assert (route[1]["share_rule"], route[1]["gpu_rows"], r_s) == ("auto", 188, 188)
    key = _key(planes)
    assert set(calibration.gpu) == {key} and calibration.measured(key)
    monkeypatch.setattr(gpu, "_calibration", gpu._Calibration())
    forced = gpu.bind("dft_predict", gpu_min_size=0, _share=0.5)
    route, outcome = _route(forced, make, reports)
    assert route[0] == "gpu_s" and outcome == want
    assert (route[1]["share_rule"], route[1]["cpu_rows"]) == ("forced", 345)


# ---------------------------------------------------------------------------------------------- 30. one available
def test_the_available_memory_is_dft_s():
    """``_dft_s._available`` is the device's ``available`` (``_runtime``'s
    ``Device.available``, dft.py's fit rule too): one rule for both paths."""

    class Device:
        def available(self, limit=None):
            return ("available", limit)

    for limit in (None, ("bytes", 1 << 30), ("fraction", 0.5), ("fraction", 1e-13)):
        assert _dft_s._available(Device(), limit) == ("available", limit)


def test_a_fraction_below_a_byte_routes_fit(device, reports):
    """A ``gpu_memory_limit`` fraction of the device's memory below one byte
    is a limit of one byte (``Device.available``), not no limit: the
    call routes ``"fit"``, dft=fast's bytes."""
    make = _s_make("invariance")
    route, outcome = _route(_on_device(gpu_memory_limit="0.0000000001%"), make, reports)
    assert route == _routed("fit") and outcome == _fast(make)


# ---------------------------------------------------------------------------------------------- 31. pinned memory
def test_gpu_s_leaves_cupys_pinned_pool_alone(device, monkeypatch, reports):
    """As on the path ``"gpu"`` (L4's R3): gpu_s uploads from pageable memory
    (no block of CuPy's pinned pool, no pinned allocation at all) and leaves
    the pool's free blocks (another user's) where they are; dft=fast's
    bytes."""
    cp = device.cp
    held = cp.cuda.alloc_pinned_memory(4096)  # another user's block, then freed
    del held
    pool = cp.get_default_pinned_memory_pool()
    free = pool.n_free_blocks()
    allocations = []
    for name in ("PinnedMemory", "alloc_pinned_memory"):
        original = getattr(cp.cuda, name)

        def recorded(*args, original=original, name=name, **kwargs):
            allocations.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(cp.cuda, name, recorded)
    make = _s_make("invariance")
    route, outcome = _route(_on_device(_share="off"), make, reports)
    assert route[0] == "gpu_s" and outcome == _fast(make)
    assert allocations == [] and pool.n_free_blocks() == free


# ==================================================================================================== fix round 1
# ---------------------------------------------------------------------------------------------- 32. one copy
#: dft.py's names that gpu_s reads at each use, none of them its own (review r1 H5).
SHARED_NAMES = (
    "_wait",
    "_rounded",
    "_POLL_S",
    "_SPEED_OF_LIGHT",
    "_PRELUDE",
    "_SHARE_BOUNDS",
    "_SHARE_MIN_S",
    "_clock",
)


def test_gpu_s_reads_dft_s_shared_helpers(monkeypatch):
    """The share's bounds and least seconds, its clock, the poll, the pool's
    rounding, the speed of light and the preludes are dft.py's, read at each
    use: gpu_s keeps no copy of them, and a patch of dft.py's reaches it (the
    clock, the poll and the preludes: tests 23, 24 and 25)."""
    assert [name for name in SHARED_NAMES if hasattr(_dft_s, name)] == []
    rates = (6.0e9, 4.0e9)  # f_cpu 0.4: 600 GPU rows of 1000, 0.2 s a side at 2e9
    assert _auto_split(rates, mac=2.0e9) == 600
    monkeypatch.setattr(gpu, "_SHARE_MIN_S", 0.25)
    assert _auto_split(rates, mac=2.0e9) == 1000
    monkeypatch.setattr(gpu, "_SHARE_BOUNDS", (0.5, 0.9))
    assert _auto_split(rates) == 1000
    monkeypatch.setattr(gpu, "_SHARE_BOUNDS", (0.1, 0.3))
    assert _auto_split(rates) is None
    call, _, planes = _plan(*_s_make("invariance")())
    monkeypatch.setattr(gpu, "_POOL_ROUNDING", 1 << 20)
    assert _dft_s.need(planes[0], 8, 3) % (1 << 20) == 0
    rows, chans = np.arange(4), np.zeros(4, np.int64)
    monkeypatch.setattr(gpu, "_SPEED_OF_LIGHT", 1.0)
    u, v = _dft_s.scaled(call, rows, chans)
    uvw = call.uvw.reshape(-1, 3)[rows]
    np.testing.assert_array_equal(u, uvw[:, 0] * call.frequency[0])
    np.testing.assert_array_equal(v, uvw[:, 1] * call.frequency[0])


# ---------------------------------------------------------------------------------------------- 33. L4's rule
def test_one_slow_wall_cannot_leave_auto_on_the_cpu_alone(
    monkeypatch, twin, reports, calibration
):
    """Review r1's stub probe (R1): one shared call whose GPU wall is 20 times
    its estimate measures the GPU factor 0.05; taken as it is, it gives f_cpu
    0.93, and every later "auto" call ran on the CPU alone (routed
    ``"share"``, the device unused), so that no call measured again. With
    L4's rule one wall moves a factor by at most 2 (to 0.5): the next six
    "auto" calls share on the device (walls of 1 s), each measuring again.
    dft=fast's bytes in every call."""
    make, planes, want = _auto_call(monkeypatch)
    monkeypatch.setattr(gpu, "_clock", _SetWalls(gpu_s=(20.0, 1.0)))
    auto = gpu.bind("dft_predict", gpu_min_size=0)
    route, outcome = _route(auto, make, reports)
    assert route[0] == "gpu_s" and outcome == want
    assert (route[1]["share_rule"], route[1]["gpu_rows"]) == ("auto", 414)
    first = dict(calibration.gpu), dict(calibration.cpu)
    later = [_route(auto, make, reports) for _ in range(6)]
    assert [route[0] for route, _ in later] == ["gpu_s"] * 6
    assert [outcome == want for _, outcome in later] == [True] * 6
    for route, _ in later:
        assert route[1]["share_rule"] == "auto" and route[1]["cpu_rows"] > 0
    assert all(executor.blocks for executor in twin.executors)
    key = _key(planes)
    assert first[0] == {key: 0.5} and first[1] == {key: pytest.approx(1.0)}


class _Cold(Twin):
    """A twin whose first block in the process compiles its kernels: 0.437 s
    in its call's ``compile_s`` (review r1's D2, a fresh process)."""

    loaded = False

    def column_phasors(self, v, m_a, n, F, var, emu):
        if not _Cold.loaded:
            _Cold.loaded = True
            self.compile_s += 0.437
        return super().column_phasors(v, m_a, n, F, var, emu)


def test_a_call_that_loaded_a_kernel_measures_no_gpu_rate(
    monkeypatch, twin, reports, calibration
):
    """Review r1's D2 (R1): a process's first shared call holds the load of
    its kernels in its GPU wall (1 s of work + 0.437 s). L4's rule takes no
    GPU factor from a call that compiled or loaded a kernel (the CPU's, 1,
    is measured): the next "auto" call splits by the estimate (414 GPU rows),
    not by the load (the factor 0.696: 352 rows)."""
    make, planes, want = _auto_call(monkeypatch)
    monkeypatch.setattr(_Cold, "loaded", False)
    twin.kind = _Cold
    monkeypatch.setattr(gpu, "_clock", _SetWalls(gpu_s=(1.437, 1.0)))
    auto = gpu.bind("dft_predict", gpu_min_size=0)
    route, outcome = _route(auto, make, reports)
    assert route[0] == "gpu_s" and outcome == want
    assert (route[1]["gpu_rows"], route[1]["compile_s"]) == (414, 0.437)
    route, outcome = _route(auto, make, reports)
    assert route[0] == "gpu_s" and outcome == want
    assert (route[1]["gpu_rows"], route[1]["compile_s"]) == (414, 0.0)
    rates = _dft_s._rates(twin.device, 3)
    mac = sum(q.mac for q in planes)
    loaded = _dft_s.split_rows("auto", 690, np.arange(690), mac, rates, (1 / 1.437, 1))
    assert loaded == 352


def test_a_forced_variant_measures_nothing(monkeypatch, twin, reports, calibration):
    """A call at a forced ``_variant`` runs at another rate than the "auto"
    variant's (R1): its walls (the GPU's 20 times its estimate) set no
    factor, and the next "auto" call shares by the estimates (414 GPU rows)
    instead of running on the CPU alone. dft=fast's bytes."""
    make, planes, want = _auto_call(monkeypatch)
    monkeypatch.setattr(gpu, "_clock", _SetWalls(gpu_s=(20.0, 1.0)))
    forced = gpu.bind("dft_predict", gpu_min_size=0, _variant="g1")
    route, outcome = _route(forced, make, reports)
    assert route[0] == "gpu_s" and route[1]["gpu_rows"] == 414 and outcome == want
    assert (calibration.gpu, calibration.cpu) == ({}, {})
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert route[0] == "gpu_s" and route[1]["gpu_rows"] == 414 and outcome == want


def test_an_unshared_gpu_call_measures_the_gpu_rate(
    monkeypatch, twin, reports, calibration
):
    """L4's rule (R2): a GPU call without a share (``_share="off"``) measures
    the GPU's factor from the walls of its planes' blocks too: every row at
    a fifth of the estimate's rate, kept as 1/2 (one wall moves a factor by
    at most 2), keyed by the call's kind (``("S", C)``, none of the path
    ``"gpu"``'s) and threads; the next "auto" call shares by it (296 GPU rows
    of 690, not 414). dft=fast's bytes."""
    make, planes, want = _auto_call(monkeypatch)
    mac = sum(q.mac for q in planes)
    rates = _dft_s._rates(twin.device, 3)
    alone = mac / (0.2 * rates[0])
    monkeypatch.setattr(gpu, "_clock", _SetWalls(gpu_s=(alone / len(planes),)))
    off = gpu.bind("dft_predict", gpu_min_size=0, _share="off")
    route, outcome = _route(off, make, reports)
    assert route[0] == "gpu_s" and route[1]["cpu_rows"] == 0 and outcome == want
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert route[0] == "gpu_s" and route[1]["gpu_rows"] == 296 and outcome == want
    assert _dft_s.split_rows("auto", 690, np.arange(690), mac, rates, (0.5, 1)) == 296
    key = _key(planes)
    assert key[0][0] == "S" and set(calibration.gpu) == {key}


# ---------------------------------------------------------------------------------------------- 34. rows per time
def _one_time_channels(m_chan=8):
    """One model time (2 times x 20 baselines, both of model time 0) and
    ``m_chan`` model channels of one channel each: m_chan planes of 40
    samples."""
    call = fc._call(
        fc._sky(47, (1, m_chan, 1, 6, 6)),
        n_baseline=20,
        frequency=tuple(1e11 + 1e9 * k for k in range(m_chan)),
        frequency_map=list(range(m_chan)),
    )
    return call | {"vis_data": fc._vis(call)}


@pytest.mark.parametrize("name", ("order", "one_time_8_channels"))
def test_the_planes_of_a_model_time_share_its_rows(name):
    """``_dft_s.plan`` keeps one array of used rows per model time, read only,
    which every plane of that time shares (review r1's R3: a copy per plane
    held 8 bytes x used rows x model channels): one buffer per model time
    with samples, its rows those of the time in path S's order."""
    make = _s_make("order") if name == "order" else fc._given(_one_time_channels)
    args, kwargs = make()
    planes = _plan(args, kwargs)[2]
    by_time = {}
    for q in planes:
        by_time.setdefault(q.a_time, []).append(q.rows)
    for rows in by_time.values():
        assert all(r is rows[0] for r in rows) and not rows[0].flags.writeable
    buffers = {q.rows.__array_interface__["data"][0] for q in planes}
    assert len(buffers) == len(by_time) < len(planes)
    used = np.isfinite(args[2]).all(axis=2).reshape(-1)
    time_of_row = np.repeat(args[5], args[2].shape[1])
    for a_time, rows in by_time.items():
        want = np.flatnonzero(used & (time_of_row == a_time))
        np.testing.assert_array_equal(rows[0], want)


# ---------------------------------------------------------------------------------------------- 35. the fill bound
def _counting(seen):
    """The fast extension, its ``_analyse`` calls counted in ``seen``."""

    def analyse(*args, **kwargs):
        seen.append(1)
        return ext._analyse(*args, **kwargs)

    return _fast_with(_analyse=analyse)


def _shapes_mac(call, plan):
    """The multiply-adds of path S that no plane of the call can exceed,
    from its shapes: per sample 2 C R F, C at most the parts (2 for a complex
    model, else 1) of the referenced model polarizations, R <= n_l, F <=
    n_m."""
    parts = 2 if call.model.dtype.kind == "c" else 1
    components = parts * np.unique(call.pol_map).size
    return 2 * plan.total * components * call.model.shape[3] * call.model.shape[4]


@pytest.mark.parametrize("name", S_PLAN_CASES)
def test_the_fill_rule_tests_its_shape_bound_first(monkeypatch, name):
    """Review r1's R4: ``_dft_s.plan`` tests the fill rule on the shapes' bound
    of the multiply-adds before it analyses a plane, so that a call whose
    bound is below the fill bound is routed ``"fill"`` with no analysis (as
    every analysis would give it: decide()'s S implies a layout for every
    plane); otherwise it analyses as before. Over the route cases of tests 2
    and 3 (path S's), at fill bounds one below the call's multiply-adds, at
    them, one above them, at the shapes' bound and one above it: the route
    of the rule on the analysed planes, with no analysis exactly where the
    shapes' bound is below the fill bound."""
    args, kwargs = _s_make(name)()
    call, plan, planes = _plan(args, kwargs)
    mac, bound = sum(q.mac for q in planes), _shapes_mac(call, plan)
    assert _dft_s._shape_mac(call, plan) == bound >= mac
    threads = gpu._cpu_threads(min(plan.threads, os.cpu_count() or 1))
    options = gpu._options(1, None, "auto", "auto", "best", None)
    monkeypatch.setattr(_dft_s, "_MIN_SECONDS", 1.0)
    for least in sorted({max(mac - 1, 1), mac, mac + 1, bound, bound + 1}):
        monkeypatch.setattr(_dft_s, "_CPU_MAC_RATE", least / threads)
        fill = _dft_s._MIN_SECONDS * _dft_s._CPU_MAC_RATE * threads  # the rule's bound
        seen = []
        reason, got = _dft_s.plan(_counting(seen), call, plan, options)
        assert reason == ("fill" if mac < fill else None), least
        assert len(seen) == (0 if bound < fill else len(planes)), least
        if reason is None:
            assert [q.mac for q in got] == [q.mac for q in planes]


def test_a_fill_routed_call_analyses_no_plane(monkeypatch, twin, reports):
    """Through ``gpu.bind`` (``gpu_min_size=1``, the defaults' rates): the
    invariance call is routed ``"fill"`` without one ``_analyse`` (decide()
    and dft_predict analyse it, as at dft=fast), dft=fast's bytes."""
    seen = []
    fast = _counting(seen)
    monkeypatch.setattr(gpu, "_fast_ext", lambda: fast)
    make = _s_make("invariance")
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=1), make, reports)
    assert route == _routed("fill") and outcome == _fast(make) and seen == []
    assert twin.executors == []


# ---------------------------------------------------------------------------------------------- 36. every exit
def test_an_error_in_the_share_rule_is_gpu_s_error(monkeypatch, twin, reports):
    """Review r1's not-confirmed 2: an exception in the share's rule (before
    any block; here the device's compute capability) is raised as every
    gpu_s error is, ``RuntimeError`` from it with ``samples_written`` 0, the
    executor closed and nothing written."""

    def capability(device):
        raise RuntimeError("no capability")

    monkeypatch.setattr(gpu, "_capability", capability)
    make = _s_make("invariance")
    args, kwargs = make()
    before = args[1].copy()
    with pytest.raises(RuntimeError) as e:
        gpu.bind("dft_predict", gpu_min_size=0)(*args, **kwargs)
    assert str(e.value) == "dft=gpu: gpu_s failed at plane 0 block 0: no capability"
    assert str(e.value.__cause__) == "no capability"
    assert e.value.samples_written == 0 and twin.executors[0].closed
    assert reports[-1][1] == "gpu_s" and reports[-1][2]["samples_written"] == 0
    assert args[1].tobytes() == before.tobytes()


class _Interrupted(Twin):
    """A twin whose column phasors raise ``KeyboardInterrupt`` at the block
    ``at`` of its call (counted from 0)."""

    at = None

    def column_phasors(self, v, m_a, n, F, var, emu):
        if len(self.blocks) == self.at:
            raise KeyboardInterrupt
        return super().column_phasors(v, m_a, n, F, var, emu)


def test_an_interrupt_keeps_the_count(monkeypatch, twin, reports):
    """Review r1's not-confirmed 4: a ``KeyboardInterrupt`` in the GPU's
    blocks (the 8th of 8 samples, plane 1's 3rd) is raised as it
    is, with ``samples_written`` (56) and the executor closed; the samples
    written have dft=fast's bytes, the others are untouched."""
    _sizes(monkeypatch, 8, 6)
    monkeypatch.setattr(_Interrupted, "at", 7)
    twin.kind = _Interrupted
    make = fc._given(functools.partial(_two_planes, False))
    args, kwargs = make()
    planes = _plan(args, kwargs)[2]
    with pytest.raises(KeyboardInterrupt) as e:
        gpu.bind("dft_predict", gpu_min_size=0)(*args, **kwargs)
    assert e.value.samples_written == 56 and twin.executors[0].closed
    assert reports[-1][1] == "gpu_s" and reports[-1][2]["samples_written"] == 56
    _assert_written(make, args[1], planes, 56)


def test_an_interrupt_joins_the_share_and_counts_it(monkeypatch, twin, reports):
    """An interrupt in the GPU's rows of a shared call (the invariance call,
    flat rows 345 to 689 on the CPU; plane 0's 2nd block, of 256 samples):
    the share is joined and its 690 samples count, with the GPU's 256
    (``samples_written`` 946); the share's rows and the GPU's written
    samples have dft=fast's bytes, the rest is untouched."""
    _sizes(monkeypatch, 256, 64)
    monkeypatch.setattr(_Interrupted, "at", 1)
    twin.kind = _Interrupted
    make = _s_make("invariance")
    args, kwargs = make()
    vis, initial = args[1], args[1].copy()
    planes = _plan(args, kwargs)[2]
    threads = threading.active_count()
    with pytest.raises(KeyboardInterrupt) as e:
        gpu.bind("dft_predict", gpu_min_size=0, _share=0.5)(*args, **kwargs)
    assert e.value.samples_written == 256 + 690 and twin.executors[0].closed
    assert threading.active_count() == threads
    want = make()[0]
    fastdft.dft_predict(*want)
    got, ref, prior = (
        fc._words(x).reshape(690, 2, -1) for x in (vis, want[1], initial)
    )
    (c0,), (c1,) = planes[0].chans, planes[1].chans
    np.testing.assert_array_equal(got[345:], ref[345:])  # the share's rows
    np.testing.assert_array_equal(got[:256, c0], ref[:256, c0])  # the GPU's
    np.testing.assert_array_equal(got[256:345, c0], prior[256:345, c0])
    np.testing.assert_array_equal(got[:345, c1], prior[:345, c1])


# ---------------------------------------------------------------------------------------------- 37. the real rule
def _r_by_the_rule(make):
    """Whether L3b's own rule sends a call to path B with engine R on every
    plane with samples, w != 0 in a used row and a non-zero model: a call of
    the path ``"gpu"`` in production."""
    args, kwargs = make()
    path, engines = ext.decide(*args, **kwargs)
    uvw = args[2][np.isfinite(args[2]).all(axis=2)]
    return (
        path == "B"
        and all(e in ("R", None) for e in engines)
        and bool(np.any(uvw[:, 2] != 0))
        and bool(np.any(args[0] != 0))
    )


#: fc.DECIDE_CASES' calls of the path "gpu" under the real rule.
R_BY_THE_RULE = tuple(
    name
    for name, (make, path) in fc.DECIDE_CASES.items()
    if path == "B" and _r_by_the_rule(make)
)


def test_the_real_rule_leaves_calls_to_the_gpu():
    """Review r1's H2: under L3b's engine rule (no engine-R world, which only
    test_dft_gpu.py has) some of fc.DECIDE_CASES are the path ``"gpu"``'s,
    B-sparse_95 (test 37's) among them. A rule change that gave every such
    call engine O would leave the path untested under the real rule, and
    fails here first."""
    assert "B-sparse_95" in R_BY_THE_RULE and len(R_BY_THE_RULE) >= 2, R_BY_THE_RULE


@pytest.mark.parametrize(
    "options",
    ({"_share": 0.3}, {"_share": "off", "_variant": "g2,emu15"}),
    ids=("shared", "emu15"),
)
def test_the_path_gpu_under_the_real_rule(device, reports, options):
    """B-sparse_95 (engine R by L3b's rule, w != 0) on the device under the
    real rule: shared with the CPU (``_share=0.3``: its share decided path B,
    engine R) and at the EMU mask 15, on the path ``"gpu"`` with dft=fast's
    bytes (engine R's: the reference's)."""
    make = fc.DECIDE_CASES["B-sparse_95"][0]
    assert _r_by_the_rule(make)
    route, outcome = _route(_on_device(**options), make, reports)
    assert route[0] == "gpu" and outcome == _fast(make)
    fields = route[1]
    if options["_share"] == "off":
        assert (fields["variant"], fields["cpu_rows"]) == ("g2,emu15", 0)
    else:
        assert fields["cpu_rows"] > 0 and fields["share_refused"] is None
        assert fields["cpu_path"] == "B"


# ---------------------------------------------------------------------------------------------- 38. the isa
class _IsaSpy:
    """The fast extension, each of its entries that gpu_s's route calls
    recording the ``isa`` it is given (a keyword without a default here, so
    that a call without one raises)."""

    def __init__(self):
        self.DECLINED, self.ISA, self.calls = ext.DECLINED, ext.ISA, []
        self._lock = threading.Lock()

    def _record(self, entry, isa):
        with self._lock:  # the share's dft_predict runs in its thread
            self.calls.append((entry, isa))

    def decide(self, *args, isa, **kwargs):
        self._record("decide", isa)
        return ext.decide(*args, isa=isa, **kwargs)

    def dft_predict(self, *args, isa, **kwargs):
        self._record("dft_predict", isa)
        return ext.dft_predict(*args, isa=isa, **kwargs)

    def _analyse(self, *args, isa):
        self._record("_analyse", isa)
        return ext._analyse(*args, isa=isa)

    def _pack(self, *args, isa):
        self._record("_pack", isa)
        return ext._pack(*args, isa=isa)


@pytest.mark.parametrize("cpu_isa", CPU_ISAS)
def test_cpu_isa_reaches_every_call_of_the_fast_extension(
    cpu_isa, monkeypatch, twin, reports
):
    """``_cpu_isa`` is the ``isa`` of each call of the fast extension on
    gpu_s's route, in process at both values: the call's ``decide``, each
    plane's ``_analyse`` and ``_pack``, and its CPU share's ``decide`` and
    ``dft_predict`` (the invariance call, 2 planes, half its rows shared);
    dft=fast's bytes."""
    spy = _IsaSpy()
    monkeypatch.setattr(gpu, "_fast_ext", lambda: spy)
    make = _s_make("invariance")
    bound = gpu.bind("dft_predict", gpu_min_size=0, _share=0.5, _cpu_isa=cpu_isa)
    route, outcome = _route(bound, make, reports)
    assert route[0] == "gpu_s" and route[1]["cpu_rows"] > 0
    assert outcome == _fast(make)
    # no _analyse: gpu_s takes the layouts of the call's decision (test 42)
    entries = ["decide", "decide", "_pack", "_pack", "dft_predict"]
    assert sorted(spy.calls) == sorted((e, cpu_isa) for e in entries)
    assert spy.calls[:2] == [("decide", cpu_isa)] * 2


# ---------------------------------------------------------------------------------------------- 39. D-M28
#: D2's warm GPU factor of path S (review r1, M) and a production call's multiply-adds (the walls measure it).
D2_GPU_FACTOR, PRODUCTION_MAC = 0.485, 1.0e12


def _measure_gpu(call, planes, factor, threads):
    """One unshared GPU call of ``planes`` at the "auto" variant, its wall
    that of PRODUCTION_MAC at ``factor`` times the GPU's estimate."""
    executor = types.SimpleNamespace(device=_Device(), compile_s=0.0)
    r_gpu = _dft_s._rates(executor.device, threads)[0]
    seconds = PRODUCTION_MAC / (factor * r_gpu)
    _dft_s._calibrate(executor, call, planes, gpu._DEFAULT, PRODUCTION_MAC, seconds)


def _cpu_alone(call, planes):
    """Whether the "auto" share runs the call on the CPU alone (routed
    ``"share"``)."""
    used = np.flatnonzero(np.isfinite(call.uvw).all(axis=2).reshape(-1))
    n_rows = call.uvw.shape[0] * call.uvw.shape[1]
    return _dft_s._split(_Device(), call, planes, used, n_rows, "auto")[1] is None


@pytest.mark.parametrize("cores", (12, 24), ids=("cores_12", "cores_24"))
def test_the_cpu_alone_route_is_left_at_other_threads(monkeypatch, calibration, cores):
    """D-M28 for gpu_s (fix round 1's open point 1): at 24 threads on 24
    logical CPUs the CPU-rate model was linear (f_cpu 0.82 uncalibrated), so
    that one GPU wall at D2's warm factor 0.485 (kept as 0.5: one wall moves
    a factor by at most 2) put f_cpu above 0.9: every later "auto" call of
    the kind ran on the CPU alone and none measured again. The model now
    holds to the physical cores (``cores_12``, this machine: f_cpu 0.70, then
    0.82 after the same wall: still shared), and the factors are keyed by the
    kind and the threads: a CPU-alone state (``cores_24``, the linear model,
    after that wall; ``cores_12`` after a second slow wall) is that of its
    threads only, and a call of the kind at 6 threads shares by its own
    estimates."""
    monkeypatch.setattr(os, "cpu_count", lambda: 24)
    monkeypatch.setattr(gpu, "_physical_cores", lambda: cores)
    monkeypatch.setattr(gpu, "_capability", lambda device: "86")
    call_24, _, planes = _plan(*_s_make("invariance", threads=24)())
    call_6 = _plan(*_s_make("invariance", threads=6)())[0]
    r_gpu, r_cpu = _dft_s._rates(_Device(), 24)
    assert r_cpu == _dft_s._CPU_MAC_RATE * cores
    assert not _cpu_alone(call_24, planes)  # fresh: f_cpu 0.70 (0.82 linear)
    _measure_gpu(call_24, planes, D2_GPU_FACTOR, 24)
    key_24 = _key(planes, 24)
    factor = gpu._stepped(None, D2_GPU_FACTOR)
    assert factor == 0.5 and calibration.get(key_24) == (factor, 1.0)
    f_cpu = r_cpu / (r_cpu + factor * r_gpu)
    assert _cpu_alone(call_24, planes) is (f_cpu > 0.9) is (cores == 24)
    if cores == 12:
        _measure_gpu(call_24, planes, D2_GPU_FACTOR / 2, 24)  # a second slow wall
        assert _cpu_alone(call_24, planes)
    assert calibration.get(_key(planes, 6)) == (1.0, 1.0)
    assert not _cpu_alone(call_6, planes)  # 6 threads: its own estimates


# ---------------------------------------------------------------------------------------------- 40. B2
def test_the_fill_rule_counts_the_physical_cores(monkeypatch):
    """B2 (``impl/l4b/b2/``, M): gpu_s's fill bound is :data:`_dft_s._MIN_SECONDS`
    of ``_CPU_MAC_RATE`` times the call's threads at most the physical cores,
    so that at 24 threads on 24 logical CPUs of 12 cores a call above 12
    threads' bound runs on the GPU (the sweep's calls of 1.1e11 and 1.6e11
    multiply-adds: 5 % and 23 % faster there than at 24 threads on the CPU),
    and one below it runs on the CPU (``"fill"``). A count below 1 is one
    thread, as in the reference kernels."""
    monkeypatch.setattr(os, "cpu_count", lambda: 24)
    monkeypatch.setattr(gpu, "_physical_cores", lambda: 12)
    assert [_dft_s._threads(t) for t in (-1, 0, 1, 30)] == [1, 1, 1, 24]
    assert _plan(*_s_make("invariance", threads=0)())[1].threads == 1
    args, kwargs = _s_make("invariance", threads=24)()
    call, plan, planes = _plan(args, kwargs)
    assert plan.threads == 24
    mac = sum(q.mac for q in planes)
    options = gpu._options(1, None, "auto", "auto", "best", None)
    monkeypatch.setattr(_dft_s, "_MIN_SECONDS", 1.0)
    for scale, want in ((0.999, None), (1.001, "fill")):
        monkeypatch.setattr(_dft_s, "_CPU_MAC_RATE", scale * mac / 12)
        reason, got = _dft_s.plan(ext, call, plan, options)
        assert reason == want, scale
        if want is None:
            assert [q.mac for q in got] == [q.mac for q in planes]


# ---------------------------------------------------------------------------------------------- 41. _fail_plane
@pytest.mark.parametrize("share", ("off", 0.5), ids=str)
def test_fail_plane_injects_a_launch_failure_on_gpu_s(device, reports, share):
    """``_fail_plane=2`` (L4's fault injection, now on gpu_s too): the second
    plane with samples that the GPU begins fails at its first launch, before
    any of its device work: ``RuntimeError`` with gpu_s's message and
    ``samples_written`` (plane 1's GPU rows, and with a share the share's
    samples once joined), those samples dft=fast's bytes and the rest
    untouched (test 23's call: 3 planes of 48 samples)."""
    make = fc._given(_three_planes)
    args, kwargs = make()
    planes = _plan(args, kwargs)[2]
    assert [(q.index, q.n) for q in planes] == [(0, 48), (1, 48), (2, 48)]
    want = make()[0]
    fastdft.dft_predict(*want)
    initial = make()[0][1]
    threads, used = threading.active_count(), device.pool.used_bytes()
    reports.clear()
    with pytest.raises(RuntimeError) as e:
        _on_device(_share=share, _fail_plane=2)(*args, **kwargs)
    cause = e.value.__cause__
    assert type(e.value) is RuntimeError and type(cause) is RuntimeError
    assert str(cause) == "dft=gpu: injected launch failure at plane 2 (_fail_plane)"
    assert str(e.value) == f"dft=gpu: gpu_s failed at plane 1 block 0: {cause}"
    split = 48 if share == "off" else 24  # the GPU's flat rows [0, split)
    written = split + 3 * (48 - split)
    assert e.value.samples_written == written
    assert threading.active_count() == threads and device.pool.used_bytes() == used
    got, ref, prior = (
        x.reshape(48, 3, -1) for x in map(fc._words, (args[1], want[1], initial))
    )
    np.testing.assert_array_equal(got[:split, 0], ref[:split, 0])  # plane 1
    np.testing.assert_array_equal(got[:split, 1:], prior[:split, 1:])  # planes 2, 3
    np.testing.assert_array_equal(got[split:], ref[split:])  # the share's rows
    ((_, path, fields),) = reports
    assert path == "gpu_s" and fields["samples_written"] == written


def test_fail_plane_beyond_the_planes_changes_nothing(device, reports):
    """``_fail_plane`` past the call's planes injects nothing: dft=fast's
    bytes on gpu_s."""
    make = fc._given(_three_planes)
    route, outcome = _route(_on_device(_share="off", _fail_plane=4), make, reports)
    assert route[0] == "gpu_s" and outcome == _fast(make)


# ---------------------------------------------------------------------------------------------- 42. one analysis
@pytest.mark.parametrize("name", S_PLAN_CASES)
def test_the_decision_keeps_the_layouts_of_its_analysis(name):
    """``decide(..., _keep=True)`` keeps its analysis: ``_Decision._layouts()``
    are ``_analyse``'s layouts of the planes with samples, in their order,
    at both ISAs, and ``_dft_s.plan`` given the decision makes the planes it
    makes from ``_analyse``."""
    args, kwargs = _s_make(name)()
    path, engines, decision = ext.decide(*args, _keep=True, **kwargs)
    assert path == "S"
    layouts = decision._layouts()
    call, plan, planes = _plan(args, kwargs)
    assert len(layouts) == len(planes) == len(plan.planes)
    for layout, q in zip(layouts, planes, strict=True):
        _same_layout(layout, q.layout)
    options = gpu._options(0, None, "auto", "auto", "best", None)
    reason, kept = _dft_s.plan(ext, call, plan, options, decision)
    assert reason is None and len(kept) == len(planes)
    for a, b in zip(kept, planes, strict=True):
        assert (a.index, a.n, a.C, a.R, a.F, a.mac) == (
            b.index,
            b.n,
            b.C,
            b.R,
            b.F,
            b.mac,
        )
        _same_layout(a.layout, b.layout)
        np.testing.assert_array_equal(a.rows, b.rows)


@pytest.mark.parametrize("share", ("off", 0.5), ids=str)
def test_gpu_s_analyses_no_plane_again(monkeypatch, twin, reports, share):
    """Step 5 D2 (the second analysis per S call): through ``gpu.bind`` the
    gpu_s route runs ``decide()`` once and ``_analyse`` never (it takes the
    decision's layouts; before, once per plane), with dft=fast's bytes."""
    seen = []
    monkeypatch.setattr(gpu, "_fast_ext", lambda: _counting(seen))
    make = _s_make("invariance")
    route, outcome = _route(
        gpu.bind("dft_predict", gpu_min_size=0, _share=share), make, reports
    )
    assert route[0] == "gpu_s" and outcome == _fast(make)
    assert seen == []


# ---------------------------------------------------------------------------------------------- 43. the GEMM's mask
def test_the_gemms_emu_mask_follows_its_own_warps(monkeypatch):
    """Step 5 D2 (item 4): the "auto" EMU mask of gpu_s's GEMM counts the
    GEMM's warps per multiprocessor (64 x 64 tiles of a band, 8 warps each),
    not one per sample: on the RTX 3090 (82 multiprocessors, 8.6) mask 15
    from 62 tiles (3,905 samples, 6.05 warps; d3's bench at 8,192 samples:
    x0.78 and x0.82 against mask 0), mask 0 below and on a full-rate FP64
    device (8.0); a band of more than 64 rows counts its row tiles."""
    device = types.SimpleNamespace(sm_count=82)
    monkeypatch.setattr(gpu, "_capability", lambda device: "86")
    assert _dft_s._GEMM_EMU_WARPS == 6 and _dft_s._B_R == 64
    assert [_dft_s._gemm_emu(device, n) for n in (1, 3904, 3905, 8192, 1 << 20)] == [
        0,
        0,
        15,
        15,
        15,
    ]
    monkeypatch.setattr(_dft_s, "_B_R", 128)
    assert [_dft_s._gemm_emu(device, n) for n in (1920, 1921)] == [0, 15]
    monkeypatch.setattr(gpu, "_capability", lambda device: "80")
    assert _dft_s._gemm_emu(device, 1 << 20) == 0
