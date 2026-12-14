"""
``gpu_s``: ``dft=fast``'s path S on the GPU, the host driver of
:mod:`astroviper._kernels.gpu.dft` (private).

C3
    Every sample that ``gpu_s`` writes has path S's bytes: those that
    ``dft=fast``'s extension writes for the same call
    (``fast/dft/src/dft_separable.cpp``'s ``compute_block``, the operations
    of ``dft_s_kernels.inc``, the write of ``dft_call.hpp``'s
    ``write_samples``), whatever the threads, the block size, the bands and
    the cos/sin variant. A plane's
    layout and packed weights are ``dft=fast``'s own, computed on the host by
    its private entries ``_analyse`` and ``_pack`` (the C++ functions that its
    ``decide`` and ``dft_predict`` run); the device performs path S's
    arithmetic on them (``cuda/dft_separable.cu``), element by element in path
    S's order, each operation one IEEE binary64 operation rounded to nearest
    even:

    * the column phasors: per folded column f and sample k, the cosine and
      sine of the turns v_k m_f, reduced exactly before their one rounding
      (``dft_s_kernels.inc``'s ``column_phasors``: Veltkamp's ``split`` and
      ``reduced_turns``);
    * the GEMM: T_re = P cos and T_im = Q sin, each element the sequential
      sum, from +0.0, of the rounded products over the folded columns in
      their order (``dft_s_generic.cpp``'s ``multiply``), whatever the tiling
      and whether a product is formed on the integer pipe (the block's EMU
      mask: ``dmul_emu``, ``__dmul_rn``'s bits); a k-step of 16 columns whose
      weights in a 64-row tile are all +-0 is skipped there
      (:data:`_ZERO_TILES`, GD4 §6.3): its products are +-0 and an element,
      from +0.0, is never -0, so adding them changes no bit;
    * the sums over the kept image rows in their order: per sample, the row
      phasor of u_k l_i, then x_re += c t_re - s t_im and x_im += c t_im +
      s t_re per component (``dft_s_kernels.inc``'s ``row_phasors`` and
      ``add_row``);
    * per visibility polarization, its correlation of the components with
      their signs (``write_samples``'); then the write, narrowed to
      vis_data's dtype, of every value that has no NaN part.

    A sample's values depend only on its u, v and its model plane: a GEMM
    element sums over all the folded columns, and X is carried across the
    bands, so that its order over the kept rows is path S's whatever the
    bands. It is the exact separable sum; there is no NUFFT, gridding,
    w-stacking, w-projection or truncated expansion anywhere.

The order of the work. The planes are those with samples of a call that
``decide()`` sends to path S, in its order (index a_time m_chan + a_chan),
each with its used rows and its channels, both increasing; sample s of a
plane is (rows[s // n_chans], chans[s % n_chans]), path S's order
(``dft_call.hpp``'s ``Samples``). Before the first write, the block size n_b
of each plane is fixed: it halves from :data:`_N_B` (not below 8) until the
plane's device buffers (:func:`need`, at the block's size) fit the device
memory that the call may use, after one ``Device.reclaim()`` if they do not
fit at once; a plane that does not fit with blocks of 8 samples makes the
call return ``"fit"`` with nothing written (the CPU then runs it). Then per
plane:
``_pack`` on the host, P and Q uploaded and the host copies dropped, and
(:data:`_ZERO_TILES`) the flags of their zero tiles per band; per block of n_b
samples: u and v scaled on the host (scale = RN(f / 299792458.0), u =
RN(uvw0 scale), as ``dft_separable.cpp``'s ``decide_path`` and
``compute_block`` form them) and uploaded, the column phasors, the GEMM
bands of :data:`_B_R` packed rows, each followed
by its rows' sums, then the correlations; the block is downloaded and written
(by dft.py's ``_write``, the path ``"gpu"``'s) before the next one starts. A
plane without components (all its referenced values +-0) has no device work:
its samples get (+0.0, +0.0), as path S writes them.

The variant of a block (speed only): its cos/sin variant (G1 or G2, of the
column and row phasors) is dft.py's ``_variant`` of the block's samples, the
path ``"gpu"``'s rule and option: G1 below 2 warps (of 32 samples) per
multiprocessor, else G2. The EMU mask of its GEMM (bit j set forms the
products of each thread's column j on the integer pipe) is ``_variant``'s
when the option forces one, else :func:`_gemm_emu`'s, by the GEMM's own
warps per multiprocessor (its grid of 64 x 64 tiles, 8 warps each), not the
block's samples: 15 from :data:`_GEMM_EMU_WARPS` on a device whose FP64 rate
is at most 1/32 of its FP32 rate, else 0.

The share (``_share``, GD4 §6.5). A call whose used rows all map to one model
time t may give the CPU the flat rows [r_s, n_rows) of the n_time x
n_baseline axis: ``dft=fast``'s extension computes them meanwhile, in a
thread (it releases the GIL), from views of vis_data and uvw from flat row
r_s on as one time of model time t, the call's other arguments and threads.
Its bytes are path S's: a sample's do not depend on how the rows are split
between calls that take path S (``dft_separable.cpp``'s opening comment),
and the share runs only when ``decide()`` sends it to path S on the call's
planes (else
``share_rule`` ``"decide"``, and the GPU computes every row). r_s is timing
only: a forced fraction f gives round(f n_rows) (1 and ``"off"``: no share);
``"auto"`` (:func:`split_rows`) compares the two rates, path S's
multiply-adds per second on the device (:data:`_GPU_MAC_RATE` x its
multiprocessors / 82) and on the CPU's threads (:data:`_CPU_MAC_RATE` x
the threads, at most the physical cores: dft.py's ``_cpu_threads``), each
times its calibration factor for the call's kind (:func:`_kind`: its planes'
largest component count) and threads (:func:`_key`). The factors follow
L4's rule, dft.py's code (``_calibrate_kind``, ``_Calibration``): every GPU
call at the "auto" variant, shared or not, measures the GPU's factor from
its wall (that of its blocks, the uploads before them not counted), unless
it compiled or loaded a kernel; a shared one the CPU's from its share's; a
wall shorter than 0.2 s measures nothing, and each measure moves a factor
by at most a factor 2 (dft.py's ``_FACTOR_STEP``). The device's rate is an
estimate only on the FP64 class that it was measured on (dft.py's
``_RATED_FP64``, the RTX 3090's): on another, ``"auto"`` gives the GPU every
row (``share_rule`` ``"unrated"``) until a GPU call of the kind has measured
the GPU's rate there, that first measure taken as it is (L4's rule). A call
that ``"auto"`` gives the CPU alone (``"share"``) measures nothing. The
planes' weights must all fit on
the device with the block buffers (else ``"memory"``); every plane is packed
and uploaded before the share starts, so that the host holds no P or Q while
the CPU computes. Then the GPU computes its rows, plane by plane; the share
is joined; a share that declines (resources) is computed by the GPU after
its own rows.

The memory bound. Device, per plane (:func:`need`): P and Q, 8 R_pad F bytes
each (R_pad: the packed rows R C rounded up to 6), m_a, the kept rows' l, the
correlations' components and signs (16 n_pol each), the zero-tile flags of P
and Q (one byte per 64-row tile of a band and k-step of 16 columns each), and
per block u and v (8 n_b each), the column phasors (8 F n_b each), one band
of T_re and T_im (8 :data:`_B_R` n_b each), X_re and X_im (8 C n_b each) and
the block's values (16 n_pol n_b), each rounded up to 512 bytes; a shared
call holds every plane's weights at once. Host: P and Q (16 R_pad F) between
``_pack`` and the upload, each plane's layout (O(R + F + C)), the used rows
of each model time with samples (8 bytes a row, one array per model time,
which its planes share: one model time of 20,000 used rows and 64 model
channels holds 160 kB of them, where a copy per plane held 10.2 MB, M) and
a block's samples (O(n_b n_pol)); a CPU share uses ``dft=fast``'s own
memory.

Errors. Any exception of the device or of the executor once the device is
held (the share's rule included) is raised as
``RuntimeError("dft=gpu: gpu_s failed at plane <index> block <b>: ...")``
from it (b counts the blocks that the GPU computed of the plane from 0), with
the attribute ``samples_written``, its frames cleared: the blocks written
before it keep path S's bytes and the later ones are untouched (GD4 §4.7).
No CPU retry. A CPU share is joined first, and its samples count once it
has written them. An interrupt (a ``BaseException`` that is no
``Exception``, such as ``KeyboardInterrupt``) is raised as it is, after the
same steps and with the same ``samples_written``. The executor is closed in
every case. A share that raised is raised after the GPU's rows, as
``RuntimeError("dft=gpu: gpu_s's CPU share (flat rows a to b) raised ...")``
from its exception, with ``samples_written`` (the GPU's).

No environment variable is read here: the options are the bound entry's.

The executor (:func:`executor`, one object per call) is the device side. Its
attributes are ``device`` (the :class:`_runtime.Device`), ``compile_s``
(seconds spent compiling or loading its kernels in the call) and
``device_s`` (seconds of its device work); its methods ``put(array)`` (an
upload), ``zeros(shape, dtype=float64)`` (zeros), ``get(array)`` (a
download), ``wait()`` (until the work queued so far is done), ``close()``
(the call's memory back to the device, at its end), ``column_phasors(v, m_a,
n, F, var, emu)`` -> (cos, sin), each (F, n), the first kernel of a block,
whose variant (``var``, ``emu``) it gives; ``tile_flags(A, F, r0, r1,
flags)``, in place on the uint8 ``flags`` (tiles, k-steps): 1 where the
weights A(r, f) of the 64-row tile of [r0, r1) and the k-step of 16 columns
are all +-0; ``gemm(A, B, r0, r1, n, F, emu, flags=None)`` -> T (r1 - r0,
n), A(r, f) read at ``[r // 6, f, r % 6]`` (``_pack``'s order), the flagged
k-steps skipped; ``accumulate(u, l_kept, t_re, t_im, r0, r1, C, x_re,
x_im, n, var)``, in place on x_re and x_im (C, n), for r in [r0, r1) in order
(kept row r // C, component r % C); and ``finalize(x_re, x_im, corr, n, C,
n_pol)`` -> the values (n, n_pol, 2) in doubles, ``corr`` the uploads
``(idx, sign)`` of the layout's correlations: their components (re, im) as
(n_pol, 2) int64 (-1: none) and their signs (re_sign, im_sign) as (n_pol, 2)
doubles. :class:`_Cuda` is the GPU's (``cuda/dft_separable.cu``): CuPy arrays
on ``device.stream``, the kernels launched through :func:`_launch`, the device
time measured by CUDA events.
"""

import contextlib
import functools
import os
import threading
import time
from typing import NamedTuple

import numpy as np

from astroviper._kernels.gpu import _runtime

#: Timing only (no byte depends on them; tests patch them): the samples per
#: block (halved, down to 8, to fit), the packed rows per band of the GEMM,
#: path S's multiply-adds per second per CPU thread (GD4 m4, M) and the least
#: CPU time worth the GPU (the fill rule: GD4 §6.5's 5e10 MAC at 6 threads),
#: its threads at most the physical cores (L4b's B2, M, ``impl/l4b/b2/``: any
#: least time in (0.26, 0.33] s routes the swept calls at 1, 6 and 12 threads
#: as 0.3 s does; at threads 0, 24 logical CPUs of 12 cores, the calls of
#: 1.1e11 and 1.6e11 multiply-adds, below the 24 threads' bound and above the
#: 12 cores', are 5 % and 23 % faster on the GPU).
_N_B = 8192
_B_R = 64
_CPU_MAC_RATE = 25.8e9
_MIN_SECONDS = 0.3
_MIN_N_B = 8
#: The threads of a block of the kernels, and the edge of the GEMM's tile
#: (``cuda/dft_separable.cu``'s __launch_bounds__ and kTile).
_THREADS = 256
_TILE = 64
#: The most blocks along a grid's y axis (CUDA's limit).
_GRID_Y = 65535
#: The rows of a micro-panel of _pack's P and Q (kTileRows).
_TILE_ROWS = 6
#: The GEMM's folded columns per k-step (``cuda/dft_separable.cu``'s kStep).
_K_STEP = 16
#: The zero-tile skip of the GEMM (GD4 §6.3; exact, so speed only; tests
#: patch it).
_ZERO_TILES = True
#: The GEMM's warps per multiprocessor from which its products are formed on the
#: integer pipe (mask 15) on an FP64-starved device (step 5 D2, item 4, M on the
#: RTX 3090, ``impl/l4b/s5/d3/bench_1_emu.json``: at _N_B 8192, 12.5 GEMM warps
#: per multiprocessor, the mask 15 takes Cygnus's w = 0 plane from 3.27 to 2.55
#: s and HL Tau's from 0.555 to 0.453 s, the mask 3 to 2.68 and 0.460 s; the
#: block rule of the path "gpu", by samples, gave mask 0 there).
_GEMM_EMU_WARPS = 6
#: The "auto" share (GD4 §6.5; timing only, E until G9): path S's
#: multiply-adds per second on the GPU on 82 multiprocessors (the RTX 3090,
#: GD4 EJ 0, M). The bounds of the CPU's fraction of the two rates, the least
#: seconds of each side at its rate and the clock of the walls are dft.py's
#: (``_SHARE_BOUNDS``, ``_SHARE_MIN_S``, ``_clock``), as are the poll of the
#: device's events (``_wait``), the pool's rounding (``_rounded``), the speed
#: of light and the preludes (``_PRELUDE``): one value for both paths, which a
#: patch of dft.py's reaches (:func:`_dft`).
_GPU_MAC_RATE = 132e9
#: The reasons of a path S call that the CPU runs.
LAYOUT, FILL, FIT, SHARE = "layout", "fill", "fit", "share"
#: The trace's ``share_rule``: the option's rule, or why the call was not
#: shared.
OFF, FORCED, AUTO, UNRATED, TIMES, MEMORY, DECIDE = (
    "off",
    "forced",
    "auto",
    "unrated",
    "times",
    "memory",
    "decide",
)


def _dft():
    """:mod:`astroviper._kernels.gpu.dft`, whose rules, helpers and constants
    ``gpu_s`` shares with the path ``"gpu"`` (the variant of a block, the
    device memory available, the rated FP64 class, the write, the share's
    bounds and clock, the poll, the pool's rounding, the speed of light, the
    preludes): imported when first needed, since it imports this module, and
    read at each use, so that a patch of one of them reaches both paths."""
    from astroviper._kernels.gpu import dft

    return dft


class Plane(NamedTuple):
    """A model plane with samples of a path S call, analysed."""

    index: int  # a_time * m_chan + a_chan (decide()'s numbering)
    a_time: int
    a_chan: int
    rows: np.ndarray  # int64, read only: a_time's used flat rows, increasing (shared)
    chans: np.ndarray  # int64: the channels of model channel a_chan, increasing
    n: int  # samples: len(rows) * len(chans)
    layout: dict  # _analyse's
    C: int  # components
    R: int  # kept image rows
    F: int  # folded columns
    n_packed: int  # R * C
    mac: int  # 2 n C R F
    analyse_s: float  # the seconds of its analysis


def _values(call, a_time, a_chan):
    """Model plane (a_time, a_chan) as ``_analyse`` and ``_pack`` take it:
    the plane itself, or an aligned C-contiguous copy of a misaligned one."""
    values = call.model[a_time, a_chan]
    return values if values.flags.aligned else values.copy()


def plan(fast, call, plan, options, decision=None):
    """``(None, planes)``: the :class:`Plane` of each of ``plan.planes``
    (dft.py's ``_Plan`` of a call that ``decide()`` sends to path S), or
    ``(reason, None)``: the reason that the CPU runs the call, ``"layout"``
    (``_analyse`` gives no layout, which cannot follow decide()'s S: both
    run the same analysis) or ``"fill"`` (with ``gpu_min_size`` > 0, fewer
    multiply-adds than :data:`_MIN_SECONDS` of the CPU's threads, at most the
    physical cores (dft.py's ``_cpu_threads``): first by :func:`_shape_mac`,
    with no plane analysed, then by the planes'). The layouts are those of
    ``decision`` (the one that ``decide(..., _keep=True)`` kept for the call:
    its analysis, ``_Decision._layouts()``), so that no plane is analysed
    again; without one, ``_analyse``'s of each plane."""
    least = None
    if options.min_size:
        threads = _dft()._cpu_threads(min(plan.threads, os.cpu_count() or 1))
        least = _MIN_SECONDS * _CPU_MAC_RATE * threads
        if _shape_mac(call, plan) < least:
            return FILL, None  # as the planes' would: decide()'s S implies a layout
    m_chan = call.model.shape[1]
    used = plan.used.reshape(-1)
    time_of_row = np.repeat(call.time_map, call.uvw.shape[1])
    planes, rows_of = [], {}  # rows_of: model time -> its used rows, shared
    kept = None
    if decision is not None:
        t0 = time.perf_counter()
        kept = decision._layouts()
        kept_s = (time.perf_counter() - t0) / max(len(kept), 1)
        if len(kept) != len(plan.planes):
            kept = None  # not this call's planes: analyse them
    for k, p in enumerate(plan.planes):
        a_time, a_chan = divmod(p, m_chan)
        if kept is not None:
            layout, analyse_s = kept[k], kept_s
        else:
            t0 = time.perf_counter()
            layout = fast._analyse(
                _values(call, a_time, a_chan),
                call.pol_map,
                call.m,
                call.threads,
                isa=options.cpu_isa,
            )
            analyse_s = time.perf_counter() - t0
        if layout is None:
            return LAYOUT, None
        rows = rows_of.get(a_time)
        if rows is None:  # one array per model time, read only, for all its planes
            rows = np.flatnonzero(used & (time_of_row == a_time)).astype(np.int64)
            rows.flags.writeable = False
            rows_of[a_time] = rows
        chans = np.flatnonzero(call.frequency_map == a_chan).astype(np.int64)
        n = rows.size * chans.size
        C, R, F = (len(layout[k]) for k in ("components", "rows", "column_a"))
        mac = 2 * n * C * R * F
        planes.append(
            Plane(
                p,
                a_time,
                a_chan,
                rows,
                chans,
                n,
                layout,
                C,
                R,
                F,
                R * C,
                mac,
                analyse_s,
            )
        )
    if least is not None and sum(q.mac for q in planes) < least:
        return FILL, None
    return None, tuple(planes)


def _shape_mac(call, plan):
    """The multiply-adds of path S that a call cannot exceed, from its shapes
    alone: per sample 2 C R F, with at most C components (each part, real or
    imaginary, of each referenced model polarization: ``_analyse``'s
    candidates), R kept image rows (of n_l) and F folded columns (of n_m)."""
    n_l, n_m = call.model.shape[3:]
    parts = 2 if call.model.dtype.kind == "c" else 1
    components = parts * int(np.unique(call.pol_map).size)
    return 2 * plan.total * components * n_l * n_m


def scaled(call, rows_k, chans_k):
    """``(u, v)`` of the samples (flat rows ``rows_k``, channels ``chans_k``)
    in turns per unit direction cosine, as path S forms them: scale = RN(f /
    299792458.0) per channel, then u = RN(uvw0 scale) and v = RN(uvw1 scale),
    one rounding each (``dft_separable.cpp``: the scale of ``decide_path``,
    u and v of ``compute_block``)."""
    scale = np.divide(call.frequency[chans_k], _dft()._SPEED_OF_LIGHT)
    uvw = call.uvw.reshape(-1, 3)
    return np.multiply(uvw[rows_k, 0], scale), np.multiply(uvw[rows_k, 1], scale)


def _bands(n_packed):
    """``(bands, tiles)``: the GEMM's bands of a plane's packed rows, each
    ``(r0, r1, o, t)``: its rows [r0, r1), its t row tiles of 64 (as
    ``s_gemm``'s blocks tile them), whose flags are the rows [o, o + t) of
    the plane's flags; and the tiles of all the bands."""
    bands, tiles = [], 0
    for r0 in range(0, n_packed, _B_R):
        r1 = min(r0 + _B_R, n_packed)
        t = _blocks(r1 - r0, _TILE)
        bands.append((r0, r1, tiles, t))
        tiles += t
    return bands, tiles


def _resident(plane, n_pol):
    """The device bytes of a plane's weights and layout, which stay on the
    device while its blocks run: P, Q, m_a, the kept rows' l, the
    correlations and (:data:`_ZERO_TILES`) the flags of P and Q."""
    if plane.C == 0:
        return 0
    r_pad = -(-plane.n_packed // _TILE_ROWS) * _TILE_ROWS
    R, F = plane.R, plane.F
    flags = ()
    if _ZERO_TILES and F:
        flags = (_bands(plane.n_packed)[1] * _blocks(F, _K_STEP),) * 2
    return _dft()._rounded(
        *(8 * r_pad * F,) * 2,  # P, Q
        8 * F,  # m_a
        8 * R,  # l_kept
        *(16 * n_pol,) * 2,  # the correlations' components and signs
        *flags,  # the zero-tile flags of P and Q
    )


def _block_bytes(plane, n_b, n_pol):
    """The device bytes of a block of ``n_b`` samples of a plane."""
    if plane.C == 0:
        return 0
    C, F = plane.C, plane.F
    return _dft()._rounded(
        *(8 * n_b,) * 2,  # u, v
        *(8 * F * n_b,) * 2,  # cos, sin
        *(8 * _B_R * n_b,) * 2,  # T_re, T_im
        *(8 * C * n_b,) * 2,  # X_re, X_im
        16 * n_pol * n_b,  # the block's values
    )


def need(plane, n_b, n_pol):
    """The device bytes of a plane in blocks of ``n_b`` samples (0 for a
    plane without components, which has no device work); see the module
    docstring."""
    return _resident(plane, n_pol) + _block_bytes(plane, n_b, n_pol)


def _available(device, limit):
    """``(bytes, cap)``: ``_runtime.Device.available(limit)``, the device
    memory a call can still allocate within ``cap``, the smaller of CuPy's
    pool limit and ``limit`` (None: no cap); the rule of dft.py's fit check
    too (tests patch this name)."""
    return device.available(limit)


def _block_sizes(device, planes, n_pol, limit):
    """``(sizes, available)``: the block size of each plane, or None when one
    does not fit with blocks of :data:`_MIN_N_B` samples (nothing is written
    before); and the device bytes available (None if not read: no plane has
    device work)."""
    available, reclaimed, sizes = None, False, []
    for plane in planes:
        n_b = _N_B
        while plane.C:
            if available is None:
                available = _available(device, limit)[0]
            if need(plane, min(n_b, plane.n), n_pol) <= available:
                break
            if not reclaimed:
                device.reclaim()
                reclaimed = True
                available = _available(device, limit)[0]
            elif n_b <= _MIN_N_B:
                return None, available
            else:
                n_b = max(n_b // 2, _MIN_N_B)
        sizes.append(n_b)
    return sizes, available


# ---------------------------------------------------------------------------------------------- the share
def _rates(device, threads):
    """``(R_gpu, R_cpu)``: path S's estimated multiply-adds per second on the
    device (:data:`_GPU_MAC_RATE` scaled by its multiprocessors) and on the
    CPU's ``threads`` (:func:`_threads`), at most the physical cores (dft.py's
    ``_cpu_threads``)."""
    cpu = _dft()._cpu_threads(_threads(threads))
    return _GPU_MAC_RATE * device.sm_count / 82, _CPU_MAC_RATE * cpu


def _threads(threads):
    """The CPU threads of a call of ``processing_function_threads``
    ``threads``: itself, at most the logical CPUs (<= 0: every one)."""
    cores = os.cpu_count() or 1
    return min(threads if threads > 0 else cores, cores)


def split_rows(share, n_rows, used, mac, rates, factors=(1.0, 1.0)):
    """r_s: the GPU computes the flat rows [0, r_s) of a call of ``n_rows``
    flat rows and ``mac`` multiply-adds, the CPU [r_s, n_rows) (none at r_s
    = n_rows); or None: the CPU computes the whole call. ``used``: the used
    flat rows, increasing.

    ``share`` ``"off"``: n_rows; the GPU's fraction f in [0, 1]: round(f
    n_rows) (ties to even); ``"auto"``: with the rates ``(R_gpu, R_cpu)``
    (:func:`_rates`) times their calibration ``factors``, the CPU's fraction
    f_cpu = R_cpu / (R_cpu + R_gpu): above dft.py's ``_SHARE_BOUNDS`` None,
    below them n_rows; within them round((1 - f_cpu) n_rows), if each side
    then takes at least dft.py's ``_SHARE_MIN_S`` seconds at its rate (its
    used rows' fraction of ``mac``), else n_rows. Timing only: no byte
    depends on r_s."""
    if share == "off":
        return n_rows
    if share != "auto":
        return round(share * n_rows)
    dft = _dft()
    r_gpu, r_cpu = rates[0] * factors[0], rates[1] * factors[1]
    if not (r_gpu > 0.0 and r_cpu > 0.0):  # NaN fails too
        return n_rows
    f_cpu = r_cpu / (r_cpu + r_gpu)
    low, high = dft._SHARE_BOUNDS
    if f_cpu > high:
        return None
    if not (f_cpu >= low and used.size):
        return n_rows
    r_s = round((1.0 - f_cpu) * n_rows)
    gpu_rows = int(np.searchsorted(used, r_s))
    gpu_s = mac * gpu_rows / used.size / r_gpu
    cpu_s = mac * (used.size - gpu_rows) / used.size / r_cpu
    if min(gpu_s, cpu_s) < dft._SHARE_MIN_S:
        return n_rows
    return r_s


def _kind(planes):
    """The kind of a path S call (its :class:`Plane` s), the first part of
    its calibration key (:func:`_key`): ``("S", C)``, C the largest component
    count of its planes; the counterpart of the path ``"gpu"``'s kinds
    (dft.py's ``_kind``: the largest chain count, complex or not), in keys of
    its own, since gpu_s's rates and walls count path S's multiply-adds, not
    kept terms."""
    return "S", max((q.C for q in planes), default=0)


def _key(planes, call):
    """The calibration key of a path S call: its :func:`_kind` and its CPU
    threads (:func:`_threads`), dft.py's ``_key``."""
    return _dft()._key(_kind(planes), _threads(call.threads))


def _calibrate(executor, call, planes, options, gpu_mac, gpu_s, cpu_mac=0, cpu_s=None):
    """After a call that the GPU ran (``gpu_mac`` of path S's multiply-adds
    in ``gpu_s`` seconds of its blocks), with a share that wrote path S's
    bytes (``cpu_mac`` in ``cpu_s`` seconds; None: no share): L4's rule,
    dft.py's ``_calibrate_kind`` on the call's :func:`_key` and
    :func:`_rates` (nothing at a forced ``_variant``; no GPU factor from a
    call that compiled or loaded a kernel, ``executor.compile_s`` > 0; no
    factor from a wall below 0.2 s; each moved by at most a factor 2)."""
    device = executor.device
    rates = functools.partial(_rates, device, call.threads)
    loaded = executor.compile_s > 0.0
    _dft()._calibrate_kind(
        device,
        _key(planes, call),
        rates,
        options,
        gpu_mac,
        gpu_s,
        cpu_mac,
        cpu_s,
        loaded,
    )


def _split(device, call, planes, used, n_rows, share):
    """``(rule, r_s, t)``: the share's rule (``share_rule``), the flat rows
    [0, r_s) of the GPU (:func:`split_rows`; None: the CPU runs the whole
    call) and the model time t of every used row (None when the call is not
    shared: ``"off"``; ``"unrated"``, an ``"auto"`` share on a device of an
    FP64 class without measured rates, before a GPU call of the kind and
    threads has measured the GPU's rate there; or ``"times"``, used rows of
    several model times)."""
    if share == "off":
        return OFF, n_rows, None
    dft = _dft()
    key = _key(planes, call)
    if share == "auto" and not (dft._rated(device) or dft._calibration.measured(key)):
        return UNRATED, n_rows, None
    rule = AUTO if share == "auto" else FORCED
    mac = sum(q.mac for q in planes)
    rates = _rates(device, call.threads)
    r_s = split_rows(share, n_rows, used, mac, rates, dft._calibration.get(key))
    if r_s is None:
        return rule, None, None
    times = np.unique(np.repeat(call.time_map, call.uvw.shape[1])[used])
    if times.size != 1:
        return TIMES, n_rows, None
    return rule, r_s, int(times[0])


def _share_arguments(call, r_s, t):
    """The CPU share's arguments: the call's, but for views of vis_data and
    uvw from flat row r_s on as one time (``reshape(1, n_rows, ...)[:,
    r_s:]``), of model time t (``time_map = [t]``)."""
    n_time, n_baseline, n_chan, n_pol = call.vis.shape
    n_rows = n_time * n_baseline
    return (
        call.model,
        call.vis.reshape(1, n_rows, n_chan, n_pol)[:, r_s:],
        call.uvw.reshape(1, n_rows, 3)[:, r_s:],
        call.frequency,
        call.frequency_map,
        np.array([t], np.int64),
        call.pol_map,
        call.l,
        call.m,
        call.threads,
    )


class _Share:
    """The CPU's share of a path S call: the flat rows [r_s, n_rows), run by
    ``dft=fast``'s extension (``dft_predict(*args, isa=isa)``, ``isa`` the
    call's ``_cpu_isa``) in a worker thread while the GPU computes its rows;
    ``rows``, ``samples`` and ``mac`` are the share's used rows, samples and
    multiply-adds."""

    def __init__(self, fast, args, isa, r_s, n_rows, rows, samples, mac):
        self.fast, self.args, self.isa = fast, args, isa
        self.r_s, self.n_rows = r_s, n_rows
        self.rows, self.samples, self.mac = rows, samples, mac
        self.thread = None
        self.path = self.error = None
        self.seconds = 0.0

    def start(self):
        thread = threading.Thread(target=self._run, name="dft=gpu gpu_s CPU share")
        thread.start()
        self.thread = thread

    def _run(self):
        clock = _dft()._clock
        t0 = clock()
        try:
            self.path = self.fast.dft_predict(*self.args, isa=self.isa)
        except BaseException as e:  # raised after the GPU's rows
            self.error = e
        self.seconds = clock() - t0

    def join(self):
        if self.thread is not None:
            self.thread.join()

    def failure(self):
        """``(error, cause)``: the RuntimeError of a share that raised (or
        returned another path than S or DECLINED), or ``(None, None)``."""
        rows = f"gpu_s's CPU share (flat rows {self.r_s} to {self.n_rows - 1})"
        if self.error is not None:
            e = self.error
            message = f"dft=gpu: {rows} raised {type(e).__name__}: {e}"
            return RuntimeError(message), e
        if self.path not in ("S", self.fast.DECLINED):
            return RuntimeError(
                f"dft=gpu: {rows} returned {self.path!r}, not 'S'"
            ), None
        return None, None


def _share(fast, call, planes, sizes, available, used, r_s, n_rows, t, n_pol, isa):
    """``(share, rule)``: the CPU's share of the flat rows [r_s, n_rows)
    (:class:`_Share`, not started), or None: the GPU computes every row,
    because the share has no used row (``rule`` None), the planes' weights do
    not all fit on the device with the block buffers (``"memory"``) or
    ``decide()`` would not send the share to path S on the call's planes
    (``"decide"``: such a share never runs on the CPU); ``isa``: the call's
    ``_cpu_isa``, that of the share's ``decide`` and ``dft_predict``."""
    cpu_rows = used.size - int(np.searchsorted(used, r_s))
    if cpu_rows == 0:
        return None, None
    resident = sum(_resident(q, n_pol) for q in planes)
    blocks = (
        _block_bytes(q, min(n_b, q.n), n_pol)
        for q, n_b in zip(planes, sizes, strict=True)
    )
    total = resident + max(blocks, default=0)
    if total and not (available is not None and total <= available):
        return None, MEMORY
    args = _share_arguments(call, r_s, t)
    m_time, m_chan = call.model.shape[:2]
    indices = {q.index for q in planes}
    engines = tuple("S" if p in indices else None for p in range(m_time * m_chan))
    path, share_engines = fast.decide(*args, isa=isa)
    if path != "S" or tuple(share_engines) != engines:
        return None, DECIDE
    samples = cpu_rows * sum(q.chans.size for q in planes)
    mac = sum(q.mac for q in planes) * cpu_rows // used.size
    return _Share(fast, args, isa, r_s, n_rows, cpu_rows, samples, mac), None


def _write(vis3, rows, chans, out):
    """The write of a block of samples (path S's, ``dft_call.hpp``'s
    ``write_samples``, is the reference's): dft.py's ``_write`` with
    polarization p's values
    ``out[:, p]`` (``vis3``: vis_data as (rows, channels, polarizations); the
    current values with a NaN part kept)."""
    _dft()._write(vis3, rows, chans, range(vis3.shape[2]), out)


class _Weights(NamedTuple):
    """A plane's uploads: P, Q, m_a, the kept rows' l, the correlations, the
    GEMM's bands (:func:`_bands`), the zero-tile flags of P and Q (or None)
    and the multiply-adds that a sample skips in their flagged tile-steps
    (each one's rows x columns: a band's last row tile and the last k-step
    may hold fewer than 64 x 16)."""

    p: object
    q: object
    m: object
    l: object
    corr: tuple
    bands: list
    flags_p: object
    flags_q: object
    skipped: int


def _upload(executor, fast, call, plane, options, stats, tiles):
    """A plane's :class:`_Weights` on the device (None for a plane without
    components): ``_pack`` on the host, P and Q uploaded and the host copies
    dropped, then (:data:`_ZERO_TILES`) their flags per band; ``tiles``
    counts the tile-steps (skipped, all)."""
    if plane.C == 0:
        return None
    n_pol = call.vis.shape[3]
    F = plane.F
    t0 = time.perf_counter()
    p, q = fast._pack(
        _values(call, plane.a_time, plane.a_chan),
        plane.layout,
        call.l,
        call.m,
        call.threads,
        isa=options.cpu_isa,
    )
    stats["host_s"] += time.perf_counter() - t0
    d_p, d_q = executor.put(p), executor.put(q)
    del p, q
    layout = plane.layout
    d_m = executor.put(np.asarray(layout["m_a"], np.float64))
    d_l = executor.put(np.ascontiguousarray(call.l[layout["rows"]], np.float64))
    corr = layout["correlations"]
    d_corr = (
        executor.put(np.array([c[:2] for c in corr], np.int64).reshape(n_pol, 2)),
        executor.put(np.array([c[2:] for c in corr], np.float64).reshape(n_pol, 2)),
    )
    bands, n_tiles = _bands(plane.n_packed)
    flags, skipped = (None, None), 0
    if _ZERO_TILES and F:
        n_k = _blocks(F, _K_STEP)
        flags = tuple(executor.zeros((n_tiles, n_k), np.uint8) for _ in range(2))
        for A, plane_flags in zip((d_p, d_q), flags, strict=True):
            for r0, r1, o, t in bands:
                executor.tile_flags(A, F, r0, r1, plane_flags[o : o + t])
        # each row tile's rows (in the flags' order) and each k-step's columns
        rows = np.concatenate(
            [
                np.minimum(_TILE, r1 - r0 - _TILE * np.arange(t))
                for r0, r1, _, t in bands
            ]
        )
        depth = np.minimum(_K_STEP, F - _K_STEP * np.arange(n_k))
        for f in flags:
            flagged = executor.get(f) != 0
            tiles[0] += int(np.count_nonzero(flagged))
            skipped += int(rows @ flagged @ depth)
        tiles[1] += 2 * n_tiles * n_k
    return _Weights(d_p, d_q, d_m, d_l, d_corr, bands, *flags, skipped)


def _gemm_emu(device, n):
    """The "auto" EMU mask of the GEMM of a block of ``n`` samples: 15 on a
    device whose FP64 rate is at most 1/32 of its FP32 rate (not dft.py's
    ``_FULL_RATE_FP64``) once the GEMM's grid (``_Cuda.gemm``: 64 x 64 tiles of
    a band of :data:`_B_R` rows, 8 warps each) holds :data:`_GEMM_EMU_WARPS`
    warps per multiprocessor, else 0. Speed only."""
    dft = _dft()
    if str(dft._capability(device)) in dft._FULL_RATE_FP64:
        return 0
    warps = 8 * _blocks(n, _TILE) * _blocks(_B_R, _TILE) / device.sm_count
    return 15 if warps >= _GEMM_EMU_WARPS else 0


def _compute(
    executor, call, vis3, plane, weights, rows, n_b, options, stats, by_var, at
):
    """The samples of ``plane`` in the flat rows ``rows`` (some of its rows,
    increasing) in blocks of ``n_b`` samples, each written once computed;
    ``at[1]`` is the block in progress, counted on from its value. The
    plane counts as begun (``executor.begun``) when it has samples here; the
    ``_fail_plane``-th one begun fails at its first launch (as on the path
    ``"gpu"``: fault injection for tests)."""
    n_pol = vis3.shape[2]
    n_chans = plane.chans.size
    n_all = rows.size * n_chans
    C, F = plane.C, plane.F
    position = None
    if n_all:
        executor.begun += 1
        position = executor.begun
    if C:
        d_p, d_q, d_m, d_l, d_corr = weights[:5]
    for s0 in range(0, n_all, n_b):
        n = min(n_b, n_all - s0)
        s = np.arange(s0, s0 + n)
        rows_k, chans_k = rows[s // n_chans], plane.chans[s % n_chans]
        if C == 0:
            out = np.zeros((n, n_pol, 2))
        else:
            if s0 == 0 and position == options.fail_plane:
                raise RuntimeError(
                    f"dft=gpu: injected launch failure at plane {position} (_fail_plane)"
                )
            var, emu = _dft()._variant(executor.device, options, n)
            if options.emu is None:  # the GEMM's own rule (_gemm_emu)
                emu = _gemm_emu(executor.device, n)
            by_var[var, emu] = by_var.get((var, emu), 0) + n
            u, v = scaled(call, rows_k, chans_k)
            d_u, d_v = executor.put(u), executor.put(v)
            x_re, x_im = executor.zeros((C, n)), executor.zeros((C, n))
            cos, sin = executor.column_phasors(d_v, d_m, n, F, var, emu)
            for r0, r1, o, t in weights.bands:
                f_p, f_q = (f if f is None else f[o : o + t] for f in weights[6:8])
                t_re = executor.gemm(d_p, cos, r0, r1, n, F, emu, f_p)
                t_im = executor.gemm(d_q, sin, r0, r1, n, F, emu, f_q)
                executor.accumulate(d_u, d_l, t_re, t_im, r0, r1, C, x_re, x_im, n, var)
                del t_re, t_im
            d_out = executor.finalize(x_re, x_im, d_corr, n, C, n_pol)
            del d_u, d_v, x_re, x_im, cos, sin
            executor.wait()
            out = executor.get(d_out)
            del d_out
            stats["skipped_mac"] += n * weights.skipped
        _write(vis3, rows_k, chans_k, out)
        stats["samples_written"] += n
        at[1] += 1


def _plane(executor, fast, call, vis3, plane, n_b, options, stats, by_var, tiles, at):
    """Every sample of ``plane`` (an unshared call); returns the wall of its
    blocks, the upload before them not counted (dft.py's ``_clock``). (The
    device arrays live in this frame only, which ``_runtime.clear_frames``
    clears on an error.)"""
    weights = _upload(executor, fast, call, plane, options, stats, tiles)
    clock = _dft()._clock
    t0 = clock()
    _compute(
        executor,
        call,
        vis3,
        plane,
        weights,
        plane.rows,
        n_b,
        options,
        stats,
        by_var,
        at,
    )
    return clock() - t0


def _shared(
    executor, fast, call, vis3, planes, sizes, share, options, stats, by_var, tiles, at
):
    """A shared call: every plane uploaded, then the share started, the
    GPU's rows [0, r_s) of every plane computed and the share joined (also
    when the GPU raised); a share that declined has its rows computed by the
    GPU after its own; the walls of one that wrote path S's bytes calibrate
    the "auto" share's rates (:func:`_calibrate`). (The device arrays live
    in this frame only.)"""
    weights = []
    for plane in planes:
        at[:] = [plane.index, 0]
        weights.append(_upload(executor, fast, call, plane, options, stats, tiles))
    blocks = [0] * len(planes)
    clock = _dft()._clock
    share.start()
    t0 = clock()
    try:
        for k, (plane, n_b, w) in enumerate(zip(planes, sizes, weights, strict=True)):
            at[:] = [plane.index, 0]
            rows = plane.rows[plane.rows < share.r_s]
            _compute(
                executor, call, vis3, plane, w, rows, n_b, options, stats, by_var, at
            )
            blocks[k] = at[1]
    finally:
        gpu_s = clock() - t0
        share.join()
        stats["cpu_s"] = share.seconds
        if share.error is None and share.path == "S":
            stats["samples_written"] += share.samples
    if share.failure()[0] is not None:
        return
    if share.path == fast.DECLINED:  # resources: it wrote nothing
        stats["cpu_share_declined"] = True
        stats.update(gpu_rows=stats["gpu_rows"] + share.rows, cpu_rows=0, cpu_share=0.0)
        for k, (plane, n_b, w) in enumerate(zip(planes, sizes, weights, strict=True)):
            at[:] = [plane.index, blocks[k]]
            rows = plane.rows[plane.rows >= share.r_s]
            _compute(
                executor, call, vis3, plane, w, rows, n_b, options, stats, by_var, at
            )
        return
    gpu_mac = stats["mac"] - share.mac
    _calibrate(
        executor, call, planes, options, gpu_mac, gpu_s, share.mac, share.seconds
    )


def run(executor, fast, call, planes, options, stats):
    """Run a path S call's ``planes`` (:func:`plan`) on the device of
    ``executor``, the device held, with its CPU share if any: None once every
    sample is written, or the reason the CPU runs the call, with nothing
    written: ``"share"`` (the "auto" share's CPU alone) or ``"fit"``. The
    trace's fields go to ``stats``: planes, samples, mac, n_b (the smallest
    block size), band_rows, var and emu (the cos/sin variant and the GEMM's
    EMU mask that ran the most samples; None when no block ran on the
    device), host_s (analysis and packing), device_s (the executor's), init_s,
    compile_s, samples_written, cpu_share, gpu_rows, cpu_rows, cpu_s,
    share_rule, cpu_share_declined, zero_tiles and skipped_mac. The executor
    is closed at the end, also when the call raises (see the module
    docstring's errors)."""
    device = executor.device
    n_pol = call.vis.shape[3]
    n_rows = call.uvw.shape[0] * call.uvw.shape[1]
    used = np.flatnonzero(np.isfinite(call.uvw).all(axis=2).reshape(-1))
    stats.update(
        planes=len(planes),
        samples=sum(q.n for q in planes),
        mac=sum(q.mac for q in planes),
        n_b=None,
        band_rows=_B_R,
        var=None,
        emu=None,
        host_s=sum(q.analyse_s for q in planes),
        device_s=0.0,
        init_s=device.init_s,
        compile_s=0.0,
        samples_written=0,
        cpu_share=0.0,
        gpu_rows=used.size,
        cpu_rows=0,
        cpu_s=0.0,
        share_rule=None,
        cpu_share_declined=False,
        zero_tiles=0.0,
        skipped_mac=0,
    )
    by_var, tiles, share = {}, [0, 0], None
    at = [planes[0].index if planes else -1, 0]
    executor.begun = 0  # the planes with samples begun (_fail_plane's count)
    try:
        rule, r_s, t = _split(device, call, planes, used, n_rows, options.share)
        if r_s is None:
            return SHARE
        stats["share_rule"] = rule
        sizes, available = _block_sizes(device, planes, n_pol, options.limit)
        if sizes is None:
            return FIT
        stats["n_b"] = min(sizes, default=_N_B)
        vis3 = call.vis.reshape(-1, call.vis.shape[2], n_pol)
        if r_s < n_rows:
            share, refused = _share(
                fast,
                call,
                planes,
                sizes,
                available,
                used,
                r_s,
                n_rows,
                t,
                n_pol,
                options.cpu_isa,
            )
            stats["share_rule"] = refused or rule
        if share is None:
            gpu_s = 0.0
            for plane, n_b in zip(planes, sizes, strict=True):
                at[:] = [plane.index, 0]
                gpu_s += _plane(
                    executor,
                    fast,
                    call,
                    vis3,
                    plane,
                    n_b,
                    options,
                    stats,
                    by_var,
                    tiles,
                    at,
                )
            _calibrate(executor, call, planes, options, stats["mac"], gpu_s)
        else:
            stats.update(
                gpu_rows=used.size - share.rows,
                cpu_rows=share.rows,
                cpu_share=share.rows / used.size,
            )
            _shared(
                executor,
                fast,
                call,
                vis3,
                planes,
                sizes,
                share,
                options,
                stats,
                by_var,
                tiles,
                at,
            )
    except BaseException as e:  # never retried; an interrupt is raised as it is
        if share is not None:
            share.join()  # (joined already, unless the GPU failed before it started)
        _runtime.clear_frames(e)
        if not isinstance(e, Exception):  # KeyboardInterrupt, SystemExit: as they are
            e.samples_written = stats["samples_written"]
            raise
        error = RuntimeError(
            f"dft=gpu: gpu_s failed at plane {at[0]} block {at[1]}: {e}"
        )
        error.samples_written = stats["samples_written"]
        raise error from e
    finally:
        stats["compile_s"] = executor.compile_s
        stats["device_s"] = executor.device_s
        if by_var:
            stats["var"], stats["emu"] = max(by_var, key=by_var.get)
        if tiles[1]:
            stats["zero_tiles"] = tiles[0] / tiles[1]
        executor.close()
    error, cause = share.failure() if share is not None else (None, None)
    if error is not None:  # the share's, after the GPU's rows
        error.samples_written = stats["samples_written"]
        raise error from cause
    return None


# ---------------------------------------------------------------------------------------------- the device
def _names(var, emu):
    """The name expressions of ``cuda/dft_separable.cu`` that blocks of the
    cos/sin variant ``var`` (1: G1, 2: G2) and the GEMM's EMU mask ``emu`` (0
    to 15) need, compiled together as one module."""
    return (
        f"s_column_phasors<{var}>",
        f"s_gemm<{emu}>",
        f"s_accumulate<{var}>",
        "s_finalize",
    )


#: The name expressions of ``cuda/dft_separable.cu``'s module of the zero-tile
#: flags (one per process, whatever the blocks' variant and mask).
_FLAG_NAMES = ("s_tile_flags",)


def _launch(kernel, grid, block, args):
    """One launch of ``kernel`` on the current stream (a module function, so
    that tests can make a launch fail)."""
    kernel(grid, block, args)


def _blocks(count, per_block):
    return -(-count // per_block)


class _Cuda:
    """The GPU's executor of one call (the interface in the module
    docstring): CuPy arrays on ``device.stream``, in its memory pool; the
    kernels of ``cuda/dft_separable.cu`` (one module per cos/sin variant and
    EMU mask, and one of the zero-tile flags, each compiled at its first use
    in the process; the seconds in ``compile_s``). ``device_s`` sums the
    times on the stream between a start event, recorded before the first
    operation queued since the last :meth:`wait` (a download does not
    record one), and the end event of the next :meth:`wait`: a block's
    work, and for a plane's first block also everything queued since its
    plane's first upload (P, Q, the layout, the zero-tile flags and their
    download; in a shared call, every plane's, before the first block),
    idle gaps included. Informational, as is ``host_s``."""

    def __init__(self, device):
        self.device, self.cp, self.stream = device, device.cp, device.stream
        self.compile_s = self.device_s = 0.0
        self._start = None
        self._var, self._emu = 1, 0  # the variant of the block in progress

    @contextlib.contextmanager
    def _on(self, start=True):
        """The device and its stream current; with ``start``, the start event
        recorded before the first operation since the last :meth:`wait`."""
        with self.cp.cuda.Device(self.device.id), self.stream:
            if start and self._start is None:
                self._start = self.cp.cuda.Event()
                self._start.record(self.stream)
            yield

    def _function(self, names, name):
        prelude = _dft()._PRELUDE
        key = ("dft_separable", names, False, prelude)  # Device.module's
        compiled = key in self.device.compile_s
        functions = self.device.module("dft_separable", names, prelude=prelude)
        if not compiled:
            self.compile_s += self.device.compile_s.get(key, 0.0)
        return functions[name]

    def _kernel(self, name, var, emu):
        return self._function(_names(var, emu), name)

    def put(self, array):
        host = np.ascontiguousarray(array)
        with self._on():
            d = self.cp.empty(host.shape, host.dtype)
            d.set(host, stream=self.stream)  # from pageable memory: no pinned staging
            return d

    def zeros(self, shape, dtype=np.float64):
        with self._on():
            return self.cp.zeros(shape, dtype)

    def get(self, array):
        with self._on(start=False):
            return array.get(stream=self.stream)

    def wait(self):
        with self._on():
            end = self.cp.cuda.Event()
            end.record(self.stream)
        _dft()._wait(end)  # by polling (dft.py's: GD4 §4.4)
        self.device_s += self.cp.cuda.get_elapsed_time(self._start, end) / 1e3
        self._start = None

    def close(self):
        self._start = None
        self.device.pool.free_all_blocks()  # CuPy's pinned pool is not this module's

    def column_phasors(self, v, m_a, n, F, var, emu):
        self._var, self._emu = var, emu
        with self._on():
            cos, sin = self.cp.empty((F, n)), self.cp.empty((F, n))
            if F:
                kernel = self._kernel(f"s_column_phasors<{var}>", var, emu)
                grid = (_blocks(n, _THREADS), min(F, _GRID_Y))
                args = (v, np.int64(n), m_a, np.int64(F), cos, sin)
                _launch(kernel, grid, (_THREADS,), args)
        return cos, sin

    def tile_flags(self, A, F, r0, r1, flags):
        tiles, n_k = flags.shape
        with self._on():
            kernel = self._function(_FLAG_NAMES, "s_tile_flags")
            args = (A, np.int64(F), np.int64(r0), np.int64(r1), flags)
            _launch(kernel, (n_k, tiles), (_THREADS,), args)

    def gemm(self, A, B, r0, r1, n, F, emu, flags=None):
        with self._on():
            t = self.cp.empty((r1 - r0, n))
            kernel = self._kernel(f"s_gemm<{emu}>", self._var, emu)
            grid = (_blocks(n, _TILE), _blocks(r1 - r0, _TILE))
            args = (A, np.int64(F), np.int64(r0), np.int64(r1), B, np.int64(n), t)
            zero = np.uint64(0) if flags is None else flags
            _launch(kernel, grid, (_THREADS,), (*args, zero))
        return t

    def accumulate(self, u, l_kept, t_re, t_im, r0, r1, C, x_re, x_im, n, var):
        with self._on():
            kernel = self._kernel(f"s_accumulate<{var}>", var, self._emu)
            grid = (_blocks(n, _THREADS),)
            args = (u, np.int64(n), l_kept, t_re, t_im, np.int64(r0), np.int64(r1))
            _launch(kernel, grid, (_THREADS,), (*args, np.int64(C), x_re, x_im))

    def finalize(self, x_re, x_im, corr, n, C, n_pol):
        idx, sign = corr
        with self._on():
            out = self.cp.empty((n, n_pol, 2))
            kernel = self._kernel("s_finalize", self._var, self._emu)
            args = (x_re, x_im, np.int64(n), idx, sign, np.int64(n_pol), out)
            _launch(kernel, (_blocks(n, _THREADS),), (_THREADS,), args)
        return out


def executor(device):
    """The device side of a call on ``device`` (see the module docstring):
    :class:`_Cuda`."""
    return _Cuda(device)
