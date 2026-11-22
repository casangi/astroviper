"""
``gpu_s``: ``dft=fast``'s path S on the GPU, the host driver of
:mod:`astroviper._kernels.gpu.dft` (private).

C3
    Every sample that ``gpu_s`` writes has path S's bytes: those that
    ``dft=fast``'s extension writes for the same call
    (``fast/dft/src/dft_separable.cpp:127-205``, the operations of
    ``dft_s_kernels.inc``, the write of ``dft_call.hpp:73-113``), whatever
    the threads, the block size, the bands and the cos/sin variant. A plane's
    layout and packed weights are ``dft=fast``'s own, computed on the host by
    its private entries ``_analyse`` and ``_pack`` (the C++ functions that its
    ``decide`` and ``dft_predict`` run); the device performs path S's
    arithmetic on them (``cuda/dft_separable.cu``), element by element in path
    S's order, each operation one IEEE binary64 operation rounded to nearest
    even:

    * the column phasors: per folded column f and sample k, the cosine and
      sine of the turns v_k m_f, reduced exactly before their one rounding
      (Veltkamp's split and ``reduced_turns``, ``dft_s_kernels.inc:86-135``);
    * the GEMM: T_re = P cos and T_im = Q sin, each element the sequential
      sum, from +0.0, of the rounded products over the folded columns in
      their order (``dft_s_generic.cpp:15-31``), whatever the tiling and
      whether a product is formed on the integer pipe (:data:`_GEMM_EMU`:
      ``dmul_emu``, ``__dmul_rn``'s bits);
    * the sums over the kept image rows in their order: per sample, the row
      phasor of u_k l_i, then x_re += c t_re - s t_im and x_im += c t_im +
      s t_re per component (``dft_s_kernels.inc:137-157``);
    * per visibility polarization, its correlation of the components with
      their signs (``dft_call.hpp:97-108``); then the write, narrowed to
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
(``dft_call.hpp:30-60``). Before the first write, the block size n_b of each
plane is fixed: it halves from :data:`_N_B` (not below 8) until the plane's
device buffers (:func:`need`, at the block's size) fit the device memory that
the call may use, after one ``Device.reclaim()`` if they do not fit at once; a
plane that does not fit with blocks of 8 samples makes the call return
``"fit"`` with nothing written (the CPU then runs it). Then per plane:
``_pack`` on the host, P and Q uploaded and the host copies dropped; per block
of n_b samples: u and v scaled on the host (scale = RN(f / 299792458.0), u =
RN(uvw0 scale), as ``dft_separable.cpp:149-152`` and ``:234``) and uploaded,
the column phasors, the GEMM bands of :data:`_B_R` packed rows, each followed
by its rows' sums, then the correlations; the block is downloaded and written
before the next one starts. A plane without components (all its referenced
values +-0) has no device work: its samples get (+0.0, +0.0), as path S
writes them.

The memory bound. Device, per plane (:func:`need`): P and Q, 8 R_pad F bytes
each (R_pad: the packed rows R C rounded up to 6), m_a, the kept rows' l, the
correlations' components and signs (16 n_pol each), and per block u and v
(8 n_b each), the column phasors (8 F n_b each), one band of T_re and T_im
(8 :data:`_B_R` n_b each), X_re and X_im (8 C n_b each) and the block's
values (16 n_pol n_b), each rounded up to 512 bytes. Host: P and Q (16 R_pad
F) between ``_pack`` and the upload, the layout (O(R + F + C)) and a block's
samples (O(n_b n_pol)).

Errors. Any exception of the device or of the executor is raised as
``RuntimeError("dft=gpu: gpu_s failed at plane <index> block <b>: ...")``
from it (b counts a plane's blocks from 0), with the attribute
``samples_written``, its frames cleared: the blocks written before it keep
path S's bytes and the later ones are untouched (GD4 §4.7). No CPU retry.

No environment variable is read here: the options are the bound entry's.

The executor (:func:`executor`, one object per call) is the device side. Its
attributes are ``device`` (the :class:`_runtime.Device`), ``compile_s``
(seconds spent compiling or loading its kernels in the call) and
``device_s`` (seconds of its device work); its methods ``put(array)`` (an
upload), ``zeros(shape)`` (+0.0 doubles), ``get(array)`` (a download),
``wait()`` (until the work queued so far is done), ``close()`` (the call's
memory back to the device, at its end), ``column_phasors(v, m_a, n, F,
var)`` -> (cos, sin), each (F, n); ``gemm(A, B, r0, r1, n, F, emu,
flags=None)`` -> T (r1 - r0, n), A(r, f) read at ``[r // 6, f, r % 6]``
(``_pack``'s order); ``accumulate(u, l_kept, t_re, t_im, r0, r1, C, x_re,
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
import os
import time
from typing import NamedTuple

import numpy as np

from astroviper._kernels.gpu import _runtime

#: Timing only (no byte depends on them; tests patch them): the samples per
#: block (halved, down to 8, to fit), the packed rows per band of the GEMM,
#: path S's multiply-adds per second per CPU thread (GD4 m4, M) and the least
#: CPU time worth the GPU (the fill rule: GD4 §6.5's 5e10 MAC at 6 threads).
_N_B = 8192
_B_R = 64
_CPU_MAC_RATE = 25.8e9
_MIN_SECONDS = 0.3
_MIN_N_B = 8
#: The samples per multiprocessor from which a block takes the cos/sin
#: variant G2, the faster there (GD4 §4.4's rule; speed only).
_G2_PER_SM = 64
#: The GEMM's EMU mask (speed only; tests patch it): bit j set forms the
#: products of each thread's column j on the integer pipe (``dmul_emu``,
#: ``__dmul_rn``'s bits). None: mask 0 (step 4 takes L4's device-ratio rule
#: and ``_variant``'s masks).
_GEMM_EMU = None
#: The host's poll of the device's events, in seconds (a blocking
#: synchronize would spin a core: GD4 §4.4).
_POLL_S = 0.002
#: The threads of a block of the kernels, and the edge of the GEMM's tile
#: (``cuda/dft_separable.cu``'s __launch_bounds__ and kTile).
_THREADS = 256
_TILE = 64
#: The most blocks along a grid's y axis (CUDA's limit).
_GRID_Y = 65535
_SPEED_OF_LIGHT = 299792458.0
_PRELUDE = ("exact_fp.cuh", "dft_phasor.cuh")
#: The rows of a micro-panel of _pack's P and Q (kTileRows).
_TILE_ROWS = 6
#: The reasons of a path S call that the CPU runs.
LAYOUT, FILL, FIT = "layout", "fill", "fit"


class Plane(NamedTuple):
    """A model plane with samples of a path S call, analysed."""

    index: int  # a_time * m_chan + a_chan (decide()'s numbering)
    a_time: int
    a_chan: int
    rows: np.ndarray  # int64: the used flat rows of model time a_time, increasing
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


def plan(fast, call, plan, options):
    """``(None, planes)``: the :class:`Plane` of each of ``plan.planes``
    (dft.py's ``_Plan`` of a call that ``decide()`` sends to path S), or
    ``(reason, None)``: the reason that the CPU runs the call, ``"layout"``
    (``_analyse`` gives no layout, which cannot follow decide()'s S: both
    run the same analysis) or ``"fill"`` (with ``gpu_min_size`` > 0, fewer
    multiply-adds than :data:`_MIN_SECONDS` of the CPU's threads)."""
    m_chan = call.model.shape[1]
    used = plan.used.reshape(-1)
    time_of_row = np.repeat(call.time_map, call.uvw.shape[1])
    planes = []
    for p in plan.planes:
        a_time, a_chan = divmod(p, m_chan)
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
        rows = np.flatnonzero(used & (time_of_row == a_time)).astype(np.int64)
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
    if options.min_size:
        threads = min(plan.threads, os.cpu_count() or 1)
        if sum(q.mac for q in planes) < _MIN_SECONDS * _CPU_MAC_RATE * threads:
            return FILL, None
    return None, tuple(planes)


def scaled(call, rows_k, chans_k):
    """``(u, v)`` of the samples (flat rows ``rows_k``, channels ``chans_k``)
    in turns per unit direction cosine, as path S forms them: scale = RN(f /
    299792458.0) per channel, then u = RN(uvw0 scale) and v = RN(uvw1 scale),
    one rounding each (``dft_separable.cpp:149-152``, ``:234``)."""
    scale = np.divide(call.frequency[chans_k], _SPEED_OF_LIGHT)
    uvw = call.uvw.reshape(-1, 3)
    return np.multiply(uvw[rows_k, 0], scale), np.multiply(uvw[rows_k, 1], scale)


def _rounded(*sizes):
    return sum(-(-int(s) // 512) * 512 for s in sizes)


def need(plane, n_b, n_pol):
    """The device bytes of a plane in blocks of ``n_b`` samples (0 for a
    plane without components, which has no device work); see the module
    docstring."""
    if plane.C == 0:
        return 0
    r_pad = -(-plane.n_packed // _TILE_ROWS) * _TILE_ROWS
    C, R, F = plane.C, plane.R, plane.F
    return _rounded(
        *(8 * r_pad * F,) * 2,  # P, Q
        8 * F,  # m_a
        8 * R,  # l_kept
        *(16 * n_pol,) * 2,  # the correlations' components and signs
        *(8 * n_b,) * 2,  # u, v
        *(8 * F * n_b,) * 2,  # cos, sin
        *(8 * _B_R * n_b,) * 2,  # T_re, T_im
        *(8 * C * n_b,) * 2,  # X_re, X_im
        16 * n_pol * n_b,  # the block's values
    )


def _available(device, limit):
    """``(bytes, cap)``: the device memory a call can still allocate, within
    ``cap``, the smaller of CuPy's pool limit and ``limit`` (0: no cap)."""
    # params: Device.available(limit) at the merge
    free, total = device.cp.cuda.runtime.memGetInfo()
    pool = device.pool
    available = free + pool.free_bytes()
    cap = pool.get_limit()
    if limit is not None:
        kind, value = limit
        option = value if kind == "bytes" else int(value * total)
        cap = min(cap, option) if cap else option
    if cap:
        available = min(available, cap - pool.used_bytes())
    return max(available, 0), cap


def _block_sizes(device, planes, n_pol, limit):
    """The block size of each plane, or None when one does not fit with
    blocks of :data:`_MIN_N_B` samples (nothing is written before)."""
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
                return None
            else:
                n_b = max(n_b // 2, _MIN_N_B)
        sizes.append(n_b)
    return sizes


def write_s(vis3, rows, chans, out):
    """The write of a block of samples (``dft_call.hpp:87-111``): for sample
    k (flat row ``rows[k]``, channel ``chans[k]``) and each polarization p,
    ``vis3[row, channel, p]`` = (out[k, p, 0], out[k, p, 1]) narrowed to
    vis_data's real dtype by ``astype`` (IEEE round to nearest, overflow to
    inf, gradual underflow: ``static_cast``'s), overflow warnings
    suppressed, unless the current value has a NaN part, which is kept.

    ``vis3`` is vis_data as (rows, channels, polarizations), written in place
    (a misaligned one too). (dft.py's ``_write`` of L4's step 2 does the same
    for the path ``"gpu"``.)"""
    real = vis3.real.dtype
    value = np.empty(rows.size, vis3.dtype)
    with np.errstate(over="ignore"):
        for p in range(vis3.shape[2]):
            current = vis3[rows, chans, p]
            write = ~(np.isnan(current.real) | np.isnan(current.imag))
            value.real = out[:, p, 0].astype(real)
            value.imag = out[:, p, 1].astype(real)
            vis3[rows[write], chans[write], p] = value[write]


def _plane(executor, fast, call, vis3, plane, n_b, options, stats, by_var, at):
    """Every block of ``plane`` in blocks of ``n_b`` samples, each written
    once computed; ``at[1]`` is the block in progress. (The device arrays live
    in this frame only, which ``_runtime.clear_frames`` clears on an error.)"""
    n_pol = vis3.shape[2]
    n_chans = plane.chans.size
    C, F, n_packed = plane.C, plane.F, plane.n_packed
    emu = _emu()
    if C:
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
    for b, s0 in enumerate(range(0, plane.n, n_b)):
        at[1] = b
        n = min(n_b, plane.n - s0)
        s = np.arange(s0, s0 + n)
        rows_k, chans_k = plane.rows[s // n_chans], plane.chans[s % n_chans]
        if C == 0:
            out = np.zeros((n, n_pol, 2))
        else:
            var = options.var
            if var is None:
                var = 1 if n < _G2_PER_SM * executor.device.sm_count else 2
            by_var[var] = by_var.get(var, 0) + n
            u, v = scaled(call, rows_k, chans_k)
            d_u, d_v = executor.put(u), executor.put(v)
            x_re, x_im = executor.zeros((C, n)), executor.zeros((C, n))
            cos, sin = executor.column_phasors(d_v, d_m, n, F, var)
            for r0 in range(0, n_packed, _B_R):
                r1 = min(r0 + _B_R, n_packed)
                t_re = executor.gemm(d_p, cos, r0, r1, n, F, emu)
                t_im = executor.gemm(d_q, sin, r0, r1, n, F, emu)
                executor.accumulate(d_u, d_l, t_re, t_im, r0, r1, C, x_re, x_im, n, var)
                del t_re, t_im
            d_out = executor.finalize(x_re, x_im, d_corr, n, C, n_pol)
            del d_u, d_v, x_re, x_im, cos, sin
            executor.wait()
            out = executor.get(d_out)
            del d_out
        write_s(vis3, rows_k, chans_k, out)
        stats["samples_written"] += n


def run(executor, fast, call, planes, options, stats):
    """Run a path S call's ``planes`` (:func:`plan`) on the device of
    ``executor``, the device held: None once every sample is written, or
    ``"fit"`` with nothing written. The trace's fields go to ``stats``:
    planes, samples, mac, n_b (the smallest block size), band_rows, var (the
    cos/sin variant of the most samples), emu, host_s (analysis and
    packing), device_s (the executor's), init_s, compile_s,
    samples_written. The executor is closed at the end."""
    device = executor.device
    n_pol = call.vis.shape[3]
    stats.update(
        planes=len(planes),
        samples=sum(q.n for q in planes),
        mac=sum(q.mac for q in planes),
        n_b=None,
        band_rows=_B_R,
        var=None,
        emu=_emu(),
        host_s=sum(q.analyse_s for q in planes),
        device_s=0.0,
        init_s=device.init_s,
        compile_s=0.0,
        samples_written=0,
    )
    by_var = {}
    at = [planes[0].index if planes else -1, 0]
    try:
        sizes = _block_sizes(device, planes, n_pol, options.limit)
        if sizes is None:
            return FIT
        stats["n_b"] = min(sizes, default=_N_B)
        vis3 = call.vis.reshape(-1, call.vis.shape[2], n_pol)
        for plane, n_b in zip(planes, sizes, strict=True):
            at[:] = [plane.index, 0]
            _plane(executor, fast, call, vis3, plane, n_b, options, stats, by_var, at)
    except Exception as e:  # the device's or the executor's: raised, never retried
        _runtime.clear_frames(e)
        error = RuntimeError(
            f"dft=gpu: gpu_s failed at plane {at[0]} block {at[1]}: {e}"
        )
        error.samples_written = stats["samples_written"]
        raise error from e
    finally:
        stats["compile_s"] = executor.compile_s
        stats["device_s"] = executor.device_s
        if by_var:
            stats["var"] = max(by_var, key=by_var.get)
        executor.close()
    return None


def _emu():
    """The GEMM's EMU mask (:data:`_GEMM_EMU`, None: 0)."""
    return 0 if _GEMM_EMU is None else _GEMM_EMU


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


def _launch(kernel, grid, block, args):
    """One launch of ``kernel`` on the current stream (a module function, so
    that tests can make a launch fail)."""
    kernel(grid, block, args)


def _wait(event):
    """Wait for ``event`` by polling it, the GIL released between the polls
    (GD4 §4.4: a blocking synchronize would spin a core)."""
    while not event.done:
        time.sleep(_POLL_S)


def _blocks(count, per_block):
    return -(-count // per_block)


class _Cuda:
    """The GPU's executor of one call (the interface in the module
    docstring): CuPy arrays on ``device.stream``, in its memory pool; the
    kernels of ``cuda/dft_separable.cu`` (one module per cos/sin variant and
    EMU mask, compiled at its first use in the process; the seconds in
    ``compile_s``); ``device_s`` the time between CUDA events recorded before
    a block's first operation and after its last (:meth:`wait`)."""

    def __init__(self, device):
        self.device, self.cp, self.stream = device, device.cp, device.stream
        self.compile_s = self.device_s = 0.0
        self._start = None
        self._var = 1  # the cos/sin variant of the block in progress

    @contextlib.contextmanager
    def _on(self, start=True):
        """The device and its stream current; with ``start``, the start event
        recorded before the first operation since the last :meth:`wait`."""
        with self.cp.cuda.Device(self.device.id), self.stream:
            if start and self._start is None:
                self._start = self.cp.cuda.Event()
                self._start.record(self.stream)
            yield

    def _kernel(self, name, var, emu):
        names = _names(var, emu)
        key = ("dft_separable", names, False, _PRELUDE)  # Device.module's
        compiled = key in self.device.compile_s
        functions = self.device.module("dft_separable", names, prelude=_PRELUDE)
        if not compiled:
            self.compile_s += self.device.compile_s.get(key, 0.0)
        return functions[name]

    def put(self, array):
        with self._on():
            return self.cp.asarray(np.ascontiguousarray(array))

    def zeros(self, shape):
        with self._on():
            return self.cp.zeros(shape)

    def get(self, array):
        with self._on(start=False):
            return array.get(stream=self.stream)

    def wait(self):
        with self._on():
            end = self.cp.cuda.Event()
            end.record(self.stream)
        _wait(end)
        self.device_s += self.cp.cuda.get_elapsed_time(self._start, end) / 1e3
        self._start = None

    def close(self):
        self._start = None
        self.device.pool.free_all_blocks()
        self.cp.get_default_pinned_memory_pool().free_all_blocks()

    def column_phasors(self, v, m_a, n, F, var):
        self._var = var
        with self._on():
            cos, sin = self.cp.empty((F, n)), self.cp.empty((F, n))
            if F:
                kernel = self._kernel(f"s_column_phasors<{var}>", var, _emu())
                grid = (_blocks(n, _THREADS), min(F, _GRID_Y))
                args = (v, np.int64(n), m_a, np.int64(F), cos, sin)
                _launch(kernel, grid, (_THREADS,), args)
        return cos, sin

    def gemm(self, A, B, r0, r1, n, F, emu, flags=None):
        assert flags is None  # the zero-tile skip comes later
        with self._on():
            t = self.cp.empty((r1 - r0, n))
            kernel = self._kernel(f"s_gemm<{emu}>", self._var, emu)
            grid = (_blocks(n, _TILE), _blocks(r1 - r0, _TILE))
            args = (A, np.int64(F), np.int64(r0), np.int64(r1), B, np.int64(n), t)
            _launch(kernel, grid, (_THREADS,), (*args, np.uint64(0)))
        return t

    def accumulate(self, u, l_kept, t_re, t_im, r0, r1, C, x_re, x_im, n, var):
        with self._on():
            kernel = self._kernel(f"s_accumulate<{var}>", var, _emu())
            grid = (_blocks(n, _THREADS),)
            args = (u, np.int64(n), l_kept, t_re, t_im, np.int64(r0), np.int64(r1))
            _launch(kernel, grid, (_THREADS,), (*args, np.int64(C), x_re, x_im))

    def finalize(self, x_re, x_im, corr, n, C, n_pol):
        idx, sign = corr
        with self._on():
            out = self.cp.empty((n, n_pol, 2))
            kernel = self._kernel("s_finalize", self._var, _emu())
            args = (x_re, x_im, np.int64(n), idx, sign, np.int64(n_pol), out)
            _launch(kernel, (_blocks(n, _THREADS),), (_THREADS,), args)
        return out


def executor(device):
    """The device side of a call on ``device`` (see the module docstring):
    :class:`_Cuda`."""
    return _Cuda(device)
