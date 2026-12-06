"""
GPU ``dft_predict`` with the exact w term, selected by ``kernels="dft=gpu"``.

The entry takes the reference's arguments
(``gridders/direct_fourier_transform/direct_fourier_transform_cpp``)
and its contract, and returns None. Its options are those of :func:`bind`,
which ``kernels`` gives it: ``kernels["gpu_min_size"]["dft"]`` and
``kernels["gpu_memory_limit"]``.

C1
    ``dft=gpu`` leaves ``vis_data`` byte for byte as ``dft=fast`` leaves it
    (``astroviper._kernels.fast.dft``), and it raises what the reference
    raises (which ``dft=fast`` raises by running the reference).
C2
    Every call on the path ``"gpu"`` writes the reference binding's bytes
    (``_direct_fourier_transform_ext.dft_predict``), whatever its
    ``processing_function_threads``: the reference's operations in its order,
    each one IEEE binary64 operation rounded to nearest even, on the device
    (``cuda/dft_direct.cu``, after the preludes ``exact_fp.cuh`` and
    ``dft_phasor.cuh``). It is the direct sum; there is no NUFFT, gridding,
    w-stacking, w-projection or truncated expansion anywhere.
C3
    Every call on the path ``"gpu_s"`` writes ``dft=fast``'s path S bytes
    (``fast/dft/src/dft_separable.cpp``), whatever its
    ``processing_function_threads``: path S's layout and packed weights from
    ``dft=fast``'s own analysis and packing on the host (``_analyse``,
    ``_pack``), then path S's operations in its order, each one IEEE binary64
    operation rounded to nearest even, on the device (``_dft_s``). It is the
    exact separable sum, with the same exclusions as C2.
C4
    Only the samples that the reference writes are written: the used rows
    (all three uvw finite) x every channel x every polarization whose current
    value has no NaN part.

Each call takes one route, by the fast extension's ``decide()`` (the decision
of ``dft=fast``'s own ``dft_predict``, made without writing anything):

* path S (w = 0 in every used row, separable sum): ``gpu_s``, path S's
  operations on the GPU, its bytes (C3), unless the call is routed to the
  CPU below;
* path B with every model plane on engine R (the reference's arithmetic on
  the CPU; the w = 0 calls whose path S would cost too much, D-B2, included):
  the GPU, whose bytes are engine R's (C2), unless the call is routed to the
  CPU below;
* path B with any plane on engine O (``dft=fast``'s exact sum over the
  orbits of a dense mirror-symmetric plane, within an oracle bound of the
  exact value, not the reference's bits): ``dft=fast`` runs it on the CPU,
  on its own path B (neither the GPU nor ``gpu_s``: no GPU kernel has
  engine O's bits);
* declined: the reference runs it, as ``dft=fast`` would.

A call with a keyword of the fast extension's own options (``isa``,
``_core``, ``_engine``, ``_keep``, ``_decision``) is declined, as
``dft=fast`` declines it: the reference has no such parameter and raises
its ``TypeError``. After ``decide()`` every CPU route passes the decision
that it kept (``_keep``) to the extension's ``dft_predict`` (``_decision``),
which then counts engine O's planes once.

Routing a call to the CPU never changes a byte: every CPU route runs
``dft=fast``'s extension, which writes ``dft=fast``'s bytes (the reference
runs the calls it declines). Without the fast extension (not built), every
call writes the reference's bytes: the calls the GPU takes run on the GPU
(w = 0 ones too), the others on the reference, and a warning is logged once.

Sharing (INTEGRATION P1). A call on the GPU may give its last rows to the
CPU, which computes them meanwhile, in a worker thread, by the fast
extension's own ``dft_predict`` on views of the call's arrays (it releases
the GIL), at the call's threads. The share is the rows of the flattened
n_time x n_baseline axis from some row on when every used row maps to one
model time (the share's ``time_map`` is that time), else whole times from
some time on. It runs only when ``decide()`` gives it the call's path,
``"B"``, and, on every plane where it has samples, the call's engine,
``"R"``: then each of its samples has engine R's bits, which are the GPU's
(a share made only of w = 0 rows could take S, whose bits are not). So no
byte depends on the share; it only changes the time. A share that the
extension declines when it runs (it could not allocate its buffers) is
computed by the GPU after its own rows.

Paths (the trace line of each call, ``report_path("dft", path, ...)``)
-------------------------------------------------------------------------
``"gpu"``
    The GPU ran the call. Its fields: ``variant`` (the cos/sin variant and
    the mask of its products on the integer pipe that ran the most samples,
    ``"g<v>,emu<m>"``), ``samples`` (the call's), ``pixels`` (the kept pixels,
    summed over the planes the GPU computed), ``planes`` (those the GPU
    computed samples of), ``chains`` (per such plane), ``bands`` (of the
    image, in whole rows), ``launches``, ``init_s`` (the device's set-up and
    the time the call spent compiling or loading kernels), ``device_s``
    (from each block's upload to its sums, summed: it includes the host's
    packing of the bands, which overlaps the device's work), ``host_s`` (the
    host's scaling, packing and writing), ``versions`` (CUDA driver, runtime
    and NVRTC), ``device_bytes`` (the device memory the call needs, which
    the fit check compared with what it may use), and its share:
    ``cpu_rows`` (rows of the flattened n_time x n_baseline axis given to
    the CPU, 0 without a share), ``cpu_share`` (their fraction of the
    rows), ``cpu_s`` (the share's wall time), ``cpu_path`` (what the share
    returned: ``"B"``, or ``"declined"``; None without a share or when it
    raised), ``share_refused`` (the share's path, or its engine on a plane
    where it has samples, when ``decide()`` gave it another than the call's;
    else None), ``cpu_share_declined`` (the share declined and the GPU
    computed its rows) and ``share_reason`` (why the ``"auto"`` share gave
    the GPU every row: ``"unrated"``, the device's FP64 class has no
    measured rates and no GPU call of the call's kind and threads has
    measured one in this process; ``"fraction"``, the CPU's fraction of the
    two rates is outside [0.1, 0.9]; ``"units"``, a side would have no unit;
    ``"short"``, a part would take less than 0.2 s; else None).
``"gpu_s"``
    The GPU ran a path S call (C3). (A path S call is reported as
    ``"gpu_s"``, or ``"routed"`` with ``cpu_path`` ``"S"``.) Its fields:
    ``planes``, ``samples``, ``mac`` (the multiply-adds of path S), ``n_b``
    (the smallest block size), ``band_rows``, ``var`` and ``emu`` (the cos/sin
    variant and the GEMM's EMU mask that ran the most samples; None when no
    block ran on the device), ``host_s`` (the analysis and the packing),
    ``device_s``, ``init_s``, ``compile_s``, ``samples_written`` (with a CPU
    share's samples once it has written them), ``cpu_share`` (the CPU's
    fraction of the used rows), ``gpu_rows``, ``cpu_rows`` (the used rows that
    each side computed), ``cpu_s``, ``share_rule`` (``"off"``, ``"forced"``,
    ``"auto"``, or why the call was not shared: ``"unrated"``, ``"times"``,
    ``"memory"``, ``"decide"``), ``cpu_share_declined``, ``zero_tiles`` (the
    fraction of the GEMM's tile-steps skipped as all +-0) and
    ``skipped_mac`` (the multiply-adds they skip: each skipped tile-step's
    rows x columns, at most 64 x 16, times the samples).
``"B"``
    ``dft=fast`` ran it on its own path B, as ``dft=fast`` would: a call
    with a plane on engine O. (A path S call is never reported as ``"S"``.)
``"routed"``
    ``dft=fast``'s extension ran it on the CPU (``cpu_path``: the path that
    the extension took, or ``"ref"`` when it declined the call and the
    reference ran it, or always without the extension), for ``reason``:

    ``"floor"``
        fewer terms than ``gpu_min_size`` (the shape bound first, then the
        samples);
    ``"fill"``
        the CPU's threads predicted faster: path B, fewer than 512 samples
        per model plane per thread (tested without CuPy), else, on the RTX
        3090's FP64 class, the cost model (:func:`_cpu_is_faster`: the
        GPU's and the CPU's predicted seconds from the kept pixels, the
        samples per plane, the threads at most the physical cores and the
        CPU's calibration, the GPU taking a call only when predicted at
        least 10 % faster); path S, too few
        multiply-adds, below about 0.3 s of the CPU's threads, at most its
        physical cores;
    ``"layout"``
        path S: ``dft=fast``'s analysis gave a plane no layout (it cannot
        follow ``decide()``'s S, which runs the same analysis);
    ``"fit"``
        the device memory the call needs is more than it may use, even after
        the device's caches were dropped; nothing was written (path B: its
        largest band of kept pixels, twice, and its largest block of samples
        and sums; path S: a plane's device buffers, even in blocks of 8
        samples); the process's first such call is logged as a warning;
    ``"share"``
        path S: the ``"auto"`` share found the CPU's threads faster (more
        than 0.9 of the two rates);
    ``"empty"``
        nothing to compute: no sample, no pixel or no polarization;
    ``"range"``
        a used sample's scaled u, v or w not finite, or
        (|u| + |v|) + |w| >= 2^50 turns, the reference's ``large_phases``,
        from which on it reduces the phases with ``reduce_turns`` (main
        #480): below it, it reduces every phase with ``round_to_integer``,
        as the GPU does. The fast extension declines such a call first (the
        same test at each channel's scale), so this route does not occur; a
        call without the extension is ``"declined"`` for it (below);
    ``"values"``
        a referenced model value of a plane with samples not finite, or so
        large that a sum could overflow (32 A n_l n_m > 2^1000 n_min);
    ``"chains"``
        a plane with samples with more than four distinct chains (its
        referenced polarizations, bitwise-equal planes merged);
    ``"device_busy"``
        another call held the device (path S's calls too);
    ``"arguments"``, ``"types"``, ``"shapes"``, ``"overlap"``, ``"maps"``, ``"lm"``
        the call is one that ``dft=fast`` takes but this module's mirror of
        its binding does not (an array subclass, a threads value of another
        type than int or a NumPy integer).
``"declined"``
    The reference ran it, its conversions, results and exceptions the
    reference's; ``reason`` is the mirror's (``"arguments"``, ``"types"``,
    ``"shapes"``, ``"overlap"``, ``"maps"``, ``"lm"``; ``"arguments"`` also
    for a keyword named as an option of the fast extension, such as ``isa``,
    which ``dft=fast`` declines too), ``"fast"`` when the
    fast extension declined a call that the mirror takes (its values),
    ``"resources"`` when it declined at run time a call that it had decided
    to take, and without the extension ``"range"``, ``"values"`` or
    ``"chains"``.

Options (:func:`bind`)
----------------------
``gpu_min_size``
    The calls with fewer terms (samples x n_l n_m) run on the CPU. ``None``:
    :data:`DEFAULT_MIN_SIZE`; 0 sends every call the GPU can take to the GPU
    (no floor, no fill rule and no cost model). The shape bound n_time n_baseline n_chan
    n_l n_m is tested first, so that small calls cost no pass over their
    samples (nor ``decide()``).
``gpu_memory_limit``
    The most device memory a call may use, counting what CuPy's memory pool
    of the process already holds: a byte count > 0 or ``"<p>%"`` (0 < p <=
    100) of the device's memory, as ``kernels["gpu_memory_limit"]`` takes it
    (``_runtime.Device.available``); a call that does not fit runs on the CPU
    (``"fit"``). ``None``: no limit beyond CuPy's pool limit.

Private options, for tests and benchmarks only (no byte depends on them):
``_variant`` (``"auto"``, or ``"g1"`` or ``"g2"`` with an optional
``",emu<mask>"``, mask 0 to 15: the cos/sin variant, G1 or G2, and the mask
of its products formed on the integer pipe, ``cuda/dft_direct.cu``; each
part left out is the "auto" rule's for each block of samples, by the
device's warps per multiprocessor: G1 below 2, else G2; on a device whose
FP64 rate is at most 1/32 of its FP32 rate the masks 3 from 6 warps and 15
from 16 warps, else 0; on the path ``"gpu_s"`` the same rule and option
give each block's cos/sin variant, and the option, or else the rule of
the GEMM's own warps per multiprocessor (``_dft_s._gemm_emu``), the mask
of its GEMM's product columns, ``cuda/dft_separable.cu``), ``_share``
(``"auto"``,
``"off"``, or
the GPU's fraction f of the rows in [0, 1]: the CPU's share is the last
N - round(f N) units, N the units (rows or times); ``"auto"`` shares when
the CPU's fraction of the two rates, R_cpu(T) / (R_cpu(T) + R_gpu), lies in
[0.1, 0.9] and each part takes at least 0.2 s at its rate (rates and parts in
kept terms, a sample x a kept pixel of its plane), R_cpu(T) being
engine R's estimated rate per thread times the call's threads T, at most the
machine's physical cores, and R_gpu the GPU's estimate at the call's
samples per plane (the RTX 3090's measured rates at the same warps per
multiprocessor, times the multiprocessors),
both times the calibration factors of the call's kind (its largest chain
count, and whether a chain is complex) and threads T, which the walls of the
GPU calls and of their shares measure, each wall moving a factor by at most
a factor 2; on a device of another FP64 class than the 3090's (compute
capability 8.6), the GPU computes every row of a kind and threads until a
GPU call of that kind and threads has measured the GPU's rate there; on the
path ``"gpu_s"``, in a call whose
used rows map to one model time, the last flat rows run on the CPU
meanwhile, by ``dft=fast``'s extension, ``"auto"`` sharing by path S's two
rates (in its multiply-adds), calibrated by the same rule for kinds of its
own (its planes' largest component count) and threads, see ``_dft_s``),
``_cpu_isa`` (``"best"`` or ``"generic"``: the ``isa`` that every call of
the fast extension is given, its decisions, the CPU routes and the share, all
of which give the same bits at both) and ``_fail_plane`` (k: the GPU's k-th
plane with samples, 1 the first, fails at its first launch, on the paths
``"gpu"`` and ``"gpu_s"``).

Errors are not retried on the CPU. ``RuntimeError`` when CuPy or a usable
device is missing, the process was forked after its parent opened the
device, a kernel cannot be compiled, CUDA fails (``"dft=gpu: CUDA error:
..."``, or ``"dft=gpu: out of device memory: ..."``) or a launch fails, and,
after the GPU's part, when the CPU's share raised. The exception carries
``samples_written``, the samples the GPU wrote before the failure (its
planes with samples in order, each in blocks of rows x channels: those
written hold the reference's bytes, the later ones are untouched), and a
note that says so and what the CPU's share wrote. On the path ``"gpu_s"``
the errors once the device is held are ``_dft_s``'s (``"dft=gpu: gpu_s
failed at plane <index> block <b>: ..."``, with ``samples_written``); a
missing CuPy or device raises as on the path ``"gpu"`` (``samples_written``
0 and the note).

Memory (GD4 §8; B f the kept pixels of a band, at most 2^19 pixels or one
image row, c = 2 for complex chains else 1, NC the chains, S a block's
samples). Device: the call's largest band of kept pixels (their l, m, n - 1
and values, 8 (3 + c NC) B f bytes, twice: the band being computed and the
next one) and its largest block of samples (u, v, w) and sums, (24 + 16 NC)
S bytes, checked before anything is written; the pool's cached blocks are
freed at the end of every call, and an exception that a caller keeps holds
no device memory. Host, independent of the number of planes: two bands with
their temporaries and a block's samples (GD4 §8's H, which tracemalloc
sees); the two pinned upload buffers, 8 (3 + c NC) B f bytes each at the
call's largest band, allocated outside CuPy's pinned memory pool and kept
between calls, each as large as the largest that a call of the process has
needed, at most 2^19 x 88 bytes (:data:`_PINNED_KEEP`: 92 MB for both; a
call that needs more, with image rows wider than 2^19 pixels, has buffers of
its own, freed at its end), until the GPU kernels' caches are released
(``_runtime.Device.reclaim``, for a call of any GPU kernel that would not fit
otherwise, frees them: they are this module's ``_runtime.register_cache``
entry); and, while a CPU share runs, dft=fast's own
peak memory for the share's rows (its decision and path B, C++ allocations,
which tracemalloc does not see). The path ``"gpu_s"``'s bounds are
``_dft_s``'s.
"""

import functools
import importlib
import importlib.util
import logging
import math
import operator
import os
import re
import threading
import time
from typing import NamedTuple

import numpy as np

from astroviper._kernels._switch import report_path
from astroviper._kernels.gpu import _dft_s, _runtime

__all__ = [
    "DECLINED",
    "DEFAULT_MIN_SIZE",
    "GPU",
    "GPU_S",
    "ROUTED",
    "available",
    "bind",
    "check_environment",
    "dft_predict",
    "prewarm_call",
]

KERNEL = "dft"
#: The paths of a call (see the module docstring), beside dft=fast's own.
GPU, ROUTED, DECLINED = "gpu", "routed", "declined"
#: The path of a path S call that the GPU ran (C3).
GPU_S = "gpu_s"
#: The reasons of a routed call (and ``_runtime.DEVICE_BUSY``, and the
#: mirror's reasons of a call that dft=fast takes and the mirror does not).
FLOOR, FILL, EMPTY, RANGE, VALUES, CHAINS, FIT = (
    "floor",
    "fill",
    "empty",
    "range",
    "values",
    "chains",
    "fit",
)
#: The reasons of a declined call beside the mirror's: the fast extension
#: declined the call (at its decision, or at run time for lack of resources).
FAST, RESOURCES = "fast", "resources"
#: The default of ``gpu_min_size``, in terms (samples x n_l n_m). Kept by L4b's
#: B2 (M, ``impl/l4b/b2/``): at 12,250 samples per plane the GPU is faster
#: down to 2e8 terms at 1 thread and to 4e8 at 6, but at 12 threads slower
#: from 8e8 on (x1.05-1.20), so that a lower floor would slow such calls.
DEFAULT_MIN_SIZE = 10**9

#: The samples per model plane per CPU thread below which the CPU is faster
#: (``"fast"``: engine R, ``"ref"``: the reference): GD4 J's 128 per reference
#: thread, times engine R's x4.15-4.50 per thread (L3 G9, M). Performance
#: only. Kept by L4b's B2 (M, ``impl/l4b/b2/``): at 24 logical threads the
#: break-even lies between 12,250 samples per plane (the CPU faster) and
#: 12,288 (the GPU x0.70), 510-512 a thread, while at 6 threads a Cygnus plane
#: of 4,608 samples, 768 a thread, is x0.85 on the GPU: no other value, per
#: logical thread or per physical core, routes every swept call as fast.
#: Since L4b's step-5 D2 it is, on path B with the fast extension, the test
#: before the cost model, which needs the device: below it the CPU runs the
#: call without CuPy (no B2 point below it had the GPU faster but Cygnus's
#: plane at threads 0 and 9,216 samples, x0.90, where the uncalibrated model
#: picks the CPU too).
_FILL_PER_THREAD = {"fast": 512, "ref": 128}
#: The cost model of path B's calls that pass the fill rule, on the RTX 3090's
#: FP64 class (:data:`_RATED_FP64`, where it was fitted; elsewhere the floor
#: and the fill rule alone route) (L4b step-5 D2, M: fitted on B2's 72 points,
#: ``impl/l4b/b2/``, validated on held-out ones): the GPU's seconds of a call,
#: ``_CALL_S[0]`` plus per plane its kept pixels times :data:`_HOST_PX_S` (the
#: host's packing) and n / rate(n), n its samples but at least
#: :data:`_FLAT_SAMPLES` (below about one warp per multiprocessor the device's
#: wall no longer falls with the samples: 0.25 s on 276 k kept pixels from 256
#: to 2,304 samples, M), rate the table's (:func:`_gpu_rate`); the CPU's,
#: ``_CALL_S[1]`` plus the kept terms at engine R's rate (:func:`_rates`)
#: times the CPU factor of the call's key once a share measured it, else the
#: prior 1 / (1 + :data:`_CPU_SCALING` (T - 1)) (T the threads, at most the
#: physical cores: engine R's rate per thread falls with them, M: 0.80, 0.73
#: and 0.57 G kept terms/s a thread at 1, 6 and 12 threads); the GPU taking
#: the call only when its route (with the "auto" share's split, if it would
#: share) is predicted :data:`_HYSTERESIS` faster.
_CALL_S = (0.005, 0.003)
_HOST_PX_S = 0.2e-6
_FLAT_SAMPLES = 1024
_HYSTERESIS = 0.1
_CPU_SCALING = 0.04
#: Distinct chains per plane at most; the bound of the scaled (|u| + |v|) + |w|
#: (turns), below which every phase is below 2^51 turns (the reference's
#: large_phases bound, kTwoTo50, main #480); the overflow bound of the values
#: (GD4 §2.3).
_MAX_CHAINS = 4
_RANGE = 2.0**50
_OVERFLOW = 2.0**1000
_SPEED_OF_LIGHT = 299792458.0
#: The reference's parameters, in order (bindings.cpp:86-88); the last one has
#: a default (1).
_PARAMETERS = (
    "model",
    "vis_data",
    "uvw",
    "frequency_coord",
    "frequency_map",
    "time_map",
    "pol_map",
    "l",
    "m",
    "processing_function_threads",
)
_INT_MAX = 2**31 - 1
_REFERENCE = (
    "astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform_cpp"
    "._direct_fourier_transform_ext"
)
_FAST_EXT = "astroviper._kernels.fast.dft._dft_fast_ext"
#: The fast extension's option keywords (its decide's and dft_predict's), which the
#: reference does not have: dft=fast declines a call with one
#: (``fast/dft/__init__.py``'s ``_OPTIONS``), and so does this module, before
#: any call of the extension, which would take it as its own option.
_FAST_OPTIONS = frozenset({"isa", "_core", "_engine", "_keep", "_decision"})
_PRELUDE = ("exact_fp.cuh", "dft_phasor.cuh")
#: Values per chunk of a pass over the model or the rows.
_CHUNK = 1 << 20
_MODEL_DTYPES = tuple(np.dtype(t) for t in ("f4", "f8", "c8", "c16"))
_VIS_DTYPES = (np.dtype("c8"), np.dtype("c16"))
_F8, _I8 = np.dtype(np.float64), np.dtype(np.int64)
#: ``_variant``'s grammar, L10's (``gpu/dft_image.py``, D-D2): the cos/sin
#: variant and an optional mask of its products on the integer pipe, 0 to 15.
_VARIANT = re.compile(r"g([12])(?:,emu([0-9]|1[0-5]))?")
#: Compute capabilities with a full-rate FP64 unit (no integer-pipe products;
#: L10's set): every other device's FP64 rate is at most 1/32 of its FP32
#: rate (6.1, 7.5, 8.6, 8.9, 12.x, ...).
_FULL_RATE_FP64 = {"60", "70", "80", "90", "100"}

#: The GPU run's sizes (GD4 §4.4), none of which changes a byte: the image
#: pixels of a band (whole image rows, at least one), the samples of a block,
#: the pixels of a launch (None: about TARGET_MS of work at the estimated rate
#: _R_EST, in terms/s on 82 multiprocessors, scaled by the device's; tests set
#: it), and the threads of a block (the kernel's __launch_bounds__).
_B_PX = 1 << 19
_S_BLK = 1 << 18
_P_LAUNCH = None
TARGET_MS = 25.0
_R_EST = 5e9
_THREADS = 32
#: The "auto" variant's bounds in warps (32 samples) per multiprocessor, speed
#: only: G2 from 2 warps, where it is faster than G1 (GD4 J §1.3); on a device
#: whose FP64 rate is at most 1/32 of its FP32 rate, the EMU masks 3 from 6
#: warps and 15 from 16 (GD4 §5, M on the RTX 3090).
_G2_WARPS = 2
_EMU_WARPS = ((16, 15), (6, 3))
#: The host's poll of the device's events (a blocking synchronize would spin
#: a core), in seconds.
_POLL_S = 0.002
#: CuPy's memory pool rounds every allocation up to a multiple of this.
_POOL_ROUNDING = 512

#: The "auto" share (INTEGRATION P1, GD4 §6.5), timing only, its rates in
#: kept terms/s (a kept term: a sample x a kept, non-zero, pixel of its plane,
#: the unit of both measures; not gpu_min_size's samples x n_l n_m): engine
#: R's rate per CPU thread (E from L3 G9's M: 0.758-0.764 G at 1 thread,
#: 4.38-4.53 G at 6), the GPU's rate by samples per plane on 82
#: multiprocessors (GD4 J §1.3, M on the RTX 3090; interpolated linearly in
#: log(n), constant beyond the ends) and, on a device whose "auto" variant
#: forms products on the integer pipe (from 6 warps per multiprocessor), the
#: rates of the masks 3 and 15 instead (GD4 §5, M on the RTX 3090 with w != 0:
#: 8.18 G terms/s at 8 warps, 7.83 G at 26.7; with w = 0, 8.79 G and 8.67 G),
#: the bounds of the CPU's fraction of the two rates, and the least seconds of
#: each part at its rate.
_CPU_RATE_R = 0.75e9
_GPU_RATE = (
    (1024, 1.45e9),
    (2624, 3.72e9),
    (5248, 5.09e9),
    (10496, 6.21e9),
    (20992, 6.47e9),
    (70140, 6.19e9),
)
_GPU_RATE_EMU = ((20992, 8.18e9), (70140, 7.83e9))
_SHARE_BOUNDS = (0.1, 0.9)
_SHARE_MIN_S = 0.2
#: The compute capabilities of the FP64 class on which _GPU_RATE and
#: _GPU_RATE_EMU were measured: the RTX 3090's, 8.6. No rate is scaled to
#: another class: on a device of any other, "auto" gives the GPU every row of
#: a call (``share_reason`` ``"unrated"``) until a GPU call of the same kind
#: and threads has measured the GPU's rate there (:class:`_Calibration`).
_RATED_FP64 = frozenset({"86"})
#: The CPU's topology in sysfs (Linux): one directory per logical CPU, whose
#: ``topology`` holds its ``physical_package_id`` and ``core_id``.
_CPU_SYSFS = "/sys/devices/system/cpu"
#: The most that one measured wall moves a calibration factor, up or down.
_FACTOR_STEP = 2.0
#: Why the "auto" share gave the GPU every row (the trace's share_reason).
UNRATED, FRACTION, UNITS, SHORT = "unrated", "fraction", "units", "short"
#: The clock of the shares' walls (which calibrate the "auto" share's rates).
_clock = time.perf_counter

_logger = logging.getLogger("astroviper.kernels")
_warned = set()  # the keys of the warnings logged (once per process each)


def _log_once(key, message, *args):
    """Log ``message`` as a warning, once per process for ``key``."""
    if key not in _warned:
        _warned.add(key)
        _logger.warning(message, *args)


# ---------------------------------------------------------------------------------------------- options
class _Options(NamedTuple):
    """A bound entry's options (see :func:`bind`)."""

    min_size: int
    limit: tuple | None  # None, ("bytes", n) or ("fraction", f)
    var: int | None  # the cos/sin variant forced (1, 2), or None: auto
    emu: int | None  # the EMU mask forced, or None: auto
    share: object  # "auto", "off" or the GPU's fraction of the rows
    cpu_isa: str
    fail_plane: int | None


def _count(name, value, minimum, what):
    """``value``, an int >= ``minimum`` (bool refused), or ``None``."""
    if value is None:
        return None
    expected = f"{name}={value!r}: expected {what}"
    if type(value) is bool or not isinstance(value, int):
        raise TypeError(f"{expected}, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(expected)
    return int(value)


def _share_option(share):
    """``share``: ``"auto"``, ``"off"``, or the GPU's fraction of the rows as
    a float in [0, 1] (an int or a float; bool refused)."""
    if isinstance(share, str) and share in ("auto", "off"):
        return share
    if (
        type(share) is bool
        or not isinstance(share, int | float)
        or not 0.0 <= share <= 1.0  # NaN fails too
    ):
        raise ValueError(
            f"_share={share!r}: expected 'auto', 'off' or the GPU's fraction of "
            "the rows, in [0, 1]"
        )
    return float(share)


def _options(gpu_min_size, gpu_memory_limit, variant, share, cpu_isa, fail_plane):
    """The options of :func:`bind`, validated in its order of parameters (the
    two GPU options as every GPU module validates them,
    ``_runtime.bind_options``)."""
    min_size, limit = _runtime.bind_options(gpu_min_size, gpu_memory_limit)
    match = _VARIANT.fullmatch(variant) if isinstance(variant, str) else None
    auto = isinstance(variant, str) and variant == "auto"
    if not auto and match is None:
        raise ValueError(
            f"_variant={variant!r}: expected 'auto', or 'g1' or 'g2' with an optional "
            "',emu<mask>' (mask 0 to 15)"
        )
    var = emu = None
    if match:
        var = int(match.group(1))
        emu = None if match.group(2) is None else int(match.group(2))
    if not (isinstance(cpu_isa, str) and cpu_isa in ("best", "generic")):
        raise ValueError(
            f"_cpu_isa={cpu_isa!r}: expected 'best' (the best instruction set of the "
            "CPU) or 'generic' (the baseline routines)"
        )
    return _Options(
        DEFAULT_MIN_SIZE if min_size is None else min_size,
        limit,
        var,
        emu,
        _share_option(share),
        cpu_isa,
        _count("_fail_plane", fail_plane, 1, "a plane position >= 1"),
    )


_DEFAULT = _options(None, None, "auto", "auto", "best", None)


def dft_predict(*args, **kwargs):
    """``dft_predict`` of the reference, with the same arguments and contract.

    Writes the predicted visibilities into ``vis_data`` in place, on the GPU
    or on the CPU (see the module docstring): byte for byte as ``dft=fast``
    writes them; the reference runs the calls it would convert or reject, and
    raises its exceptions.
    """
    _call(_DEFAULT, args, kwargs)


def bind(
    entry,
    *,
    gpu_min_size=None,
    gpu_memory_limit=None,
    _variant="auto",
    _share="auto",
    _cpu_isa="best",
    _fail_plane=None,
):
    """Entry ``entry`` of this module with its options.

    Parameters
    ----------
    entry : str
        ``"dft_predict"``.
    gpu_min_size : int or None
        The calls with fewer terms (samples x n_l n_m) run on the CPU; 0
        sends every call the GPU can take to the GPU. None:
        ``DEFAULT_MIN_SIZE``.
    gpu_memory_limit : int, str or None
        The most device memory a call may use (a byte count > 0 or ``"<p>%"``
        of the device's memory, as ``kernels["gpu_memory_limit"]`` takes it);
        a call that does not fit runs on the CPU. None: no limit but CuPy's.
    _variant, _share, _cpu_isa, _fail_plane
        Private options for tests and benchmarks (see the module docstring).

    Returns
    -------
    callable
        The entry, with the reference's arguments and contract (the module's
        own entry when every option has its default).

    Raises
    ------
    TypeError, ValueError
        For another entry (``ValueError``) or an invalid option, which the
        message names.
    """
    if entry != "dft_predict":
        raise ValueError(f"{entry!r} is not an entry of {__name__}: dft_predict")
    options = _options(
        gpu_min_size, gpu_memory_limit, _variant, _share, _cpu_isa, _fail_plane
    )
    if options == _DEFAULT:
        return dft_predict

    @functools.wraps(dft_predict)
    def bound(*args, **kwargs):
        _call(options, args, kwargs)

    return bound


# ---------------------------------------------------------------------------------------------- environment
_UNSET = object()
_fast_module = _UNSET


def _fast_ext():
    """The fast extension (``_dft_fast_ext``), imported at the first call, or
    None when it is not available (logged once: every call then writes the
    reference's bytes)."""
    global _fast_module
    if _fast_module is _UNSET:
        try:
            module = importlib.import_module(_FAST_EXT)
        except ImportError as e:
            _logger.warning("dft=gpu: %s; every call writes the reference's bytes", e)
            module = None
        _fast_module = module
    return _fast_module


def _reference():
    return importlib.import_module(_REFERENCE)


def available():
    """Whether CuPy is installed (imports no CuPy)."""
    return importlib.util.find_spec("cupy") is not None


def check_environment():
    """The checks of ``python -m astroviper._kernels --check``, which touch no
    device (``_runtime.check_environment``): that CuPy is installed and can
    find NVRTC and the CUDA headers (``RuntimeError``)."""
    _runtime.check_environment()


# ---------------------------------------------------------------------------------------------- binding
class _Call(NamedTuple):
    """A call that the mirror of the fast binding takes, its arrays as given."""

    model: np.ndarray
    vis: np.ndarray
    uvw: np.ndarray
    frequency: np.ndarray
    frequency_map: np.ndarray
    time_map: np.ndarray
    pol_map: np.ndarray
    l: np.ndarray
    m: np.ndarray
    threads: int


def _argument(name, args, kwargs):
    """The argument ``name`` of a call, or None when it is not given."""
    index = _PARAMETERS.index(name)
    return args[index] if index < len(args) else kwargs.get(name)


def _shape_bound(args, kwargs):
    """n_time n_baseline n_chan n_l n_m, from the shapes alone, or None when
    they cannot be read."""
    shapes = (
        getattr(_argument("vis_data", args, kwargs), "shape", None),
        getattr(_argument("model", args, kwargs), "shape", None),
    )
    if not all(isinstance(s, tuple) for s in shapes):
        return None
    if len(shapes[0]) != 4 or len(shapes[1]) != 5:
        return None
    return math.prod(shapes[0][:3]) * shapes[1][3] * shapes[1][4]


def _int(value):
    """pybind11's conversion of ``value`` to a C int, or None where the mirror
    does not take ``value`` (another type, or out of range)."""
    if type(value) in (int, bool) or isinstance(value, np.integer):
        value = operator.index(value)
        return value if -_INT_MAX - 1 <= value <= _INT_MAX else None
    return None


def _typed(array, dtype):
    """An argument that the reference reads as given: an ndarray (no
    subclass) of ``dtype`` in native byte order, C-contiguous."""
    return (
        type(array) is np.ndarray
        and array.dtype == dtype
        and array.dtype.isnative
        and array.flags.c_contiguous
    )


def _overlaps(a, b):
    """The binding's overlaps(): the two arrays' byte ranges intersect."""
    a0, b0 = a.__array_interface__["data"][0], b.__array_interface__["data"][0]
    return a.nbytes > 0 and b.nbytes > 0 and a0 < b0 + b.nbytes and b0 < a0 + a.nbytes


def _valid_map(values, length, limit):
    """The binding's valid_map (the reference's require_map)."""
    if values.ndim != 1 or values.shape[0] != length:
        return False
    return length == 0 or (int(values.min()) >= 0 and int(values.max()) < limit)


def _r2_max(l, m):
    """max l^2 + max m^2, as the binding sums them (float64)."""
    return float(np.max(l * l, initial=0.0)) + float(np.max(m * m, initial=0.0))


def _bind(args, kwargs):
    """``(call, None)`` for a call that the fast binding's ``accept()``
    (``fast/dft/python/bindings.cpp``) takes, or ``(None, reason)``: its Python
    mirror, checked in its order. It is conservative: it may decline what
    ``accept()`` takes (an array subclass, a threads value that is not an int,
    a bool or a NumPy integer), never the reverse. Misaligned arrays are
    taken."""
    if len(args) > len(_PARAMETERS):
        return None, "arguments"
    bound = dict(zip(_PARAMETERS, args, strict=False))
    for name, value in kwargs.items():
        if name not in _PARAMETERS or name in bound:
            return None, "arguments"
        bound[name] = value
    if any(name not in bound for name in _PARAMETERS[:9]):
        return None, "arguments"
    model, vis, uvw, frequency, frequency_map, time_map, pol_map, l, m = (
        bound[name] for name in _PARAMETERS[:9]
    )
    # Types: model and vis_data of the reference's dtypes, the others typed.
    if type(model) is not np.ndarray or type(vis) is not np.ndarray:
        return None, "types"
    if model.dtype not in _MODEL_DTYPES or not model.dtype.isnative:
        return None, "types"
    if vis.dtype not in _VIS_DTYPES or not vis.dtype.isnative:
        return None, "types"
    for array, dtype in (
        (uvw, _F8),
        (frequency, _F8),
        (frequency_map, _I8),
        (time_map, _I8),
        (pol_map, _I8),
        (l, _F8),
        (m, _F8),
    ):
        if not _typed(array, dtype):
            return None, "types"
    threads = _int(bound.get("processing_function_threads", 1))
    if threads is None:
        return None, "types"
    # The checks of dft_predict_bind on the shapes and layouts, in its order.
    if model.ndim != 5 or not model.flags.c_contiguous:
        return None, "shapes"
    if uvw.ndim != 3 or uvw.shape[2] != 3 or vis.ndim != 4:
        return None, "shapes"
    if vis.shape[:2] != uvw.shape[:2]:
        return None, "shapes"
    if not vis.flags.c_contiguous or not vis.flags.writeable:
        return None, "shapes"
    n_time, _, n_vis_chan, n_pol = vis.shape
    m_time, m_chan, m_pol, n_l, n_m = model.shape
    if frequency.ndim != 1 or frequency.shape[0] != n_vis_chan:
        return None, "shapes"
    inputs = (model, uvw, frequency, frequency_map, time_map, pol_map, l, m)
    if any(_overlaps(vis, a) for a in inputs):
        return None, "overlap"
    if not (
        _valid_map(frequency_map, n_vis_chan, m_chan)
        and _valid_map(time_map, n_time, m_time)
        and _valid_map(pol_map, n_pol, m_pol)
    ):
        return None, "maps"
    if l.ndim != 1 or l.shape[0] != n_l or m.ndim != 1 or m.shape[0] != n_m:
        return None, "lm"
    if not (np.isfinite(l).all() and np.isfinite(m).all()) or not _r2_max(l, m) < 1.0:
        return None, "lm"
    return _Call(*inputs[:1], vis, *inputs[1:], threads), None


# ---------------------------------------------------------------------------------------------- routing
class _Plan(NamedTuple):
    """A call's samples: per model plane (index a_time * m_chan + a_chan, as
    ``decide()`` numbers them) its used rows, channels and samples."""

    used: np.ndarray  # (n_time, n_baseline): the used rows (all three uvw finite)
    used_rows: int
    rows: tuple  # per plane
    channels: tuple  # per plane
    samples: tuple  # per plane: rows x channels
    total: int  # samples of the call: used rows x n_vis_chan
    terms: int  # total x n_l n_m
    planes: tuple  # the planes with samples, in order
    threads: int  # the threads (<= 0: the cores), at most the used rows


class _Chains(NamedTuple):
    """A plane's chains: its referenced model polarizations with
    bitwise-equal planes merged (one each), the chain of each visibility
    polarization, and whether a referenced imaginary part is not +-0."""

    chains: tuple
    chain_of: tuple
    cplx: bool


def _plan(call):
    m_time, m_chan, _, n_l, n_m = call.model.shape
    used = np.isfinite(call.uvw).all(axis=2)
    rows_of_time = np.zeros(m_time, np.int64)
    np.add.at(rows_of_time, call.time_map, used.sum(axis=1))
    channels_of = np.bincount(call.frequency_map, minlength=m_chan)
    rows = tuple(int(rows_of_time[p // m_chan]) for p in range(m_time * m_chan))
    channels = tuple(int(channels_of[p % m_chan]) for p in range(m_time * m_chan))
    samples = tuple(r * c for r, c in zip(rows, channels, strict=True))
    used_rows = int(np.count_nonzero(used))
    total = used_rows * call.vis.shape[2]
    threads = call.threads if call.threads > 0 else (os.cpu_count() or 1)
    return _Plan(
        used,
        used_rows,
        rows,
        channels,
        samples,
        total,
        total * n_l * n_m,
        tuple(p for p, s in enumerate(samples) if s),
        min(threads, max(used_rows, 1)),
    )


def _route(call, options, per_thread):
    """``(reason, plan)``: the reason the CPU runs a call by its samples
    (``"empty"``, ``"floor"``, ``"fill"``), or None. Performance only."""
    plan = _plan(call)
    if plan.terms == 0 or call.vis.shape[3] == 0:
        return EMPTY, plan
    if options.min_size:
        if plan.terms < options.min_size:
            return FLOOR, plan
        if plan.total < per_thread * plan.threads * len(plan.planes):
            return FILL, plan
    return None, plan


def _chunks(values):
    """``values`` (1-D) in chunks of at most :data:`_CHUNK` values."""
    for start in range(0, values.shape[0], _CHUNK):
        yield values[start : start + _CHUNK]


def _in_range(call, plan):
    """Every used sample's scaled u, v and w finite with (|u| + |v|) + |w| <
    2^50 turns, as the host scales them: scale = RN(f / 299792458.0),
    u = RN(uvw0 scale). |RN(x s)| grows with |s| and the sum with its terms,
    so each used row is tested at the largest |scale| (a non-finite scale
    gives a non-finite product)."""
    scale = np.max(np.abs(call.frequency / _SPEED_OF_LIGHT), initial=0.0)
    rows = call.uvw.reshape(-1, 3)
    used = plan.used.reshape(-1)
    step = _CHUNK // 4
    for start in range(0, rows.shape[0], step):
        part = np.abs(rows[start : start + step][used[start : start + step]])
        with np.errstate(invalid="ignore", over="ignore"):
            part *= scale
            turns = (part[:, 0] + part[:, 1]) + part[:, 2]
        if not np.all(turns < _RANGE):  # NaN fails too
            return False
    return True


def _plane_values(call, p, referenced):
    """``(finite, A, cplx)`` of plane ``p``'s referenced values: all finite,
    the largest |re| or |im|, and whether an imaginary part is not +-0."""
    m_chan = call.model.shape[1]
    complex_model = call.model.dtype.kind == "c"
    largest, cplx = 0.0, False
    for pol in referenced:
        plane = call.model[p // m_chan, p % m_chan, pol].reshape(-1)
        for part in _chunks(plane):
            if not np.isfinite(part).all():
                return False, largest, cplx
            if complex_model:
                largest = max(
                    largest,
                    float(np.max(np.abs(part.real), initial=0.0)),
                    float(np.max(np.abs(part.imag), initial=0.0)),
                )
                cplx = cplx or bool(np.any(part.imag != 0))
            else:
                largest = max(largest, float(np.max(np.abs(part), initial=0.0)))
    return True, largest, cplx


def _same_plane(a, b):
    """Whether two model planes (1-D views) are bitwise equal."""
    word = np.dtype(f"u{a.dtype.itemsize // (2 if a.dtype.kind == 'c' else 1)}")
    return all(
        np.array_equal(x.view(word), y.view(word))
        for x, y in zip(_chunks(a), _chunks(b), strict=True)
    )


def _plane_chains(call, p, pol_map):
    """``(chains, chain_of)`` of plane ``p``, or None beyond
    :data:`_MAX_CHAINS` chains."""
    m_chan = call.model.shape[1]
    plane = call.model[p // m_chan, p % m_chan]
    chains, chain = [], {}
    for pol in pol_map:
        if pol in chain:
            continue
        values = plane[pol].ravel()
        h = next(
            (h for h, q in enumerate(chains) if _same_plane(values, plane[q].ravel())),
            None,
        )
        if h is None:
            if len(chains) == _MAX_CHAINS:
                return None
            chains.append(pol)
            h = len(chains) - 1
        chain[pol] = h
    return tuple(chains), tuple(chain[pol] for pol in pol_map)


def _domain(call, plan):
    """``(None, chains)`` for a call within the GPU direct path's domain (GD4
    §2.3, with the stricter range), ``chains`` a :class:`_Chains` per plane
    with samples in ``plan.planes``'s order; else ``(reason, None)``: the
    cheapest test first (the rows, then the values, then the chains)."""
    if not _in_range(call, plan):
        return RANGE, None
    pol_map = [int(p) for p in call.pol_map.tolist()]
    referenced = sorted(set(pol_map))
    n_l, n_m = call.model.shape[3:]
    n_min = math.sqrt(1.0 - _r2_max(call.l, call.m))
    cplx = []
    for p in plan.planes:
        finite, largest, plane_cplx = _plane_values(call, p, referenced)
        if not finite or 32.0 * largest * n_l * n_m > _OVERFLOW * n_min:
            return VALUES, None
        cplx.append(plane_cplx)
    chains = []
    for p, plane_cplx in zip(plan.planes, cplx, strict=True):
        found = _plane_chains(call, p, pol_map)
        if found is None:
            return CHAINS, None
        chains.append(_Chains(*found, plane_cplx))
    return None, tuple(chains)


def _call(options, args, kwargs):
    fast = _fast_ext()
    if fast is None:
        return _call_without_fast(options, args, kwargs)
    if _FAST_OPTIONS.intersection(kwargs):
        # Not the reference's parameters (dft=fast declines them too): it raises its TypeError.
        return _declined("arguments", args, kwargs)
    if options.min_size:
        bound = _shape_bound(args, kwargs)
        if bound is not None and bound < options.min_size:
            return _cpu(fast, FLOOR, options, args, kwargs)
    path, engines, decision = fast.decide(
        *args, isa=options.cpu_isa, _keep=True, **kwargs
    )
    if path == fast.DECLINED:
        # A keyword such as _variant lands here: the reference raises its TypeError.
        call, reason = _bind(args, kwargs)
        return _declined(FAST if call is not None else reason, args, kwargs)
    if path == "S":
        return _call_s(fast, options, args, kwargs, decision)
    if path != "B" or any(e not in ("R", None) for e in engines):
        return _fast(fast, options, args, kwargs, decision)  # engine O: on the CPU
    call, reason = _bind(args, kwargs)
    if call is None:
        return _cpu(fast, reason, options, args, kwargs, decision)
    reason, plan = _route(call, options, _FILL_PER_THREAD["fast"])
    chains = None
    if reason is None:
        reason, chains = _domain(call, plan)
    if reason is None:
        reason = _on_gpu(fast, call, plan, chains, options, args, kwargs)
    if reason is not None:
        return _cpu(fast, reason, options, args, kwargs, decision)
    return None


def _call_s(fast, options, args, kwargs, decision):
    """A call that ``decide()`` sends to path S (``decision``: the one it
    kept): ``gpu_s`` (C3), or the CPU route (``dft=fast``'s path S) for the
    mirror's reason, ``"empty"``, ``"floor"``, ``"layout"``, ``"fill"``,
    ``"fit"``, ``"share"`` or ``"device_busy"``."""
    call, reason = _bind(args, kwargs)
    if call is None:
        return _cpu(fast, reason, options, args, kwargs, decision)
    reason, plan = _route(call, options, 0)  # the fill rule is path S's (_dft_s)
    planes = None
    if reason is None:
        reason, planes = _dft_s.plan(fast, call, plan, options, decision)
    if reason is None:
        reason = _on_gpu_s(fast, call, plan, planes, options, args, kwargs)
    if reason is not None:
        return _cpu(fast, reason, options, args, kwargs, decision)
    return None


def _call_without_fast(options, args, kwargs):
    """A call without the fast extension: the GPU or the reference."""
    call, reason = _bind(args, kwargs)
    if call is None:
        return _declined(reason, args, kwargs)
    if options.min_size and _shape_bound(args, kwargs) < options.min_size:
        return _cpu(None, FLOOR, options, args, kwargs)
    reason, plan = _route(call, options, _FILL_PER_THREAD["ref"])
    if reason is not None:
        return _cpu(None, reason, options, args, kwargs)
    reason, chains = _domain(call, plan)
    if reason is not None:
        return _declined(reason, args, kwargs)
    reason = _on_gpu(None, call, plan, chains, options, args, kwargs)
    if reason is not None:
        return _cpu(None, reason, options, args, kwargs)
    return None


def _cpu(fast, reason, options, args, kwargs, decision=None):
    """The call run on the CPU by the fast extension, whose bytes the GPU
    writes (by the reference when it declines it, or without it), with the
    routines of ``options.cpu_isa``; ``decision``: the one that ``decide()``
    kept for the call, if it ran (``dft_predict`` then decides and counts no
    plane again)."""
    if fast is not None:
        path = fast.dft_predict(
            *args, isa=options.cpu_isa, _decision=decision, **kwargs
        )
        report_path(KERNEL, ROUTED, reason=reason, cpu_path=path)
        if path != fast.DECLINED:
            return None
    report_path(KERNEL, ROUTED, reason=reason, cpu_path="ref")
    _reference().dft_predict(*args, **kwargs)
    return None


def _declined(reason, args, kwargs):
    report_path(KERNEL, DECLINED, reason=reason)
    _reference().dft_predict(*args, **kwargs)
    return None


def _fast(fast, options, args, kwargs, decision):
    """The call run by dft=fast on its own path (the reference when it
    declines it at run time, for lack of resources), with the ``decision``
    that ``decide()`` kept for it and the routines of ``options.cpu_isa``."""
    path = fast.dft_predict(*args, isa=options.cpu_isa, _decision=decision, **kwargs)
    if path == fast.DECLINED:
        return _declined(RESOURCES, args, kwargs)
    report_path(KERNEL, path)
    return None


# ---------------------------------------------------------------------------------------------- the GPU
def _device():
    """``_runtime.require_device()``, whose ``RuntimeError`` (CuPy or a
    usable device missing, or the process forked after its parent opened the
    device) carries ``samples_written`` 0 and the note that nothing was
    written: no CPU retry."""
    try:
        return _runtime.require_device()
    except RuntimeError as e:
        e.samples_written = 0
        e.add_note(_NOTHING_WRITTEN)
        raise


def _on_gpu(fast, call, plan, chains, options, args, kwargs):
    """Run the call on the GPU and return None, or return the reason the CPU
    runs it (``"fill"``: with a floor, the fast extension and the RTX 3090's
    FP64 class, the cost model predicts the CPU faster, :func:`_cpu_is_faster`;
    ``_runtime.DEVICE_BUSY``: another call holds the device; ``"fit"``: it
    needs more device memory than it may use). Raises ``RuntimeError`` (with
    ``samples_written`` 0 and a note) when CuPy or a usable device is
    missing or the process was forked after its parent opened the device:
    no CPU retry."""
    device = _device()
    if options.min_size and fast is not None and _rated(device):
        if _cpu_is_faster(device, call, plan, chains, options):
            return FILL
    with _runtime.claim(device, KERNEL) as held:
        if not held:
            return _runtime.DEVICE_BUSY
        return _gpu(device, fast, call, plan, chains, options, args, kwargs)


def _on_gpu_s(fast, call, plan, planes, options, args, kwargs):
    """Run a path S call on the GPU (``gpu_s``: ``_dft_s.run`` on its
    ``planes``, each block at :func:`_variant`'s variant) and return None,
    its trace line ``"gpu_s"`` with the run's statistics; or return the
    reason the CPU runs it, with nothing written (``"fit"``, ``"share"``, or
    ``_runtime.DEVICE_BUSY``: another call holds the device). Raises as
    :func:`_on_gpu` when CuPy or a usable device is missing."""
    device = _device()
    with _runtime.claim(device, KERNEL) as held:
        if not held:
            return _runtime.DEVICE_BUSY
        stats, reason = {}, None
        try:
            reason = _dft_s.run(
                _dft_s.executor(device), fast, call, planes, options, stats
            )
        finally:
            if reason is None:
                report_path(KERNEL, GPU_S, **stats)
        if reason == FIT:
            _log_once(
                FIT,
                "dft=gpu: a plane of a call does not fit in the device memory that "
                "is free and allowed, even in blocks of %d samples and after a "
                "reclaim: such calls run on the CPU (logged once)",
                _dft_s._MIN_N_B,
            )
        return reason


def _names(nc, cplx, var, w0, emu):
    """The name expressions of the direct kernel's instance for ``nc`` chains,
    complex values (``cplx``) or not, the cos/sin variant ``var`` (1: G1, 2:
    G2), ``w0`` (every sample's w is +-0) and the mask ``emu`` (0-15) of the
    cos/sin's products on the integer pipe: the 1-tuple
    ``("dft_direct<NC, true|false, VAR, true|false, EMU>",)``."""
    flag = ("false", "true")
    return (f"dft_direct<{nc}, {flag[bool(cplx)]}, {var}, {flag[bool(w0)]}, {emu}>",)


def _capability(device):
    """The device's compute capability, CuPy's string (such as ``"86"``)."""
    return str(device.cp.cuda.Device(device.id).compute_capability)


def _auto_variant(capability, sm_count, n):
    """``(VAR, EMU)`` of the "auto" variant for a block of ``n`` samples on a
    device of compute capability ``capability`` (CuPy's string) with
    ``sm_count`` multiprocessors, by its warps per multiprocessor, n / (32
    sm_count): G1 below 2 (where it is the faster), else G2; with products on
    the integer pipe only on a device whose FP64 rate is at most 1/32 of its
    FP32 rate (not in :data:`_FULL_RATE_FP64`): the mask 3 from 6 warps and 15
    from 16 warps (:data:`_EMU_WARPS`; GD4 §5, M on the RTX 3090: 8.79 G
    terms/s at 8 warps and 8.67 G at 26.7 with w = 0, 8.18 G and 7.83 G with
    w != 0). Speed only: every one gives the reference's bits."""
    warp = 32 * sm_count
    if n < _G2_WARPS * warp:
        return 1, 0
    if str(capability) not in _FULL_RATE_FP64:
        for warps, emu in _EMU_WARPS:
            if n >= warps * warp:
                return 2, emu
    return 2, 0


def _variant(device, options, n):
    """``(VAR, EMU)`` of a block of ``n`` samples: the cos/sin variant and
    the mask that ``_variant`` forces, each part left out being
    :func:`_auto_variant`'s on this device (speed only)."""
    var, emu = _auto_variant(_capability(device), device.sm_count, n)
    if options.var is not None:
        var = options.var
    if options.emu is not None:
        emu = options.emu
    return var, emu


def _scaled(call, rows, chans):
    """The scaled u, v, w (turns per unit direction cosine) of the samples
    ``rows`` x ``chans`` (flat row indices and channels), row-major, as the
    reference forms them (``cpp:563-585``): per channel scale = RN(f /
    299792458.0), then u = RN(uvw0 scale), v and w alike. A (samples, 3)
    array."""
    scale = np.divide(call.frequency[chans], _SPEED_OF_LIGHT)
    uvw = call.uvw.reshape(-1, 3)[rows]
    return np.multiply(uvw[:, None, :], scale[None, :, None]).reshape(-1, 3)


def _kept(values, chains, r0, r1):
    """The kept pixels of the image rows [r0, r1) of a model plane (see
    :func:`_pack_band`), as a flat mask in row-major order."""
    kept = np.zeros((r1 - r0) * values.shape[2], bool)
    for pol in chains.chains:
        x = values[pol, r0:r1].reshape(-1)
        if x.dtype.kind == "c":
            kept |= x.real != 0
            kept |= x.imag != 0
        else:
            kept |= x != 0
    return kept


def _pack_band(call, values, chains, r0, r1):
    """The kept pixels of the image rows [r0, r1) of a model plane
    (``values``: its m_pol x n_l x n_m values) and their values, on the host,
    one NumPy ufunc per IEEE operation (GD4 §3.1): ``(px, val)``, px (P, 3)
    the l, m and n - 1 of each kept pixel in row-major order, val (P, NC,
    1 + cplx) model / n of each chain.

    A pixel is kept where a referenced polarization of the plane has a
    component x != 0 on its native dtype (-0.0 dropped, a float32 subnormal
    kept: NumPy does not flush). The chains are tested: each referenced
    polarization equals one of them bit for bit. The reference keeps the
    pixels where any polarization is non-zero (``cpp:519-561``); the pixels it
    keeps beyond these add only +-0 to sums that start at +0.0, which are never
    -0 in RN, so they change nothing.

    Per kept pixel, as ``direction_n`` (``cpp:167-171``): r2 = RN(RN(l l) +
    RN(m m)), n = RN(sqrt(RN(1 - r2))), n - 1 = RN(RN(-r2) / RN(1 + n)); per
    chain, model / n = RN(x / n), x the exact double of the value (its real
    part, and its imaginary part for complex chains)."""
    n_m = values.shape[2]
    index = np.flatnonzero(_kept(values, chains, r0, r1))
    l = call.l[r0 + index // n_m]
    m = call.m[index % n_m]
    r2 = np.add(np.multiply(l, l), np.multiply(m, m))
    n = np.sqrt(np.subtract(1.0, r2))
    px = np.empty((index.size, 3))
    px[:, 0], px[:, 1] = l, m
    np.divide(np.negative(r2), np.add(1.0, n), out=px[:, 2])
    parts = 2 if chains.cplx else 1
    val = np.empty((index.size, len(chains.chains), parts))
    for h, pol in enumerate(chains.chains):
        x = values[pol, r0:r1].reshape(-1)[index]
        if x.dtype.kind == "c":
            np.divide(x.real.astype(np.float64), n, out=val[:, h, 0])
            if chains.cplx:
                np.divide(x.imag.astype(np.float64), n, out=val[:, h, 1])
        else:
            np.divide(x.astype(np.float64), n, out=val[:, h, 0])
    return px, val


def _write(vis, rows, chans, chain_of, sums):
    """The write of a block of samples (the last loop of the reference's
    ``dft_predict``, ``cpp:613-622``): for each sample k (flat row
    ``rows[k]``, channel ``chans[k]``) and each polarization p, ``vis[row,
    channel, p]`` = (sums[k, chain_of[p], 0], sums[k, chain_of[p], 1]),
    narrowed to vis_data's real dtype by ``astype`` (IEEE round to nearest,
    overflow to inf, gradual underflow: ``static_cast``'s), overflow warnings
    suppressed, unless the current value has a NaN part, which is kept.

    ``vis`` is vis_data as (rows, channels, polarizations), written in place
    (a misaligned one too); nothing else is written (C4)."""
    real = vis.real.dtype
    with np.errstate(over="ignore"):
        for p, h in enumerate(chain_of):
            current = vis[rows, chans, p]
            keep = ~(np.isnan(current.real) | np.isnan(current.imag))
            value = np.empty(rows.size, vis.dtype)
            value.real = sums[:, h, 0].astype(real)
            value.imag = sums[:, h, 1].astype(real)
            vis[rows[keep], chans[keep], p] = value[keep]


def _launch(kernel, grid, block, args):
    """One launch of ``kernel``, ``grid`` blocks of ``block`` threads, on the
    current stream (a module function, so that tests can make a launch
    fail)."""
    kernel((grid,), (block,), args)


def _wait(event):
    """Wait for ``event`` by polling it, the GIL released between the polls
    (GD4 §4.4: a blocking synchronize would spin a core)."""
    while not event.done:
        time.sleep(_POLL_S)


#: The pinned upload buffer that the process keeps between calls, at most,
#: in bytes, for each of the two: a band of 2^19 kept pixels with four
#: complex chains (8 (3 + 2 x 4) bytes a pixel).
_PINNED_KEEP = _B_PX * 8 * (3 + 2 * _MAX_CHAINS)


class _Pinned:
    """The two pinned host buffers of the bands' uploads (GD4 §4.4), kept
    between the calls of the process (a call uses them under the device
    lock) and allocated outside CuPy's pinned memory pool, whose blocks are
    other code's: each as large as the largest that a call has needed, up to
    :data:`_PINNED_KEEP` bytes, until ``Device.reclaim`` frees them
    (:func:`_evict_pinned`); a call that needs more has a buffer of its own,
    freed once it is dropped."""

    def __init__(self):
        self.kept = [None, None]

    def buffer(self, cp, k, values):
        """Upload buffer ``k`` (0 or 1): pinned host memory of ``values``
        float64 values."""
        held = self.kept[k]
        if held is not None and held.size >= values:
            return held[:values]
        keep = 8 * values <= _PINNED_KEEP
        if keep:
            self.kept[k] = held = None  # freed before the larger one is allocated
        memory = cp.cuda.PinnedMemory(8 * values, cp.cuda.runtime.hostAllocPortable)
        array = np.ndarray(
            (values,), np.float64, buffer=cp.cuda.PinnedMemoryPointer(memory, 0)
        )
        if keep:
            self.kept[k] = array
        return array

    def nbytes(self):
        """The pinned bytes kept between calls."""
        return sum(0 if a is None else a.nbytes for a in self.kept)

    def drop(self):
        """Free the kept buffers (after a call whose copies may not have
        finished, or at :func:`_evict_pinned`)."""
        self.kept = [None, None]


_pinned = _Pinned()


def _evict_pinned():
    """Free the pinned upload buffers that the process keeps between calls:
    the GPU kernels' cache-release path (``_runtime.register_cache``), which
    ``Device.reclaim`` runs, under the device lock, for a call of any GPU
    kernel that would not fit otherwise (no call of this module then uses
    them, and none left a copy from them running: a call that raised waited
    for its stream, :func:`_settle`). They are host memory, so that their
    release frees no device memory: it returns False."""
    _pinned.drop()
    return False


_runtime.register_cache(KERNEL, _evict_pinned)


def _settle(device):
    """After a call that raised: wait for the work on the device's stream (a
    copy from a kept pinned buffer may still run); when the device cannot (a
    CUDA error), free the kept buffers instead of using them again."""
    try:
        device.stream.synchronize()
    except device.errors:
        _pinned.drop()


class _Slot:
    """One of the two upload buffers of the bands (GD4 §4.4): pinned host
    memory (:data:`_pinned`'s buffer ``k``) and device memory of ``values``
    float64 values each, the call's largest band's (:func:`_footprint`),
    allocated at the slot's first upload, and the event recorded after the
    launches of the band that used them last."""

    def __init__(self, cp, k, values):
        self.cp, self.k, self.values = cp, k, values
        self.host = self.device = self.event = None

    def upload(self, px, val, stream):
        """Copy a band's pixels and values into the pinned buffer, once the
        band that used it last (two uploads earlier) has finished, and start
        its upload on ``stream``: ``(d_px, d_val)``, views of the device
        buffer."""
        if self.event is not None:
            _wait(self.event)
            self.event = None
        size = px.size + val.size
        if self.host is None:  # once a call, at its largest band
            self.host = _pinned.buffer(self.cp, self.k, self.values)
            self.device = self.cp.empty(self.values)
        self.host[: px.size] = px.reshape(-1)
        self.host[px.size : size] = val.reshape(-1)
        self.device[:size].set(self.host[:size], stream=stream)
        return self.device[: px.size], self.device[px.size : size]

    def record(self, stream):
        """Record the event of the band just launched from this buffer."""
        self.event = self.cp.cuda.Event(disable_timing=True)
        self.event.record(stream)


# ---------------------------------------------------------------------------------------------- fit (GD4 §8)
def _rounded(*sizes):
    """The bytes that CuPy's pool holds for allocations of ``sizes`` bytes."""
    unit = _POOL_ROUNDING
    return sum(-(-int(s) // unit) * unit for s in sizes)


def _footprint(call, plan, chains, bands):
    """``(need, values, terms)``: the device bytes of the call's largest band
    and sample block (GD4 §8), each allocation rounded as CuPy's pool rounds
    it, the values (float64) of an upload buffer, the largest band's, and the
    call's kept terms (its samples x the kept pixels of their plane: the unit
    of the "auto" share's rates).

    The two upload buffers (:class:`_Slot`) hold the largest band's kept
    pixels, 3 + c NC values (8 bytes each) a pixel (its l, m and n - 1 and
    the values of its NC chains, c = 2 for complex chains, else 1), and a
    block's samples (u, v and w, 24 bytes each) and sums (16 NC bytes each),
    c, NC and the blocks those of each plane with samples: 2 B f (24 + 8 c
    NC) + (24 + 16 NC) S, B f the kept pixels of a band and S = min(_S_BLK,
    a plane's samples)."""
    m_chan = call.model.shape[1]
    values = block = terms = 0
    for p, plane in zip(plan.planes, chains, strict=True):
        model = call.model[p // m_chan, p % m_chan]
        nc = len(plane.chains)
        kept = [int(np.count_nonzero(_kept(model, plane, r0, r1))) for r0, r1 in bands]
        values = max(values, max(kept, default=0) * (3 + nc * (2 if plane.cplx else 1)))
        samples = min(_S_BLK, plan.samples[p])
        block = max(block, _rounded(24 * samples, 16 * nc * samples))
        terms += plan.samples[p] * sum(kept)
    return 2 * _rounded(8 * values) + block, values, terms


def _need(call, plan, chains, bands):
    """The device bytes that :func:`_footprint` gives."""
    return _footprint(call, plan, chains, bands)[0]


def _fits(device, limit, need):
    """Whether ``need`` bytes fit the device memory a call may use
    (``Device.available(limit)``, ``limit`` the call's ``gpu_memory_limit``);
    when they do not at first, after the device's caches are dropped
    (``Device.reclaim``). The process's first call that does not fit is
    logged."""
    if need <= device.available(limit)[0]:
        return True
    device.reclaim()
    available, cap = device.available(limit)
    if need <= available:
        return True
    _log_once(
        FIT,
        "dft=gpu: a call needs %d bytes of device memory, %d are free and "
        "allowed (%s), even after a reclaim: such calls run on the CPU "
        "(logged once)",
        need,
        available,
        _runtime.limit_text(cap),
    )
    return False


# ---------------------------------------------------------------------------------------------- sharing (P1)
def _interpolate(table, x):
    """``table``'s rate at ``x``, linear in log(x) between its points and
    constant beyond them."""
    xs = [math.log(p) for p, _ in table]
    ys = [r for _, r in table]
    t = math.log(max(x, 1))
    if t <= xs[0]:
        return ys[0]
    for k in range(1, len(xs)):
        if t <= xs[k]:
            return ys[k - 1] + (ys[k] - ys[k - 1]) * (t - xs[k - 1]) / (
                xs[k] - xs[k - 1]
            )
    return ys[-1]


def _gpu_rate(samples, emu=False):
    """The GPU's estimated rate (terms/s) at ``samples`` per plane, on 82
    multiprocessors (:data:`_GPU_RATE`); ``emu``: where the "auto" variant
    forms products on the integer pipe (:data:`_GPU_RATE_EMU`)."""
    return _interpolate(_GPU_RATE_EMU if emu else _GPU_RATE, samples)


@functools.cache
def _physical_cores():
    """The machine's physical CPU cores: the distinct (package, core) pairs of
    its logical CPUs in sysfs (:data:`_CPU_SYSFS`), at most the logical CPUs
    (``os.cpu_count()``), which they are where sysfs does not say. Read once
    per process; timing only."""
    logical = os.cpu_count() or 1
    cores = set()
    try:
        for name in os.listdir(_CPU_SYSFS):
            topology = os.path.join(_CPU_SYSFS, name, "topology")
            if not (
                name[:3] == "cpu" and name[3:].isdigit() and os.path.isdir(topology)
            ):
                continue
            with open(os.path.join(topology, "physical_package_id")) as package:
                with open(os.path.join(topology, "core_id")) as core:
                    cores.add((package.read().strip(), core.read().strip()))
    except (OSError, ValueError):
        return logical
    return min(len(cores), logical) if cores else logical


def _cpu_threads(threads):
    """The threads of the CPU-rate model of a call that runs on ``threads``
    (> 0) CPU threads: at most the physical cores (a core's second hardware
    thread adds a fraction of a core: L4's G9 extra, M, engine R at 24
    threads on this machine's 12 cores ran at 6.9 G kept terms/s, 9.2
    threads' worth of the per-thread rate; the CPU factor of the calls'
    threads measures the rest)."""
    return min(threads, _physical_cores())


def _rates(device, plan):
    """``(R_gpu, R_cpu(T))``, terms/s: the GPU's estimate at the call's
    samples per plane with samples (the integer pipe's rates where the "auto"
    variant of such a plane's block has a mask), read at the same warps per
    multiprocessor on the RTX 3090's 82 (the tables' device) and scaled by
    the device's multiprocessors, and engine R's at the call's threads T (at
    most the physical cores, :func:`_cpu_threads`). The GPU's is an estimate
    only on the 3090's FP64 class (:data:`_RATED_FP64`)."""
    per_plane = plan.total / max(len(plan.planes), 1)
    threads = _cpu_threads(min(plan.threads, os.cpu_count() or 1))
    block = min(per_plane, _S_BLK)
    emu = _auto_variant(_capability(device), device.sm_count, block)[1] != 0
    at = per_plane * 82 / device.sm_count
    return _gpu_rate(at, emu) * device.sm_count / 82, _CPU_RATE_R * threads


def _split(share, units, terms, rates, factors=(1.0, 1.0)):
    """``(g, reason)``: the GPU computes the first units [0, g) of a call of
    ``units`` units (rows or times, :func:`_unit`) and ``terms`` kept terms
    (the rates' unit, :func:`_footprint`), and the CPU's share is the units
    [g, units) (none at g = units); ``reason``
    is why the ``"auto"`` rule gave the GPU every unit (``"fraction"``,
    ``"units"``, ``"short"``), else None.

    ``share`` ``"off"``: no share; the GPU's fraction f in [0, 1]: g =
    round(f units) (ties to even); ``"auto"``: with the rates ``(R_gpu,
    R_cpu)`` times their calibration ``factors``, the CPU's fraction f_cpu =
    R_cpu / (R_cpu + R_gpu) must lie in :data:`_SHARE_BOUNDS`; then g =
    round((1 - f_cpu) units), with at least one unit on each side, and each
    part must take at least :data:`_SHARE_MIN_S` seconds at its rate (on its
    fraction of the units of the terms); else no share. Timing only: no byte
    depends on g."""
    if share == "off":
        return units, None
    if share != "auto":
        return min(units, round(share * units)), None
    r_gpu, r_cpu = rates[0] * factors[0], rates[1] * factors[1]
    if not (r_gpu > 0.0 and r_cpu > 0.0):  # NaN fails too
        return units, FRACTION
    f = r_cpu / (r_cpu + r_gpu)
    low, high = _SHARE_BOUNDS
    if not low <= f <= high:
        return units, FRACTION
    g = round((1.0 - f) * units)
    if not 0 < g < units:
        return units, UNITS
    gpu_s = terms * g / units / r_gpu
    cpu_s = terms * (units - g) / units / r_cpu
    if min(gpu_s, cpu_s) < _SHARE_MIN_S:
        return units, SHORT
    return g, None


def _gpu_units(share, units, terms, rates, factors=(1.0, 1.0)):
    """The GPU's units of :func:`_split`."""
    return _split(share, units, terms, rates, factors)[0]


def _measured(terms, seconds, rate):
    """A part's calibration factor: its measured rate (its terms over its
    wall) over its estimate ``rate``; None without terms, or for a wall
    shorter than :data:`_SHARE_MIN_S` (no measure of a rate)."""
    if not (terms > 0 and seconds >= _SHARE_MIN_S and rate > 0.0):  # NaN fails
        return None
    return terms / seconds / rate


def _stepped(current, measured, free=False):
    """The factor ``measured`` moved from ``current`` (None: 1, the
    estimate's, before a first measure) by at most :data:`_FACTOR_STEP` up or
    down; ``free``: a first measure (``current`` None) is taken as it is."""
    if current is None:
        if free:
            return measured
        current = 1.0
    return min(max(measured, current / _FACTOR_STEP), current * _FACTOR_STEP)


class _Calibration:
    """The factors of the "auto" share's rates (measured over estimated) by
    the call's key (:func:`_key`: its kind, its largest chain count and
    whether a chain is complex, on the path ``"gpu_s"`` ``_dft_s._kind``'s
    ``("S", C)``; and its CPU threads, whose rate the CPU factor measures, so
    that a call at other threads, say 24 after 2, never inherits it):
    process state under a lock (timing only).

    The GPU's factor is measured by every GPU call at the "auto" variant
    whose GPU wall is at least :data:`_SHARE_MIN_S` (and that loaded no
    kernel), shared or not; the CPU's by the CPU share of a shared one. Each
    measure moves a factor by at most :data:`_FACTOR_STEP` (:func:`_stepped`),
    so that one wall off by more (say a CPU share slowed by another task's
    threads) cannot set a split that the next calls never measure again;
    but on a device of an FP64 class without measured rates
    (:data:`_RATED_FP64`) the first GPU measure of a key sets its factor,
    there being no estimate to bound it by."""

    def __init__(self):
        self.lock = threading.Lock()
        self.gpu, self.cpu = {}, {}

    def get(self, key):
        """``(GPU factor, CPU factor)`` of the key ``key`` (1 before a
        measure)."""
        with self.lock:
            return self.gpu.get(key, 1.0), self.cpu.get(key, 1.0)

    def measured(self, key):
        """Whether a GPU call of the key ``key`` has measured the GPU's
        rate."""
        with self.lock:
            return key in self.gpu

    def cpu_measured(self, key):
        """Whether a share of a call of the key ``key`` has measured the CPU's
        rate."""
        with self.lock:
            return key in self.cpu

    def measure(self, key, gpu, cpu, rated):
        """Record the measured factors ``gpu`` and ``cpu`` (None: not
        measured) of the key ``key``, on a device whose FP64 class is
        ``rated`` or not."""
        with self.lock:
            if gpu is not None:
                self.gpu[key] = _stepped(self.gpu.get(key), gpu, free=not rated)
            if cpu is not None:
                self.cpu[key] = _stepped(self.cpu.get(key), cpu)


_calibration = _Calibration()


def _rated(device):
    """Whether the GPU's rates were measured on the device's FP64 class."""
    return _capability(device) in _RATED_FP64


def _kind(chains):
    """The kind of a call (its planes' :class:`_Chains`): its largest chain
    count, and whether a chain is complex."""
    return max(len(c.chains) for c in chains), any(c.cplx for c in chains)


def _key(kind, threads):
    """The calibration key of a call of the kind ``kind`` (:func:`_kind`, or
    ``_dft_s._kind``) on ``threads`` CPU threads (> 0: the plan's)."""
    return kind, threads


def _unit(call, plan):
    """The units of a call's share, ``(units, rows, t)``: when every used row
    maps to one model time t, the rows of the flattened n_time x n_baseline
    axis (1 row a unit); else whole times (n_baseline rows a unit, t
    None)."""
    n_time, n_baseline = plan.used.shape
    times = call.time_map[plan.used.any(axis=1)]
    if times.size and bool(np.all(times == times[0])):
        return n_time * n_baseline, 1, int(times[0])
    return n_time, n_baseline, None


def _share_arguments(call, unit, g):
    """The keyword arguments of the share of the units [g, units) (``unit``:
    :func:`_unit`): the call's, but for views of its vis_data and uvw from
    that unit on and its time_map's (the flattened rows of one model time t
    as one time, ``time_map=[t]``; or whole times)."""
    _, rows, t = unit
    if rows == 1:
        n_time, n_baseline, n_chan, n_pol = call.vis.shape
        n = n_time * n_baseline
        vis = call.vis.reshape(1, n, n_chan, n_pol)[:, g:]
        uvw = call.uvw.reshape(1, n, 3)[:, g:]
        time_map = np.array([t], np.int64)
    else:
        vis, uvw, time_map = call.vis[g:], call.uvw[g:], call.time_map[g:]
    return {
        "model": call.model,
        "vis_data": vis,
        "uvw": uvw,
        "frequency_coord": call.frequency,
        "frequency_map": call.frequency_map,
        "time_map": time_map,
        "pol_map": call.pol_map,
        "l": call.l,
        "m": call.m,
        "processing_function_threads": call.threads,
    }


class _Share:
    """The CPU's share of a call on the GPU (INTEGRATION P1, GD4 §6.5): the
    rows [split, end) of the flattened n_time x n_baseline axis, run by the
    fast extension's own ``dft_predict`` on views of the call's arrays
    (``kwargs``) in a worker thread, while the GPU computes the rows
    [0, split); the extension releases the GIL."""

    def __init__(self, fast, split, end, kwargs, options):
        self.fast, self.split, self.end, self.kwargs = fast, split, end, kwargs
        self.options = options  # the call's (its cpu_isa)
        self.thread = None
        self.path = self.error = None
        self.seconds = 0.0

    def start(self):
        thread = threading.Thread(target=self._run, name="dft=gpu CPU share")
        thread.start()
        self.thread = thread

    def _run(self):
        t0 = _clock()
        try:
            self.path = self.fast.dft_predict(isa=self.options.cpu_isa, **self.kwargs)
        except BaseException as e:  # raised after the GPU's part
            self.error = e
        self.seconds = _clock() - t0

    def join(self):
        if self.thread is not None:
            self.thread.join()


def _share(fast, device, call, plan, chains, options, stats, terms):
    """The CPU's share of a call of ``terms`` kept terms that the GPU runs
    (:class:`_Share`, not yet started), or None: the GPU computes every row.
    Only with the fast
    extension. A share runs only when ``decide()`` gives it the call's path,
    ``"B"``, and, on every plane where it has samples, the call's engine,
    ``"R"`` (INTEGRATION P1, the rule of ``fast/dft/__init__.py``); else
    ``stats["share_refused"]`` is its path or that engine. An ``"auto"``
    share that gives the GPU every row says why in
    ``stats["share_reason"]``: on a device of an FP64 class without measured
    rates, until a GPU call of the kind and threads has measured the GPU's
    rate, ``"unrated"``; else :func:`_split`'s reason. The factors are those
    of the call's kind and threads (:func:`_key`)."""
    if fast is None or options.share == "off":
        return None
    unit = _unit(call, plan)
    units, rows, _ = unit
    key = _key(_kind(chains), plan.threads)
    if options.share == "auto" and not (_rated(device) or _calibration.measured(key)):
        stats["share_reason"] = UNRATED
        return None
    factors = _calibration.get(key)
    g, reason = _split(options.share, units, terms, _rates(device, plan), factors)
    if g >= units:
        stats["share_reason"] = reason
        return None
    kwargs = _share_arguments(call, unit, g)
    path, engines = fast.decide(isa=options.cpu_isa, **kwargs)
    refused = path
    if path == "B":
        refused = next((e for e in engines if e not in ("R", None)), None)
    if refused is not None:
        stats["share_refused"] = refused
        return None
    n, split = plan.used.size, g * rows
    stats.update(cpu_rows=n - split, cpu_share=(n - split) / n)
    return _Share(fast, split, n, kwargs, options)


def _calibrate(
    device, plan, chains, options, gpu_terms, gpu_s, cpu_terms, cpu_s, loaded
):
    """After a call that the GPU ran (``gpu_terms`` kept terms, in ``gpu_s``
    seconds) at the "auto" variant (a forced one runs at another rate): the
    factors that its walls measure (:func:`_measured`), for the next "auto"
    share of its kind: the GPU's (none when the call ``loaded`` or compiled a
    kernel, whose time its wall holds) and, after a share that took path B
    (``cpu_terms`` in ``cpu_s`` seconds; None: no share), the CPU's; both
    keyed by the call's kind and threads (:func:`_key`)."""
    rates = functools.partial(_rates, device, plan)
    _calibrate_kind(
        device,
        _key(_kind(chains), plan.threads),
        rates,
        options,
        gpu_terms,
        gpu_s,
        cpu_terms,
        cpu_s,
        loaded,
    )


def _calibrate_kind(
    device, kind, rates, options, gpu_work, gpu_s, cpu_work, cpu_s, loaded
):
    """The rule of :func:`_calibrate`, for a call of the calibration key
    ``kind`` (:func:`_key`) on either path (``_dft_s``'s gpu_s calls it
    too): ``rates()`` gives the estimates ``(R_gpu, R_cpu)`` in the unit of
    ``gpu_work`` and ``cpu_work`` (here kept terms; on the path ``"gpu_s"``,
    path S's multiply-adds), and each measure moves its factor by at most
    :data:`_FACTOR_STEP` (:class:`_Calibration`)."""
    if options.var is not None or options.emu is not None:
        return
    r_gpu, r_cpu = rates()
    gpu = None if loaded else _measured(gpu_work, gpu_s, r_gpu)
    cpu = None if cpu_s is None else _measured(cpu_work, cpu_s, r_cpu)
    _calibration.measure(kind, gpu, cpu, _rated(device))


# ---------------------------------------------------------------------------------------------- the cost model
def _kept_pixels(call, plan, chains):
    """The kept pixels of each plane with samples (``plan.planes``' order):
    those of its image where a value of one of its chains is not +-0
    (:func:`_kept`'s, over the whole image)."""
    m_chan = call.model.shape[1]
    kept = []
    for p, plane in zip(plan.planes, chains, strict=True):
        values = call.model[p // m_chan, p % m_chan]
        kept.append(int(np.count_nonzero(_kept(values, plane, 0, values.shape[1]))))
    return kept


def _gpu_seconds(device, plan, kept, scale=1.0):
    """The cost model's seconds of the GPU alone on ``scale`` of each plane's
    samples (:data:`_CALL_S`, :data:`_HOST_PX_S`, :data:`_FLAT_SAMPLES`): the
    constants fitted on the RTX 3090, whose FP64 class alone the model routes
    (:func:`_on_gpu`); no calibration factor (the GPU factor measures a call's
    rate against the table at its samples, which in the flat regime below
    :data:`_FLAT_SAMPLES` and with the host's packing is not the model's)."""
    capability, sm_count = _capability(device), device.sm_count
    seconds = _CALL_S[0]
    for p, pixels in zip(plan.planes, kept, strict=True):
        n = max(plan.samples[p] * scale, _FLAT_SAMPLES)
        emu = _auto_variant(capability, sm_count, min(n, _S_BLK))[1] != 0
        rate = _gpu_rate(n * 82 / sm_count, emu) * sm_count / 82
        seconds += pixels * (_HOST_PX_S + n / rate)
    return seconds


def _cpu_seconds(plan, kept, rate, scale=1.0):
    """The cost model's seconds of the CPU (``rate``: kept terms per second)
    on ``scale`` of the call's kept terms."""
    terms = sum(
        plan.samples[p] * pixels for p, pixels in zip(plan.planes, kept, strict=True)
    )
    return _CALL_S[1] + scale * terms / rate


def _cpu_is_faster(device, call, plan, chains, options):
    """The cost model's route of a path B call (engine R) that passed the
    fill rule: whether the CPU (``dft=fast``'s path B at the call's threads)
    is predicted faster than the GPU's route, which the GPU must beat by
    :data:`_HYSTERESIS` to take the call. The GPU's route is the GPU alone,
    or, where the "auto" (or a forced) share would split the call
    (:func:`_split` on :func:`_rates` and the calibration factors, as
    :func:`_share` splits it), the slower of its two parts. The CPU's rate is
    :func:`_rates`' times the CPU factor of the call's key (:func:`_key`)
    once a share has measured it, else times the prior 1 / (1 +
    :data:`_CPU_SCALING` (T - 1)), T the threads at most the physical cores;
    timing only."""
    kept = _kept_pixels(call, plan, chains)
    key = _key(_kind(chains), plan.threads)
    factors = _calibration.get(key)
    rates = _rates(device, plan)
    if _calibration.cpu_measured(key):
        cpu_factor = factors[1]
    else:
        threads = _cpu_threads(min(plan.threads, os.cpu_count() or 1))
        cpu_factor = 1.0 / (1.0 + _CPU_SCALING * (threads - 1))
    cpu_rate = rates[1] * cpu_factor
    t_cpu = _cpu_seconds(plan, kept, cpu_rate)
    units = _unit(call, plan)[0]
    terms = sum(
        plan.samples[p] * pixels for p, pixels in zip(plan.planes, kept, strict=True)
    )
    g = _split(options.share, units, terms, rates, factors)[0]
    if 0 < g < units:
        part = g / units
        t_gpu = max(
            _gpu_seconds(device, plan, kept, part),
            _cpu_seconds(plan, kept, cpu_rate, 1.0 - part),
        )
    elif g <= 0:
        t_gpu = _CALL_S[0] + t_cpu
    else:
        t_gpu = _gpu_seconds(device, plan, kept)
    return t_gpu * (1.0 + _HYSTERESIS) >= t_cpu


# ---------------------------------------------------------------------------------------------- the run
class _Run:
    """One call on the GPU, the device held (GD4 §4.4): its planes with
    samples in order, each in blocks of at most :data:`_S_BLK` samples
    (row-major over the plane's used rows and channels), each block over the
    image's bands of whole rows (at most :data:`_B_PX` pixels, at least one
    row), each band's kept pixels in launches; then the block's write.
    ``written`` counts the samples written, in order, and ``terms`` their
    kept terms (each sample x the kept pixels of its plane); the trace's
    statistics go to ``stats``."""

    def __init__(self, device, call, plan, chains, options, stats):
        self.device, self.cp, self.stream = device, device.cp, device.stream
        self.call, self.plan, self.chains = call, plan, chains
        self.options, self.stats = options, stats
        n_time, n_baseline, n_chan, n_pol = call.vis.shape
        n_l, n_m = call.model.shape[3:]
        rows = max(1, _B_PX // n_m)
        self.bands = tuple((r, min(r + rows, n_l)) for r in range(0, n_l, rows))
        self.vis = call.vis.reshape(n_time * n_baseline, n_chan, n_pol)
        self.used = plan.used.reshape(-1)
        self.time_of_row = np.repeat(call.time_map, n_baseline)
        self.slots = ()  # the two upload buffers, once the call fits (_gpu)
        self.uploads = 0
        self.by_variant = {}  # samples per (cos/sin variant, EMU mask)
        self.position = 0  # the planes with samples begun (_fail_plane's count)
        self.written = 0  # the samples written, in order
        self.terms = 0  # their kept terms (the "auto" share's rates' unit)
        self.seen = set()  # the planes computed
        stats.update(
            variant=None,
            samples=plan.total,
            pixels=0,
            planes=0,
            chains=[],
            bands=len(self.bands),
            launches=0,
            init_s=device.init_s,
            device_s=0.0,
            host_s=0.0,
            versions=dict(device.versions),
            device_bytes=0,
            cpu_rows=0,
            cpu_share=0.0,
            cpu_s=0.0,
            cpu_path=None,
            share_refused=None,
            cpu_share_declined=False,
            share_reason=None,
        )

    def close(self):
        """The stats' variant (the one that ran the most samples, with its
        mask), and every device buffer back to its pool (the pinned upload
        buffers stay with :data:`_pinned`, or are freed when they are the
        call's own)."""
        if self.by_variant:
            var, emu = max(self.by_variant, key=self.by_variant.get)
            self.stats["variant"] = f"g{var},emu{emu}"
        self.slots = ()

    def _kernel(self, names):
        """The instance ``names`` (compiled at its first use in the process:
        the time counts in ``init_s``)."""
        t0 = time.perf_counter()
        functions = self.device.module("dft_direct", names, prelude=_PRELUDE)
        self.stats["init_s"] += time.perf_counter() - t0
        return functions[names[0]]

    def rows(self, lo, hi):
        """The samples of the flat rows [lo, hi) (of the n_time x n_baseline
        axis) of every plane with samples, in order."""
        for p, chains in zip(self.plan.planes, self.chains, strict=True):
            self.plane(p, chains, lo, hi)

    def plane(self, p, chains, lo, hi):
        """The samples of the flat rows [lo, hi) of model plane ``p`` (a_time
        m_chan + a_chan), its :class:`_Chains` ``chains``: every block."""
        call, stats = self.call, self.stats
        a_time, a_chan = divmod(p, call.model.shape[1])
        mine = self.used[lo:hi] & (self.time_of_row[lo:hi] == a_time)
        rows = lo + np.flatnonzero(mine)
        chans = np.flatnonzero(call.frequency_map == a_chan)
        samples = rows.size * chans.size
        if samples == 0:
            return
        self.position += 1
        first = p not in self.seen
        values = call.model[a_time, a_chan]
        for k0 in range(0, samples, _S_BLK):
            kept = self._block(
                rows, chans, k0, min(samples, k0 + _S_BLK), values, chains
            )
            if k0 == 0 and first:
                stats["pixels"] += kept
        if first:  # a plane computed, counted once
            self.seen.add(p)
            stats["planes"] += 1
            stats["chains"].append(len(chains.chains))

    def _block(self, rows, chans, k0, k1, values, chains):
        """The samples [k0, k1) of a plane over every band, then their write.
        Returns the plane's kept pixels."""
        cp, stats = self.cp, self.stats
        t0 = time.perf_counter()
        n, n_chans = k1 - k0, chans.size
        i0 = k0 // n_chans
        smp = _scaled(self.call, rows[i0 : -(-k1 // n_chans)], chans)
        smp = np.ascontiguousarray(smp[k0 - i0 * n_chans : k1 - i0 * n_chans])
        w0 = not np.any(smp[:, 2])  # every scaled w +-0
        var, emu = _variant(self.device, self.options, n)
        self.by_variant[var, emu] = self.by_variant.get((var, emu), 0) + n
        kernel = self._kernel(_names(len(chains.chains), chains.cplx, var, w0, emu))
        k = np.arange(k0, k1)
        sample_rows, sample_chans = rows[k // n_chans], chans[k % n_chans]
        host_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        d_smp = cp.empty(smp.shape)  # set from pageable memory: no pinned staging
        d_smp.set(smp, stream=self.stream)
        d_sums = cp.zeros((n, len(chains.chains), 2))
        grid = -(-n // _THREADS)
        estimate = TARGET_MS * 1e-3 * _R_EST * (self.device.sm_count / 82) / n
        kept = 0
        for r0, r1 in self.bands:
            t2 = time.perf_counter()
            px, val = _pack_band(self.call, values, chains, r0, r1)
            host_s += time.perf_counter() - t2
            count = px.shape[0]
            if count == 0:
                continue
            kept += count
            slot = self.slots[self.uploads % 2]
            self.uploads += 1
            d_px, d_val = slot.upload(px, val, self.stream)
            per_launch = _P_LAUNCH
            if per_launch is None:
                per_launch = min(count, max(64, round(estimate)))
            for p0 in range(0, count, per_launch):
                p1 = min(count, p0 + per_launch)
                if self.position == self.options.fail_plane:
                    raise RuntimeError(
                        f"dft=gpu: injected launch failure at plane {self.position} "
                        "(_fail_plane)"
                    )
                args = (d_smp, np.int64(n), d_px, d_val, np.int64(p0), np.int64(p1))
                _launch(kernel, grid, _THREADS, (*args, d_sums))
                stats["launches"] += 1
            slot.record(self.stream)
        done = cp.cuda.Event(disable_timing=True)
        done.record(self.stream)
        _wait(done)
        for slot in self.slots:
            slot.event = None
        sums = d_sums.get()
        stats["device_s"] += time.perf_counter() - t1
        t3 = time.perf_counter()
        _write(self.vis, sample_rows, sample_chans, chains.chain_of, sums)
        self.written += n
        self.terms += n * kept
        stats["host_s"] += host_s + time.perf_counter() - t3
        return kept


#: The note of an error raised before the call wrote anything.
_NOTHING_WRITTEN = "dft=gpu: the call wrote nothing"


def _note(run, share):
    """The note of an error raised once the call had started: what it
    wrote."""
    written = 0 if run is None else run.written
    started = share is not None and share.thread is not None
    if not (written or started):
        return _NOTHING_WRITTEN
    note = (
        f"dft=gpu: the GPU wrote {written} of the call's samples (its planes with "
        "samples in order, each in blocks of rows x channels), the later ones "
        "unchanged"
    )
    if not started:
        return note
    if share.error is not None:
        clause = "which its CPU share, which raised, may have written in part"
    elif share.path == "B":
        clause = "which its CPU share wrote"
    elif share.path == share.fast.DECLINED:
        clause = (
            "which its CPU share declined, leaving them to the GPU after its own "
            "rows (in the count)"
        )
    else:
        clause = f"which its CPU share, which returned {share.path!r}, may have written"
    return f"{note} (but for the rows {share.split} to {share.end - 1}, {clause})"


def _run_shared(device, run, share, plan, chains, options, stats, terms):
    """The GPU's rows [0, split) while the worker computes the share, then
    the share's outcome: path B calibrates the "auto" share (the share's kept
    terms: the call's ``terms`` less the GPU's); a share that declined is
    computed by the GPU; a share that raised (or returned another path)
    raises ``RuntimeError`` (the GPU's error, if any, wins)."""
    loaded = len(device.compile_s)
    share.start()
    t0 = _clock()
    try:
        run.rows(0, share.split)
    finally:
        gpu_s = _clock() - t0
        share.join()
        stats["cpu_s"], stats["cpu_path"] = share.seconds, share.path
    rows = f"the CPU share (rows {share.split} to {share.end - 1})"
    if share.error is not None:
        e = share.error
        raise RuntimeError(f"dft=gpu: {rows} raised {type(e).__name__}: {e}") from e
    if share.path == share.fast.DECLINED:  # it could not allocate: nothing written
        stats["cpu_share_declined"] = True
        run.rows(share.split, share.end)
        return
    if share.path != "B":
        raise RuntimeError(f"dft=gpu: {rows} returned {share.path!r}, not 'B'")
    loaded = len(device.compile_s) != loaded
    cpu_terms = terms - run.terms
    _calibrate(
        device,
        plan,
        chains,
        options,
        run.terms,
        gpu_s,
        cpu_terms,
        share.seconds,
        loaded,
    )


def _run_alone(device, run, plan, chains, options):
    """Every row on the GPU; its wall calibrates the "auto" share's GPU
    rate."""
    loaded = len(device.compile_s)
    t0 = _clock()
    run.rows(0, plan.used.size)
    gpu_s = _clock() - t0
    loaded = len(device.compile_s) != loaded
    _calibrate(device, plan, chains, options, run.terms, gpu_s, 0, None, loaded)


def _gpu(device, fast, call, plan, chains, options, args, kwargs):
    """Run the call on the GPU, the device held: None, or ``"fit"`` when it
    needs more device memory than it may use (nothing written). The GPU
    computes every plane with samples in order (``chains``: their
    :class:`_Chains`), each block written once computed, but for the rows of
    a CPU share (:func:`_share`), which a worker thread computes meanwhile.
    The trace line is ``"gpu"`` with the run's statistics (see the module
    docstring), also when it raises (GD4 §4.7: ``RuntimeError`` with
    ``samples_written`` and a note; no CPU retry)."""
    cp = device.cp
    stats, run, share, started = {}, None, None, False
    try:
        with cp.cuda.Device(device.id), device.stream:
            run = _Run(device, call, plan, chains, options, stats)
            need, values, terms = _footprint(call, plan, chains, run.bands)
            if not _fits(device, options.limit, need):
                return FIT
            stats["device_bytes"] = need
            run.slots = (_Slot(cp, 0, values), _Slot(cp, 1, values))
            started = True
            share = _share(fast, device, call, plan, chains, options, stats, terms)
            if share is None:
                _run_alone(device, run, plan, chains, options)
            else:
                _run_shared(device, run, share, plan, chains, options, stats, terms)
    except BaseException as e:
        _runtime.clear_frames(e)  # a kept exception must not keep the buffers
        _settle(device)
        error = e
        if isinstance(e, cp.cuda.memory.OutOfMemoryError):
            error = RuntimeError(f"dft=gpu: out of device memory: {e}")
        elif isinstance(e, device.errors):
            error = RuntimeError(f"dft=gpu: CUDA error: {e}")
        error.samples_written = 0 if run is None else run.written
        error.add_note(_note(run, share))
        if error is e:
            raise
        raise error from e
    finally:
        if run is not None:
            run.close()
        device.pool.free_all_blocks()  # CuPy's pinned pool is not this module's
        if started:
            report_path(KERNEL, GPU, **stats)
    return None


# ---------------------------------------------------------------------------------------------- tests and prewarm
def _cos_sin_turns(turns, variant="g2"):
    """Test entry: the device's (cos, sin) of 2 pi ``turns`` by the direct
    kernel's cos/sin variant ``variant``, ``_variant``'s grammar without
    ``"auto"`` (``"g1"``, ``"g2,emu15"``, ...; no mask is mask 0:
    ``dft_cos_sin_turns<VAR, EMU>``), under the device lock."""
    match = _VARIANT.fullmatch(variant)
    if match is None:
        raise ValueError(f"variant={variant!r}: expected 'g1' or 'g2' [',emu<mask>']")
    var, emu = int(match.group(1)), int(match.group(2) or 0)
    name = f"dft_cos_sin_turns<{var}, {emu}>"
    device = _runtime.require_device()
    cp = device.cp
    t = np.ascontiguousarray(turns, np.float64).reshape(-1)
    size = max(t.size, 1)
    with device.lock, cp.cuda.Device(device.id):
        kernel = device.module("dft_direct", (name,), prelude=_PRELUDE)[name]
        d_t = cp.asarray(t if t.size else np.zeros(1))
        out = cp.empty((size, 2))
        kernel((-(-size // _THREADS),), (_THREADS,), (d_t, np.int64(t.size), out))
        host = out.get()[: t.size]
    return host[:, 0].reshape(np.shape(turns)), host[:, 1].reshape(np.shape(turns))


def prewarm_call(limit=None):
    """Compile and run the GPU path once (``gpu/prewarm.py``'s ``dft``
    branch): a 64 x 64 call of two model times and two polarizations with
    w != 0 on the GPU (no floor, no share), within ``limit`` (the prewarm's
    ``gpu_memory_limit`` as ``_runtime.Device.available`` takes it: None,
    ``("bytes", n)`` or ``("fraction", f)``), at the variants G1 and G2 and,
    on a device where the "auto" rule can choose them (whose FP64 rate is at
    most 1/32 of its FP32 rate), G2 with the masks 3 and 15, for a float64
    model whose polarizations are equal (one real chain) and a complex128 one
    (two complex chains). It compiles ``dft_direct<1, false, VAR, false,
    EMU>`` and ``dft_direct<2, true, VAR, false, EMU>`` for (VAR, EMU) (1, 0),
    (2, 0) and there (2, 3), (2, 15), and writes only its own arrays.
    ``RuntimeError`` when a call does not run on the GPU (it does not fit
    within ``limit``, or another call holds the device)."""
    device = _runtime.require_device()
    variants = ["g1,emu0", "g2,emu0"]
    if _capability(device) not in _FULL_RATE_FP64:
        variants += ["g2,emu3", "g2,emu15"]
    rng = np.random.default_rng(0)
    n, rows = 64, 64
    l = (np.arange(n) - n // 2) * -1.0e-3
    m = (np.arange(n) - n // 2) * 1.0e-3
    uvw = rng.uniform(-2000.0, 2000.0, (2, rows, 3))
    plane = rng.uniform(-1e-3, 1e-3, (2, 1, 1, n, n))
    shape = (2, 1, 2, n, n)
    models = (
        np.concatenate([plane, plane], axis=2),
        rng.uniform(-1e-3, 1e-3, shape) + 1j * rng.uniform(-1e-4, 1e-4, shape),
    )
    maps = (np.zeros(1, np.int64), np.arange(2, dtype=np.int64))
    fast = _fast_ext()
    for variant in variants:
        options = _options(0, None, variant, "off", "best", None)._replace(limit=limit)
        for model in models:
            vis = np.zeros((2, rows, 1, 2), np.complex128)
            args = (model, vis, uvw, np.array([1.0e9]), *maps, maps[1], l, m)
            call, _ = _bind(args, {})
            plan = _plan(call)
            _, chains = _domain(call, plan)
            reason = _on_gpu(fast, call, plan, chains, options, args, {})
            if reason is not None:
                raise RuntimeError(
                    f"dft=gpu: the prewarm's call at {variant!r} did not run on the "
                    f"GPU ({reason})"
                )
