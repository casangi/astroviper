"""
Fast anti-aliasing gridder and degridder, selected by ``kernels="grid=fast"``.

``anti_alias_grid``, ``anti_alias_grid_uv_sampling`` and ``anti_alias_degrid``
take the arguments of the reference entries
(``gridders/anti_alias/anti_alias_grid_cpp``).

Contract. The oracle is the reference binding called with the same arguments
and ``processing_function_threads=1``, in the same process (so under the same
floating-point control state: the fast threads inherit the caller's, as the
reference's do). Every call that the fast kernel takes (path ``"fast"``
below) gives the oracle's results bit for bit, at every thread count, with
either instruction set and at every block length:

* ``anti_alias_grid``: the grid (both parts of every cell, complex64 or
  complex128) and the normalization;
* ``anti_alias_grid_uv_sampling``: the grid's real parts and the
  normalization; the bits of the imaginary parts never change;
* ``anti_alias_degrid``: the visibilities (complex64 or complex128), which
  the reference gives the same at any thread count.

Bit for bit holds for every value that is not a NaN; a NaN result is a NaN
in both, with its sign and payload unspecified (x86 keeps the payload of an
operation's first operand, and either compiler may commute an addition).
Two different NaNs meet only through infinite data, a NaN in the kernel
table, or two NaN cells in one stencil of the degrid's grid (a model image
with NaN pixels gives them). Not promised: equality with the gridders of the
reference on more than one thread, which add to the grid atomically in the
order their threads arrive and are not equal to themselves from run to run.
Exactly the reference's cells are written, with no zeroing and no private
grid, so a fresh ``np.zeros`` grid commits the pages that the reference's
call commits.
That holds for grids aligned to their cell size (16 bytes for complex128, 8
for complex64), as ``np.zeros`` grids are: uv sampling stores each cell it
adds to whole, its imaginary half with the bits it had, where the reference
stores only the real half, so on a grid aligned to less, a cell that
straddles two pages makes it write (with the same bits) a page that the
reference does not touch.

The gridder takes the samples in key order (time, baseline, channel) in
blocks of records, computes each sample's centre test, liveness, terms and
kernel values (the reference's own ``stencil_kernel_values``) and the
stencil sums of 16 samples side by side, then adds the block's
normalization terms and its grid rows in the reference's order, each u row
of the grid by one owner (``include/grid_fast.hpp``); uv sampling adds the
weights to the real parts only. The degrid takes the samples in chunks of
1,024, 4 side by side, each visibility from its own chains.

Conversions stay the reference's, with one named exception (user decision
U3): a complex64 ``vis_data`` of ``anti_alias_grid``, which the reference
binding converts into a complex128 copy before it runs, is read in place
and each part widened exactly to double as it is read. The bits are those of
the reference's run on its copy, without the copy (twice the visibilities'
bytes). Every other argument that pybind11 would convert declines.

Each call takes one of two paths:

``"fast"``
    The fast kernel ran and wrote the outputs. The path is not reported to
    the kernel switch: a call's trace line then has the implementation's
    name, ``"fast"``, as its path. An empty call (no samples or no
    polarizations) takes it and writes nothing, as the reference does.
``"declined"``
    Reported to the kernel switch for the call's trace line. The reference
    binding then runs with the same arguments, so the result is the
    reference's, bit for bit, and so is any exception (type and message).
    A call declines, with nothing written, when one of these rules fails;
    they are checked in this order, in C++ with the GIL held
    (``python/bindings.cpp``):

    1. the arguments bind to the reference's parameters: at most 16, 15 or
       14 positionals (grid, uv sampling, degrid), no unknown or repeated
       keyword, every parameter without a default given; keyword names are
       compared in place, so a name that UTF-8 cannot encode declines too;
    2. pybind11 would take each argument without a conversion: a grid (and
       the degrid's ``vis_data``) whose dtype is NumPy's native complex64 or
       complex128; the other arrays of the reference's element type, native
       byte order and C-contiguous (not a list, not another dtype); ``n_uv``
       and ``delta_lm`` as the reference's casting conversion makes them;
       ``support``, ``oversampling``, ``interpolation`` and
       ``processing_function_threads`` as its int conversion takes them; the
       complex64 ``vis_data`` above excepted;
    3. the reference binding's own checks pass: the dimensions,
       C-contiguity, writable outputs, a ``delta_lm`` of shape ``(2,)``;
    4. the reference would run the call with defined behaviour, and the fast
       path can: every extent, size and index within ``int``; the shapes the
       reference never checks (the normalization against the grid,
       ``vis_data`` and ``weight`` against ``uvw`` and the maps, the maps
       and ``frequency_coord`` 1-D of their lengths); map values inside the
       grid; ``support`` 1 to 128,
       ``oversampling`` 1 to 2^20, and a kernel table that every offset
       reads inside of; and every floating-point exception masked on the
       calling thread, as NumPy leaves them (on x86 the six mask bits of
       MXCSR), since the fast path also runs operations whose results it
       discards (uv sampling's sums on the imaginary parts, the chains of a
       polarization that the degrid skips, the normalization terms of
       polarizations that add nothing), which an unmasked exception could
       trap on where the reference completes;
    5. memory: the gridders' grid and normalization aligned (the reference
       adds to aligned ones by atomic compare-exchange and serialises its adds
       to misaligned ones through a lock); no written array sharing
       memory with another array argument; for a misaligned ``cgk_1D``, its
       aligned copy made;
    6. resources: the call's scratch allocated and its threads started,
       both before anything is written.

Every other array is read at any alignment (the degrid's ``vis_data`` also
written), so that the arrays that Dask hands its workers at arbitrary
offsets run without copies.

Reproducibility. As the bits do not depend on the thread count, an accepted
gridder call gives the same grid at any thread count and in every run. This
holds for accepted calls only: a declined call runs the reference as given,
on ``processing_function_threads`` threads, whose grids are not reproducible
from run to run above one thread. The grids of a run are therefore
reproducible at any thread count only if each of its gridder calls takes the
fast path or runs on one thread. A complex64 ``vis_data``, as measured data
give, does not by itself decline (U3), but two kinds of call that imaging
makes from real data do, by rule 2, and so also run at the reference's
speed:

* a ``vis_data`` that is not C-contiguous, as cube imaging passes it: it
  selects each image channel of a chunk of several channels as a view, a
  strided one-channel slice, which the reference binding copies;
* a float32 ``weight``, as natural weighting keeps the dtype of the data's
  weights (float32 in data converted from an MSv2), which the reference
  binding converts to float64.

In the gridder test files run with ``grid=fast`` (the kernel plugin's
gridder files), 692 of 2,700 ``anti_alias_grid`` calls declined: 189 with a
float32 weight, which took 9.0 s against 4.5 s for the 2,008 fast calls,
and 500 of the other 503, those diagnosed, for a strided ``vis_data``
(0.17 s); and 84 of 1,687 uv sampling calls, 83 of them with a float32
weight (2.3 s against 3.1 s for the fast calls).

Threads. An accepted call runs on T threads, T the least of
``processing_function_threads`` (1 when it is not given; 0 or less means the
hardware concurrency, as in the reference), the CPUs of the process's
affinity mask, and one thread per 2^21 cell updates
(``n_samples * n_pol * support**2``, at least one), so that small calls run
on one. The caller's thread is one of them. The others are started for the
call and joined before it returns. They wait for each other (twice per block
of the gridders) by polling a bounded number of times and then sleeping; the
polls spend CPU time without work, the more so when the cores are
oversubscribed: on 200,000 samples of support 9, a call on 6 threads took
2.4 times the CPU time of the same call on one thread, and six such calls at
once (36 threads on 24) 3.8 to 4.1 times (the reference, in the same runs:
2.1 and 2.9 times its own one-thread CPU time, which is 4.9 times the fast
path's). Each block of the gridders' samples is computed in equal parts,
and its grid rows are then cut into 2T bands of about equal work (one band on
one thread), which the threads claim in turn, each band added by one thread
in the reference's order; the degrid's threads claim its chunks. Which
thread takes which band or chunk changes no bits. The kernel runs without
the GIL.

Memory. Besides its arguments, a gridder call allocates one scratch buffer
of ``16 C + R b + 4 T m + 8 (m + 1) + 16 (2 T + 1)`` bytes: C visibility
channels, records of ``b = 16 + 16 S + 25 n_pol`` bytes (S the support) for
blocks of ``R = min(n_samples, max(256, min(65,536, 2^20 // b)))`` samples
(about 1 MiB), and the band cuts' histograms of ``m = ceil(m_u / g)`` bins of
``g = max(1, ceil(T m_u / 65,536))`` rows each (m_u the grid's u extent). For
calls of the Cygnus benchmark's shapes (support 13, 2 polarizations, 4,800
rows) that is about 1.11 MB on one thread and 1.20 MB on six. A degrid call
allocates ``16 C + 4 T (16 S + n_pol + 64)`` bytes (about 1 kB per thread).
A misaligned ``cgk_1D`` adds its aligned copy (8 bytes per value, NumPy's).
Both come from malloc (the scratch by ``operator new``) and are freed when
the call returns. Like any freed block, malloc may keep them in its heap as
free memory for the next allocations (glibc does for blocks below its mmap
threshold, which rises past 1 MB once the process has freed a larger mapped
block, as of a NumPy array), so a call can leave up to its scratch and copy
there, and later calls reuse that memory rather than add to it. (Mapping the
scratch from the system on every call instead would fault in each of its
pages again on every call.) There are no copies of the visibilities, weights
or uvw, at any alignment, no per-thread grids, and nothing is kept from one
call to the next. The started threads' stacks and handles are not in these
figures.

Speed, measured on one machine (12 cores, 24 threads, AVX2), in one process,
at the Cygnus benchmark's call shapes (631,260 samples of 2 polarizations, a
4,800 x 4,800 grid, support 13, oversampling 10,000, linear interpolation),
complex128 unless stated, the grid's pages already committed. The fast
times are the best of 7 interleaved runs (the medians were up to 35 %
higher at 6 threads or more); the reference's are its best of the same 7 at
6 threads and a single run at one thread:

* ``anti_alias_grid``: 0.139 s on one thread against the reference's
  0.911 s, 0.048 s on 6 threads against its 0.276 s, 0.040 s on 12 and
  0.051 s on 24. A complex64 grid: 0.133 s (0.847 s) and 0.049 s (0.224 s).
  A complex64 ``vis_data``: 0.138 s, against 0.916 s for the reference,
  which converts it. A fresh ``np.zeros`` grid, whose pages the call
  commits: 0.151 s on one thread, 0.053 s on 6 (the reference: 0.263 s).
* ``anti_alias_grid_uv_sampling``: 0.143 s (0.567 s) and 0.050 s on 6
  threads (0.181 s).
* ``anti_alias_degrid``: 0.127 s (0.223 s), 0.028 s on 6 threads (0.042 s)
  and 0.016 s on 12 or 24.
* Smaller kernels: support 9 (oversampling 300, linear) grids in 0.078 s
  (0.457 s) and 0.032 s on 6 threads (0.139 s); support 7 (oversampling
  100, nearest) in 0.056 s (0.293 s) and 0.028 s (0.095 s).
* Small calls (support 9, 2 polarizations, medians of 21): 1,000 samples
  take 0.13 to 0.16 ms, against 0.44 to 0.76 ms for the reference on one
  thread; 90,000 samples on 6 threads take 7.3 ms when they fall on a few
  cells near the grid's centre, against 393 ms for the reference (its
  atomic additions contend), and 14.5 ms spread over the grid (40.2 ms).

It gains little in these cases:

* The degrid is 1.8 times faster on one thread and 1.5 times on 6.
* More than 12 threads are no faster than 12.
* Calls of few cell updates run on one thread (the cap above): 20,000
  samples of support 9 on a few cells take 7 to 8 ms (two runs) whatever
  ``processing_function_threads`` is, against 13.9 ms for the reference on
  one thread (66 to 69 ms on 6).
* A declined call takes the reference's time, plus the checks: among them
  cube imaging's strided ``vis_data`` and float32 weights (see
  Reproducibility).

The generic instruction set was not timed.

``ISA`` is the instruction set that the entries run (``isa="best"``):
``"avx2"`` when the CPU has it, or ``"generic"``; ``bind(entry,
isa="generic")`` runs the baseline routines instead. Both give the same bits.
The extension's private entries ``_grid_blocked`` (the same rules and drivers
with a given block length, bands per thread, thread cap, injected faults and
``isa``; it returns the path and the stats, with the rule that a declined call
breaks) and ``_exceeds_int`` (the rule on ``int`` ranges, on shapes only) are
for the tests.
"""

import functools

# The extension by its module path: when it is not built, the import raises
# ModuleNotFoundError naming it (``from <package> import <module>`` would
# raise a plain ImportError, which ``pytest.importorskip`` does not skip).
import astroviper._kernels.fast.grid._grid_fast_ext as _fast
from astroviper._kernels._switch import report_path
from astroviper._kernels.fast import check_isa
from astroviper._kernels.fast.grid._grid_fast_ext import DECLINED, ISA
from astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp import (
    _anti_alias_grid_ext as _reference,
)

__all__ = [
    "DECLINED",
    "ISA",
    "anti_alias_degrid",
    "anti_alias_grid",
    "anti_alias_grid_uv_sampling",
    "bind",
]


def anti_alias_grid(*args, **kwargs):
    """``anti_alias_grid`` of the reference, with the same arguments and results.

    Adds to ``grid`` and ``normalization`` in place by the fast kernel, or,
    when the call declines it, by the reference binding (which also raises the
    reference's exceptions).
    """
    return _run("anti_alias_grid", "best", args, kwargs)


def anti_alias_grid_uv_sampling(*args, **kwargs):
    """``anti_alias_grid_uv_sampling`` of the reference, with the same arguments
    and results; see :func:`anti_alias_grid`."""
    return _run("anti_alias_grid_uv_sampling", "best", args, kwargs)


def anti_alias_degrid(*args, **kwargs):
    """``anti_alias_degrid`` of the reference, with the same arguments and
    results: writes ``vis_data`` in place; see :func:`anti_alias_grid`."""
    return _run("anti_alias_degrid", "best", args, kwargs)


def bind(entry, *, isa="best"):
    """Entry ``entry`` of this module with the routines that ``isa`` names.

    Parameters
    ----------
    entry : str
        ``"anti_alias_grid"``, ``"anti_alias_grid_uv_sampling"`` or
        ``"anti_alias_degrid"``.
    isa : str
        ``"best"`` (the default: the module's entry itself, with the routines
        ``ISA`` names) or ``"generic"`` (the baseline routines). Both give the
        same bits.

    Returns
    -------
    callable
        The entry, with the reference's arguments and results.

    Raises
    ------
    ValueError
        For another entry or another ``isa``.
    """
    function = {
        "anti_alias_grid": anti_alias_grid,
        "anti_alias_grid_uv_sampling": anti_alias_grid_uv_sampling,
        "anti_alias_degrid": anti_alias_degrid,
    }.get(entry)
    if function is None:
        raise ValueError(
            f"{entry!r} is not an entry of {__name__}: anti_alias_grid, "
            "anti_alias_grid_uv_sampling, anti_alias_degrid"
        )
    if check_isa(isa) == "best":
        return function

    @functools.wraps(function)
    def bound(*args, **kwargs):
        return _run(entry, isa, args, kwargs)

    return bound


def _run(entry, isa, args, kwargs):
    # A keyword named isa is not one of the reference's, which refuses it.
    if "isa" in kwargs or getattr(_fast, entry)(*args, isa=isa, **kwargs) == DECLINED:
        report_path("grid", DECLINED)
        return getattr(_reference, entry)(*args, **kwargs)
    return None
