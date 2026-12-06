"""
Fast imaging-weight gridder and degridder, selected by ``kernels="weights=fast"``.

``grid_imaging_weights`` and ``degrid_imaging_weights`` take the arguments of
the reference entries (``imaging_setup/imaging_weighting/grid_imaging_weights_cpp``).

Contract. The reference kernels are serial, so their results do not depend
on ``processing_function_threads``, which they ignore. Every call that the
fast kernel takes (path ``"fast"`` below) gives the reference's results bit
for bit, NaNs included, at every thread count and block length, in the
calling thread's floating-point environment (the call's threads take its
rounding and flush modes):

* ``grid_imaging_weights``: every word of ``grid`` (float32 or float64) and
  of ``sum_weight``; the words that the reference does not change keep their
  bytes and are not written;
* ``degrid_imaging_weights``: every word of ``imaging_weight``; the words that
  the reference does not write (samples off the grid, polarizations past
  ``pol_map``'s length) keep their bytes and are not written.

The bits are the reference's because every word receives the reference's
operations on the reference's operands in the reference's order: each grid
cell its samples' weights in (time, baseline, channel) order, the direct
cell's addition of a sample before its conjugate cell's, each as
``(GridT)((double)g + w)``; each ``sum_weight`` element its terms (``2 w``,
or ``w`` per accepted cell when truncating) in the same order; each
imaging weight its own expression. NaNs keep their bits because no term is a
NaN (NaN weights and positions are skipped, as by the reference), so a NaN
result is either a NaN word that was there before, which each addition
propagates as the reference's does, or the default NaN of an operation on
infinities.

The gridder takes the samples in key order in blocks of records (each
sample's direct and conjugate cell, their u rows and its weight, made with
the reference's operations, ``include/weights_fast.hpp``), the records of a
block made by all threads in equal parts; then one thread adds the block's
``sum_weight`` terms in record order while the others each add the cells of
a band of u rows, in record order, every band by one thread. The degrid
writes each (sample, polarization) element once, its threads claiming chunks
of 4,096 samples.

Each call takes one of two paths:

``"fast"``
    The fast kernel ran and wrote the outputs. The path is not reported to
    the kernel switch: a call's trace line then has the implementation's
    name, ``"fast"``, as its path. An empty call (no samples, or no output
    polarizations in the degrid) takes it and writes nothing, as the
    reference does.
``"declined"``
    Reported to the kernel switch for the call's trace line. The reference
    binding then runs with the same arguments, so the result is the
    reference's, bit for bit, and so is any exception (type and message).
    A call declines, with nothing written, when one of these rules fails;
    they are checked in this order, in C++ with the GIL held
    (``python/bindings.cpp``):

    1. the arguments bind to the reference's parameters: at most 10 or 12
       positionals (grid, degrid), no unknown or repeated keyword, every
       parameter without a default given;
    2. pybind11 would take each argument without a conversion: the density
       grid an ndarray whose dtype equals float32 or float64, ``sum_weight``
       and ``imaging_weight`` ndarrays whose dtype equals float64 (the
       reference compares dtypes by equality, so an equal copy of a
       descriptor, as unpickling makes, is taken); the other arrays of the
       reference's element type, native byte order and C-contiguous (not a
       list, not another dtype), with one exception, below; ``n_uv`` and
       ``delta_lm`` as the reference's casting conversion makes them;
       ``processing_function_threads`` and ``truncate_uv_cells`` as its int
       and bool conversions take them;
    3. the reference binding's own checks pass (main's #460 binding): the
       dimensions, C-contiguity (of the array's buffer, as NumPy exports it:
       NumPy's C-contiguity),
       element counts, writable outputs, extents within ``int``, the
       shapes of every array against the grid's and ``data_weights``',
       at least one polarization (grid), ``pol_map`` no longer than the
       data's polarizations (degrid), the map values inside the grid, a
       ``delta_lm`` of shape ``(2,)``;
    4. the reference would run the call to its end with defined results:
       no NaN in ``briggs_factors`` (degrid: the reference raises
       ``ValueError`` for a NaN factor that it reads; a declined call gets
       the reference's outcome); every floating-point
       exception masked on the calling thread, as NumPy leaves them (the
       fast path makes the reference's operations in another order across
       samples, so an unmasked exception would trap elsewhere); and no
       signalling NaN in a float32 ``data_weights`` (``data_weight``): the
       reference's float64 copy is NumPy's cast, which reports widening one
       as an invalid operation (a ``RuntimeWarning`` by default, a
       ``TypeError`` under ``np.errstate(invalid="raise")`` or a warnings
       filter ``"error"``), so such a call is the reference's. This row is
       checked by the call's threads, each scanning an equal part of the
       array before anything is written;
    5. memory: no written array (``grid`` and ``sum_weight``;
       ``imaging_weight``) sharing memory with another array argument;
    6. resources: the call's scratch allocated and its threads started,
       both before anything is written.

Conversions stay the reference's, with one exception (decision D-L7-11, as
``grid=fast`` takes a complex64 ``vis_data``, user decision U3): a float32
``data_weights`` (``data_weight``), native and C-contiguous, which the
reference binding converts into a float64 copy before it runs (the equalized
WEIGHT data of the unit tests' cube imaging are float32), is read in place
and each value widened exactly as it is read. The bits are those of the
reference's run on its copy (quiet NaN payloads included: the host's
widening, as NumPy's cast; a signalling NaN declines, rule 4), without the
copy (8 bytes per sample and polarization).

Every array is read (and written) at any alignment, as the reference reads
it, so that the arrays that Dask hands its workers at arbitrary offsets run
without copies.

Threads. An accepted call runs on T threads, T the least of
``processing_function_threads`` (1 when it is not given; 0 or less means the
hardware concurrency), the CPUs of the process's affinity mask, and one
thread per 2**15 samples (at least one), so that small calls run on one. The
caller's thread is one of them; the others are started for the call, in the
caller's floating-point control state, and joined before it returns. They
wait for each other (twice per block of the gridder, and once after their
scans of a float32 data-weight array in the degrid) by polling a bounded
number of times and then sleeping. Which thread takes which band or chunk
changes no bits. The kernel runs without the GIL.

Memory. Besides its arguments, a gridder call allocates one scratch buffer
of ``24 C + 32 R + 4 (T + 1) m + 8 (2 T + 1) + 8 T`` bytes: C visibility
channels, records of 32 bytes for blocks of ``R = min(n_samples, 65,536)``
samples (2 MiB), and the band cuts' histograms of ``m = ceil(m_u / g)`` bins
of ``g = max(1, ceil(T m_u / 65,536))`` rows each (m_u the grid's u extent).
A degrid call allocates ``24 C + 8 n_pol_out`` bytes. Both come from malloc
and are freed when the call returns. There are no copies of the arrays and
no per-thread grids, and nothing is kept from one call to the next.

Speed, measured on one machine (12 cores, 24 threads), best of 5 or 7 calls,
warm grids, float64 data weights, the range of two runs
(``eval/phase4/impl/l7/bench``, d5 and d7):

* the Cygnus A Briggs call (631,260 samples, a 4000 x 4000 float64 grid):
  ``grid_imaging_weights`` 7.3 ms on one thread against the reference's 7.3
  to 7.4 ms, 3.8 to 5.1 ms on 6 threads, 4.5 to 4.6 ms on 12 or 24;
  ``degrid_imaging_weights`` 7.5 ms (9.4 to 9.9 ms), 1.5 to 1.6 ms on 6
  threads, 1.1 ms on 12;
* 102.4 M samples (64 channels on 8 planes of 2048 x 2048): the gridder 2.4
  to 2.6 s on one thread against 2.8 to 3.3 s, 0.86 to 0.93 s on 6 and 0.84 s
  on 12 threads; the degrid 2.6 to 2.9 s on one thread, as the reference's
  2.6 to 3.0 s, 0.46 to 0.47 s on 6 and 0.26 to 0.28 s on 12;
* 10**9 samples in 20 calls into one grid: the gridder 8.8 to 10.3 s on 6
  threads against the reference's 28.0 to 32.5 s, the degrid 5.2 to 5.5 s
  against 28.9 to 33.7 s.

The gridder gains little on one thread and little past 6 threads: its work
is two scattered read-modify-writes a sample on a grid larger than the
caches, plus the sum_weight chain, which one thread adds per block (bucketing
each band's updates, which spares each band ticket its scan of the block's
records, was measured no faster at 102.4 M samples and slower on the Cygnus
call at 6 threads, so it is not done). Calls of fewer than 2**16 samples run
on one thread (the cap above).

``ISA`` is ``"generic"``: the module has the baseline routines only, which
both values of the ``isa`` option of :func:`bind` select. The extension's
private entries ``_weights_blocked`` (the same rules and drivers with a given
block length, bands per thread, thread cap and injected faults; it returns
the path and the stats, with the rule that a declined call breaks),
``_accept``, ``_signalling_nan``, ``_fold_sums`` and ``_fp_default`` are for
the tests and for ``weights=gpu``.
"""

# The extension by its module path: when it is not built, the import raises
# ModuleNotFoundError naming it (``from <package> import <module>`` would
# raise a plain ImportError, which ``pytest.importorskip`` does not skip).
import astroviper._kernels.fast.weights._weights_fast_ext as _fast
from astroviper._kernels._switch import report_path
from astroviper._kernels.fast import check_isa
from astroviper._kernels.fast.weights._weights_fast_ext import DECLINED, ISA
from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.grid_imaging_weights_cpp import (
    _grid_imaging_weights_ext as _reference,
)

__all__ = ["DECLINED", "ISA", "bind", "degrid_imaging_weights", "grid_imaging_weights"]


def grid_imaging_weights(*args, **kwargs):
    """``grid_imaging_weights`` of the reference, with the same arguments and
    results.

    Adds to ``grid`` and ``sum_weight`` in place by the fast kernel, or, when
    the call declines it, by the reference binding (which also raises the
    reference's exceptions).
    """
    return _run("grid_imaging_weights", args, kwargs)


def degrid_imaging_weights(*args, **kwargs):
    """``degrid_imaging_weights`` of the reference, with the same arguments and
    results: writes ``imaging_weight`` in place; see
    :func:`grid_imaging_weights`."""
    return _run("degrid_imaging_weights", args, kwargs)


def bind(entry, *, isa="best"):
    """Entry ``entry`` of this module with the routines that ``isa`` names.

    Parameters
    ----------
    entry : str
        ``"grid_imaging_weights"`` or ``"degrid_imaging_weights"``.
    isa : str
        ``"best"`` (the default) or ``"generic"``: both are the baseline
        routines here, the only ones the module has.

    Returns
    -------
    callable
        The entry itself, with the reference's arguments and results.

    Raises
    ------
    ValueError
        For another entry or another ``isa``.
    """
    function = {
        "grid_imaging_weights": grid_imaging_weights,
        "degrid_imaging_weights": degrid_imaging_weights,
    }.get(entry)
    if function is None:
        raise ValueError(
            f"{entry!r} is not an entry of {__name__}: grid_imaging_weights, "
            "degrid_imaging_weights"
        )
    check_isa(isa)
    return function


def _run(entry, args, kwargs):
    if getattr(_fast, entry)(*args, **kwargs) == DECLINED:
        report_path("weights", DECLINED)
        return getattr(_reference, entry)(*args, **kwargs)
    return None
