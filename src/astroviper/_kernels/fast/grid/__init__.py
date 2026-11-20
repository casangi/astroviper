"""
Fast anti-aliasing gridder and degridder, selected by ``ASTROVIPER_KERNELS=grid=fast``.

``anti_alias_grid``, ``anti_alias_grid_uv_sampling`` and ``anti_alias_degrid``
take the arguments of the reference entries (``gridders/anti_alias_grid_cpp``)
and are to give the reference's results at ``processing_function_threads=1``
bit for bit, at every thread count, instruction set and block length: the
grid (both parts of every cell; for uv sampling the real parts, the imaginary
parts' bits unchanged), the normalization and, for the degrid, the
visibilities. Bit for bit holds for every value that is not a NaN; a NaN
result is a NaN in both, with its sign and payload unspecified. The
multi-threaded reference is not equal to itself across runs and is not the
oracle.

The gridder takes the samples in key order (time, baseline, channel) in
blocks of records, computes each sample's centre test, liveness, terms and
kernel values (the reference's own ``stencil_kernel_values``) and the
stencil sums of 16 samples side by side, then adds the block's
normalization terms and its grid rows in the reference's order, each u row
of the grid by one owner (``include/grid_fast.hpp``); uv sampling adds the
weights to the real parts only, and the imaginary parts keep their bits. The
degrid takes the samples in chunks, 4 side by side, each visibility from its
own chains. A complex64 ``vis_data`` of ``anti_alias_grid``, which the
reference binding converts into a complex128 copy, is read in place and
widened exactly (user decision U3): the same bits, without the copy.

The extension declines every call that the reference binding would not run
exactly as given, with defined behaviour, or that the fast path cannot run
(``python/bindings.cpp``, in this order): arguments that do not bind to the
reference's parameters; an argument that pybind11 would convert into a copy,
or refuse (another dtype or byte order, a list, a non-contiguous array, an
int it cannot cast), the complex64 ``vis_data`` above excepted; the
reference binding's own checks (dimensions, C-contiguity, a read-only
output); what the reference would run as undefined behaviour (an extent or
size beyond ``int``, shapes it never checks, map values outside the grid)
and the fast path's limits (support 1 to 128, oversampling 1 to 2^20, a
kernel table that every offset reads inside of); a misaligned grid or
normalization of the gridders, which the reference adds to atomically, or a
written array that shares memory with another argument; and a scratch
allocation or a thread start that fails. Every other array is read at any
alignment (a misaligned ``cgk_1D`` through an aligned copy).

An accepted call runs on ``processing_function_threads`` threads (0 or
less: the hardware concurrency, as in the reference), at most the CPUs of
the process's affinity mask and one thread per 2^21 cell updates
(``n_samples * n_pol * support**2``), so that small calls run on one; the
threads are started for the call and joined before it returns. The bits do
not depend on the thread count. The extension's private entries
``_grid_blocked`` (the same rules and drivers with a given block length,
bands per thread, thread cap and injected faults; it returns the path and
the stats, with the rule a declined call breaks) and ``_exceeds_int`` (the
rule on ``int`` ranges, on shapes only) are for the tests.

Each declined call is reported to the kernel switch as path ``"declined"``
for its trace line, and the reference binding then runs with the same
arguments, so the result is the reference's, bit for bit, and so is any
exception. A call that the fast kernel runs reports nothing: its trace path
is the implementation's name, ``"fast"``. ``ISA`` is the instruction set of
this process: ``"avx2"`` when the CPU has it, or ``"generic"`` (set
``ASTROVIPER_KERNELS_ISA=generic`` before the import to force it, for tests).
"""

# The extension by its module path: when it is not built, the import raises
# ModuleNotFoundError naming it (``from <package> import <module>`` would
# raise a plain ImportError, which ``pytest.importorskip`` does not skip).
import astroviper._kernels.fast.grid._grid_fast_ext as _fast
from astroviper._kernels._switch import report_path
from astroviper._kernels.fast.grid._grid_fast_ext import DECLINED, ISA
from astroviper.processing_functions.imaging.gridders.anti_alias_grid_cpp import (
    _anti_alias_grid_ext as _reference,
)

__all__ = [
    "DECLINED",
    "ISA",
    "anti_alias_degrid",
    "anti_alias_grid",
    "anti_alias_grid_uv_sampling",
]


def anti_alias_grid(*args, **kwargs):
    """``anti_alias_grid`` of the reference, with the same arguments and results.

    Adds to ``grid`` and ``normalization`` in place by the fast kernel, or,
    when the call declines it, by the reference binding (which also raises the
    reference's exceptions).
    """
    if _fast.anti_alias_grid(*args, **kwargs) == DECLINED:
        report_path("grid", DECLINED)
        return _reference.anti_alias_grid(*args, **kwargs)
    return None


def anti_alias_grid_uv_sampling(*args, **kwargs):
    """``anti_alias_grid_uv_sampling`` of the reference, with the same arguments
    and results; see :func:`anti_alias_grid`."""
    if _fast.anti_alias_grid_uv_sampling(*args, **kwargs) == DECLINED:
        report_path("grid", DECLINED)
        return _reference.anti_alias_grid_uv_sampling(*args, **kwargs)
    return None


def anti_alias_degrid(*args, **kwargs):
    """``anti_alias_degrid`` of the reference, with the same arguments and
    results: writes ``vis_data`` in place; see :func:`anti_alias_grid`."""
    if _fast.anti_alias_degrid(*args, **kwargs) == DECLINED:
        report_path("grid", DECLINED)
        return _reference.anti_alias_degrid(*args, **kwargs)
    return None
