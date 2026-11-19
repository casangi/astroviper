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

In this version the three entries decline every call, so a selected
``grid=fast`` runs the reference; the private test entry ``_grid_blocked``
of the extension runs calls of the three entries through the fast drivers.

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
