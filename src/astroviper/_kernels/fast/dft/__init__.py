"""
Fast ``dft_predict``, selected by ``ASTROVIPER_KERNELS=dft=fast``.

It computes the reference's exact direct sum (``direct_fourier_transform_cpp``)

    V_k = sum_q (M_q / n_q) exp(+2 pi i (u_k l_q + v_k m_q + w_k (n_q - 1)))

without approximating any term: by an exact algebraic refactoring at
``w == 0`` (path S, within rounding of the exact value but not bitwise equal
to the reference), or by the reference's own arithmetic (path B, bit for bit
the reference). Each call takes one path, chosen in C++ from its inputs alone
(all of its model planes, rows and w) before anything is written:

``"S"``
    Every used row (all three uvw finite) has ``w == 0``, and the separable
    sum costs at most about 64 times the reference's terms: the separable sum,
    a GEMM over the folded model per model plane, with the phases ``u l`` and
    ``v m`` exact before one rounding of the reduced angle, so that its error
    does not grow with the phase (the reference's does). What remains is the
    rounding of the weights M / n, which it shares with the reference bit for
    bit (large only near the horizon, where n is ill-conditioned), and of its
    own sums: usually a few eps sum|M/n|, at most about the chain length's
    worth, and in another order than the reference's, so that at a given
    sample the reference can be the closer (both lose relative precision
    where values are subnormal). Where a sample's terms reach beyond
    float32's range, a complex64 sample of one kernel can overflow to inf
    where the other's is finite. It writes the samples that the reference
    writes and no other. A
    sample's bits do not depend on the threads or the instruction set, nor on
    how the rows and channels are split into calls that take S (a split can
    change the path of a part, as the path is decided per call).
``"B"``
    A used row has ``w != 0`` (``-0.0`` counts as 0), or the call is one of
    ``w == 0`` that the separable sum would cost too much for (a sparse
    model): engine R, the reference's own operations in its order, vectorised
    across samples, so that every value it writes is the reference's, bit for
    bit (signed zeros and subnormals included), whatever the threads and the
    instruction set. It writes the samples that the reference writes and no
    other, and a sample's bits do not depend on how the rows and channels are
    split into calls that take B (a part whose used rows all have ``w == 0``
    can take S). Its scaled ``|u|``, ``|v|`` and ``|w|`` must be below 2^51
    turns, as for S.
``"declined"``
    Anything else, including every call the reference binding would convert
    or reject and a call that cannot allocate its buffers or start its
    threads: the reference binding runs with the same arguments, so the
    result is the reference's, bit for bit, and so is any exception.

Misaligned inputs (such as Dask's deserialised arrays) are read through
aligned copies, and a misaligned ``vis_data`` is written in place. The path
is reported to the kernel switch, so that each trace line
names it. ``ISA`` is the instruction set of paths S and B in this process:
``"avx2"`` when the CPU has it, or ``"generic"`` (set
``ASTROVIPER_KERNELS_ISA=generic`` before the import to force it, for tests).

``decide(*args, **kwargs)`` takes ``dft_predict``'s arguments and returns its
decision, ``(path, engines)``, without writing anything (and without the
GIL); it reports nothing to the switch and never raises:

* ``path`` is the path that the extension's ``dft_predict`` takes for the
  same arguments (``"S"``, ``"B"`` or ``"declined"``): its acceptance and
  then its decision, the same C++ function, without packing a plane. A call
  that cannot allocate its buffers or start its threads declines there,
  which ``decide`` cannot foresee.
* ``engines`` names, per model plane ``(a_time, a_chan)`` at index
  ``a_time * m_chan + a_chan``, what computes its samples: ``"S"`` (path S),
  ``"R"`` (path B's engine R, the reference's bits), or ``None`` for a plane
  without samples (no used row of its time or no channel of its channel);
  ``()`` when the call declines.

Since a sample's bits do not depend on how the rows and channels are split
into calls that take the same path, a share of a call (some of its rows or
channels) writes the call's bits for its samples when ``decide`` gives it
the call's path; a share can take another path (one whose used rows all have
``w == 0`` can take S).

``_analyse(plane, pol_map, m, threads=1, *, isa="best")`` and ``_pack(plane,
layout, l, m, threads=1, *, isa="best")`` are private entries for
``dft=gpu``'s path S, which packs its weights on the host with this code (not
``impl()`` entries): path S's layout of one model plane ``(m_pol, n_l, n_m)``,
from the analysis that ``decide`` and ``dft_predict`` run (``None`` where a
referenced value is not finite or too large), and its packed weights ``P`` and
``Q`` in path S's micro-panel order, element ``(r, f)`` at
``[r // 6, f, r % 6]``. Both run without the GIL and raise ``TypeError`` or
``ValueError`` naming a bad argument (they never decline). ``isa`` is the
fast entries' uniform option: the analysis and the packing are generic code,
so ``"best"`` and ``"generic"`` run the same routines and return the same
values.
"""

from astroviper._kernels._switch import report_path
from astroviper._kernels.fast.dft._dft_fast_ext import DECLINED, ISA, decide
from astroviper._kernels.fast.dft._dft_fast_ext import _analyse as _analyse
from astroviper._kernels.fast.dft._dft_fast_ext import _pack as _pack
from astroviper._kernels.fast.dft._dft_fast_ext import dft_predict as _fast_predict
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform_cpp._direct_fourier_transform_ext import (
    dft_predict as _reference_predict,
)

__all__ = ["ISA", "decide", "dft_predict"]


def dft_predict(*args, **kwargs):
    """``dft_predict`` of the reference, with the same arguments and contract.

    Writes the predicted visibilities into ``vis_data`` in place by path S or
    B, or, when the call declines it, by the reference binding (which also
    raises the reference's exceptions).
    """
    path = _fast_predict(*args, **kwargs)
    report_path("dft", path)
    if path == DECLINED:
        _reference_predict(*args, **kwargs)
