"""
Fast ``dft_predict``, selected by ``kernels="dft=fast"``.

It computes the reference's exact direct sum (``direct_fourier_transform_cpp``)

    V_k = sum_q (M_q / n_q) exp(+2 pi i (u_k l_q + v_k m_q + w_k (n_q - 1)))

without approximating any term: by an exact algebraic refactoring at
``w == 0`` (path S, within rounding of the exact value but not bitwise equal
to the reference), or, with ``w``, by the reference's own arithmetic (path B's
engine R, bit for bit the reference) or by an exact algebraic refactoring
(path B's engine O, within rounding of the exact value). Each call takes one
path, chosen in C++ from its inputs alone (all of its model planes, rows and
w) before anything is written:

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
    model). Each model plane is computed by one of two engines, which the
    engine rule chooses from the plane alone (its referenced polarizations,
    ``l``, ``m`` and ``pol_map``; never from the samples, the threads or the
    instruction set), engine R for every plane of a ``w == 0`` call:

    * engine R, the reference's own operations in its order, vectorised
      across samples, so that every value it writes on its planes is the
      reference's, bit for bit (signed zeros and subnormals included),
      whatever the threads and the instruction set;
    * engine O, on dense mirror-symmetric planes (the rule's choice where it
      needs at most half of engine R's operations and no more memory), the
      exact sum over the orbits of the mirror symmetries of the image axes
      (up to 8 pixels per record, the phases ``u l`` and ``v m`` exact before
      one rounding, as in S, and the reference's own ``w (n - 1)``): exact
      algebra, within an oracle bound of the exact value as S is (not bitwise
      the reference), its bits as invariant as engine R's.

    The test entry ``_dft_fast_ext.plane_engines`` exposes the rule's choice
    per plane, and ``decide`` names each plane's engine (below). A sample's
    bits depend only on its ``u``, ``v`` and ``w``, its model plane, ``l``,
    ``m`` and ``pol_map``: not on the threads or the instruction set, nor on
    how the rows and channels are split into calls that take B (a part whose
    used rows all have ``w == 0`` can take S, or engine R by D-B2). It writes
    the samples that the reference writes and no other. Its scaled ``|u|``,
    ``|v|`` and ``|w|`` must be below 2^51 turns, as for S.
``"declined"``
    Anything else, including every call the reference binding would convert
    or reject and a call that cannot allocate its buffers or start its
    threads: the reference binding runs with the same arguments, so the
    result is the reference's, bit for bit, and so is any exception.
    A call declines, too, when one of its samples has ``|u| + |v| + |w|`` of
    2^50 turns or more (the reference's ``large_phases``): the reference
    reduces the phases of such a sample exactly from 2^51 turns on (main
    #480), which neither path does.

Misaligned inputs (such as Dask's deserialised arrays) are read through
aligned copies, and a misaligned ``vis_data`` is written in place. The path
is reported to the kernel switch, so that each trace line
names it. ``ISA`` is the instruction set of paths S and B that ``dft_predict``
runs (``isa="best"``): ``"avx2"`` when the CPU has it, or ``"generic"``.

``bind("dft_predict", *, isa="best", _core="auto", _engine="auto")`` returns
the entry with these options (``dft_predict`` itself for the defaults):

* ``isa``: the routines of paths S and B, ``"best"`` (those that ``ISA``
  names) or ``"generic"`` (the baseline routines); both give the same bits.
* ``_core`` and ``_engine`` are test and benchmark options only (D-D1).
  ``_core`` is engine O's ``e(w (n - 1))``: ``"auto"`` (the core of the
  reference's ``cos_sin_of_turns``, without its reductions, in a tile where
  ``|w (n - 1)| <= 1/8``) or ``"full"`` (the full function everywhere), which
  give the same bits. ``_engine``: ``"auto"`` (the engine rule, above),
  ``"R"``, which forces engine R on every plane of path B (the reference's
  bits), or ``"O"``, which forces engine O on every plane of path B (D-B2's
  calls included; calls of path S stay S), without the engine rule's
  guarantee that its packed plane takes no more memory than engine R's (M_O
  <= M_R).

A call of ``dft_predict`` with a keyword ``isa``, ``_core``, ``_engine`` or
``_decision`` is declined, and the reference raises its ``TypeError`` (it
has no such parameter): the options are ``bind``'s, and ``_decision`` is
the extension's (below).

``decide(*args, isa="best", _core="auto", _engine="auto", _keep=False,
**kwargs)`` takes ``dft_predict``'s arguments and the extension's options and
returns its decision, ``(path, engines)``, without writing anything (and
without the GIL); it reports nothing to the switch. A bad value of an option
raises ``ValueError`` if it is a string and ``TypeError`` (pybind11's
conversion) if it is not, before anything else (``bind`` checks the type
itself: ``ValueError`` for both):

* ``path`` is the path that the extension's ``dft_predict`` takes for the
  same arguments (``"S"``, ``"B"`` or ``"declined"``): its acceptance and
  then its decision, the same C++ function, without packing a plane (for
  path B it runs engine O's counting pass of each plane, which the engine
  rule needs). A call that cannot allocate its buffers or start its threads
  declines there, which ``decide`` cannot foresee.
* ``engines`` names, per model plane ``(a_time, a_chan)`` at index
  ``a_time * m_chan + a_chan``, what computes its samples: ``"S"`` (path S),
  ``"R"`` (path B's engine R, the reference's bits), ``"O"`` (path B's engine
  O, within an oracle bound; never the reference's bits), or ``None`` for a
  plane without samples (no used row of its time or no channel of its
  channel); ``()`` when the call declines. With the default ``_engine``,
  these are the engine rule's.
* With ``_keep=True`` it returns ``(path, engines, decision)``: ``decision``
  (a ``_dft_fast_ext._Decision``, ``None`` where the call declines) keeps
  path B's engines and engine O's counting passes for the extension's
  ``dft_predict(*args, ..., _decision=decision, **kwargs)`` of the same
  arguments and options, which then takes them instead of choosing and
  counting again (a router's ``decide``, then ``dft_predict``: the same
  bits, without a second counting pass). ``dft_predict`` raises
  ``ValueError``, before anything is written, for a decision kept for other
  arguments (another path, ``w``, ``_engine``, model dtype or shape, ``l``,
  ``m``, ``pol_map``, planes with samples or kept pixels of a plane), and
  ``TypeError`` for an object that is not one; a model whose values changed
  since without changing those can fail engine O's check of its packing
  (``RuntimeError``).

Since a sample's bits do not depend on how the rows and channels are split
into calls that take the same path, a share of a call (some of its rows or
channels) writes the call's bits for its samples when ``decide`` gives it
the call's path and engines (a plane's engine depends on the plane alone, so
a share of path B with w != 0 has the call's engines); a share can take
another path (one whose used rows all have ``w == 0`` can take S, or path B
with engine R by D-B2).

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

import functools

from astroviper._kernels._switch import report_path
from astroviper._kernels.fast import check_isa
from astroviper._kernels.fast.dft._dft_fast_ext import DECLINED, ISA, decide
from astroviper._kernels.fast.dft._dft_fast_ext import _analyse as _analyse
from astroviper._kernels.fast.dft._dft_fast_ext import _pack as _pack
from astroviper._kernels.fast.dft._dft_fast_ext import dft_predict as _fast_predict
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform_cpp._direct_fourier_transform_ext import (
    dft_predict as _reference_predict,
)

__all__ = ["ISA", "bind", "decide", "dft_predict"]

#: The values of bind's options, the default first.
_ISAS = ("best", "generic")
_CORES = ("auto", "full")
_ENGINES = ("auto", "R", "O")
#: The extension's option keywords, which the reference does not have.
_OPTIONS = frozenset({"isa", "_core", "_engine", "_decision"})


def dft_predict(*args, **kwargs):
    """``dft_predict`` of the reference, with the same arguments and contract.

    Writes the predicted visibilities into ``vis_data`` in place by path S or
    B, or, when the call declines it, by the reference binding (which also
    raises the reference's exceptions).
    """
    _predict(_ISAS[0], _CORES[0], _ENGINES[0], args, kwargs)


def bind(entry, *, isa="best", _core="auto", _engine="auto"):
    """Entry ``entry`` of this module (``"dft_predict"``) with the routines
    of paths S and B that ``isa`` names, and engine O's test and benchmark
    options ``_core`` and ``_engine`` (D-D1).

    Parameters
    ----------
    entry : str
        ``"dft_predict"``.
    isa : str
        ``"best"`` (the default: the routines that ``ISA`` names) or
        ``"generic"`` (the baseline routines). Both give the same bits.
    _core : str
        ``"auto"`` (the default: engine O's ``e(w (n - 1))`` by the core of
        ``cos_sin_of_turns`` in a tile where ``|w (n - 1)| <= 1/8``) or
        ``"full"`` (the full function everywhere). Both give the same bits.
    _engine : str
        ``"auto"`` (the default: the engine rule, per plane of path B),
        ``"R"`` or ``"O"`` (that engine on every plane of path B; ``"O"``
        without the rule's guarantee M_O <= M_R). Calls of path S stay S.

    Returns
    -------
    callable
        The entry, with the reference's arguments and contract:
        ``dft_predict`` itself for the defaults, else a function that wraps
        it with these options.

    Raises
    ------
    ValueError
        For another entry or another value of an option, naming it.
    """
    if entry != "dft_predict":
        raise ValueError(f"{entry!r} is not an entry of {__name__}: dft_predict")
    options = (_check_isa(isa), _check_core(_core), _check_engine(_engine))
    if options == (_ISAS[0], _CORES[0], _ENGINES[0]):
        return dft_predict

    @functools.wraps(dft_predict)
    def bound(*args, **kwargs):
        _predict(*options, args, kwargs)

    return bound


# params: astroviper._kernels.fast.check_isa at the merge
def _check_isa(isa):
    """``isa`` if it is a value of the ``isa`` option, else ``ValueError``."""
    if type(isa) is not str or isa not in _ISAS:
        raise ValueError(
            f"isa={isa!r}: expected 'best' (the best instruction set of the CPU) "
            "or 'generic' (the baseline routines)"
        )
    return isa


def _check_core(core):
    """``core`` if it is a value of the ``_core`` option, else ``ValueError``."""
    if type(core) is not str or core not in _CORES:
        raise ValueError(
            f"_core={core!r}: expected 'auto' (the core where |w (n - 1)| <= 1/8 "
            "in a tile) or 'full' (the full function everywhere)"
        )
    return core


def _check_engine(engine):
    """``engine`` if it is a value of the ``_engine`` option, else ``ValueError``."""
    if type(engine) is not str or engine not in _ENGINES:
        raise ValueError(
            f"_engine={engine!r}: expected 'auto' (the engine rule), 'R' (engine R "
            "on every plane of path B) or 'O' (engine O on every plane of path B)"
        )
    return engine


def _predict(isa, core, engine, args, kwargs):
    # A keyword named isa, _core, _engine or _decision is not one of the
    # reference's: the call is declined, and the reference refuses it (PP
    # section 2.4, rule 3).
    if _OPTIONS.intersection(kwargs):
        path = DECLINED
    else:
        path = _fast_predict(*args, isa=isa, _core=core, _engine=engine, **kwargs)
    report_path("dft", path)
    if path == DECLINED:
        _reference_predict(*args, **kwargs)
