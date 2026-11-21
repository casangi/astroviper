"""
Fast DFT imager: ``dft_image`` and ``dft_image_uv_sampling``.

They compute what the reference imager computes
(``direct_fourier_transform_cpp``): for every plane and polarization,

    I[p] += n sum_k value_k[p] exp(-2 pi i (u_k l + v_k m + w_k (n - 1)))

with the exact w term, and the sum of the weights into the normalization.
Each call takes one path, chosen in C++ from its inputs alone before anything
is written, and reported to the kernel switch (``report_path``), with the
field ``small_angle``:

``"I"``
    Engine IR: the reference's own arithmetic, vectorised across pixels,
    with its tiles, its choice of the w evaluation per sample and tile, its
    sums in sample order and its write, except for the one place where the
    reference truncates a series: on its small-angle tiles it evaluates
    exp(2 pi i w (n - 1)) by a Taylor polynomial, which engine IR replaces by
    the function it truncates, the reference's ``cos_sin_of_turns`` of
    fl(w (n - 1)) (small-angle mode ``SMALL_ANGLE = "P"``). So:

    * the normalization is the reference's, bit for bit;
    * every image element that no small-angle term reaches is the
      reference's, bit for bit: the whole image of every call without a
      kept sample with w != 0 (w = 0 calls, as the memo images), and every
      full-phase term, whatever the dtype, the prior value, the threads or
      the instruction set;
    * every element is that of the reference's arithmetic with the
      polynomial replaced (``tests/unit/kernels/dft_image_twin.py``,
      ``ir_twin(small_angle="P")``), bit for bit, within the reference's own
      error of the exact sum.

    An element's bits do not depend on the threads, the instruction set or
    the rows a call writes (``_image_part``); as in the reference, splitting
    the samples (rows, channels, Dask chunks) changes the sums.
``"declined"``
    Nothing is written, and the reference binding runs with the same
    arguments: its result, bit for bit, and its exceptions. A call is
    declined when the reference binding would convert an argument or raise;
    when the image or the normalization shares memory with the other or with
    an input; with no pixel (n_l n_m = 0: for n_m = 0 the reference dies of
    SIGFPE, as without this module); when a kept sample has
    (|u| + |v|) + |w| >= 2**50 wavelengths (NaN included: every phase the
    reference reduces then stays below 2**51 turns, where its cos_sin_of_turns
    is exact); when a kept weighted value is not finite or a plane and
    polarization sums more than 2**1000 of |re| + |im|; and when a buffer
    cannot be allocated or a thread started.

Misaligned inputs (Dask's deserialised arrays) are read through aligned
copies; the image and the normalization are written in place at any
alignment. ``ISA`` is the instruction set that ``isa="best"`` selects here
(``"avx2"`` when the CPU has it, else ``"generic"``); ``bind(entry,
isa="generic")`` runs the baseline routines, with the same bits.
"""

import functools

from astroviper._kernels._switch import report_path
from astroviper._kernels.fast.dft_image import _dft_image_fast_ext as _ext
from astroviper._kernels.fast.dft_image._dft_image_fast_ext import (
    DECLINED,
    ISA,
    SMALL_ANGLE,
)
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform_cpp import (
    _direct_fourier_transform_ext as _reference,
)

__all__ = [
    "DECLINED",
    "ISA",
    "RATES",
    "SMALL_ANGLE",
    "bind",
    "decide",
    "dft_image",
    "dft_image_uv_sampling",
]

#: The entries of this module, the reference's names.
ENTRIES = ("dft_image", "dft_image_uv_sampling")
#: The values of the ``isa`` option.
ISAS = ("best", "generic")
#: The values of the private ``engine`` option: the routing rule, or engine IR.
ENGINES = ("auto", "I")
#: Measured rates per path, terms (kept samples x pixels) per second and core
#: on the benchmark machine, from the lane's G9 benchmarks; None until then.
RATES = {"I": None}


def dft_image(*args, **kwargs):
    """``dft_image`` of the reference, with the same arguments and contract.

    Adds to ``image`` and ``normalization`` in place by engine IR or, when
    the call declines it, by the reference binding (which also raises the
    reference's exceptions).
    """
    _run("dft_image", "best", args, kwargs)


def dft_image_uv_sampling(*args, **kwargs):
    """``dft_image_uv_sampling`` of the reference, with the same arguments
    and contract (see :func:`dft_image`)."""
    _run("dft_image_uv_sampling", "best", args, kwargs)


def bind(entry, *, isa="best"):
    """Entry ``entry`` of this module with the routines that ``isa`` names.

    Parameters
    ----------
    entry : str
        ``"dft_image"`` or ``"dft_image_uv_sampling"``.
    isa : str
        ``"best"`` (the default: the module's entry itself, with the routines
        ``ISA`` names) or ``"generic"`` (the baseline routines). Both give the
        same bits.

    Returns
    -------
    callable
        The entry, with the reference's arguments and contract.

    Raises
    ------
    ValueError
        For another entry or another ``isa``.
    """
    _check_entry(entry)
    function = dft_image if entry == "dft_image" else dft_image_uv_sampling
    if _check_isa(isa) == "best":
        return function

    @functools.wraps(function)
    def bound(*args, **kwargs):
        _run(entry, isa, args, kwargs)

    return bound


def decide(entry, *args, engine="auto", **kwargs):
    """``(path, info)``: the path that ``entry`` takes for the call (the same
    C++ decision), without writing anything; only a failure to allocate or to
    start the threads of the call itself can make the entry decline where
    this does not.

    ``info`` holds ``"engine"`` (the engine of a call that is taken),
    ``"F"`` (the grid's fold factor, n_l n_m over the product of the row and
    column classes, mirror pairs counting once), ``"samples"`` (the kept
    samples of the whole call, those the reference images: a finite uvw row
    and at least one valid polarization; the GPU imager's terms are this
    times n_l n_m), ``"planes_with_samples"``,
    ``"small_angle_tiles"`` (the (plane, reference tile) pairs that a term on
    the reference's small-angle branch reaches: where small-angle mode P can
    differ from the reference; 0 means the call is the reference's bytes),
    each ``None`` for a declined call, and ``"reason"``, why the call is
    declined (``None``, ``"args"``, ``"overlap"``, ``"empty"``, ``"range"``,
    ``"values"`` or ``"resources"``; those of
    ``tests/unit/kernels/dft_image_cases.py``'s ``decline_reason`` but the
    last). ``engine="I"`` (engine IR) is the GPU imager's choice for its CPU
    routes; in this stage both values give engine IR.
    """
    _check_entry(entry)
    return _ext.decide(entry, args, kwargs, _check_engine(engine))


def _check_entry(entry):
    if entry not in ENTRIES:
        raise ValueError(
            f"{entry!r} is not an entry of {__name__}: {', '.join(ENTRIES)}"
        )


def _check_isa(isa):
    # params: astroviper._kernels.fast.check_isa at the merge
    if type(isa) is not str or isa not in ISAS:
        raise ValueError(
            f"isa={isa!r}: expected 'best' (the best instruction set of the CPU) "
            "or 'generic' (the baseline routines)"
        )
    return isa


def _check_engine(engine):
    if type(engine) is not str or engine not in ENGINES:
        raise ValueError(
            f"engine={engine!r}: expected 'auto' (the routing rule) or 'I' (engine IR)"
        )
    return engine


def _run(entry, isa, args, kwargs):
    # A keyword named isa is not one of the reference's, which refuses it
    # (as it refuses the private options, which the extension declines).
    if "isa" in kwargs:
        path = DECLINED
    else:
        path = getattr(_ext, entry)(*args, isa=isa, **kwargs)
    report_path("dft_image", path, small_angle=SMALL_ANGLE)
    if path == DECLINED:
        getattr(_reference, entry)(*args, **kwargs)


def _pack(entry, *args, write_normalization=True, **kwargs):
    """The kept samples of a call that ``decide`` takes, as the reference's
    ``collect_samples`` stores them, bit for bit: ``(plane_start, u, v, w,
    values)``, NumPy arrays (``plane_start``: the n_planes + 1 starts of each
    plane's samples; ``u``, ``v``, ``w`` in wavelengths; ``values`` of shape
    (samples, n_pol, 2), the weighted (re, im), or (samples, n_pol, 1), the
    weight, for the uv sampling; +0 for a polarization that is not valid),
    the normalization added to as the reference adds it if
    ``write_normalization``. ``None`` for a declined call, which writes
    nothing. For the GPU imager."""
    _check_entry(entry)
    return _ext.pack(entry, args, kwargs, bool(write_normalization))


def _image_part(
    entry,
    *args,
    rows,
    write_normalization=False,
    engine="auto",
    isa="best",
    **kwargs,
):
    """The path of the call, writing only image rows ``rows = (r0, r1)``
    (``r0`` a multiple of 4, ``r1 <= n_l``) and the normalization if
    ``write_normalization``: each element with the bits it has in the whole
    call, which is ``rows=(0, n_l), write_normalization=True``. Not reported
    to the switch. For the GPU imager: its CPU routes run
    ``rows=(0, n_l), write_normalization=True, engine="I"``, its share of a
    call ``rows=(r_s, n_l), write_normalization=False, engine="I"``."""
    _check_entry(entry)
    r0, r1 = (int(r) for r in rows)
    return _ext.image_part(
        entry,
        args,
        kwargs,
        r0,
        r1,
        bool(write_normalization),
        _check_engine(engine),
        _check_isa(isa),
    )


def _cos_sin_turns(turns, isa="best"):
    """``(cos, sin)`` of 2 pi ``turns`` by engine IR's vector
    ``cos_sin_of_turns`` (tests only)."""
    return _ext.cos_sin_turns(turns, isa=_check_isa(isa))
