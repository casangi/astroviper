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
    sums in sample order (shared by polarizations with bitwise equal values,
    and kept at +0 for one whose values are all zero) and its write, except
    for the one place where the reference truncates a series: on its
    small-angle tiles it evaluates exp(2 pi i w (n - 1)) by a Taylor
    polynomial, which engine IR replaces by the function it truncates, the
    reference's ``cos_sin_of_turns`` of fl(w (n - 1)) (small-angle mode
    ``SMALL_ANGLE = "P"``). So:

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
``"X"``
    Engine XA, where the image grid folds: the entries of l (and of m) pair
    into classes of bitwise opposite values (xradio's grids, and every
    centred grid), and a call takes engine XA when the fold factor
    F = n_l n_m / (row classes x column classes) is at least 3 (a centred
    square grid: F ~ 3.9) and the call has at least
    ``XA_MIN_SAMPLES[entry]`` kept samples per plane with a kept sample (128
    for ``dft_image``, 256 for ``dft_image_uv_sampling``: below them engine
    IR, which has no fixed work over the classes, is the faster), else
    engine IR; neither depends on the threads or the instruction set, and
    there is no option. Per plane,
    its w = 0 samples are one real GEMM over the classes' representatives
    (its Z part), and its w != 0 samples share, per sample, the w term
    cos_sin_of_turns(fl(w (n - 1))) of the four mirror pixels of a class
    pair (its N part: no expansion of the w term), with the phases u l and
    v m exact before one rounding (the fast DFT's ``reduced_turns``), the
    reference's ``cos_sin_of_turns`` of them, every sum in blocks of 256 (Z)
    or 128 (N) samples (each a sequential sum from +0, the block sums added
    in order), the slots S = C_Z + C_N combined into the four mirror pixels
    of a class pair, and engine IR's write. So:

    * the normalization is the reference's, bit for bit;
    * every element is that of ``tests/unit/kernels/dft_image_twin.py``'s
      ``xa_twin`` (this frozen order), bit for bit, not the reference's
      (complex128 images differ from it at the level of rounding; an exact
      zero sum can be written as -0.0 where the reference writes +0.0);
    * every element is within n (L_X + c_X + 2 pi (6 + kappa) T_w + kappa)
      eps A_p of the exact sum, plus the output's rounding
      (``tests/unit/kernels/oracles_image.py``'s ``xa_bound``, (1_X):
      L_X = 256 + ceil(K_Z / 256) + g (128 + ceil(K_N / 128)) + 6 for a
      plane of K_Z kept samples with w = 0 and K_N with w != 0, where
      g = min(1 + 2 pi T_w, sqrt(2)) is the growth of the w != 0 samples'
      rotated values, c_X its constant, T_w the largest |w (n - 1)| in
      turns over the plane's samples at the pixel, kappa = r^2 / (1 - r^2)
      at the pixel, A_p the sum of |re| + |im| of the plane's values of
      polarization p, eps = 2**-53), within the reference's own error.

    An element's bits do not depend on the threads, the instruction set, the
    units of classes, the evaluation of the w term by the core or the full
    function, or the rows a call writes (``_image_part``).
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

# The extension by its module path: when it is not built, the import raises
# ModuleNotFoundError naming it (``from <package> import <module>`` would
# raise a plain ImportError, which ``pytest.importorskip`` does not skip).
import astroviper._kernels.fast.dft_image._dft_image_fast_ext as _ext
from astroviper._kernels._switch import report_path
from astroviper._kernels.fast.dft_image._dft_image_fast_ext import (
    DECLINED,
    ISA,
    SMALL_ANGLE,
    XA_MIN_SAMPLES,
)
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform_cpp import (
    _direct_fourier_transform_ext as _reference,
)

__all__ = [
    "DECLINED",
    "ISA",
    "RATES",
    "SMALL_ANGLE",
    "XA_MIN_SAMPLES",
    "bind",
    "decide",
    "dft_image",
    "dft_image_uv_sampling",
]

#: The entries of this module, the reference's names.
ENTRIES = ("dft_image", "dft_image_uv_sampling")
#: The values of the ``isa`` option.
ISAS = ("best", "generic")
#: The values of the private ``engine`` option of ``decide`` and
#: ``_image_part``: the routing rule, or engine IR.
ENGINES = ("auto", "I")
#: The values of ``_image``'s ``engine`` (tests only): also engine XA.
IMAGE_ENGINES = ("auto", "I", "X")
#: The values of ``_image``'s ``core`` option.
CORES = ("auto", "full")
#: The values of ``_image``'s ``tables`` option (engine XA's Z part tables).
TABLES = ("auto", "unit", "shared")
#: Engine IR's measured rates, terms (kept samples x pixels) per second and
#: thread, by the reference's w evaluation of the terms: (path 0: w = 0,
#: path 1: the small-angle tiles, path 2: the full phase), for each entry
#: (``{"I": {entry: (path 0, path 1, path 2)}}``, the GPU imager's routing
#: layout). Measured (M) at one thread, isa "best" (AVX2), on the lane's
#: benchmark machine (AMD Ryzen 9 5900X), L9 S1.5's G9 benchmarks in
#: eval/phase4/impl/l9/: paths 0 and 1 from B1 (memo A2, 451,500 rows, 160^2;
#: complex64 image and float32 PSF, w zeroed and true w, 100 % of the terms
#: on the path: g9_b1_s1_5_1.json), path 2 from B2 (memo A3 at 100x its
#: cell, true w, 92.8 % of the terms on the full phase; complex64 image and
#: float64 uv sampling: g9_b2_s1_5_1.json). Routing only: no bit depends on it.
#: These are one thread's rates: per thread, the rate falls as the threads
#: grow (M, memo A2, the rate per thread at T threads over the rate at T = 1,
#: the L9 S1 review's B1, eval/phase4/impl/l9/r1/g9_b1_r1_1.json; 12 cores, 24
#: hardware threads): complex64 w zeroed 0.88, 0.65, 0.33 at T = 6, 12, 24;
#: true w 0.89, 0.67, 0.33; the float32 PSF 0.71, 0.52, 0.26. So T times these
#: rates overstates T threads by up to x1.9 (the PSF at T = 12) within the
#: cores, and T = 24 runs no faster than T = 12.
#: Engine XA's (``{"X": {entry: (Z part, N part)}}``): terms per second and
#: thread of its w = 0 samples (the real GEMM) and of its w != 0 samples (the
#: slots), measured (M) at one thread, isa "best" (AVX2), on the same machine:
#: L9 S2.3's probe on memo A2 (451,500 rows, 160^2, F = 3.90; complex64
#: image and float32 PSF, w zeroed and true w, every term of a call in one
#: part), eval/phase4/impl/l9b/probe_s2_3_3.json; S2.4's G9 measures them
#: again. Per thread at T = 6 the complex64 w-zeroed rate is 0.82 of T = 1's
#: (M, the same probe). Routing only (the GPU imager reads ``RATES["I"]``):
#: no bit depends on them.
RATES = {
    "I": {
        "dft_image": (1.21e9, 4.93e8, 3.93e8),
        "dft_image_uv_sampling": (5.96e9, 6.76e8, 5.00e8),
    },
    "X": {
        "dft_image": (3.29e9, 1.18e9),
        "dft_image_uv_sampling": (1.43e10, 2.54e9),
    },
}


def dft_image(*args, **kwargs):
    """``dft_image`` of the reference, with the same arguments and contract.

    Adds to ``image`` and ``normalization`` in place by engine XA or engine
    IR (the routing rule) or, when the call declines it, by the reference
    binding (which also raises the reference's exceptions).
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
    last). The path of a call that is taken is ``"X"`` (engine XA) where F is
    at least 3 and ``"samples"`` is at least ``XA_MIN_SAMPLES[entry]`` times
    ``"planes_with_samples"``, else ``"I"``, whatever its w; ``engine="I"``
    (engine IR whatever the grid) is the GPU imager's choice for its CPU
    routes.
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


def _check_engine(engine, engines=ENGINES):
    if type(engine) is not str or engine not in engines:
        if engines == IMAGE_ENGINES:
            expected = "'auto' (the routing rule), 'I' (engine IR) or 'X' (engine XA)"
        else:
            expected = "'auto' (the routing rule) or 'I' (engine IR)"
        raise ValueError(f"engine={engine!r}: expected {expected}")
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
    call, which is ``rows=(0, n_l), write_normalization=True`` (engine IR
    with the whole call's reference tiles, engine XA with the whole grid's
    classes, computing those with a member among the rows). Not reported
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


def _image(
    entry,
    *args,
    engine="auto",
    band_rows=0,
    block=0,
    share_chains=True,
    c_tile=0,
    core="auto",
    isa="best",
    tables="auto",
    units=0,
    **kwargs,
):
    """The path of the whole call, as ``bind(entry, isa=isa)`` runs it (not
    reported to the switch), with the engine's work cut by the options, none
    of which changes a bit (tests only). 0 and ``"auto"`` are the production
    rule.

    Engine IR's unit is (plane, band of rows, range of pixel vectors), a
    pixel vector being 4 consecutive columns of one row inside one reference
    column tile (the reference's tiles of 4 rows by ceil(n_m / ceil(n_m /
    64)) columns, whose max |n - 1| selects the w evaluation of each sample,
    are always the whole call's); a unit takes its plane's samples in blocks
    and writes its pixels after the last one.

    band_rows : int
        Rows per band, a multiple of 4 from 4 to 64 (bands start on a
        reference tile's first row); 0: the rows in ceil(n_l / 32) equal
        bands, rounded up to a multiple of 4 rows within 4 .. 32, whatever
        the threads.
    block : int
        Samples per block, 1 .. 64; 0: 64.
    share_chains : bool
        Whether the polarizations of a plane share chains of sums: none for
        a polarization stored as +-0 on every sample (it is still written,
        its sums being +0), one for polarizations whose stored values are
        bitwise equal on every sample; ``False``: a chain per polarization.
    c_tile : int
        1 .. 64. For engine IR, the width of its column ranges in vectors of
        4 columns, the ranges also cut at every reference column tile's
        boundary (so ``c_tile=6`` cuts a 64-column grid, one reference tile
        of 16 vectors, into ranges of 6, 6 and 4 vectors); 0: ranges of whole
        reference column tiles of at most min(256, 4096 / band rows) padded
        columns (at least one tile) when they give the planes with samples
        at least 2 units per worker, else every reference column tile in two
        ranges. For engine XA, its C tile: a unit's band of row classes and
        tile of column classes have ``c_tile`` classes each (the last the
        rest); 0: bands of at most 64 row classes (at most 1024 GEMM rows of
        (class, polarization, part)) and tiles of at most 64 column classes,
        narrowed, the larger first, until the planes with samples have at
        least 2 units per worker (where the tables are shared: a plane, the
        bands first, ``units`` per worker); a band is narrowed only while the
        largest band of the next split keeps at least 2 classes, a tile while
        the largest tile keeps at least 3, the classes cut as evenly as
        integers allow (so a band can hold a single class, a tile two).
    core : str
        How the engines evaluate the w term where the reduction-free core
        of ``cos_sin_of_turns`` is the full function bit for bit (|t| <= 1/8
        turn): ``"auto"``, the core, engine IR's on the reference's
        small-angle tiles (there |w (n - 1)| < 1/8 turn) and engine XA's for
        a sample whose quad of column classes all have |w (n - 1)| <= 1/8;
        or ``"full"``, the full function everywhere.
    engine : str
        ``"auto"`` (the routing rule), ``"I"`` (engine IR) or ``"X"`` (engine
        XA whatever the grid's fold).
    isa
        As ``_image_part``'s.
    tables : str
        How engine XA's units get the phasor tables of their w = 0 samples:
        ``"unit"``, each its own, per block of 256 samples; ``"shared"``,
        once per (plane, block) for every class, in a first parallel loop
        whose tables the units' GEMMs read in a second, one block a round
        (the units' C tiles kept between the rounds; the planes in turn, each
        with units of its own, bands narrowed first); ``"auto"``, shared
        where the units were narrowed for the workers and the C tiles of a
        plane's units and a block's tables fit 1 MiB per worker, in rounds of
        as many blocks as 1 MiB per worker holds, else each its own.
    units : int
        1 .. 64: where engine XA's tables are shared, its bands are narrowed
        (while the largest band of the next split keeps at least 2 classes)
        until a plane has at least ``units`` units per worker, so that the
        parallel loops, which hand the units to whichever worker is free,
        balance workers of unequal speed; 0: the production rule, 4.

    Raises ValueError naming the option for a value outside its range.
    """
    _check_entry(entry)
    return _ext.image(
        entry,
        args,
        kwargs,
        _check_engine(engine, IMAGE_ENGINES),
        _check_count("band_rows", band_rows, _BAND_ROWS),
        _check_count("block", block, _BLOCK),
        _check_flag("share_chains", share_chains),
        _check_count("c_tile", c_tile, _C_TILE),
        _check_core(core),
        _check_isa(isa),
        tables=_check_tables(tables),
        units=_check_count("units", units, _UNITS),
    )


#: The knobs' values (0 = the production rule) and what ``_image`` says of them.
_BAND_ROWS = (
    {0, *range(4, 65, 4)},
    "expected 0 (the production rule) or a multiple of 4 from 4 to 64",
)
_BLOCK = (
    set(range(65)),
    "expected 0 (the production block, 64 samples) or a sample count from 1 to 64",
)
_C_TILE = (
    set(range(65)),
    "expected 0 (the production rule) or a column range of 1 to 64 vectors of 4 columns",
)
_UNITS = (
    set(range(65)),
    "expected 0 (the production rule) or 1 to 64 units per worker",
)


def _check_count(name, value, rule):
    values, expected = rule
    if not isinstance(value, int) or isinstance(value, bool) or value not in values:
        raise ValueError(f"{name}={value!r}: {expected}")
    return int(value)


def _check_flag(name, value):
    if not isinstance(value, bool):
        raise ValueError(f"{name}={value!r}: expected True or False")
    return value


def _check_core(core):
    if type(core) is not str or core not in CORES:
        raise ValueError(
            f"core={core!r}: expected 'auto' (the reduction-free core on the "
            "small-angle tiles) or 'full' (the full cos_sin_of_turns)"
        )
    return core


def _check_tables(tables):
    if type(tables) is not str or tables not in TABLES:
        raise ValueError(
            f"tables={tables!r}: expected 'auto' (the production rule), 'unit' "
            "(each unit its own tables) or 'shared' (once per plane and block)"
        )
    return tables


def _cos_sin_turns(turns, isa="best"):
    """``(cos, sin)`` of 2 pi ``turns`` by engine IR's vector
    ``cos_sin_of_turns`` (tests only)."""
    return _ext.cos_sin_turns(turns, isa=_check_isa(isa))


def _core(turns, isa="best"):
    """``(cos, sin)`` of 2 pi ``turns`` by the reduction-free core of engine
    IR's vector ``cos_sin_of_turns``: x = fl(2 pi t), then its Cephes trees,
    without the reductions to the nearest turn and quarter turn; for every
    |t| < 1/8 this is the full function's value bit for bit (tests only;
    engine IR evaluates it on the reference's small-angle tiles, where
    |fl(w (n - 1))| < 1/8)."""
    return _ext.core(turns, isa=_check_isa(isa))
