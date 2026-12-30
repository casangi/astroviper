"""Gridder cases, the decline corpus and a NumPy geometry oracle.

One module for the tests of every implementation of the ``grid`` kernel
(``grid=ref1``, ``grid=fast``, ``grid=gpu``), so that they use the same calls
and the same corpus, tied together by one rule (INTEGRATION.md P3 and its
"Shared helpers, decided"):

* :func:`random_case` and :func:`edge_case` build calls of the three entries
  (:class:`Case`, :meth:`Case.call`) from the parameters of both designs'
  corpora: grid-fast's edge suite (section 9) and grid-gpu's random corpus and
  edge cases (section 10).
* :func:`geometry` is the NumPy geometry oracle: for each sample, in the
  reference's order (time, baseline, channel), its uv position, the centre
  cell, whether the reference places it (its NaN and bounds tests), the
  offsets, the kernel values along u and v and the table indices they read,
  with the reference's own IEEE operations in its order
  (``anti_alias_grid.cpp:69-154``, ``kernel_lookup.hpp:40-65``). :func:`live`
  gives the (sample, polarization) pairs that an entry adds or writes, and
  :func:`numpy_gridder` runs a call as the reference does at one thread, in
  NumPy, from them: the check of the oracle against the reference itself.
* :func:`classify` says what the reference binding does with a call *as
  given* (:data:`LABELS`): it raises before writing, casts a scalar,
  ``n_uv`` or ``delta_lm`` with its own caster,
  runs it as undefined behaviour (an access out of bounds, an atomic on
  misaligned memory, an ``int`` overflow), runs it with an argument that
  shares memory with one it writes, reads or writes a misaligned array
  through plain loads and stores, or runs it as given. :data:`CORPUS` holds
  the calls the implementations must decline or may take, each labelled;
  ``test_grid_cases`` checks every label against :func:`classify` and the
  reference.
* :func:`check_subset` applies the rule **gpu takes => fast takes => the
  reference runs it as given** (:data:`TAKEN_OK`) to the corpus or to any
  calls. "Takes" means the implementation runs the call with its own kernel:
  not declined, and for the GPU not routed to the CPU either.

The calls are small (grids of at most 512 x 512, at most 20,000 samples), and
no call of the corpus reaches memory it does not own: an access out of bounds
lands in a padded parent array (:attr:`Call.keep`), and a call that cannot be
made safe that way is marked ``run=False`` (never run on the reference).
"""

import dataclasses
import inspect
import math
import operator
from collections.abc import Callable

import numpy as np

#: The speed of light of the reference gridder (``anti_alias_grid.cpp:64``).
C = 299792458.0
INT_MAX = 2**31 - 1
INT_MIN = -(2**31)

ENTRIES = ("anti_alias_grid", "anti_alias_grid_uv_sampling", "anti_alias_degrid")
#: The entries that add to ``grid`` and ``normalization`` (atomically).
GRID_ENTRIES = ENTRIES[:2]

_COMMON = ("uvw", "frequency_coord", "frequency_map", "time_map", "pol_map")
_TAIL = ("cgk_1D", "n_uv", "delta_lm", "support", "oversampling")
_OPTIONAL = ("interpolation", "processing_function_threads")
#: The parameters of each entry, in the binding's order (``bindings.cpp``).
PARAMETERS = {
    "anti_alias_grid": (
        ("grid", "normalization", "vis_data", *_COMMON, "weight", *_TAIL, *_OPTIONAL)
    ),
    "anti_alias_grid_uv_sampling": (
        ("grid", "normalization", *_COMMON, "weight", *_TAIL, *_OPTIONAL)
    ),
    "anti_alias_degrid": ("grid", "vis_data", *_COMMON, *_TAIL, *_OPTIONAL),
}
#: The dtypes of the sample arrays that the gridders read in place, with any
#: strides.
_SAMPLE_TYPES = {
    "vis_data": (np.dtype(np.complex64), np.dtype(np.complex128)),
    "weight": (np.dtype(np.float32), np.dtype(np.float64)),
}
#: The binding's defaults.
DEFAULTS = {"interpolation": 0, "processing_function_threads": 1}
#: The arguments each entry writes.
WRITTEN = {
    "anti_alias_grid": ("grid", "normalization"),
    "anti_alias_grid_uv_sampling": ("grid", "normalization"),
    "anti_alias_degrid": ("vis_data",),
}
_FLOAT, _INT = np.dtype(np.float64), np.dtype(np.int64)
#: How the binding takes each argument: ``"array"`` (``py::array``, never
#: converted), ``"float64_array"`` (``py::array`` that must be native float64,
#: ``require_dtype<double>``: never converted, refused otherwise),
#: ``(dtype, False)`` (``array_t<T, c_style>`` declared ``.noconvert()``: a
#: C-contiguous array of the type, refused otherwise), ``(dtype, True)``
#: (``c_style | forcecast``: any cast) or ``"int"`` (its ``int`` caster).
_TYPES = {
    "grid": "array",
    "normalization": "float64_array",
    "uvw": (_FLOAT, False),
    "frequency_coord": (_FLOAT, False),
    "frequency_map": (_INT, False),
    "time_map": (_INT, False),
    "pol_map": (_INT, False),
    "weight": "array",
    "vis_data": "array",
    "cgk_1D": (_FLOAT, False),
    "n_uv": (_INT, True),
    "delta_lm": (_FLOAT, True),
    "support": "int",
    "oversampling": "int",
    "interpolation": "int",
    "processing_function_threads": "int",
}


# ---------------------------------------------------------------------- labels
#: The reference runs the call exactly as given.
RUNS = "runs"
#: A read-only array, or the degrid's ``vis_data``, is misaligned: the
#: reference reads (and writes) it through plain loads and stores, whose values
#: x86 defines; its oracle is the reference on aligned copies.
MISALIGNED = "misaligned"
#: The binding's own caster converts a scalar (by ``int()``) or ``n_uv`` or
#: ``delta_lm`` (forcecast): an implementation that calls the same caster
#: sees the reference's values.
CASTS = "casts"
#: The reference raises before it writes anything.
RAISES = "raises"
#: The reference runs the call as undefined behaviour (see :func:`undefined`).
UNDEFINED = "undefined"
#: A written array shares memory with another argument: the result depends on
#: the order of the reference's writes and reads.
ALIASED = "aliased"
LABELS = (RUNS, MISALIGNED, CASTS, RAISES, UNDEFINED, ALIASED)
#: The labels of the calls "the reference runs as given": an implementation
#: may take only these (and must give the reference's result).
TAKEN_OK = frozenset({RUNS, MISALIGNED, CASTS})


# ----------------------------------------------------------------------- calls
@dataclasses.dataclass
class Call:
    """A call of ``entry``: ``values`` by parameter name (absent ones are not
    passed), the first ``positional`` of them by position and the rest by
    keyword, plus ``extra_args`` and ``extra_kwargs``. ``keep`` names the
    padded parent arrays of views that the reference may write or read out of
    bounds, to compare with their bytes."""

    entry: str
    values: dict
    positional: int
    extra_args: tuple = ()
    extra_kwargs: dict = dataclasses.field(default_factory=dict)
    keep: dict = dataclasses.field(default_factory=dict)

    @property
    def args(self):
        names = [p for p in PARAMETERS[self.entry] if p in self.values]
        return tuple(self.values[p] for p in names[: self.positional]) + self.extra_args

    @property
    def kwargs(self):
        names = [p for p in PARAMETERS[self.entry] if p in self.values]
        return {p: self.values[p] for p in names[self.positional :]} | self.extra_kwargs

    def arrays(self):
        """Every array of the call and the parents it keeps, by name."""
        named = {k: v for k, v in self.values.items() if isinstance(v, np.ndarray)}
        return named | {f"parent of {k}": v for k, v in self.keep.items()}

    def run(self, function):
        """``function(*self.args, **self.kwargs)``."""
        return function(*self.args, **self.kwargs)


def outcome(function, call):
    """``(error, arrays)``: the type name and message of the exception that
    ``call.run(function)`` raised (or None), and a copy of every array of the
    call afterwards (:meth:`Call.arrays`)."""
    try:
        call.run(function)
        error = None
    except Exception as e:
        error = (type(e).__name__, str(e))
    return error, {k: v.copy() for k, v in call.arrays().items()}


def bits(array):
    """The array as unsigned integers of its element (or part) size."""
    array = np.ascontiguousarray(array)
    if array.dtype.kind == "c":
        array = array.view(array.real.dtype)
    return array.view(
        {8: np.uint64, 4: np.uint32, 2: np.uint16, 1: np.uint8}[array.dtype.itemsize]
    )


def same_bits(a, b, nan_payload=True):
    """Whether ``a`` and ``b`` have the same shape, dtype and bits; with
    ``nan_payload=False`` a NaN equals any NaN at the same element (part)
    (the NaN rule of grid-fast's contract)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if nan_payload or a.dtype.kind not in "fc":
        return bool(np.array_equal(bits(a), bits(b)))
    fa = np.ascontiguousarray(a).view(a.real.dtype) if a.dtype.kind == "c" else a
    fb = np.ascontiguousarray(b).view(b.real.dtype) if b.dtype.kind == "c" else b
    na, nb = np.isnan(fa), np.isnan(fb)
    return bool(np.array_equal(na, nb) and np.array_equal(bits(fa[~na]), bits(fb[~nb])))


# ----------------------------------------------------------------------- cases
@dataclasses.dataclass
class Case:
    """The arrays of one call of each entry: the grid entries add ``vis`` (or,
    for uv sampling, the weights) to ``grid`` and ``normalization``, and the
    degrid samples ``grid`` into ``model_vis``. :meth:`call` copies them."""

    name: str
    grid: np.ndarray  # complex128 (m_time, m_chan, m_pol, m_u, m_v): initial values
    normalization: np.ndarray  # (m_time, m_chan, m_pol): initial values
    vis: np.ndarray  # complex128 (n_time, n_baseline, n_chan, n_pol)
    model_vis: np.ndarray  # complex128: initial vis_data of the degrid
    uvw: np.ndarray
    frequency_coord: np.ndarray
    frequency_map: np.ndarray
    time_map: np.ndarray
    pol_map: np.ndarray
    weight: np.ndarray
    cgk_1D: np.ndarray
    delta_lm: np.ndarray
    support: int
    oversampling: int
    interpolation: int

    def call(self, entry, grid_dtype=np.complex128, vis_dtype=np.complex128, threads=1):
        """A :class:`Call` of ``entry`` on fresh copies: the arrays by position,
        the scalars by keyword (``threads=None``: the thread count absent)."""
        with np.errstate(over="ignore"):  # complex64 narrows the extreme cases to inf
            values = {"grid": self.grid.astype(grid_dtype)}
            if entry in GRID_ENTRIES:
                values["normalization"] = self.normalization.copy()
            if entry == "anti_alias_grid":
                values["vis_data"] = self.vis.astype(vis_dtype)
            if entry == "anti_alias_degrid":
                values["vis_data"] = self.model_vis.astype(vis_dtype)
        values |= {name: getattr(self, name).copy() for name in _COMMON}
        if entry in GRID_ENTRIES:
            values["weight"] = self.weight.copy()
        values |= {
            "cgk_1D": self.cgk_1D.copy(),
            "n_uv": np.array(self.grid.shape[3:], np.int64),
            "delta_lm": self.delta_lm.copy(),
            "support": self.support,
            "oversampling": self.oversampling,
            "interpolation": self.interpolation,
        }
        if threads is not None:
            values["processing_function_threads"] = threads
        positional = PARAMETERS[entry].index("delta_lm") + 1
        return Call(entry, values, positional)

    @property
    def samples(self):
        """``n_time * n_baseline * n_chan``."""
        n_time, n_baseline = self.uvw.shape[:2]
        return n_time * n_baseline * len(self.frequency_map)


def table_length(support, oversampling, interpolation):
    """The kernel table length that both gridder designs require (grid-fast
    section 5, rule 4; grid-gpu section 5.1): ``os * (S // 2 + 1)`` for the
    linear lookup, which clamps its indices below that, and for the nearest
    lookup (any ``interpolation != 1``) one more than its largest index,
    ``os * (S // 2) + (os + 1) // 2``, since an offset is at most half a cell
    and a rounding ulp. The nearest length is the shortest the reference reads
    only inside of at every uvw (an offset of exactly +0.5 reaches its last
    value)."""
    sc = support // 2
    if interpolation == 1:
        return oversampling * (sc + 1)
    return max(oversampling * (sc + 1), oversampling * sc + (oversampling + 1) // 2 + 1)


def kernel_table(support, oversampling, interpolation=1, length=None):
    """A production-shaped table: ``cos(x)**2`` falling to 0 over the half
    stencil, its last cell zero, ``length`` (default :func:`table_length`)
    values."""
    full = oversampling * (support // 2 + 1)
    n = table_length(support, oversampling, interpolation) if length is None else length
    table = np.cos(np.linspace(0.0, 1.5, max(full, 1))) ** 2
    table[-oversampling:] = 0.0
    return np.concatenate([table, np.zeros(max(n - full, 0))])[:n]


#: The kinds of :func:`random_case`: grid-fast's edge-suite kinds.
KINDS = (
    "base",
    "zero_weights",
    "nan_heavy",
    "inf",
    "mixed",
    "table_nan",
    "pol_noninjective",
)
#: The supports, oversamplings and interpolations of both designs' corpora.
SUPPORTS = (1, 2, 3, 5, 7, 8, 9, 13, 32)
OVERSAMPLINGS = (1, 3, 10, 100, 300, 10000)
INTERPOLATIONS = (0, 1, 2, -1)
#: The grid planes of both corpora: grid-fast's and grid-gpu's (64 x 64,
#: 129 x 130 and 512 x 512).
PLANES = ((32, 32), (48, 40), (64, 64), (129, 130), (64, 63), (512, 512))


def random_case(
    seed,
    kind="base",
    *,
    support=None,
    oversampling=None,
    interpolation=None,
    plane=None,
    rows=None,
    arange_pols=False,
):
    """A random case of grid-fast's edge suite and grid-gpu's random corpus.

    ``kind`` is one of :data:`KINDS`: zero, -0.0 and NaN weights and zero and
    NaN visibilities (``zero_weights``), NaN and infinite uvw too
    (``nan_heavy``), infinite visibilities and weights (``inf``), all of these
    (``mixed``), a NaN in the kernel table (``table_nan``), or a non-injective
    polarization map (``pol_noninjective``; otherwise a random permutation of
    planes, or ``arange`` with ``arange_pols``, grid-gpu's condition). The
    support, oversampling, interpolation, grid plane ``(m_u, m_v)`` and
    ``rows`` ``(n_time, n_baseline, n_chan, n_pol)`` are drawn from the
    corpora's ranges unless given. A wide spread of uv positions (some
    stencils leave the grid) with a dense core; random initial grids with
    -0.0 cells, random initial normalizations, and degrid currents with 5 %
    NaN.
    """
    rng = np.random.default_rng(seed)
    S = int(rng.choice(SUPPORTS)) if support is None else support
    os_ = int(rng.choice(OVERSAMPLINGS)) if oversampling is None else oversampling
    interp = int(rng.choice(INTERPOLATIONS)) if interpolation is None else interpolation
    if rows is None:
        n_pol = int(rng.choice([1, 2, 4] if arange_pols else [1, 2, 3, 4]))
        rows = (
            int(rng.integers(1, 6)),
            int(rng.integers(1, 50)),
            int(rng.integers(1, 5)),
            n_pol,
        )
    n_time, n_bl, n_ch, n_pol = rows
    if plane is None:
        m_u, m_v = PLANES[
            int(rng.integers(0, len(PLANES) - 1))
        ]  # 512^2 only when asked
    else:
        m_u, m_v = plane
    m_time, m_chan = int(rng.integers(1, 3)), int(rng.integers(1, 4))
    if kind == "pol_noninjective":
        m_pol = int(rng.integers(1, 4))
        pmap = rng.integers(0, m_pol, n_pol)
    elif arange_pols:
        m_pol, pmap = n_pol, np.arange(n_pol)
    else:
        m_pol = n_pol + int(rng.integers(0, 2))
        pmap = rng.permutation(m_pol)[:n_pol]
    table = kernel_table(S, os_, interp)
    if kind == "table_nan":
        table[int(rng.integers(0, table.size))] = np.nan
    freq = rng.uniform(0.9e9, 1.1e9, n_ch)
    delta_lm = np.array([-1.0 / m_u, 1.0 / m_v])
    # u = uvw_u * f / c cells from the centre: up to 0.6 m wide, a third of the rows near the centre
    uvw = rng.uniform(-0.6, 0.6, (n_time, n_bl, 3)) * (
        np.array([m_u, m_v, 1.0]) * C / freq.mean()
    )
    uvw[rng.random((n_time, n_bl)) < 0.35] *= 0.02
    shape = (n_time, n_bl, n_ch, n_pol)
    vis = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    weight = rng.uniform(0.1, 2.0, shape)
    if kind in ("nan_heavy", "mixed"):
        uvw[rng.random((n_time, n_bl)) < 0.1, int(rng.integers(0, 2))] = np.nan
        uvw[rng.random((n_time, n_bl)) < 0.03, 0] = np.inf
    if kind in ("zero_weights", "mixed", "nan_heavy"):
        r = rng.random(shape)
        weight[r < 0.15] = 0.0
        weight[(r >= 0.15) & (r < 0.22)] = -0.0
        weight[(r >= 0.22) & (r < 0.28)] = np.nan
        vis[(r >= 0.28) & (r < 0.34)] = 0.0
        vis[(r >= 0.34) & (r < 0.38)] = complex(-0.0, -0.0)
        vis[(r >= 0.38) & (r < 0.41)] = complex(np.nan, 1.0)
        vis[(r >= 0.41) & (r < 0.44)] = complex(1.0, np.nan)
    if kind in ("inf", "mixed"):
        r = rng.random(shape)
        vis[r < 0.03] = complex(np.inf, 0.0)
        weight[(r >= 0.03) & (r < 0.05)] = np.inf
    planes = (m_time, m_chan, m_pol, m_u, m_v)
    grid = rng.standard_normal(planes) + 1j * rng.standard_normal(planes)
    grid.reshape(-1)[:3] = complex(-0.0, -0.0)
    model = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    model.reshape(-1)[rng.random(model.size) < 0.05] = complex(np.nan, 0.0)
    return Case(
        name=f"{kind}-{seed}",
        grid=grid,
        normalization=rng.standard_normal(planes[:3]),
        vis=vis,
        model_vis=model,
        uvw=uvw,
        frequency_coord=freq,
        frequency_map=rng.integers(0, m_chan, n_ch).astype(np.int64),
        time_map=rng.integers(0, m_time, n_time).astype(np.int64),
        pol_map=np.asarray(pmap, np.int64),
        weight=weight,
        cgk_1D=table,
        delta_lm=delta_lm,
        support=S,
        oversampling=os_,
        interpolation=interp,
    )


#: grid-fast's edge suite: 70 cases, the kinds in turn (seed 20261119 + i).
FAST_EDGE_SUITE = [(20261119 + i, KINDS[i % len(KINDS)]) for i in range(70)]


def fast_edge_case(seed, kind):
    """A case of grid-fast's edge suite (its judge's ``make_case``): S in
    {7, 8, 9, 13}, os in {3, 10, 100, 300}, nearest or linear, a grid plane
    of 32 to 64 cells."""
    rng = np.random.default_rng(seed + 1)
    return random_case(
        seed,
        kind,
        support=int(rng.choice([7, 8, 9, 13])),
        oversampling=int(rng.choice([3, 10, 100, 300])),
        interpolation=int(rng.choice([0, 1])),
        plane=(int(rng.choice([32, 48, 64])), int(rng.choice([32, 40, 64]))),
    )


def gpu_corpus_case(seed):
    """A case of grid-gpu's random corpus (section 10, item 1): its supports,
    oversamplings, interpolations (0, 1, 2, -1) and planes (64 x 64,
    129 x 130), ``arange`` polarization maps of 1, 2 or 4."""
    rng = np.random.default_rng(seed + 1)
    return random_case(
        seed,
        KINDS[seed % 5],
        support=int(rng.choice(SUPPORTS)),
        oversampling=int(rng.choice([1, 3, 100, 10000])),
        interpolation=int(rng.choice(INTERPOLATIONS)),
        plane=((64, 64), (129, 130))[seed % 2],
        arange_pols=True,
    )


def exact_geometry(m_u, m_v, n_chan):
    """``(frequency_coord, delta_lm)`` for which the reference's uv scale of
    channel ``k`` is exactly ``k + 1`` cells per metre along u and v, so that
    ``u_pos = (k + 1) * uvw_u + m_u // 2`` is exact for the positions the
    edge cases construct (``m_u`` and ``m_v`` powers of two)."""
    assert m_u & (m_u - 1) == 0 and m_v & (m_v - 1) == 0, (m_u, m_v)
    freq = C * np.arange(1, n_chan + 1, dtype=np.float64)
    delta_lm = np.array([-1.0 / m_u, -1.0 / m_v])
    return freq, delta_lm


def _edge(
    name, uv, *, support=7, oversampling=10, interpolation=1, plane=(64, 64), **arrays
):
    """A case of one time, one channel and ``len(uv)`` baselines at the uv
    positions ``uv`` (cells from the centre, exact), with defaults for the
    other arrays (2 polarizations, ``arange``)."""
    uv = np.asarray(uv, np.float64)
    n_bl, n_pol = len(uv), arrays.pop("n_pol", 2)
    freq, delta_lm = exact_geometry(*plane, 1)
    uvw = np.zeros((1, n_bl, 3))
    uvw[0, :, :2] = uv
    shape = (1, n_bl, 1, n_pol)
    rng = np.random.default_rng(sum(map(ord, name)))
    planes = (1, 1, n_pol, *plane)
    values = {
        "grid": rng.standard_normal(planes) + 1j * rng.standard_normal(planes),
        "normalization": rng.standard_normal(planes[:3]),
        "vis": rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        "model_vis": rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        "weight": rng.uniform(0.1, 2.0, shape),
        "cgk_1D": kernel_table(support, oversampling, interpolation),
    }
    values |= arrays
    return Case(
        name=name,
        uvw=uvw,
        frequency_coord=freq,
        frequency_map=np.zeros(1, np.int64),
        time_map=np.zeros(1, np.int64),
        pol_map=np.arange(n_pol, dtype=np.int64),
        delta_lm=delta_lm,
        support=support,
        oversampling=oversampling,
        interpolation=interpolation,
        **values,
    )


def _edges():
    """Stencils exactly on every edge of a 64 x 64 grid (live) and one cell
    over (dead), S = 7: centres 3 and 60 live, 2 and 61 not."""
    m, sc = 64, 3
    centres = (sc, m - sc - 1, sc - 1, m - sc, m // 2)
    positions = [
        (cu - m // 2 + du, cv - m // 2)
        for cu in centres
        for cv in centres
        for du in (0.0, 0.25, -0.375)
    ]
    return _edge("edges", positions)


def _half_offsets(support, oversampling, interpolation, length=None):
    """uv positions whose offsets are exactly +0.5 (``u_pos = k + 0.5``, which
    rounds up), and ones a few ulps either side, along both axes; the table
    of ``length`` values (default the minimal one, :func:`table_length`)."""
    half = [k + 0.5 for k in range(-3, 4)]
    # an ulp of u_pos (37.5 and 29.5 on the 64-cell grid) either side of a half cell: offsets just inside 0.5
    near = [
        np.nextafter(37.5, 38.0) - 32,
        np.nextafter(37.5, 37.0) - 32,
        np.nextafter(29.5, 30.0) - 32,
    ]
    near += [29.5 + 2**-40 - 32]
    positions = [(u, v) for u in half + near for v in (0.0, 0.5, -1.5)]
    table = kernel_table(support, oversampling, interpolation, length)
    return _edge(
        f"half_offsets-S{support}-os{oversampling}-i{interpolation}",
        positions,
        support=support,
        oversampling=oversampling,
        interpolation=interpolation,
        cgk_1D=table,
    )


def _nonfinite_uv():
    """u or v NaN, +-inf and +-1e300 (never placed), among placed samples."""
    bad = [np.nan, np.inf, -np.inf, 1e300, -1e300]
    positions = (
        [(b, 0.0) for b in bad]
        + [(0.0, b) for b in bad]
        + [(1.25, -2.0), (np.nan, np.inf)]
    )
    return _edge("nonfinite_uv", positions)


def _weights():
    """Weights 0, -0.0, NaN, +-inf, negative and subnormal (one per sample,
    both polarizations)."""
    values = np.array([0.0, -0.0, np.nan, np.inf, -np.inf, -1.5, 5e-324, 2.0])
    positions = [(0.25 * i, -0.5 * i) for i in range(len(values))]
    weight = np.repeat(values, 2).reshape(1, len(values), 1, 2)
    return _edge("weights", positions, weight=weight)


def _zero_vis():
    """Two signed-zero parts contribute only to normalization; a nonzero
    part also contributes to the grid."""
    values = [
        complex(0.0, 0.0),
        complex(-0.0, -0.0),
        complex(0.0, -0.0),
        complex(-0.0, 0.0),
        complex(1.0, 0.0),
        complex(0.0, -1.0),
        complex(-0.0, 1e-300),
        complex(5e-324, -0.0),
    ]
    vis = np.repeat(np.array(values), 2).reshape(1, len(values), 1, 2)
    positions = [(0.5 * i - 2.0, 0.25 * i) for i in range(len(values))]
    return _edge("zero_vis", positions, vis=vis)


def _zero_edge_table():
    """A table whose outer values are +0.0 (its last cell, as in production)
    on a grid of -0.0: +0.0 terms meet -0.0 cells."""
    case = _edge("zero_edge_table", [(0.3, -0.7), (1.0, 2.0), (-5.25, 4.5)])
    case.grid[...] = complex(-0.0, -0.0)
    case.normalization[...] = -0.0
    return case


def _c64_extremes():
    """Products that a complex64 grid or visibility narrows to +-inf or to
    subnormals: visibilities and grid values of 1e39 and 1e-41 (the
    complex128 case adds them as they are)."""
    values = np.array([3e38, -1e39, 1e-41, -3e-42, 1.0, 2e-45])
    vis = np.repeat(values * (1 - 0.5j), 2).reshape(1, len(values), 1, 2)
    positions = [(0.75 * i - 1.0, -0.5 * i + 0.25) for i in range(len(values))]
    case = _edge(
        "c64_extremes", positions, vis=vis, weight=np.full((1, len(values), 1, 2), 1.5)
    )
    flat = case.grid.reshape(-1)
    flat[::7] = 1e39 + 1e-41j
    flat[3::11] = -1e-41 - 3e38j
    return case


def _accumulation():
    """Initial grids and normalizations of -0.0, 5e-324, +-inf and 1e308."""
    case = _edge("accumulation", [(0.0, 0.0), (0.4, -0.2), (1.0, 1.0), (-3.5, 2.25)])
    flat = case.grid.reshape(-1)
    for i, value in enumerate(
        [
            complex(-0.0, -0.0),
            complex(5e-324, -5e-324),
            complex(np.inf, 1.0),
            complex(-np.inf, -np.inf),
            complex(1e308, -1e308),
        ]
    ):
        flat[i::5] = value
    case.normalization.reshape(-1)[:2] = (-0.0, 1e308)
    return case


def _hot_spot():
    """20,000 samples within a cell of the centre of a 128 x 128 grid: every
    sample adds to the same few hundred cells (grid-gpu's hot-spot tile)."""
    rng = np.random.default_rng(128)
    positions = rng.uniform(-0.75, 0.75, (20000, 2))
    return _edge("hot_spot", positions, plane=(128, 128), n_pol=1)


#: The named edge cases of grid-gpu section 10 (items 2-4), as functions.
EDGE_CASES = {
    "edges": _edges,
    "half_offsets_nearest_os1": lambda: _half_offsets(7, 1, 0),
    "half_offsets_nearest_os3": lambda: _half_offsets(7, 3, 0),
    "half_offsets_nearest_os100": lambda: _half_offsets(9, 100, 2),
    "half_offsets_linear_os1": lambda: _half_offsets(7, 1, 1),
    "half_offsets_linear_os10000": lambda: _half_offsets(13, 10000, 1),
    "nonfinite_uv": _nonfinite_uv,
    "weights": _weights,
    "zero_vis": _zero_vis,
    "zero_edge_table": _zero_edge_table,
    "c64_extremes": _c64_extremes,
    "accumulation": _accumulation,
    "hot_spot": _hot_spot,
}


def edge_case(name):
    """The edge case ``name`` of :data:`EDGE_CASES`."""
    return EDGE_CASES[name]()


def taylor_view(grid, index=1, terms=3):
    """``(parent, view)``: ``grid`` copied into the slice
    ``[:, index * m_chan:(index + 1) * m_chan]`` of a parent of
    ``terms * m_chan`` channels that holds other values, as the Taylor-term
    gridders pass ``grid[:, t:t + 1]``: a C-contiguous view when
    ``m_time == 1``."""
    m_time, m_chan = grid.shape[:2]
    parent = np.full((m_time, terms * m_chan, *grid.shape[2:]), 7.0 - 3.0j, grid.dtype)
    view = parent[:, index * m_chan : (index + 1) * m_chan]
    view[...] = grid
    return parent, view


# ------------------------------------------------------------ geometry oracle
@dataclasses.dataclass
class Geometry:
    """Per sample ``s = (t * n_baseline + b) * n_chan + ch`` (the reference's
    order): the uv position in cells (``u_pos``, ``v_pos``), the centre cell
    (``u_centre``, ``v_centre``, floats as the reference tests them), whether
    the reference places the sample (``placed``: not NaN, its stencil inside
    the grid), and for the placed ones (in order, ``index``) the offsets, the
    kernel values ``ku``, ``kv`` (``(n_placed, S)``) and the lowest and highest
    table index they read (``table_reads``, ``(lo, hi)`` or None)."""

    n_time: int
    n_baseline: int
    n_chan: int
    u_pos: np.ndarray
    v_pos: np.ndarray
    u_centre: np.ndarray
    v_centre: np.ndarray
    placed: np.ndarray
    index: np.ndarray
    offset_u: np.ndarray
    offset_v: np.ndarray
    ku: np.ndarray | None
    kv: np.ndarray | None
    table_reads: tuple | None


def _table_indices(support, oversampling, interpolation, offset):
    """The table indices (two for linear: ``k``, ``k1``) and weights of the
    stencil of each offset, as ``stencil_kernel_values`` computes them."""
    sc = support // 2
    i = np.arange(support)
    if interpolation == 1:
        last = oversampling * (sc + 1) - 1
        center = offset * oversampling
        pos = np.abs(
            (oversampling * (i - sc)).astype(np.float64)[None, :] + center[:, None]
        )
        k = np.minimum(pos.astype(np.int64), last)
        k1 = np.minimum(k + 1, last)
        return (k, k1), pos - k.astype(np.float64)
    c = np.floor(offset * oversampling + 0.5).astype(np.int64)
    return (np.abs(oversampling * (i - sc)[None, :] + c[:, None]),), None


def kernel_values(cgk_1D, support, oversampling, interpolation, offset):
    """``(n, support)`` kernel values of ``stencil_kernel_values`` for the
    offsets ``offset`` (nearest grid point minus position, cells)."""
    table = np.asarray(cgk_1D, np.float64).reshape(-1)
    indices, w = _table_indices(support, oversampling, interpolation, offset)
    if w is None:
        return table[indices[0]]
    k, k1 = indices
    return table[k] * (1.0 - w) + table[k1] * w


def geometry(
    uvw,
    frequency_coord,
    delta_lm,
    plane,
    support,
    oversampling,
    interpolation,
    cgk_1D=None,
    n_chan=None,
):
    """The :class:`Geometry` of a call on a grid plane ``plane`` =
    ``(m_u, m_v)`` (the first ``n_chan`` frequencies, default all). With
    ``cgk_1D`` the kernel values too, else only the table indices (a table
    that the reference would read out of bounds gives ``ku = kv = None``)."""
    m_u, m_v = plane
    uvw = np.asarray(uvw, np.float64)
    n_time, n_baseline = uvw.shape[:2]
    freq = np.asarray(frequency_coord, np.float64).reshape(-1)
    n_chan = freq.size if n_chan is None else n_chan
    freq = freq[:n_chan]
    dl, dm = np.asarray(delta_lm, np.float64).reshape(-1)[:2]
    scale_u = -(freq * dl * m_u) / C
    scale_v = -(freq * dm * m_v) / C
    rows = uvw.reshape(n_time * n_baseline, 3)
    with np.errstate(invalid="ignore", over="ignore"):
        u = (rows[:, 0:1] * scale_u[None, :]).reshape(-1)
        v = (rows[:, 1:2] * scale_v[None, :]).reshape(-1)
        u_pos, v_pos = u + float(m_u // 2), v + float(m_v // 2)
        uc, vc = np.floor(u_pos + 0.5), np.floor(v_pos + 0.5)
        sc = support // 2
        placed = ~np.isnan(u) & ~np.isnan(v)
        placed &= (
            ~(uc + sc >= m_u) & ~(vc + sc >= m_v) & ~(uc - sc < 0) & ~(vc - sc < 0)
        )
    index = np.nonzero(placed)[0]
    offset_u, offset_v = uc[index] - u_pos[index], vc[index] - v_pos[index]
    table_reads, ku, kv = None, None, None
    if index.size and support > 0:
        lo, hi = [], []
        for offset in (offset_u, offset_v):
            indices, _ = _table_indices(support, oversampling, interpolation, offset)
            lo.append(min(int(k.min()) for k in indices))
            hi.append(max(int(k.max()) for k in indices))
        table_reads = (min(lo), max(hi))
        if cgk_1D is not None:
            size = np.asarray(cgk_1D).size
            if table_reads[0] >= 0 and table_reads[1] < size:
                ku = kernel_values(
                    cgk_1D, support, oversampling, interpolation, offset_u
                )
                kv = kernel_values(
                    cgk_1D, support, oversampling, interpolation, offset_v
                )
    elif cgk_1D is not None:
        ku = kv = np.zeros((index.size, max(support, 0)))
    return Geometry(
        n_time,
        n_baseline,
        n_chan,
        u_pos,
        v_pos,
        uc,
        vc,
        placed,
        index,
        offset_u,
        offset_v,
        ku,
        kv,
        table_reads,
    )


def live(entry, geometry, n_pol, vis_data=None, weight=None, *, normalization=False):
    """``(n_placed, n_pol)``: whether the reference adds (grid entries) or
    reads and may write (degrid) each placed (sample, polarization): grid,
    ``vis * weight`` has no NaN part and is not 0 + 0i; uv sampling, the
    weight is neither NaN nor 0. For normalization, zero residuals also
    count at nonzero weight. For degrid, the current ``vis_data`` has no NaN
    part (``anti_alias_grid.cpp:161-165, 341-343``, ``anti_alias_degrid.cpp:
    119-122``)."""
    flat = geometry.index[:, None] * n_pol + np.arange(n_pol)[None, :]
    with np.errstate(invalid="ignore"):
        if entry == "anti_alias_degrid":
            current = np.asarray(vis_data).reshape(-1)[flat]
            return ~(np.isnan(current.real) | np.isnan(current.imag))
        w = np.asarray(weight).reshape(-1)[flat]
        if entry == "anti_alias_grid_uv_sampling":
            return ~np.isnan(w) & (w != 0.0)
        vis = np.asarray(vis_data).reshape(-1)[flat]
        wr, wi = vis.real * w, vis.imag * w
        if normalization:
            return ~(np.isnan(wr) | np.isnan(wi)) & (w != 0.0)
        return ~(np.isnan(wr) | np.isnan(wi)) & ~((wr == 0.0) & (wi == 0.0))


def _cells(g, pairs, plane_index, m_u, m_v, support):
    """``(n, S, S)`` flat grid indices of the stencil of each pair."""
    du = np.arange(support) - support // 2
    rows = g.u_centre[g.index[pairs]].astype(np.int64)[:, None] + du[None, :]
    cols = g.v_centre[g.index[pairs]].astype(np.int64)[:, None] + du[None, :]
    return (
        plane_index[:, None, None] * (m_u * m_v)
        + rows[:, :, None] * m_v
        + cols[:, None, :]
    )


def _ordered_sum(values):
    """The sum of each row of ``values`` from 0.0, in order (``norm = 0;
    norm += x``): ``add.accumulate`` is sequential."""
    zeros = np.zeros((values.shape[0], 1), values.dtype)
    return np.add.accumulate(np.concatenate([zeros, values], axis=1), axis=1)[:, -1]


def numpy_gridder(call):
    """Run ``call`` as the reference binding does at one thread, in NumPy,
    writing its arrays (the grid and normalization, or the degrid's
    ``vis_data``). Only for calls that :func:`classify` labels :data:`RUNS`
    (or :data:`CASTS`): the arguments are read as the binding passes them
    (:func:`bound`) and as the reference reads them (flat, its strides).
    NumPy's floating-point warnings (``inf * 0`` and the like) are off: the
    IEEE results are the point."""
    with np.errstate(all="ignore"):
        _numpy_gridder(call.entry, bound(call)[0])


def _numpy_gridder(entry, v):
    grid = v["grid"]
    m_time, m_chan, m_pol, m_u, m_v = grid.shape
    S, os_, interp = v["support"], v["oversampling"], v.get("interpolation", 0)
    fmap, tmap, pmap = (
        np.asarray(v[k]).reshape(-1) for k in ("frequency_map", "time_map", "pol_map")
    )
    n_pol = pmap.size
    g = geometry(
        v["uvw"],
        v["frequency_coord"],
        v["delta_lm"],
        (m_u, m_v),
        S,
        os_,
        interp,
        v["cgk_1D"],
        fmap.size,
    )
    on = live(entry, g, n_pol, v.get("vis_data"), v.get("weight"))
    pairs, pols = np.nonzero(on)  # in key order: placed samples, then polarizations
    samples = g.index[pairs]
    t = samples // (g.n_baseline * g.n_chan)
    ch = samples % g.n_chan
    plane = (tmap[t] * m_chan + fmap[ch]) * m_pol + pmap[pols]
    conv = g.ku[pairs][:, :, None] * g.kv[pairs][:, None, :]
    cells = _cells(g, pairs, plane, m_u, m_v, S).reshape(-1)
    flat = samples * n_pol + pols
    if entry in GRID_ENTRIES:
        part = grid.reshape(-1).view(grid.real.dtype)
        w = np.asarray(v["weight"]).reshape(-1)[flat].astype(np.float64)
        if entry == "anti_alias_grid":
            vis = np.asarray(v["vis_data"]).reshape(-1)[flat].astype(np.complex128)
            re = (conv * (vis.real * w)[:, None, None]).astype(part.dtype)
            im = (conv * (vis.imag * w)[:, None, None]).astype(part.dtype)
            np.add.at(part, 2 * cells + 1, im.reshape(-1))
        else:
            re = (conv * w[:, None, None]).astype(part.dtype)
        np.add.at(part, 2 * cells, re.reshape(-1))
        norm_pairs, norm_pols = np.nonzero(
            live(entry, g, n_pol, v.get("vis_data"), v["weight"], normalization=True)
        )
        ns = g.index[norm_pairs]
        planes = (
            tmap[ns // (g.n_baseline * g.n_chan)] * m_chan + fmap[ns % g.n_chan]
        ) * m_pol + pmap[norm_pols]
        nw = (
            np.asarray(v["weight"])
            .reshape(-1)[ns * n_pol + norm_pols]
            .astype(np.float64)
        )
        nc = g.ku[norm_pairs][:, :, None] * g.kv[norm_pairs][:, None, :]
        np.add.at(
            v["normalization"].reshape(-1),
            planes,
            nw * _ordered_sum(nc.reshape(len(ns), S * S)),
        )
        return
    vis = v["vis_data"]
    cell = grid.reshape(-1)[cells].reshape(conv.shape)
    acc_r = _ordered_sum(
        (conv * cell.real.astype(np.float64)).reshape(len(pairs), S * S)
    )
    acc_i = _ordered_sum(
        (conv * cell.imag.astype(np.float64)).reshape(len(pairs), S * S)
    )
    norm = _ordered_sum(conv.reshape(len(pairs), S * S))
    write = norm > 0.0
    part = vis.reshape(-1).view(vis.real.dtype)
    part[2 * flat[write]] = (acc_r[write] / norm[write]).astype(part.dtype)
    part[2 * flat[write] + 1] = (acc_i[write] / norm[write]).astype(part.dtype)


# ---------------------------------------------------------------- classification
def _named(call):
    """The call's arguments by parameter name, as the binding binds them, with
    the defaults; ``TypeError`` (as pybind11 raises it) when they do not bind."""
    names = PARAMETERS[call.entry]
    args, kwargs = call.args, call.kwargs
    if len(args) > len(names):
        raise TypeError(
            "incompatible function arguments: too many positional arguments"
        )
    named = dict(zip(names, args, strict=False))
    for key, value in kwargs.items():
        if key not in names or key in named:
            raise TypeError(f"incompatible function arguments: {key!r}")
        named[key] = value
    for name in names:
        if name not in named:
            if name not in DEFAULTS:
                raise TypeError(f"incompatible function arguments: {name!r} missing")
            named[name] = DEFAULTS[name]
    return named


def _int_cast(value):
    """``(label, int)``: how pybind11's ``int`` caster takes ``value``, or
    ``(RAISES, None)``: a ``float`` (NumPy's ``float64`` included) is refused,
    an integer (``__index__``) is taken as it is, any other number by
    ``int()`` (:data:`CASTS`, such as a NumPy ``float32``), and the result
    must fit a C ``int``."""
    if isinstance(value, float):
        return RAISES, None
    if hasattr(type(value), "__index__"):
        number, label = operator.index(value), RUNS
    elif isinstance(value, str | bytes) or not hasattr(type(value), "__int__"):
        return RAISES, None
    else:
        try:
            number, label = int(value), CASTS
        except (TypeError, ValueError, OverflowError):
            return RAISES, None
    if not INT_MIN <= number <= INT_MAX:
        return RAISES, None
    return label, number


def bound(call):
    """``(arrays, labels)``: the call's arguments as the reference receives
    them (pybind11's conversions applied) by name, and the conversion label of
    each converted argument (:data:`CASTS`). ``TypeError`` when pybind11
    refuses an argument."""
    values, labels = {}, {}
    for name, value in _named(call).items():
        kind = _TYPES[name]
        if kind == "int":
            label, number = _int_cast(value)
            if label == RAISES:
                raise TypeError(f"incompatible function arguments: {name}={value!r}")
            values[name] = number
            if label != RUNS:
                labels[name] = label
        elif kind in ("array", "float64_array"):
            if not isinstance(value, np.ndarray):
                raise TypeError(
                    f"incompatible function arguments: {name} is not an array"
                )
            values[name] = value
        else:
            dtype, forcecast = kind
            given = (
                isinstance(value, np.ndarray)
                and value.dtype == dtype
                and value.flags.c_contiguous
            )
            if given:
                values[name] = value
                continue
            if not forcecast:
                raise TypeError(f"incompatible function arguments: {name}")
            try:
                values[name] = np.ascontiguousarray(
                    np.asarray(value).astype(dtype, casting="unsafe")
                )
            except (TypeError, ValueError):
                raise TypeError(f"incompatible function arguments: {name}") from None
            labels[name] = CASTS
    return values, labels


def _binding_error(entry, v):
    """The binding's own checks, in its order (main 3c2b3ec0's
    ``bindings.cpp:62-130, 172-216, 278-325``): the reason it raises, or None.
    Since main #460 the normalization is a native float64 array that is never
    converted, and ``delta_lm`` must have shape ``(2,)``."""
    grid, uvw, dlm = v["grid"], v["uvw"], v["delta_lm"]
    vis = v.get("vis_data")
    if entry in GRID_ENTRIES:
        norm = v["normalization"]
        if norm.dtype != _FLOAT or not norm.dtype.isnative:
            return "normalization is not native float64 (require_dtype<double>)"
        if entry == "anti_alias_grid" and not norm.flags.writeable:
            return "normalization must be writeable (modified in place)"
    if grid.ndim != 5:
        return "grid must be 5-D"
    if entry in GRID_ENTRIES and v["normalization"].ndim != 3:
        return "normalization must be 3-D"
    if entry == "anti_alias_degrid" and vis.ndim != 4:
        return "vis_data must be 4-D"
    if uvw.ndim != 3 or uvw.shape[2] != 3:
        return "uvw must be 3-D (n_time, n_baseline, 3)"
    if not grid.flags.c_contiguous:
        return "grid must be C-contiguous"
    if entry in GRID_ENTRIES and not v["normalization"].flags.c_contiguous:
        return "normalization must be C-contiguous"
    if entry == "anti_alias_degrid" and not vis.flags.c_contiguous:
        return "vis_data must be C-contiguous"
    if entry in GRID_ENTRIES and not grid.flags.writeable:
        return "grid must be a writable array"
    if entry == "anti_alias_degrid" and not vis.flags.writeable:
        return "vis_data must be a writable array"
    complex_types = (np.dtype(np.complex64), np.dtype(np.complex128))
    if not any(grid.dtype is t for t in complex_types):
        return "grid must be complex64 or complex128"
    if entry == "anti_alias_degrid" and not any(vis.dtype is t for t in complex_types):
        return "vis_data must be complex64 or complex128"
    for name in ("frequency_map", "pol_map"):
        if v[name].ndim < 1:
            return f"{name} has no axis 0"
    if dlm.ndim != 1 or dlm.shape[0] != 2:
        return "delta_lm must have shape (2,)"
    if entry in GRID_ENTRIES:
        samples = (*uvw.shape[:2], v["frequency_map"].shape[0], v["pol_map"].shape[0])
        for name, types in _SAMPLE_TYPES.items():
            if name not in v:
                continue
            if v[name].dtype not in types:
                return f"{name} must be {types[0]} or {types[1]}"
            if v[name].shape != samples:
                return f"{name} must have shape {samples}"
    if (
        entry == "anti_alias_grid_uv_sampling"
        and not v["normalization"].flags.writeable
    ):
        return "normalization: array is not writeable"
    return None


def exceeds_int(grid_shape, vis_shape, uvw_shape):
    """Whether the reference's ``int`` extents, strides or indices overflow:
    any extent, or any trailing product of the grid, normalization, visibility
    or uvw shape, above ``INT_MAX`` (grid-fast section 5, rule 4). Shapes
    only: such arrays are never allocated."""

    def trailing(shape):
        return [math.prod(shape[i:]) for i in range(len(shape))]

    sizes = [*grid_shape, *trailing(grid_shape), *trailing(grid_shape[:3])]
    sizes += [*vis_shape, *trailing(vis_shape), *uvw_shape, *trailing(uvw_shape)]
    return any(size > INT_MAX for size in sizes)


#: Shapes at the ``int`` limit, ``(name, grid shape, visibility shape, uvw
#: shape, exceeds)``, for the implementations' overflow predicates.
INT_LIMITS = [
    ("grid_at_limit", (1, 1, 1, 46340, 46340), (1, 1, 1, 1), (1, 1, 3), False),
    ("grid_plane_over", (1, 1, 1, 46341, 46341), (1, 1, 1, 1), (1, 1, 3), True),
    ("grid_planes_over", (2, 2, 2, 16384, 16384), (1, 1, 1, 1), (1, 1, 3), True),
    ("grid_empty_planes_over", (0, 3, 1, 32768, 32768), (1, 1, 1, 1), (1, 1, 3), True),
    ("vis_at_limit", (1, 1, 1, 8, 8), (1, 1, 1, INT_MAX), (1, 1, 3), False),
    ("vis_over", (1, 1, 1, 8, 8), (1, 2, 1073741824, 1), (1, 2, 3), True),
    ("rows_over", (1, 1, 1, 8, 8), (65536, 32768, 1, 1), (65536, 32768, 3), True),
    ("uvw_over", (1, 1, 1, 8, 8), (1, 715827883, 1, 1), (1, 715827883, 3), True),
    ("extent_over", (1, 1, 1, 8, 8), (1, 1, 1, 2**31), (1, 1, 3), True),
]


def accesses(entry, v):
    """``{name: (lo, hi)}``: the lowest and highest element index of each
    array that the reference reads or writes in a call of the bound
    arguments ``v`` (:func:`bound`), or ``{name: None}`` for an array it reads
    out of bounds before the geometry is known. Those reads come first: the
    binding reads ``delta_lm[0:2]``, the reference the first ``n_chan``
    values of ``frequency_coord`` (its per-channel scales) before it returns
    on a call without rows, and with rows the first ``n_time`` of
    ``time_map``. A call without rows or channels reads nothing else and
    writes nothing."""
    grid = v["grid"]
    m_time, m_chan, m_pol, m_u, m_v = grid.shape
    uvw, fmap, tmap, pmap = v["uvw"], v["frequency_map"], v["time_map"], v["pol_map"]
    n_time, n_baseline = uvw.shape[:2]
    n_chan, n_pol = fmap.shape[0], pmap.shape[0]
    out = {"delta_lm": (0, 1)}
    if n_chan:
        out["frequency_coord"] = (0, n_chan - 1)
    if n_time * n_baseline:
        out["time_map"] = (0, n_time - 1)
    for name, (_, hi) in out.items():
        if hi >= v[name].size:
            return {name: None}
    if n_time * n_baseline == 0 or n_chan == 0:
        return out
    S, os_, interp = v["support"], v["oversampling"], v["interpolation"]
    g = geometry(
        uvw,
        v["frequency_coord"],
        v["delta_lm"],
        (m_u, m_v),
        S,
        os_,
        interp,
        None,
        n_chan,
    )
    if g.table_reads:
        out["cgk_1D"] = g.table_reads
    if not g.index.size or n_pol == 0:
        return out
    flat = (g.index[:, None] * n_pol + np.arange(n_pol)[None, :]).reshape(-1)
    read = "vis_data" if entry == "anti_alias_degrid" else "weight"
    out[read] = (int(flat.min()), int(flat.max()))
    if entry == "anti_alias_grid":
        out["vis_data"] = out["weight"]
    for name in ("vis_data", "weight"):
        if name in out and out[name][1] >= v[name].size:
            return out
    if out.get("cgk_1D") and (
        out["cgk_1D"][0] < 0 or out["cgk_1D"][1] >= v["cgk_1D"].size
    ):
        return out
    g = geometry(
        uvw,
        v["frequency_coord"],
        v["delta_lm"],
        (m_u, m_v),
        S,
        os_,
        interp,
        v["cgk_1D"],
        n_chan,
    )
    on = live(entry, g, n_pol, v.get("vis_data"), v.get("weight"))
    pairs, pols = np.nonzero(on)
    if entry in GRID_ENTRIES:
        npairs, npols = np.nonzero(
            live(entry, g, n_pol, v.get("vis_data"), v["weight"], normalization=True)
        )
        if npairs.size:
            ns = g.index[npairs]
            planes = (
                tmap.reshape(-1)[ns // (n_baseline * n_chan)] * m_chan
                + fmap.reshape(-1)[ns % n_chan]
            ) * m_pol + pmap.reshape(-1)[npols]
            out["normalization"] = (int(planes.min()), int(planes.max()))
    if not pairs.size:
        return out
    samples = g.index[pairs]
    t = samples // (n_baseline * n_chan)
    ch = samples % n_chan
    plane = (
        tmap.reshape(-1)[t] * m_chan + fmap.reshape(-1)[ch]
    ) * m_pol + pmap.reshape(-1)[pols]
    if S > 0:
        cells = _cells(g, pairs, plane, m_u, m_v, S)
        out["grid"] = (int(cells.min()), int(cells.max()))
    return out


def undefined(entry, v):
    """Why the reference runs a call of the bound arguments ``v`` as
    undefined behaviour, or None: a negative support (``std::vector(support)``
    throws ``std::length_error``: at one thread a ``ValueError``, at more the
    exception leaves a ``std::thread`` and the process aborts), an ``int``
    overflow (:func:`exceeds_int`, or ``os * (S // 2 + 1)``), an atomic add on a
    misaligned grid or normalization, or an access out of bounds
    (:func:`accesses`)."""
    S, os_ = v["support"], v["oversampling"]
    if S < 0:
        return f"support {S} < 0"
    if exceeds_int(
        v["grid"].shape,
        (*v["uvw"].shape[:2], v["frequency_map"].shape[0], v["pol_map"].shape[0]),
        v["uvw"].shape,
    ):
        return "an int extent, stride or index overflows"
    if abs(os_) * (S // 2 + 1) > INT_MAX:
        return "oversampling * (support // 2 + 1) overflows int"
    if entry in GRID_ENTRIES:
        for name in ("grid", "normalization"):
            if not v[name].flags.aligned:
                return f"{name} is misaligned: the reference adds to it with atomic compare-exchange"
    with np.errstate(all="ignore"):
        spans = accesses(entry, v)
    for name, span in spans.items():
        size = v[name].size
        if span is None or span[0] < 0 or span[1] >= size:
            return f"{name} is accessed out of bounds ({span} of {size} elements)"
    return None


def classify(call):
    """``(label, reason)``: what the reference binding does with ``call`` as
    given (:data:`LABELS`; ``test_grid_cases`` checks the corpus's labels
    against the reference). In order: :data:`RAISES` (the binding refuses an
    argument, or its checks raise), :data:`UNDEFINED` (:func:`undefined`),
    :data:`ALIASED` (a written array shares memory with another argument),
    :data:`CASTS` (the conversions of :func:`bound`), :data:`MISALIGNED` (a misaligned array, read or written by
    plain loads and stores), else :data:`RUNS`."""
    try:
        v, conversions = bound(call)
    except TypeError as e:
        return RAISES, str(e)
    reason = _binding_error(call.entry, v)
    if reason:
        return RAISES, reason
    reason = undefined(call.entry, v)
    if reason:
        return UNDEFINED, reason
    arrays = {k: a for k, a in v.items() if isinstance(a, np.ndarray)}
    for written in WRITTEN[call.entry]:
        for name, other in arrays.items():
            if name != written and np.shares_memory(arrays[written], other):
                return ALIASED, f"{written} shares memory with {name}"
    if conversions:
        return CASTS, ", ".join(conversions)
    misaligned = [k for k, a in arrays.items() if not a.flags.aligned]
    if misaligned:
        return MISALIGNED, ", ".join(misaligned)
    return RUNS, ""


def aligned(call):
    """The oracle call of a :data:`MISALIGNED` call: the same call on aligned
    copies of its misaligned arrays."""
    values = {
        k: (np.array(a) if isinstance(a, np.ndarray) and not a.flags.aligned else a)
        for k, a in call.values.items()
    }
    return dataclasses.replace(call, values=values, keep={})


def misaligned(array, offset=1):
    """A copy of ``array`` at byte ``offset`` (1-7) of a uint8 buffer: not
    aligned, C-contiguous, writeable."""
    buffer = np.zeros(array.nbytes + 8, np.uint8)
    copy = buffer[offset : offset + array.nbytes].view(array.dtype).reshape(array.shape)
    copy[...] = array
    assert not copy.flags.aligned or array.dtype.itemsize == 1
    return copy


def padded(array, before=0, after=0, fill=0):
    """``(view, parent)``: ``array`` copied into a C-contiguous view of a flat
    parent with ``before`` and ``after`` more elements of ``fill``: the
    reference's accesses out of bounds of the view stay inside the parent."""
    flat = np.asarray(array).reshape(-1)
    parent = np.full(before + flat.size + after, fill, flat.dtype)
    view = parent[before : before + flat.size].reshape(np.shape(array))
    view[...] = array
    return view, parent


# --------------------------------------------------------------------- corpus
def _base_case():
    """The corpus's base call: a (2, 2, 2, 32, 32) grid, 2 times x 5 baselines
    x 2 channels x 2 polarizations, S = 7, os = 10, linear, an exact uv scale
    (1 and 2 cells per metre) with one sample at offset +0.5 exactly and one
    off the grid."""
    rng = np.random.default_rng(461)
    planes, shape = (2, 2, 2, 32, 32), (2, 5, 2, 2)
    freq, delta_lm = exact_geometry(32, 32, 2)
    uvw = rng.uniform(-5.0, 5.0, (2, 5, 3))
    uvw[0, 1, :2] = (2.5, -1.25)  # channel 0 at u_pos 18.5: offset +0.5
    uvw[1, 3, :2] = (14.0, 0.0)  # off the grid in both channels
    model = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    model[1, 0, 1, 1] = complex(np.nan, 0.0)
    return Case(
        name="base",
        grid=rng.standard_normal(planes) + 1j * rng.standard_normal(planes),
        normalization=rng.uniform(0.5, 2.0, planes[:3]),
        vis=rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        model_vis=model,
        uvw=uvw,
        frequency_coord=freq,
        frequency_map=np.arange(2, dtype=np.int64),
        time_map=np.arange(2, dtype=np.int64),
        pol_map=np.arange(2, dtype=np.int64),
        weight=rng.uniform(0.1, 1.0, shape),
        cgk_1D=kernel_table(7, 10, 1),
        delta_lm=delta_lm,
        support=7,
        oversampling=10,
        interpolation=1,
    )


BASE = _base_case()


def base_call(entry, grid_dtype=np.complex128, vis_dtype=np.complex128, threads=1):
    """A fresh call of ``entry`` on :data:`BASE`."""
    return BASE.call(entry, grid_dtype, vis_dtype, threads)


@dataclasses.dataclass(frozen=True, eq=False)
class Row:
    """A corpus row: ``build(entry, fill)`` makes a fresh call of an entry of
    ``labels`` (``{entry: label}``) from :func:`base_call`. ``run=False``: never
    run the reference on it as given (it would reach memory the call does not
    own, or abort), or running it shows nothing (a padded read by a call that
    writes nothing). ``pads``: the reference reads or writes the padding of the
    parents it keeps (:attr:`Call.keep`), whose values ``fill`` (0 or 1)
    selects."""

    name: str
    labels: dict
    build: Callable
    note: str = ""
    run: bool = True
    pads: bool = False

    def call(self, entry, fill=0):
        """A fresh call of ``entry``."""
        return self.build(entry, fill)


def _apply(change, value, call, fill):
    """``change(value)``, ``change(value, call)`` or ``change(value, call,
    fill)``, by the number of its required parameters."""
    required = [
        p
        for p in inspect.signature(change).parameters.values()
        if p.default is p.empty
        and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    return change(*(value, call, fill)[: len(required)])


def _set(**changes):
    """A builder that replaces arguments of the base call: a value (an array
    is copied), or a callable of the base value (and of the call and the
    fill, see :func:`_apply`). Arguments the entry does not take are left
    out."""

    def build(entry, fill):
        call = base_call(entry)
        for name, change in changes.items():
            if name not in call.values:
                continue
            if callable(change):
                call.values[name] = _apply(change, call.values[name], call, fill)
            else:
                call.values[name] = (
                    change.copy() if isinstance(change, np.ndarray) else change
                )
        return call

    return build


def _keep(name, before=0, after=0, fills=(0, 0)):
    """A change that pads argument ``name`` with ``fills[fill]`` (its parent
    kept)."""

    def change(value, call, fill):
        view, parent = padded(value, before, after, fills[fill])
        call.keep[name] = parent
        return view

    return change


def _short(name, drop, fills):
    """A change that shortens ``name`` by ``drop`` elements of its last axis,
    padded after with ``fills[fill]`` so that the reference reads (or writes)
    on into its parent."""

    def change(value, call, fill):
        short = np.ascontiguousarray(value[..., : value.shape[-1] - drop])
        after = drop * (value.size // value.shape[-1]) + 8
        view, parent = padded(short, 0, after, fills[fill])
        call.keep[name] = parent
        return view

    return change


def _binding(change):
    """A builder that changes how the base call passes its arguments."""

    def build(entry, fill):
        call = base_call(entry)
        change(call)
        return call

    return build


def _all_positional(call):
    call.positional = len(call.values)


def _too_many(call):
    call.positional = len(call.values)
    call.extra_args = (1,)


def _unknown_keyword(call):
    call.extra_kwargs = {"thread_count": 1}


def _given_twice(call):
    call.positional = len(call.values)
    call.extra_kwargs = {"processing_function_threads": 1}


def _missing_oversampling(call):
    del call.values["oversampling"]


def _defaults_absent(call):
    del call.values["interpolation"], call.values["processing_function_threads"]


def _transposed(grid):
    """The same values, in a non-contiguous array (the last two axes)."""
    return np.swapaxes(np.swapaxes(grid, 3, 4).copy(), 3, 4)


def _strided(array):
    """The same values, every other element of its parent's last axis."""
    return np.repeat(array, 2, axis=-1)[..., ::2]


def _readonly(array):
    array = array.copy()
    array.flags.writeable = False
    return array


def _in_grid(value, call):
    """``value`` copied into the first bytes of the grid, and returned as a
    view of them."""
    grid = call.values["grid"]
    view = grid.reshape(-1).view(np.uint8)[: value.nbytes].view(value.dtype)
    view[...] = value.reshape(-1)
    return view.reshape(value.shape)


def _out_of_range_map(name, value_of):
    """A builder that gives ``name[0]`` the value ``value_of(grid shape)``,
    with the grid (and the normalization) padded by four planes (elements)
    per channel and polarization on both sides, filled with ``fill``, so that
    the reference's accesses land in their parents."""

    def build(entry, fill):
        call = base_call(entry)
        shape = call.values["grid"].shape
        call.values[name] = call.values[name].copy()
        call.values[name][0] = value_of(shape)
        for array, unit in (("grid", shape[3] * shape[4]), ("normalization", 1)):
            if array in call.values:
                pad = 4 * unit * shape[1] * shape[2]
                call.values[array], call.keep[array] = padded(
                    call.values[array], pad, pad, fill
                )
        return call

    return build


def _taylor_row(entry, fill):
    """The base call with one time plane: its grid a Taylor-term view
    ``parent[:, 2:4]`` of a parent of 6 channels (:func:`taylor_view`)."""
    call = base_call(entry)
    v = call.values
    v["time_map"] = np.zeros(2, np.int64)
    parent, v["grid"] = taylor_view(v["grid"][:1], 1, 3)
    call.keep["grid"] = parent
    if "normalization" in v:
        v["normalization"] = v["normalization"][:1].copy()
    return call


def _empty_rows(entry, fill):
    """No rows: ``n_time = 0``."""
    call = base_call(entry)
    v = call.values
    v["uvw"] = np.zeros((0, 5, 3))
    v["time_map"] = np.zeros(0, np.int64)
    for name in ("vis_data", "weight"):
        if name in v:
            v[name] = np.ascontiguousarray(v[name][:0])
    return call


def _no_pols(entry, fill):
    """No polarizations: ``n_pol = 0``."""
    call = base_call(entry)
    v = call.values
    v["pol_map"] = np.zeros(0, np.int64)
    for name in ("vis_data", "weight"):
        if name in v:
            v[name] = np.ascontiguousarray(v[name][..., :0])
    return call


def _no_chans(entry, fill):
    """No channels: ``n_chan = 0``, and no frequencies."""
    call = base_call(entry)
    v = call.values
    v["frequency_map"] = np.zeros(0, np.int64)
    v["frequency_coord"] = np.zeros(0)
    for name in ("vis_data", "weight"):
        if name in v:
            v[name] = np.ascontiguousarray(v[name][:, :, :0])
    return call


def _no_rows_and(name, change):
    """A builder of the call without rows (:func:`_empty_rows`) with
    ``change`` applied to argument ``name`` (see :func:`_apply`)."""

    def build(entry, fill):
        call = _empty_rows(entry, fill)
        call.values[name] = _apply(change, call.values[name], call, fill)
        return call

    return build


def _grid_entries(label, degrid=None):
    labels = dict.fromkeys(GRID_ENTRIES, label)
    if degrid is not None:
        labels["anti_alias_degrid"] = degrid
    return labels


def _all(label):
    return dict.fromkeys(ENTRIES, label)


def _vis(grid, degrid):
    return {"anti_alias_grid": grid, "anti_alias_degrid": degrid}


def _corpus():
    """The rows of :data:`CORPUS`: grid-fast's decline rows (section 9) and
    grid-gpu's ``_bind`` rules (section 5.1), each as a change of the base
    call, labelled with what the reference does with it as given."""
    nearest_os1 = {"oversampling": 1, "interpolation": 0}
    rows = [
        # how the arguments are passed
        Row("all_positional", _all(RUNS), _binding(_all_positional)),
        Row(
            "defaults_absent",
            _all(RUNS),
            _binding(_defaults_absent),
            "nearest, one thread",
        ),
        Row("too_many_positionals", _all(RAISES), _binding(_too_many)),
        Row("unknown_keyword", _all(RAISES), _binding(_unknown_keyword)),
        Row("threads_given_twice", _all(RAISES), _binding(_given_twice)),
        Row("missing_oversampling", _all(RAISES), _binding(_missing_oversampling)),
        # grid
        Row("grid_complex64", _all(RUNS), _set(grid=lambda g: g.astype(np.complex64))),
        Row("grid_list", _all(RAISES), _set(grid=lambda g: g.tolist())),
        Row("grid_float64", _all(RAISES), _set(grid=lambda g: g.real.copy())),
        Row("grid_transposed", _all(RAISES), _set(grid=_transposed)),
        Row("grid_big_endian", _all(RAISES), _set(grid=lambda g: g.astype(">c16"))),
        Row("grid_readonly", _grid_entries(RAISES, RUNS), _set(grid=_readonly)),
        Row(
            "grid_misaligned",
            _grid_entries(UNDEFINED, MISALIGNED),
            _set(grid=misaligned),
            "the grid entries add to it with atomic compare-exchange",
            run=False,
        ),
        Row(
            "grid_taylor_view",
            _all(RUNS),
            _taylor_row,
            "grid[:, 2:4] of a parent of 6 channels",
        ),
        # normalization
        Row(
            "normalization_float32",
            _grid_entries(RAISES),
            _set(normalization=lambda n: n.astype(np.float32)),
        ),
        Row(
            "normalization_big_endian",
            _grid_entries(RAISES),
            _set(normalization=lambda n: n.astype(">f8")),
        ),
        Row(
            "normalization_strided",
            _grid_entries(RAISES),
            _set(normalization=_strided),
        ),
        Row(
            "normalization_list",
            _grid_entries(RAISES),
            _set(normalization=lambda n: n.tolist()),
        ),
        Row(
            "normalization_readonly",
            _grid_entries(RAISES),
            _set(normalization=_readonly),
        ),
        Row(
            "normalization_misaligned",
            _grid_entries(UNDEFINED),
            _set(normalization=misaligned),
            "atomic compare-exchange on misaligned memory",
            run=False,
        ),
        Row(
            "normalization_short",
            _grid_entries(UNDEFINED),
            _set(normalization=_short("normalization", 1, (0.0, 0.0))),
            "shape (2, 2, 1): written past its end",
            pads=True,
        ),
        Row(
            "normalization_in_grid",
            _grid_entries(ALIASED),
            _set(normalization=_in_grid),
        ),
        # vis_data
        Row(
            "vis_complex64",
            _vis(RUNS, RUNS),
            _set(vis_data=lambda x: x.astype(np.complex64)),
            "the gridders read it in double precision",
        ),
        Row(
            "vis_float64",
            _vis(RAISES, RAISES),
            _set(vis_data=lambda x: x.real.copy()),
        ),
        Row("vis_strided", _vis(RUNS, RAISES), _set(vis_data=_strided)),
        Row("vis_list", _vis(RAISES, RAISES), _set(vis_data=lambda x: x.tolist())),
        Row(
            "vis_big_endian",
            _vis(RAISES, RAISES),
            _set(vis_data=lambda x: x.astype(">c16")),
        ),
        Row("vis_readonly", _vis(RUNS, RAISES), _set(vis_data=_readonly)),
        Row("vis_misaligned", _vis(MISALIGNED, MISALIGNED), _set(vis_data=misaligned)),
        Row(
            "vis_short",
            _vis(RAISES, UNDEFINED),
            _set(vis_data=_short("vis_data", 1, (1 + 1j, -2 + 0.5j))),
            "shape (2, 5, 2, 1): the degrid reads and writes past its end",
            pads=True,
        ),
        Row("vis_in_grid", _vis(ALIASED, ALIASED), _set(vis_data=_in_grid)),
        # weight
        Row(
            "weight_float32",
            _grid_entries(RUNS),
            _set(weight=lambda w: w.astype(np.float32)),
        ),
        Row("weight_strided", _grid_entries(RUNS), _set(weight=_strided)),
        Row("weight_misaligned", _grid_entries(MISALIGNED), _set(weight=misaligned)),
        Row(
            "weight_short",
            _grid_entries(RAISES),
            _set(weight=_short("weight", 1, (0.5, 0.25))),
            "shape (2, 5, 2, 1)",
            pads=True,
        ),
        # uvw
        Row("uvw_float32", _all(RAISES), _set(uvw=lambda u: u.astype(np.float32))),
        Row(
            "uvw_two_columns",
            _all(RAISES),
            _set(uvw=lambda u: np.ascontiguousarray(u[..., :2])),
        ),
        Row("uvw_flat", _all(RAISES), _set(uvw=lambda u: u.reshape(-1, 3))),
        Row("uvw_misaligned", _all(MISALIGNED), _set(uvw=misaligned)),
        # frequency_coord
        Row(
            "frequency_coord_longer",
            _all(RUNS),
            _set(frequency_coord=lambda f: np.append(f, 3 * C)),
            "the reference reads the first n_chan",
        ),
        Row(
            "frequency_coord_2d",
            _all(RUNS),
            _set(frequency_coord=lambda f: f.reshape(1, -1)),
        ),
        Row(
            "frequency_coord_float32",
            _all(RAISES),
            _set(frequency_coord=lambda f: f.astype(np.float32)),
        ),
        Row(
            "frequency_coord_short",
            _all(UNDEFINED),
            _set(frequency_coord=_short("frequency_coord", 1, (2 * C, 1.5 * C))),
            "read past its end",
            pads=True,
        ),
        # the maps
        Row(
            "frequency_map_int32",
            _all(RAISES),
            _set(frequency_map=lambda m: m.astype(np.int32)),
        ),
        Row(
            "frequency_map_misaligned", _all(MISALIGNED), _set(frequency_map=misaligned)
        ),
        Row("pol_map_permuted", _all(RUNS), _set(pol_map=lambda m: m[::-1].copy())),
        Row("pol_map_repeated", _all(RUNS), _set(pol_map=lambda m: np.zeros_like(m))),
        Row(
            "time_map_longer",
            _all(RUNS),
            _set(time_map=lambda m: np.append(m, 0)),
            "the reference reads the first n_time",
        ),
        Row(
            "time_map_short",
            _all(UNDEFINED),
            _set(time_map=_short("time_map", 1, (0, 1))),
            "read past its end",
            pads=True,
        ),
        Row(
            "frequency_map_out_of_range",
            _all(UNDEFINED),
            _out_of_range_map("frequency_map", lambda shape: shape[1]),
            "the value m_chan: past the end of the grid (and normalization)",
            pads=True,
        ),
        Row(
            "time_map_out_of_range",
            _all(UNDEFINED),
            _out_of_range_map("time_map", lambda shape: shape[0]),
            "the value m_time: past the end of the grid (and normalization)",
            pads=True,
        ),
        Row(
            "pol_map_negative",
            _all(UNDEFINED),
            _out_of_range_map("pol_map", lambda shape: -1),
            "the value -1: before the grid (and normalization)",
            pads=True,
        ),
        # cgk_1D
        Row("cgk_2d", _all(RUNS), _set(cgk_1D=lambda t: t.reshape(1, -1))),
        Row("cgk_float32", _all(RAISES), _set(cgk_1D=lambda t: t.astype(np.float32))),
        Row("cgk_misaligned", _all(MISALIGNED), _set(cgk_1D=misaligned)),
        Row(
            "cgk_nan_entry",
            _all(RUNS),
            _set(cgk_1D=lambda t: np.where(np.arange(t.size) == 3, np.nan, t)),
        ),
        Row(
            "cgk_one_short_linear",
            _all(RUNS),
            _set(cgk_1D=lambda t: t[:-1].copy()),
            "os * (S // 2 + 1) - 1 values: the linear lookup reads at most index os * (S // 2) + os // 2 + 1",
        ),
        Row(
            "cgk_short_linear",
            _all(UNDEFINED),
            _set(cgk_1D=_short("cgk_1D", 9, (0.25, 0.75))),
            "os * (S // 2) + 1 values",
            pads=True,
        ),
        Row(
            "cgk_minimal_nearest_os1",
            _all(RUNS),
            _set(**nearest_os1, cgk_1D=kernel_table(7, 1, 0)),
            "S // 2 + 2 values: the sample at offset +0.5 reads index S // 2 + 1",
        ),
        Row(
            "cgk_production_nearest_os1",
            _all(UNDEFINED),
            _set(
                **nearest_os1,
                cgk_1D=lambda t, call, fill: _keep("cgk_1D", 0, 4, (0.25, 0.75))(
                    t[:4], call, fill
                ),
            ),
            "os * (S // 2 + 1) values at os = 1: the sample at offset +0.5 reads one past the end",
            pads=True,
        ),
        # the scalars
        Row("support_0", _all(RUNS), _set(support=0)),
        Row(
            "support_negative",
            _all(UNDEFINED),
            _set(support=-1),
            "std::vector(-1) throws std::length_error: ValueError at one thread, an abort at more",
            run=False,
        ),
        Row(
            "support_129",
            _all(RUNS),
            _set(support=129, cgk_1D=kernel_table(129, 10, 1)),
        ),
        Row("support_float", _all(RAISES), _set(support=7.0)),
        Row(
            "support_numpy_float32",
            _all(CASTS),
            _set(support=np.float32(7.0)),
            "pybind11 takes it by int()",
        ),
        Row(
            "oversampling_0_linear",
            _all(UNDEFINED),
            _set(oversampling=0, cgk_1D=_keep("cgk_1D", 1, 0, (0.25, 0.75))),
            "the linear lookup reads cgk_1D[-1]",
            pads=True,
        ),
        Row(
            "oversampling_0_nearest",
            _all(RUNS),
            _set(oversampling=0, interpolation=0),
            "every kernel value is cgk_1D[0]",
        ),
        Row(
            "oversampling_2pow20_plus_1",
            _all(RUNS),
            _set(
                support=1, oversampling=2**20 + 1, cgk_1D=kernel_table(1, 2**20 + 1, 1)
            ),
            "above grid=fast's static limit (8 MB table)",
        ),
        Row("interpolation_2", _all(RUNS), _set(interpolation=2), "nearest"),
        Row("interpolation_minus_1", _all(RUNS), _set(interpolation=-1), "nearest"),
        Row("interpolation_float", _all(RAISES), _set(interpolation=1.0)),
        Row("threads_string", _all(RAISES), _set(processing_function_threads="x")),
        Row("threads_float", _all(RAISES), _set(processing_function_threads=1.0)),
        Row("threads_2pow31", _all(RAISES), _set(processing_function_threads=2**31)),
        Row("threads_6", _all(RUNS), _set(processing_function_threads=6)),
        Row("threads_0", _all(RUNS), _set(processing_function_threads=0)),
        Row("threads_minus_1", _all(RUNS), _set(processing_function_threads=-1)),
        # n_uv and delta_lm
        Row("n_uv_list", _all(CASTS), _set(n_uv=lambda n: n.tolist())),
        Row("n_uv_int32", _all(CASTS), _set(n_uv=lambda n: n.astype(np.int32))),
        Row("n_uv_float", _all(CASTS), _set(n_uv=lambda n: n + 0.5)),
        Row("n_uv_string", _all(RAISES), _set(n_uv="x")),
        Row(
            "delta_lm_float32",
            _all(CASTS),
            _set(delta_lm=lambda d: d.astype(np.float32)),
        ),
        Row("delta_lm_list", _all(CASTS), _set(delta_lm=lambda d: d.tolist())),
        Row("delta_lm_3", _all(RAISES), _set(delta_lm=lambda d: np.append(d, 1.0))),
        Row("delta_lm_2d", _all(RAISES), _set(delta_lm=lambda d: d.reshape(1, 2))),
        Row(
            "delta_lm_size_1",
            _all(RAISES),
            _set(delta_lm=_short("delta_lm", 1, (-1 / 32, -1 / 64))),
            "refused before it is read (main 3fc0a6e7; it was read past its end)",
        ),
        # empty calls
        Row("no_rows", _all(RUNS), _empty_rows),
        Row("no_polarizations", _all(RUNS), _no_pols),
        Row("no_channels", _all(RUNS), _no_chans, "frequency_coord is not read"),
        Row(
            "no_rows_frequency_coord_short",
            _all(UNDEFINED),
            _no_rows_and(
                "frequency_coord", _short("frequency_coord", 1, (2 * C, 1.5 * C))
            ),
            "read past its end before the return on no rows; nothing is written",
            run=False,
            pads=True,
        ),
        Row(
            "no_rows_delta_lm_size_1",
            _all(RAISES),
            _no_rows_and("delta_lm", _short("delta_lm", 1, (-1 / 32, -1 / 64))),
            "refused before it is read (main 3fc0a6e7); nothing is written",
        ),
    ]
    names = [row.name for row in rows]
    assert len(names) == len(set(names)), names
    return rows


#: The decline corpus (see :class:`Row`): about 80 calls of each entry.
CORPUS = _corpus()


def corpus(entry):
    """The rows of :data:`CORPUS` that apply to ``entry``."""
    return [row for row in CORPUS if entry in row.labels]


# ---------------------------------------------------------------- subset rule
def check_subset(entry, calls, gpu_takes=None, fast_takes=None):
    """The violations of **gpu takes => fast takes => the reference runs it as
    given** over ``calls``: an iterable of ``(name, make)``, ``make()`` giving
    a fresh :class:`Call` of ``entry`` (each predicate gets its own).

    ``gpu_takes(call)`` and ``fast_takes(call)`` say whether an implementation
    runs the call with its own kernel (fast: its path is ``"fast"``; gpu: its
    binding takes it and it is not routed to the CPU, at a floor of 0); either
    may be None (not built). The third link is :func:`classify` in
    :data:`TAKEN_OK`. Returns ``["<name>: <violation>", ...]`` (empty: the
    rule holds).
    """
    violations = []
    for name, make in calls:
        label, reason = classify(make())
        fast = None if fast_takes is None else bool(fast_takes(make()))
        gpu = None if gpu_takes is None else bool(gpu_takes(make()))
        if gpu and fast is False:
            violations.append(f"{name}: gpu takes it and fast declines it")
        for impl, takes in (("gpu", gpu), ("fast", fast)):
            if takes and label not in TAKEN_OK:
                violations.append(
                    f"{name}: {impl} takes a call the reference {label} ({reason})"
                )
    return violations


def corpus_calls(entry):
    """``(name, make)`` of the corpus rows of ``entry``, for :func:`check_subset`."""
    return [(row.name, lambda row=row: row.call(entry)) for row in corpus(entry)]
