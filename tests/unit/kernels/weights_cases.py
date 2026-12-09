"""Imaging-weight cases and the decline corpus.

One module for the tests of every implementation of the ``weights`` kernel
(``weights=fast``, ``weights=gpu``), so that they use the same calls and the
same corpus, labelled from main's #460 binding of the reference
(``imaging_setup/imaging_weighting/grid_imaging_weights_cpp/python/bindings.cpp``):

* :func:`random_case` builds a call of either entry (:class:`Case`) from a
  seed and its shape: random uv positions over the grid (``spread`` times
  the half grid; past it above 1), the continuum (all channels on one plane)
  or cube maps, float32 or float64 grids, either cell rule, special values
  (NaN positions and weights, infinities, signed zeros, subnormals, NaN
  cells with payloads and -0 cells on cells that the samples reach, NaN,
  infinite and subnormal densities on cells that the degrid reads, quiet NaN
  payloads in float32 weights) and arrays at misaligned addresses;
* :func:`exact_case` places samples on chosen positions exactly (the uv scale
  is a power of two, so ``u = uvw * scale`` is exact): cell edges at
  ``k + 0.5`` and ``k``, the grid's first and last cells and just past them,
  the centre (where the direct and conjugate cells coincide) and hot spots;
* :data:`DECLINES` holds the calls that an implementation must decline, each
  with the rule it breaks (the reason of ``_weights_blocked``) and what the
  reference does with it (``"raises"``, ``"converts"`` an argument into a
  copy, ``"writes and raises"`` for a NaN Briggs factor that it reads (it
  raises; some main versions write earlier elements first), ``"runs"`` with
  memory shared between a written array and another argument, or
  ``"warns"``: a float32 weights array with a signalling NaN, whose float64
  copy NumPy reports as its error policy says);
* :func:`reached_cells` gives the cells that a case's samples reach, where
  the special values are placed;
* every array of a case lives in a parent byte buffer with guard bytes on
  both sides (:attr:`Case.storage`), so that a test compares everything the
  call may touch: :func:`same_bytes`.

The calls are small (grids of at most 128 x 128, at most 60,000 samples).
"""

import dataclasses
import pickle

import numpy as np

#: The speed of light of the reference (``grid_imaging_weights.cpp:12``).
C = 299792458.0
INT_MAX = 2**31 - 1

ENTRIES = ("grid_imaging_weights", "degrid_imaging_weights")
#: The parameters of each entry, in the binding's order.
PARAMETERS = {
    "grid_imaging_weights": (
        "grid",
        "sum_weight",
        "uvw",
        "frequency_coord",
        "chan_map",
        "data_weights",
        "n_uv",
        "delta_lm",
        "processing_function_threads",
        "truncate_uv_cells",
    ),
    "degrid_imaging_weights": (
        "imaging_weight",
        "grid_imaging_weight",
        "briggs_factors",
        "uvw",
        "frequency_coord",
        "chan_map",
        "pol_map",
        "data_weight",
        "n_uv",
        "delta_lm",
        "processing_function_threads",
        "truncate_uv_cells",
    ),
}
#: The arrays each entry writes.
WRITTEN = {
    "grid_imaging_weights": ("grid", "sum_weight"),
    "degrid_imaging_weights": ("imaging_weight",),
}
GUARD = 64  # guard bytes on each side of an array's storage
FILL = 0xA5  # their value
SNAN = 0x7FF0000000000001
QNAN_PAYLOAD = 0x7FF8000000ABCDEF

#: Reasons of the fast extension's rules (``python/bindings.cpp``).
BINDING = "rule 1: arguments"
GRID_TYPE = "rule 2: grid type"
OUTPUT_TYPE = "rule 2: output type"
ARRAY_TYPE = "rule 2: array type"
CAST = "rule 2: n_uv or delta_lm"
SCALAR = "rule 2: int or bool argument"
DIMENSIONS = "rule 3: dimensions"
CONTIGUOUS = "rule 3: C-contiguity"
COUNT = "rule 3: element count"
WRITABLE = "rule 3: read-only output"
INT_RANGE = "rule 3: int range"
SHAPE = "rule 3: shapes"
MAP_VALUE = "rule 3: map values"
BRIGGS = "rule 4: NaN Briggs factor"
TRAPS = "rule 4: floating-point traps"
SIGNALLING_NAN = "rule 4: signalling NaN weights"
OVERLAP = "rule 5: overlap"
SCRATCH = "rule 6: scratch"
THREAD_START = "rule 6: thread start"


def placed(array, offset=0, rng=None):
    """A copy of ``array`` (C order, the same dtype object) in a parent byte
    buffer of its bytes plus ``GUARD`` guard bytes of ``FILL`` on each side,
    at ``offset`` bytes past a 64-byte boundary (so a nonzero offset below
    its item size misaligns it). Returns ``(view, parent)``."""
    array = np.asarray(array)
    parent = np.full(array.nbytes + 2 * GUARD + 64, FILL, np.uint8)
    start = (-parent.ctypes.data) % 64 + GUARD + offset
    start = start if start + array.nbytes <= parent.size - GUARD else start - 64
    raw = parent[start : start + array.nbytes]
    view = raw.view(array.dtype) if array.nbytes else np.empty(0, array.dtype)
    view = view.reshape(array.shape)
    if array.nbytes:
        view[...] = array
    return view, parent[start - GUARD : start + array.nbytes + GUARD]


@dataclasses.dataclass
class Case:
    """A call of ``entry`` by keyword (``kwargs``); ``storage`` holds the
    parent buffers of its arrays, by name (see :func:`placed`)."""

    entry: str
    kwargs: dict
    storage: dict = dataclasses.field(default_factory=dict)
    name: str = ""

    def args(self):
        """The call by position, every parameter given in the binding's order
        (the keywords it does not hold as keywords)."""
        names = PARAMETERS[self.entry]
        return tuple(self.kwargs[n] for n in names if n in self.kwargs)

    def snapshot(self):
        """The bytes of every storage buffer (guards included) and of every
        array argument, by name."""
        out = {f"storage:{k}": v.tobytes() for k, v in self.storage.items()}
        for k, v in self.kwargs.items():
            if isinstance(v, np.ndarray):
                out[k] = v.tobytes()
        return out


def same_bytes(a, b):
    """The names whose bytes differ between two snapshots (``[]``: none)."""
    return sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))


def _put(case, name, array, offset):
    view, parent = placed(array, offset)
    case.kwargs[name] = view
    case.storage[name] = parent


def reached_cells(case, pols=(0,)):
    """The flat indices into the density grid of ``case`` of the cells its
    samples reach, by the reference's expressions in NumPy (a guide for
    placing special values and for the corpus's self-checks, not an oracle):
    the gridder's cells that receive a weight (both cells of a sample under
    nearest, each one in bounds under truncation; NaN weights not excluded),
    or the degrid's density cells that it reads (the direct cell, on
    polarizations ``pols``)."""
    k = case.kwargs
    grid_entry = case.entry == "grid_imaging_weights"
    density = k["grid" if grid_entry else "grid_imaging_weight"]
    _, n_pol_g, m_u, m_v = density.shape
    frequency = np.asarray(k["frequency_coord"], np.float64)
    delta = np.asarray(k["delta_lm"], np.float64)
    uvw = np.asarray(k["uvw"], np.float64)
    truncate = bool(k["truncate_uv_cells"])
    with np.errstate(all="ignore"):
        u = uvw[:, :, None, 0] * (-(frequency * delta[0] * m_u) / C)
        v = uvw[:, :, None, 1] * (-(frequency * delta[1] * m_v) / C)
        plane = np.broadcast_to(np.asarray(k["chan_map"], np.int64), u.shape)
        placed = []
        for pu, pv in ((u, v), (-u, -v)):
            pu, pv = pu + m_u // 2, pv + m_v // 2
            if truncate:
                ui, vi = np.trunc(pu), np.trunc(pv)
                ok = (ui > 0) & (ui < m_u) & (vi > 0) & (vi < m_v)
            else:
                ui, vi = np.floor(pu + 0.5), np.floor(pv + 0.5)
                ok = (ui >= 0) & (ui < m_u) & (vi >= 0) & (vi < m_v)
            placed.append((ui, vi, ok & ~(np.isnan(u) | np.isnan(v))))
    (ud, vd, okd), (uc, vc, okc) = placed
    if not truncate:  # nearest: both cells or neither
        okd = okc = okd & okc
    sets = [(ud, vd, okd)] if not grid_entry else [(ud, vd, okd), (uc, vc, okc)]
    cells = [
        ((plane[ok] * n_pol_g + p) * m_u + ui[ok].astype(np.int64)) * m_v
        + vi[ok].astype(np.int64)
        for ui, vi, ok in sets
        for p in pols
    ]
    return np.unique(np.concatenate(cells)) if cells else np.empty(0, np.int64)


def _on_reached(rng, case, count, pols=(0,)):
    """``count`` distinct cells that ``case``'s samples reach (fewer when
    fewer are reached), in random order."""
    reached = reached_cells(case, pols)
    return rng.permutation(reached)[: min(count, reached.size)]


def random_case(
    seed,
    entry="grid_imaging_weights",
    *,
    n_time=3,
    n_baseline=40,
    n_vis_chan=4,
    n_pol=2,
    n_chan_g=2,
    n_pol_g=1,
    plane=(64, 60),
    grid_dtype=np.float64,
    truncate=False,
    continuum=False,
    spread=0.6,
    special=False,
    offsets=0,
    threads=1,
    n_pol_out=1,
    accumulate=True,
    weights_dtype=np.float64,
    signalling=False,
):
    """A call of ``entry`` with random positions over ``spread`` times the
    half grid (past it, so that some fall off, above 1), weights in [0.5, 2),
    and with ``special`` the special values of the module docstring (with
    ``signalling``, the float32 weights' NaN payloads include a signalling
    NaN, which the implementations decline: rule 4). ``offsets`` is the byte
    offset of every array (an int) or a dict of offsets by name.
    ``continuum`` maps every channel to plane 0; otherwise channel c maps to
    plane ``c % n_chan_g``. ``accumulate``: the grid (or the degrid's
    ``imaging_weight``) starts with nonzero values."""
    rng = np.random.default_rng(seed)
    m_u, m_v = plane
    frequency = np.linspace(1.0e9, 1.4e9, n_vis_chan)
    delta_lm = np.array([-1.0 / m_u, 1.0 / m_v]) * 2.0e-3
    # |u_pix| = |uvw| * f * |dl| * m / c, up to spread * m / 2 (|dl| = 2e-3 / m)
    f_max = frequency.max() if frequency.size else 1.0e9
    reach = spread * 0.5 * C / (f_max * np.abs(delta_lm))
    uvw = rng.uniform(-1.0, 1.0, (n_time, n_baseline, 3))
    uvw[..., :2] *= reach
    weights = rng.uniform(0.5, 2.0, (n_time, n_baseline, n_vis_chan, n_pol))
    if continuum:
        chan_map = np.zeros(n_vis_chan, np.int64)
    else:
        chan_map = np.arange(n_vis_chan, dtype=np.int64) % n_chan_g
    if special:
        flat = uvw.reshape(-1, 3)
        flat[
            rng.choice(flat.shape[0], max(1, flat.shape[0] // 20), replace=False), 0
        ] = np.nan
        flat[
            rng.choice(flat.shape[0], max(1, flat.shape[0] // 30), replace=False), 1
        ] = np.nan
        w0 = weights[..., 0].reshape(-1)
        picks = rng.choice(w0.size, min(w0.size, 60), replace=False)
        values = [
            np.nan,
            np.inf,
            -np.inf,
            -0.0,
            0.0,
            5e-324,
            -5e-324,
            1e308,
            3.4e38,
            -2.5,
        ]
        w0[picks] = np.resize(values, picks.size)
    if np.dtype(weights_dtype) != np.float64:
        with np.errstate(over="ignore"):
            weights = weights.astype(weights_dtype)
        if special and np.dtype(weights_dtype) == np.float32:
            # NaNs with payloads (quiet ones of both signs, which the reference's
            # float64 copy widens with their bits kept; with `signalling`, a
            # signalling one, whose widening NumPy reports: declined, rule 4)
            first = 0x7FA00001 if signalling else 0x7FC0ABCD
            bits = weights.view(np.uint32).reshape(-1)
            bits[rng.choice(bits.size, 6, replace=False)] = [first, 0xFFC12345] * 3
    case = Case(entry, {}, name=f"random {seed} {entry}")
    off = (
        (lambda n: offsets.get(n, 0))
        if isinstance(offsets, dict)
        else (lambda n: offsets)
    )
    density_name = "grid" if entry == "grid_imaging_weights" else "grid_imaging_weight"

    def reached(density, count, pols=(0,)):
        """``count`` cells (at most) that the samples reach, for special values."""
        where = Case(
            entry,
            {
                density_name: density,
                "uvw": uvw,
                "frequency_coord": frequency,
                "delta_lm": delta_lm,
                "chan_map": chan_map,
                "truncate_uv_cells": truncate,
            },
        )
        return _on_reached(rng, where, count, pols)

    if entry == "grid_imaging_weights":
        grid = np.zeros((n_chan_g, n_pol_g, m_u, m_v), grid_dtype)
        sum_weight = np.zeros((n_chan_g, n_pol_g))
        if accumulate:
            grid[...] = rng.uniform(0.0, 3.0, grid.shape)
            sum_weight[...] = rng.uniform(0.0, 10.0, sum_weight.shape)
        if special:
            # NaN cells with payloads and -0 cells where samples add (H1 of
            # review round 1: so that their propagation is exercised)
            bits = grid.view(np.uint64 if grid.dtype == np.float64 else np.uint32)
            nan = QNAN_PAYLOAD if grid.dtype == np.float64 else 0x7FC0ABCD
            cells = reached(grid, 16)
            bits.reshape(-1)[cells[::2]] = nan
            grid.reshape(-1)[cells[1::2]] = -0.0
            sum_weight.reshape(-1)[0] = -0.0
        arrays = dict(
            grid=grid,
            sum_weight=sum_weight,
            uvw=uvw,
            frequency_coord=frequency,
            chan_map=chan_map,
            data_weights=weights,
        )
    else:
        density = rng.uniform(0.0, 50.0, (n_chan_g, n_pol_g, m_u, m_v)).astype(
            grid_dtype
        )
        density.reshape(-1)[
            rng.choice(density.size, density.size // 10, replace=False)
        ] = 0.0
        briggs = np.stack(
            [
                rng.uniform(0.01, 0.2, (n_chan_g, n_pol_g)),
                rng.uniform(0.5, 2.0, (n_chan_g, n_pol_g)),
            ]
        )
        pol_map = (np.arange(n_pol_out, dtype=np.int64) * 7 + seed) % max(n_pol_g, 1)
        if special:
            # NaN, infinite and subnormal densities where the degrid reads
            cells = reached(density, 24, tuple(sorted(set(pol_map.tolist()))))
            density.reshape(-1)[cells[0::4]] = np.nan
            density.reshape(-1)[cells[1::4]] = np.nan
            density.reshape(-1)[cells[2::4]] = np.inf
            density.reshape(-1)[cells[3::4]] = 1e-45
            briggs[0].reshape(-1)[0] = np.inf
            briggs[1].reshape(-1)[-1] = -0.0
        out = np.full(weights.shape, -7.0) if accumulate else np.zeros(weights.shape)
        arrays = dict(
            imaging_weight=out,
            grid_imaging_weight=density,
            briggs_factors=briggs,
            uvw=uvw,
            frequency_coord=frequency,
            chan_map=chan_map,
            pol_map=pol_map.astype(np.int64),
            data_weight=weights,
        )
    for name, array in arrays.items():
        _put(case, name, array, off(name))
    case.kwargs["n_uv"] = np.array(plane, np.int64)
    case.kwargs["delta_lm"] = delta_lm
    case.kwargs["processing_function_threads"] = threads
    case.kwargs["truncate_uv_cells"] = truncate
    return case


#: The uv scales of :func:`exact_case`'s channels: ``-(f * dl * m) / c`` is
#: exact for ``f = k c`` and ``dl = 1 / m`` (m a power of two).
EXACT_FREQUENCIES = (C, 0.5 * C, 2.0 * C)


def exact_case(
    entry,
    positions,
    *,
    plane=(16, 16),
    truncate=False,
    grid_dtype=np.float64,
    weights=None,
    n_pol=1,
    n_chan_g=1,
):
    """A call whose samples sit at the pixel positions ``positions`` (a list
    of ``(u_pos, v_pos)``, the reference's ``u + m_u // 2``), one baseline
    each at one time and channel 0 (uv scale -1, exact), with ``weights``
    (default 1.0, 1.5, 2.0, ...)."""
    m_u, m_v = plane
    n = len(positions)
    uv = np.array(positions, float).reshape(n, 2) - np.array([m_u // 2, m_v // 2])
    uvw = np.zeros((1, n, 3))
    uvw[0, :, :2] = -uv  # scale -1: u = -uvw
    if weights is None:
        weights = 1.0 + 0.5 * np.arange(n)
    data = np.zeros((1, n, 1, n_pol))
    data[0, :, 0, :] = np.asarray(weights, float)[:, None]
    case = Case(entry, {}, name=f"exact {entry} {positions[:3]}...")
    common = dict(
        uvw=uvw,
        frequency_coord=np.array([EXACT_FREQUENCIES[0]]),
        chan_map=np.zeros(1, np.int64),
    )
    if entry == "grid_imaging_weights":
        arrays = dict(
            grid=np.zeros((n_chan_g, 1, m_u, m_v), grid_dtype),
            sum_weight=np.zeros((n_chan_g, 1)),
            data_weights=data,
            **common,
        )
    else:
        density = np.arange(1, n_chan_g * m_u * m_v + 1, dtype=grid_dtype).reshape(
            n_chan_g, 1, m_u, m_v
        )
        arrays = dict(
            imaging_weight=np.full(data.shape, -7.0),
            grid_imaging_weight=density,
            briggs_factors=np.stack(
                [np.full((n_chan_g, 1), 0.25), np.full((n_chan_g, 1), 1.0)]
            ),
            pol_map=np.zeros(1, np.int64),
            data_weight=data,
            **common,
        )
    for name, array in arrays.items():
        _put(case, name, array, 0)
    case.kwargs["n_uv"] = np.array(plane, np.int64)
    case.kwargs["delta_lm"] = np.array([1.0 / m_u, 1.0 / m_v])
    case.kwargs["processing_function_threads"] = 1
    case.kwargs["truncate_uv_cells"] = truncate
    return case


def edge_positions(m=16):
    """Pixel positions at the cell edges and the grid's borders (see
    :func:`exact_case`): for nearest, ``k + 0.5`` rounds up; ``-0.5`` and
    ``m - 0.5`` are the first positions off the grid; for truncation, cell 0
    is skipped and ``m - 1 + 0.75`` is its last cell."""
    c = m // 2
    us = [
        -0.75,
        -0.5,
        -0.25,
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
        c - 0.5,
        c - 0.25,
        c,
        c + 0.25,
        c + 0.5,
        m - 1.5,
        m - 1.0,
        m - 0.75,
        m - 0.5,
        m - 0.25,
        m,
        m + 0.5,
    ]
    return [(u, v) for u in us for v in (c + 0.25, 0.5, m - 0.5, 0.0)]


def hot_spot(entry, n=600, *, truncate=False, grid_dtype=np.float64):
    """``n`` samples on one cell and its conjugate, and a few others."""
    rng = np.random.default_rng(7)
    positions = [(9.25, 4.75)] * n + [tuple(p) for p in rng.uniform(0.0, 15.9, (40, 2))]
    weights = rng.uniform(0.25, 4.0, len(positions))
    return exact_case(
        entry, positions, truncate=truncate, grid_dtype=grid_dtype, weights=weights
    )


def taken_cases():
    """The corpus of calls that every implementation takes (path ``"fast"``
    for ``weights=fast``): ``(name, builder)``, each builder making a fresh
    :class:`Case`."""
    rows = []
    for entry in ENTRIES:
        for truncate in (False, True):
            for dtype in (np.float64, np.float32):
                tag = f"{entry[:4]} {'trunc' if truncate else 'near'} {np.dtype(dtype).name}"
                rows += [
                    (
                        f"{tag} random",
                        lambda e=entry, t=truncate, d=dtype: random_case(
                            11, e, truncate=t, grid_dtype=d
                        ),
                    ),
                    (
                        f"{tag} special",
                        lambda e=entry, t=truncate, d=dtype: random_case(
                            12, e, truncate=t, grid_dtype=d, special=True
                        ),
                    ),
                    (
                        f"{tag} continuum",
                        lambda e=entry, t=truncate, d=dtype: random_case(
                            13,
                            e,
                            truncate=t,
                            grid_dtype=d,
                            continuum=True,
                            n_vis_chan=7,
                            n_chan_g=1,
                        ),
                    ),
                    (
                        f"{tag} edges",
                        lambda e=entry, t=truncate, d=dtype: exact_case(
                            e, edge_positions(), truncate=t, grid_dtype=d
                        ),
                    ),
                    (
                        f"{tag} hot spot",
                        lambda e=entry, t=truncate, d=dtype: hot_spot(
                            e, truncate=t, grid_dtype=d
                        ),
                    ),
                    (
                        f"{tag} misaligned",
                        lambda e=entry, t=truncate, d=dtype: random_case(
                            14, e, truncate=t, grid_dtype=d, special=True, offsets=3
                        ),
                    ),
                ]
        rows += [
            (
                f"{entry[:4]} 4 pols, 2 planes of 2 pols",
                lambda e=entry: random_case(
                    15, e, n_pol=4, n_chan_g=2, n_pol_g=2, n_pol_out=4
                ),
            ),
            (
                f"{entry[:4]} 1 pol, 3 planes",
                lambda e=entry: random_case(16, e, n_pol=1, n_chan_g=3, n_vis_chan=6),
            ),
            (
                f"{entry[:4]} fresh outputs",
                lambda e=entry: random_case(17, e, accumulate=False),
            ),
            (
                f"{entry[:4]} odd plane 33 x 17",
                lambda e=entry: random_case(18, e, plane=(33, 17)),
            ),
            (
                f"{entry[:4]} 1 x 1 plane",
                lambda e=entry: random_case(19, e, plane=(1, 1), spread=0.01),
            ),
            (f"{entry[:4]} no times", lambda e=entry: random_case(20, e, n_time=0)),
            (
                f"{entry[:4]} no baselines",
                lambda e=entry: random_case(21, e, n_baseline=0),
            ),
            (
                f"{entry[:4]} no channels",
                lambda e=entry: random_case(22, e, n_vis_chan=0),
            ),
            (f"{entry[:4]} threads 0", lambda e=entry: random_case(23, e, threads=0)),
            (f"{entry[:4]} threads -3", lambda e=entry: random_case(24, e, threads=-3)),
            (
                f"{entry[:4]} equal dtypes",
                lambda e=entry: equal_dtypes(random_case(25, e)),
            ),
            (
                f"{entry[:4]} lists for n_uv and delta_lm",
                lambda e=entry: _changed(
                    random_case(26, e),
                    n_uv=[64, 60],
                    delta_lm=[-2.0e-3 / 64, 2.0e-3 / 60],
                ),
            ),
            (
                f"{entry[:4]} float32 delta_lm",
                lambda e=entry: _changed(
                    random_case(27, e),
                    delta_lm=np.array([-2.0e-3 / 64, 2.0e-3 / 60], np.float32),
                ),
            ),
            (
                f"{entry[:4]} truncate numpy bool",
                lambda e=entry: _changed(
                    random_case(28, e), truncate_uv_cells=np.bool_(True)
                ),
            ),
            (
                f"{entry[:4]} truncate None",
                lambda e=entry: _changed(random_case(28, e), truncate_uv_cells=None),
            ),
            (
                f"{entry[:4]} numpy int threads",
                lambda e=entry: _changed(
                    random_case(29, e), processing_function_threads=np.int32(3)
                ),
            ),
            (
                f"{entry[:4]} large",
                lambda e=entry: random_case(
                    30,
                    e,
                    n_time=6,
                    n_baseline=1000,
                    n_vis_chan=8,
                    plane=(128, 128),
                    special=True,
                ),
            ),
            (
                f"{entry[:4]} spread past the grid",
                lambda e=entry: random_case(38, e, spread=1.2, special=True),
            ),
            (
                f"{entry[:4]} spread past the grid, truncate",
                lambda e=entry: random_case(
                    39, e, spread=1.2, special=True, truncate=True, n_baseline=200
                ),
            ),
        ]
    rows += [
        (
            "degr pol prefix 0",
            lambda: random_case(31, "degrid_imaging_weights", n_pol_out=0),
        ),
        (
            "degr pol prefix 1 of 4",
            lambda: random_case(
                32, "degrid_imaging_weights", n_pol=4, n_pol_g=3, n_pol_out=1
            ),
        ),
        (
            "degr pol permuted",
            lambda: _changed(
                random_case(
                    33, "degrid_imaging_weights", n_pol=2, n_pol_g=2, n_pol_out=2
                ),
                pol_map=np.array([1, 0], np.int64),
            ),
        ),
        ("degr zero denominators", lambda: zero_denominators()),
        (
            "grid infinities on one cell",
            lambda: exact_case(
                "grid_imaging_weights",
                [(5.0, 5.0)] * 4,
                weights=[np.inf, 1.0, -np.inf, 2.0],
            ),
        ),
        (
            "grid float32 overflow",
            lambda: exact_case(
                "grid_imaging_weights",
                [(5.0, 5.0)] * 3,
                grid_dtype=np.float32,
                weights=[3.0e38, 3.0e38, -1.0e39],
            ),
        ),
        (
            "grid subnormal float32",
            lambda: exact_case(
                "grid_imaging_weights",
                [(6.0, 3.0)] * 3,
                grid_dtype=np.float32,
                weights=[1e-46, 1e-45, -2e-45],
            ),
        ),
    ]
    # a float32 data_weights (data_weight), which the reference converts into a
    # float64 copy and the implementations read in place (D-L7-11)
    for entry in ENTRIES:
        rows += [
            (
                f"{entry[:4]} float32 data weights",
                lambda e=entry: random_case(
                    35, e, weights_dtype=np.float32, special=True
                ),
            ),
            (
                f"{entry[:4]} float32 data weights misaligned",
                lambda e=entry: random_case(
                    36, e, weights_dtype=np.float32, special=True, offsets=2
                ),
            ),
            (
                f"{entry[:4]} float32 data weights, truncate, float32 grid",
                lambda e=entry: random_case(
                    37,
                    e,
                    weights_dtype=np.float32,
                    truncate=True,
                    grid_dtype=np.float32,
                ),
            ),
        ]
    # NumPy calls an array with a size-1 axis of any stride C-contiguous and exports
    # its buffer with C strides, so the reference takes it (require_c_contiguous)
    for entry in ENTRIES:
        density = "grid" if entry == "grid_imaging_weights" else "grid_imaging_weight"
        weights = "data_weights" if entry == "grid_imaging_weights" else "data_weight"
        rows += [
            (
                f"{entry[:4]} {density} size-1 axis of stride 0",
                lambda e=entry, d=density: _changed(
                    random_case(34, e),
                    **{d: _odd_size_one(random_case(34, e).kwargs[d])},
                ),
            ),
            (
                f"{entry[:4]} {weights} size-1 axis of stride 0",
                lambda e=entry, w=weights: _odd_weights(e, w),
            ),
        ]
    return rows


def zero_denominators():
    """A degrid whose denominators ``a G + b`` are 0, inf and NaN (inf - inf)."""
    case = exact_case("degrid_imaging_weights", [(3.0, 3.0), (4.0, 4.0), (5.0, 5.0)])
    density = case.kwargs["grid_imaging_weight"]
    density[0, 0, 3, 3], density[0, 0, 4, 4], density[0, 0, 5, 5] = 4.0, np.inf, 1.0
    briggs = case.kwargs["briggs_factors"]
    briggs[0, 0, 0], briggs[1, 0, 0] = -0.25, 1.0  # -0.25 * 4 + 1 = 0
    case.kwargs["data_weight"][0, 2, 0, 0] = np.inf
    return case


def _changed(case, **changes):
    case.kwargs.update(changes)
    return case


def equal_dtypes(case):
    """``case`` with each array viewed as an equal copy of its dtype (as
    unpickling makes it), not NumPy's own descriptor."""
    for name, value in list(case.kwargs.items()):
        if isinstance(value, np.ndarray):
            case.kwargs[name] = value.view(pickle.loads(pickle.dumps(value.dtype)))
    return case


# ---------------------------------------------------------------------- declines
def _base(entry, seed=40):
    return random_case(seed, entry)


def _replace(entry, name, value, seed=40):
    case = _base(entry, seed)
    case.kwargs[name] = value(case.kwargs[name]) if callable(value) else value
    return case


def _swapped(array):
    return array.astype(array.dtype.newbyteorder("S"))


def _readonly(array):
    array = array.copy()
    array.flags.writeable = False
    return array


def _oversized_empty_grid(dtype=np.float64):
    """main's ``_logical_oversized_empty_grid``: zero elements, channel axis
    beyond int."""
    base = np.empty(0, dtype=dtype)
    return np.lib.stride_tricks.as_strided(
        base,
        shape=(INT_MAX + 1, 1, 0, 1),
        strides=(0, 0, base.itemsize, base.itemsize),
        writeable=True,
    )


def _shared_grid_and_sum(entry):
    case = _base(entry)
    grid = case.kwargs["grid"]
    case.kwargs["sum_weight"] = grid.reshape(-1)[
        : case.kwargs["sum_weight"].size
    ].reshape(case.kwargs["sum_weight"].shape)
    return case


def _weights_inside_grid(entry):
    case = _base(entry)
    weights = case.kwargs["data_weights"]
    grid = case.kwargs["grid"]
    case.kwargs["data_weights"] = grid.reshape(-1)[: weights.size].reshape(
        weights.shape
    )
    return case


def _in_place_degrid(entry):
    case = _base(entry)
    case.kwargs["imaging_weight"] = case.kwargs["data_weight"]
    return case


def _nan_briggs(entry, where):
    case = random_case(41, entry, n_chan_g=2, n_pol_g=2, n_pol=2, n_pol_out=2)
    case.kwargs["briggs_factors"][where] = np.nan
    return case


def _declines(entry):
    grid_entry = entry == "grid_imaging_weights"
    out_name = "grid" if grid_entry else "imaging_weight"
    density = "grid" if grid_entry else "grid_imaging_weight"
    weights = "data_weights" if grid_entry else "data_weight"
    n_params = len(PARAMETERS[entry])
    rows = [
        # rule 1
        (
            "too many positionals",
            BINDING,
            "raises",
            lambda: _positional(entry, extra=1),
        ),
        ("unknown keyword", BINDING, "raises", lambda: _replace(entry, "isa", "best")),
        ("missing uvw", BINDING, "raises", lambda: _dropped(entry, "uvw")),
        ("given twice", BINDING, "raises", lambda: _positional(entry, twice=True)),
        # rule 2
        (
            f"{density} a list",
            GRID_TYPE,
            "raises",
            lambda: _replace(entry, density, lambda a: a.tolist()),
        ),
        (
            f"{density} int64",
            GRID_TYPE,
            "raises",
            lambda: _replace(entry, density, lambda a: a.astype(np.int64)),
        ),
        (
            f"{density} byte-swapped",
            GRID_TYPE,
            "raises",
            lambda: _replace(entry, density, _swapped),
        ),
        (
            f"{density} float16",
            GRID_TYPE,
            "raises",
            lambda: _replace(entry, density, lambda a: a.astype(np.float16)),
        ),
        (
            "uvw float32",
            ARRAY_TYPE,
            "converts",
            lambda: _replace(entry, "uvw", lambda a: a.astype(np.float32)),
        ),
        (
            "uvw byte-swapped",
            ARRAY_TYPE,
            "converts",
            lambda: _replace(entry, "uvw", _swapped),
        ),
        (
            "uvw Fortran order",
            ARRAY_TYPE,
            "converts",
            lambda: _replace(entry, "uvw", np.asfortranarray),
        ),
        (
            "uvw a list",
            ARRAY_TYPE,
            "converts",
            lambda: _replace(entry, "uvw", lambda a: a.tolist()),
        ),
        (
            "uvw complex",
            ARRAY_TYPE,
            "raises",
            lambda: _replace(entry, "uvw", lambda a: a.astype(np.complex128)),
        ),
        (
            f"{weights} float16",
            ARRAY_TYPE,
            "converts",
            lambda: _replace(entry, weights, lambda a: a.astype(np.float16)),
        ),
        (
            f"{weights} float32 byte-swapped",
            ARRAY_TYPE,
            "converts",
            lambda: _replace(entry, weights, lambda a: _swapped(a.astype(np.float32))),
        ),
        (
            f"{weights} float32 strided",
            ARRAY_TYPE,
            "converts",
            lambda: _replace(
                entry,
                weights,
                lambda a: np.repeat(a.astype(np.float32), 2, axis=1)[:, ::2],
            ),
        ),
        (
            f"{weights} strided",
            ARRAY_TYPE,
            "converts",
            lambda: _replace(entry, weights, lambda a: np.repeat(a, 2, axis=1)[:, ::2]),
        ),
        (
            "chan_map int32",
            ARRAY_TYPE,
            "converts",
            lambda: _replace(entry, "chan_map", lambda a: a.astype(np.int32)),
        ),
        (
            "frequency_coord float32",
            ARRAY_TYPE,
            "converts",
            lambda: _replace(entry, "frequency_coord", lambda a: a.astype(np.float32)),
        ),
        ("n_uv not a number", CAST, "raises", lambda: _replace(entry, "n_uv", "abc")),
        (
            "delta_lm not a number",
            CAST,
            "raises",
            lambda: _replace(entry, "delta_lm", "abc"),
        ),
        (
            "delta_lm None",
            DIMENSIONS,
            "raises",
            lambda: _replace(entry, "delta_lm", None),
        ),
        (
            "threads a float",
            SCALAR,
            "raises",
            lambda: _replace(entry, "processing_function_threads", 2.0),
        ),
        (
            "threads beyond int",
            SCALAR,
            "raises",
            lambda: _replace(entry, "processing_function_threads", 2**40),
        ),
        (
            "truncate a string",
            SCALAR,
            "raises",
            lambda: _replace(entry, "truncate_uv_cells", "x"),
        ),
        # rule 3
        (
            f"{density} 3-D",
            DIMENSIONS,
            "raises",
            lambda: _replace(entry, density, lambda a: a[:, 0]),
        ),
        (
            "uvw of 2 columns",
            DIMENSIONS,
            "raises",
            lambda: _replace(entry, "uvw", lambda a: np.ascontiguousarray(a[..., :2])),
        ),
        (
            "chan_map 2-D",
            DIMENSIONS,
            "raises",
            lambda: _replace(entry, "chan_map", lambda a: a.reshape(1, -1)),
        ),
        (
            "delta_lm of 3",
            DIMENSIONS,
            "raises",
            lambda: _replace(entry, "delta_lm", np.array([1e-4, 1e-4, 1.0])),
        ),
        (
            f"{density} Fortran order",
            CONTIGUOUS,
            "raises",
            lambda: _replace(entry, density, np.asfortranarray),
        ),
        (
            f"{out_name} read-only",
            WRITABLE,
            "raises",
            lambda: _replace(entry, out_name, _readonly),
        ),
        (
            f"{density} beyond int",
            INT_RANGE,
            "raises",
            lambda: _beyond_int(entry, density),
        ),
        (
            "frequency_coord too short",
            SHAPE,
            "raises",
            lambda: _replace(entry, "frequency_coord", lambda a: a[:-1].copy()),
        ),
        (
            "chan_map too long",
            SHAPE,
            "raises",
            lambda: _replace(entry, "chan_map", lambda a: np.append(a, 0)),
        ),
        (
            f"{weights} of other times",
            SHAPE,
            "raises",
            lambda: _replace(entry, weights, lambda a: np.ascontiguousarray(a[:-1])),
        ),
        (
            "chan_map value -1",
            MAP_VALUE,
            "raises",
            lambda: _map_value(entry, "chan_map", -1),
        ),
        (
            "chan_map value past the planes",
            MAP_VALUE,
            "raises",
            lambda: _map_value(entry, "chan_map", 2),
        ),
        (
            "chan_map value int64 max",
            MAP_VALUE,
            "raises",
            lambda: _map_value(entry, "chan_map", np.iinfo(np.int64).max),
        ),
        # rule 4: a float32 weights array with a signalling NaN, whose float64
        # copy NumPy reports (a RuntimeWarning by default; here ignored)
        (
            f"{weights} float32 signalling NaN",
            SIGNALLING_NAN,
            "warns",
            lambda: random_case(
                45, entry, weights_dtype=np.float32, special=True, signalling=True
            ),
        ),
        (
            f"{weights} float32 signalling NaN in pol 1",
            SIGNALLING_NAN,
            "warns",
            lambda: _signalling_nan_in_pol_1(entry, weights),
        ),
        # rule 5
    ]
    if grid_entry:
        rows += [
            (
                "sum_weight float32",
                OUTPUT_TYPE,
                "raises",
                lambda: _replace(entry, "sum_weight", lambda a: a.astype(np.float32)),
            ),
            (
                "sum_weight byte-swapped",
                OUTPUT_TYPE,
                "raises",
                lambda: _replace(entry, "sum_weight", _swapped),
            ),
            (
                "sum_weight strided",
                CONTIGUOUS,
                "raises",
                lambda: _replace(
                    entry, "sum_weight", lambda a: np.repeat(a, 2, axis=1)[:, ::2]
                ),
            ),
            (
                "sum_weight of 2 pols",
                SHAPE,
                "raises",
                lambda: _replace(
                    entry, "sum_weight", lambda a: np.zeros((a.shape[0], 2))
                ),
            ),
            (
                "data_weights of no pol",
                SHAPE,
                "raises",
                lambda: _replace(
                    entry, "data_weights", lambda a: np.zeros(a.shape[:3] + (0,))
                ),
            ),
            ("grid of no pol", SHAPE, "raises", lambda: _no_grid_pol(entry)),
            (
                "sum_weight inside grid",
                OVERLAP,
                "runs",
                lambda: _shared_grid_and_sum(entry),
            ),
            (
                "data_weights inside grid",
                OVERLAP,
                "runs",
                lambda: _weights_inside_grid(entry),
            ),
        ]
    else:
        rows += [
            (
                "imaging_weight float32",
                OUTPUT_TYPE,
                "raises",
                lambda: _replace(
                    entry, "imaging_weight", lambda a: a.astype(np.float32)
                ),
            ),
            (
                "briggs_factors float32",
                ARRAY_TYPE,
                "converts",
                lambda: _replace(
                    entry, "briggs_factors", lambda a: a.astype(np.float32)
                ),
            ),
            (
                "pol_map int32",
                ARRAY_TYPE,
                "converts",
                lambda: _replace(entry, "pol_map", lambda a: a.astype(np.int32)),
            ),
            (
                "briggs_factors of 3 planes",
                DIMENSIONS,
                "raises",
                lambda: _replace(
                    entry, "briggs_factors", lambda a: np.concatenate([a, a[:1]])
                ),
            ),
            (
                "briggs_factors of other planes",
                SHAPE,
                "raises",
                lambda: _replace(
                    entry, "briggs_factors", lambda a: np.ascontiguousarray(a[:, :1])
                ),
            ),
            (
                "pol_map longer than the pols",
                SHAPE,
                "raises",
                lambda: _replace(entry, "pol_map", np.zeros(3, np.int64)),
            ),
            (
                "imaging_weight of other pols",
                SHAPE,
                "raises",
                lambda: _replace(
                    entry, "imaging_weight", lambda a: np.zeros(a.shape[:3] + (1,))
                ),
            ),
            (
                "pol_map value 1 of 1 pol",
                MAP_VALUE,
                "raises",
                lambda: _replace(entry, "pol_map", np.array([1], np.int64)),
            ),
            (
                "pol_map value int64 min",
                MAP_VALUE,
                "raises",
                lambda: _replace(entry, "pol_map", np.array([np.iinfo(np.int64).min])),
            ),
            (
                "NaN Briggs a, read",
                BRIGGS,
                "writes and raises",
                lambda: _nan_briggs(entry, (0, 1, 1)),
            ),
            (
                "NaN Briggs b, read",
                BRIGGS,
                "writes and raises",
                lambda: _nan_briggs(entry, (1, 0, 0)),
            ),
            (
                "NaN Briggs never read",
                BRIGGS,
                "runs",
                lambda: _nan_briggs_unread(entry),
            ),
            (
                "data_weight float32 signalling NaN, no output pol",
                SIGNALLING_NAN,
                "warns",
                lambda: random_case(
                    48,
                    entry,
                    n_pol_out=0,
                    weights_dtype=np.float32,
                    special=True,
                    signalling=True,
                ),
            ),
            (
                "imaging_weight is data_weight",
                OVERLAP,
                "runs",
                lambda: _in_place_degrid(entry),
            ),
            (
                "imaging_weight inside the density grid",
                OVERLAP,
                "runs",
                lambda: _out_inside_density(entry),
            ),
        ]
    assert n_params
    return [
        (f"{entry[:4]} {name}", rule, effect, build)
        for name, rule, effect, build in rows
    ]


def _positional(entry, extra=0, twice=False):
    case = _base(entry)
    names = PARAMETERS[entry]
    args = [case.kwargs.pop(n) for n in names]
    if extra:
        args.append(1)
    if twice:
        case.kwargs["uvw"] = args[names.index("uvw")]
    case.positional = tuple(args)
    return case


def _dropped(entry, name):
    case = _base(entry)
    del case.kwargs[name]
    return case


def _odd_size_one(array):
    """A 4-D array whose axis 1 (size 1) has stride 0."""
    return np.lib.stride_tricks.as_strided(
        array,
        shape=array.shape,
        strides=(array.strides[0], 0, *array.strides[2:]),
        writeable=True,
    )


def _odd_weights(entry, name):
    case = random_case(42, entry, n_baseline=1)
    weights = case.kwargs[name]
    case.kwargs[name] = np.lib.stride_tricks.as_strided(
        weights,
        shape=weights.shape,
        strides=(weights.strides[0], 0, *weights.strides[2:]),
        writeable=False,
    )
    return case


def _beyond_int(entry, name):
    case = _base(entry)
    grid_entry = entry == "grid_imaging_weights"
    case.kwargs[name] = _oversized_empty_grid()
    case.kwargs["uvw"] = np.zeros((1, 1, 3))
    case.kwargs["frequency_coord"] = np.empty(0)
    case.kwargs["chan_map"] = np.empty(0, np.int64)
    weights = np.empty((1, 1, 0, 1))
    if grid_entry:
        case.kwargs["data_weights"] = weights
        case.kwargs["sum_weight"] = np.empty((1, 1))
    else:
        case.kwargs["data_weight"] = weights
        case.kwargs["imaging_weight"] = np.empty((1, 1, 0, 1))
        case.kwargs["briggs_factors"] = np.empty((2, 1, 1))
        case.kwargs["pol_map"] = np.empty(0, np.int64)
    case.storage.clear()
    return case


def _map_value(entry, name, value):
    case = _base(entry)
    values = case.kwargs[name].copy()
    values[-1] = value
    case.kwargs[name] = values
    return case


def _no_grid_pol(entry):
    case = _base(entry)
    grid = case.kwargs["grid"]
    case.kwargs["grid"] = np.zeros((grid.shape[0], 0, *grid.shape[2:]))
    case.kwargs["sum_weight"] = np.zeros((grid.shape[0], 0))
    case.storage.clear()
    return case


def _signalling_nan_in_pol_1(entry, name):
    """A float32 weights array whose one signalling NaN is in polarization 1,
    which neither entry reads here (the reference's copy casts all of it)."""
    case = random_case(46, entry, weights_dtype=np.float32)
    case.kwargs[name].view(np.uint32)[0, 0, 0, 1] = 0x7FA00001
    return case


def _nan_briggs_unread(entry):
    """A NaN in a Briggs factor of a plane that no channel maps to: the
    reference runs to its end, the fast entries still decline (rule 4 reads
    the whole array)."""
    case = random_case(43, entry, n_chan_g=3, continuum=True)
    case.kwargs["briggs_factors"][0, 2, 0] = np.nan
    return case


def _out_inside_density(entry):
    case = random_case(44, entry, grid_dtype=np.float64)
    density = case.kwargs["grid_imaging_weight"]
    out = case.kwargs["imaging_weight"]
    if density.size < out.size:
        raise AssertionError("the density grid must hold the output")
    case.kwargs["imaging_weight"] = density.reshape(-1)[-out.size :].reshape(out.shape)
    return case


#: ``(name, rule, effect, builder)`` of every call the implementations decline.
DECLINES = _declines("grid_imaging_weights") + _declines("degrid_imaging_weights")


def call(function, case):
    """``function`` called with ``case``'s arguments (positional ones first,
    when the builder made some)."""
    return function(*getattr(case, "positional", ()), **case.kwargs)


def outcome(function, case):
    """``("ok", None)`` or ``("raise", (type name, message))`` of a call."""
    try:
        call(function, case)
    except Exception as e:  # the outcome itself is compared
        return ("raise", (type(e).__name__, str(e)))
    return ("ok", None)


#: NumPy error policies under which a call's outcome is compared.
POLICIES = ("default", "errstate raise", "warnings error")


def outcome_under(policy, function, case):
    """The outcome of a call under a NumPy error policy (``POLICIES``: the
    defaults, ``np.errstate(invalid="raise")``, or a warnings filter
    ``"error"``), and the messages of the RuntimeWarnings it emitted."""
    import warnings

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("error" if policy == "warnings error" else "always")
        if policy == "errstate raise":
            with np.errstate(invalid="raise"):
                got = outcome(function, case)
        else:
            got = outcome(function, case)
    return got, [str(w.message) for w in seen if issubclass(w.category, RuntimeWarning)]


def signalling_case(entry, where="last"):
    """A call with float32 data weights holding one signalling NaN at flat
    word ``where`` (``"first"``, ``"last"``; ``"none"``: no such NaN), of
    4 x 300 x 4 samples (enough for teams)."""
    case = random_case(47, entry, n_time=4, n_baseline=300, weights_dtype=np.float32)
    name = "data_weights" if entry == "grid_imaging_weights" else "data_weight"
    if where != "none":
        case.kwargs[name].view(np.uint32).reshape(-1)[0 if where == "first" else -1] = (
            0x7FA00001
        )
    return case
