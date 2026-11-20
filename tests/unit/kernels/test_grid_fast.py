"""``grid=fast``: the fast gridder and degridder against the reference at one thread, bit for bit.

The oracle is the reference binding called with the same arguments and
``processing_function_threads=1`` in the same process. Results are compared
NaN-aware bitwise (the contract's NaN rule): the same NaN elements (parts), and
every other element equal as unsigned integers; every input array is
compared byte for byte (neither writes one).

The three entries run through the extension's private test entry
``_grid_blocked`` (the public entries' rules and drivers), which takes the
block length R of the gridders' records (0: the design's formula), so that
one call spans many blocks, or, where said, through the public entries; the
degrid takes its samples in chunks of 1,024 and groups of 4. The decline
rules are tested in ``test_grid_fast_decline.py``.

* ``test_bitwise_cases``: grid-fast's edge suite (70 cases of every kind:
  zero, -0.0 and NaN weights, NaN-heavy uvw, infinite visibilities and
  weights, a NaN in the kernel table, non-injective polarization maps; S in
  {7, 8, 9, 13}, os in {3, 10, 100, 300}, nearest and linear; random initial
  grids with -0.0 cells, nonzero initial normalizations, degrid visibilities
  with 5 % NaN current values, 1 to 4 polarizations) and the named edge cases
  of the shared corpus: ``anti_alias_grid`` and
  ``anti_alias_grid_uv_sampling`` on complex64 and complex128 grids with R in
  {64, 100, 1000} and the formula's, ``anti_alias_grid`` with complex64
  visibilities too (user decision U3: the reference converts them into a
  complex128 copy, the fast path widens each one exactly as it reads it), and
  ``anti_alias_degrid`` on every grid x visibility dtype pair; and the same
  calls through the extension's public entries (which the selected wrapper
  calls: the decline rules, then the drivers);
* ``test_misaligned_inputs``: every array the fast path reads at any
  alignment (all but a gridder's grid and normalization; the degrid's
  vis_data, which it writes, and grid too) at byte offsets 1 to 7 of a
  buffer: the public entries take the call and give the reference's bits on
  the aligned arrays;
* ``test_complex64_vis_widened`` (U3): complex64 visibilities with quiet and
  signalling NaN parts, signed zeros, subnormals and extremes: the bits of the
  reference called with the same complex64 array, which are those of the
  reference called with its exact complex128 widening; the array is not
  written;
* ``test_degrid_groups``: 1 to 5 polarizations (pairs of polarizations, then
  a single one) over three chunks whose last groups are partial;
* ``test_uv_imag_bits``: uv sampling never changes the bits of an imaginary
  part, whatever they are (random bit patterns, quiet and signalling NaN
  payloads, infinities, -0.0, subnormals);
* ``test_signed_zero_untouched``: a grid of -0.0 keeps -0.0 in every cell
  that no live stencil touches (uv sampling: in every imaginary part);
* ``test_normalization_nan_inf``: NaN and infinite normalizations (a zero
  table with infinite weights, a NaN table entry, weights of +-inf) exactly
  where the reference has them, for both gridder entries;
* ``test_isa_invariance``: the same calls in subprocesses with the default
  instruction set and with ``ASTROVIPER_KERNELS_ISA=generic`` give the same
  bits, and ``ISA`` names the instruction set.
"""

import json
import platform
from pathlib import Path

import numpy as np
import pytest

from tests.unit.kernels import grid_cases as gc

ext = pytest.importorskip(
    "astroviper._kernels.fast.grid._grid_fast_ext",
    reason="fast gridder module not built",
)

from astroviper.processing_functions.imaging.gridders.anti_alias_grid_cpp import (  # noqa: E402
    _anti_alias_grid_ext as reference,
)

GRID, UV, DEGRID = gc.ENTRIES
DTYPES = {"c64": np.complex64, "c128": np.complex128}
#: The block lengths of the gridders: 0 is the formula of DESIGN section 4.1.
BLOCKS = {"R64": 64, "R100": 100, "R1000": 1000, "Rformula": 0}
#: The samples of a degrid chunk and of a degrid group (DESIGN section 4.2).
CHUNK, GROUP = 1024, 4

#: The calls of ``test_bitwise_cases``: (entry, grid dtype, vis dtype, block,
#: through the public entry rather than ``_grid_blocked``).
VARIANTS = [
    pytest.param((GRID, g, "c128", BLOCKS[b], False), id=f"grid-{g}-{b}")
    for g in DTYPES
    for b in BLOCKS
]
VARIANTS += [
    pytest.param((GRID, g, "c64", BLOCKS[b], False), id=f"grid-{g}-vis_c64-{b}")
    for g in DTYPES
    for b in BLOCKS
]
VARIANTS += [
    pytest.param((UV, g, None, BLOCKS[b], False), id=f"uv-{g}-{b}")
    for g in DTYPES
    for b in BLOCKS
]
VARIANTS += [
    pytest.param((DEGRID, g, v, None, False), id=f"degrid-{g}-vis_{v}")
    for g in DTYPES
    for v in DTYPES
]
VARIANTS += [
    pytest.param((entry, g, v, None, True), id=f"public-{name}-{g}-vis_{v}")
    for entry, name in ((GRID, "grid"), (DEGRID, "degrid"))
    for g in DTYPES
    for v in DTYPES
]
VARIANTS += [
    pytest.param((UV, g, None, None, True), id=f"public-uv-{g}") for g in DTYPES
]

CASES = [
    pytest.param(("suite", seed, kind), id=f"{kind}-{seed}")
    for seed, kind in gc.FAST_EDGE_SUITE
]
CASES += [pytest.param(("edge", name), id=name) for name in gc.EDGE_CASES]


def _case(spec):
    if spec[0] == "suite":
        return gc.fast_edge_case(spec[1], spec[2])
    return gc.edge_case(spec[1])


def expected_block(n, support, n_pol, block):
    """The block length the gridders take: ``min(n, block)``, or the formula
    ``min(n, clamp(2^20 // b, 256, 65,536))`` with b bytes per record."""
    if block:
        return min(n, block)
    b = 16 + 16 * support + 25 * n_pol
    return min(n, min(max(2**20 // b, 256), 65536))


def run_both(case, entry, grid_dtype, vis_dtype=np.complex128, block=0):
    """The reference call (at one thread) and the fast one of ``case``:
    ``(reference call, fast call, path, stats)``."""
    ref_call = case.call(entry, grid_dtype, vis_dtype)
    fast_call = case.call(entry, grid_dtype, vis_dtype)
    return run_calls(ref_call, fast_call, block)


def run_calls(ref_call, fast_call, block=0):
    """Runs ``ref_call`` on the reference and ``fast_call`` through
    ``_grid_blocked``: ``(ref_call, fast_call, path, stats)``."""
    entry = ref_call.entry
    with np.errstate(all="ignore"):
        ref_call.run(getattr(reference, entry))
    path, stats = ext._grid_blocked(
        entry, *fast_call.args, block=block, **fast_call.kwargs
    )
    return ref_call, fast_call, path, stats


def assert_same(ref_call, fast_call):
    """The written arrays NaN-aware bitwise, every other array byte for
    byte."""
    written = gc.WRITTEN[ref_call.entry]
    for name in written:
        a, b = ref_call.values[name], fast_call.values[name]
        assert gc.same_bits(a, b, nan_payload=False), name
    for name, a in ref_call.arrays().items():
        if name not in written:
            assert gc.same_bits(a, fast_call.arrays()[name]), name


def assert_stats(case, entry, block, stats):
    """The stats of a one-thread call: the gridders' block length, blocks,
    band and scratch (the uv scales and R records), or the degrid's chunks and
    scratch (the uv scales and 4 group slots)."""
    n, n_pol, S = case.samples, case.pol_map.size, case.support
    n_chan = case.frequency_map.size
    assert stats["threads"] == 1
    if entry == DEGRID:
        assert stats["R"] == CHUNK and stats["blocks"] == -(-n // CHUNK)
        assert stats["bands"] == 0
        assert stats["scratch_bytes"] == 16 * n_chan + GROUP * (16 * S + n_pol + 64)
        return
    R = expected_block(n, S, n_pol, block)
    assert stats["bands"] == 1
    assert stats["R"] == R and stats["blocks"] == -(-n // R)
    assert stats["scratch_bytes"] == 16 * n_chan + R * (16 + 16 * S + 25 * n_pol)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("spec", CASES)
def test_bitwise_cases(spec, variant):
    entry, grid, vis, block, public = variant
    case = _case(spec)
    if public:  # the extension's entry, which the selected wrapper calls
        dtypes = DTYPES[grid], DTYPES[vis or "c128"]
        ref_call, fast_call = case.call(entry, *dtypes), case.call(entry, *dtypes)
        with np.errstate(all="ignore"):
            ref_call.run(getattr(reference, entry))
            assert fast_call.run(getattr(ext, entry)) == "fast"
        assert_same(ref_call, fast_call)
        return
    ref_call, fast_call, path, stats = run_both(
        case, entry, DTYPES[grid], DTYPES[vis or "c128"], block or 0
    )
    assert path == "fast"
    assert_same(ref_call, fast_call)
    assert_stats(case, entry, block or 0, stats)


# ------------------------------------------------------------------- U3 vis
def _c64_vis(case):
    """``case.vis`` as complex64, with float32 specials in its parts: quiet
    and signalling NaNs (either sign, with payloads), +-0, subnormals, the
    largest finite values and +-inf."""
    with np.errstate(all="ignore"):
        vis = case.vis.astype(np.complex64)
    specials = np.array(
        [
            0x7FC00000,  # quiet NaN
            0xFFC00123,  # negative quiet NaN with a payload
            0x7F800001,  # signalling NaN
            0xFFA00ABC,  # negative signalling NaN with a payload
            0x00000000,
            0x80000000,  # -0.0
            0x00000001,  # the smallest subnormal
            0x807FFFFF,  # the largest negative subnormal
            0x7F7FFFFF,  # the largest float
            0xFF800000,  # -inf
        ],
        np.uint32,
    )
    parts = vis.view(np.uint32).reshape(-1)
    for i, value in enumerate(specials):
        parts[3 * i :: 3 * len(specials)] = value  # real and imaginary parts in turn
    return vis


@pytest.mark.parametrize("block", [64, 0], ids=["R64", "Rformula"])
@pytest.mark.parametrize("grid_dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("kind", ["base", "mixed", "nan_heavy"])
def test_complex64_vis_widened(kind, grid_dtype, block):
    """U3: a complex64 ``vis_data`` of ``anti_alias_grid`` gives the bits of
    the reference called with the same array (which pybind11 converts into a
    complex128 copy), which are those of the reference called with the exact
    widening ``vis.astype(complex128)``; the fast path reads the array in
    place and does not write it."""
    case = gc.random_case(
        20261122,
        kind,
        support=9,
        oversampling=300,
        interpolation=1,
        plane=(64, 64),
        rows=(3, 40, 3, 3),
    )
    vis = _c64_vis(case)
    calls = [case.call(GRID, grid_dtype, np.complex64) for _ in range(3)]
    for call in calls:
        call.values["vis_data"] = vis.copy()
    with np.errstate(all="ignore"):
        calls[2].values["vis_data"] = vis.astype(np.complex128)
        calls[2].run(reference.anti_alias_grid)
    ref_call, fast_call, path, _ = run_calls(calls[0], calls[1], block)
    assert path == "fast"
    assert_same(ref_call, fast_call)
    assert gc.same_bits(fast_call.values["vis_data"], vis)
    for name in gc.WRITTEN[GRID]:
        assert gc.same_bits(ref_call.values[name], calls[2].values[name]), name
    added = gc.bits(fast_call.values["grid"]) != gc.bits(case.grid.astype(grid_dtype))
    assert added.sum() > 100


# --------------------------------------------------------------- alignment
def _at_offset(array, offset):
    """A copy of ``array`` at byte ``offset`` of a uint8 buffer: C-contiguous
    and writeable, misaligned unless ``offset`` is a multiple of its
    alignment (as Dask hands its workers arrays at arbitrary offsets of the
    frames it received)."""
    buffer = np.zeros(array.nbytes + 8, np.uint8)
    copy = buffer[offset : offset + array.nbytes].view(array.dtype).reshape(array.shape)
    copy[...] = array
    return copy


_INPUTS = ("uvw", "frequency_coord", "frequency_map", "time_map", "pol_map", "cgk_1D")
#: The arrays of each entry that the fast path reads (the degrid's vis_data:
#: also writes) at any alignment: all but a gridder's grid and normalization.
MISALIGNABLE = {
    GRID: ("vis_data", *_INPUTS, "weight", "n_uv", "delta_lm"),
    UV: (*_INPUTS, "weight", "n_uv", "delta_lm"),
    DEGRID: ("grid", "vis_data", *_INPUTS, "n_uv", "delta_lm"),
}
MISALIGNED_VARIANTS = [
    (GRID, "c128", "c128"),
    (GRID, "c64", "c64"),
    (UV, "c128", "c128"),
    (UV, "c64", "c128"),
    (DEGRID, "c128", "c128"),
    (DEGRID, "c64", "c128"),
    (DEGRID, "c64", "c64"),
]


@pytest.mark.parametrize("offset", range(1, 8))
@pytest.mark.parametrize(
    "variant",
    MISALIGNED_VARIANTS,
    ids=[f"{e.split('_', 2)[-1]}-{g}-vis_{v}" for e, g, v in MISALIGNED_VARIANTS],
)
def test_misaligned_inputs(variant, offset):
    """Every array the fast path reads (and the degrid's vis_data and grid) at
    byte offsets 1 to 7 of a buffer: the extension's entry takes the call
    (path ``"fast"``, a misaligned cgk_1D read through an aligned copy) and
    gives the bits of the reference on the aligned arrays, at one thread; the
    inputs are not written."""
    entry, grid, vis = variant
    case = gc.random_case(
        20261125 + offset,
        "mixed",
        support=7,
        oversampling=100,
        interpolation=1,
        plane=(64, 64),
        rows=(2, 250, 4, 2),
    )
    assert case.samples == 2000
    ref_call = case.call(entry, DTYPES[grid], DTYPES[vis])
    fast_call = case.call(entry, DTYPES[grid], DTYPES[vis])
    for name in MISALIGNABLE[entry]:
        fast_call.values[name] = _at_offset(fast_call.values[name], offset)
        if fast_call.values[name].dtype.alignment == 8:
            assert not fast_call.values[name].flags.aligned, name
    with np.errstate(all="ignore"):
        ref_call.run(getattr(reference, entry))
        assert fast_call.run(getattr(ext, entry)) == "fast"
    assert_same(ref_call, fast_call)


# ------------------------------------------------------------------ degrid
@pytest.mark.parametrize(
    "pair",
    [(g, v) for g in DTYPES for v in DTYPES],
    ids=[f"{g}-vis_{v}" for g in DTYPES for v in DTYPES],
)
@pytest.mark.parametrize("n_pol", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("kind", ["base", "nan_heavy"])
def test_degrid_groups(kind, n_pol, pair):
    """1 to 5 polarizations (passes over pairs, then a single one) over
    2,700 samples, three chunks of at most 1,024: groups of 4 samples and the
    partial last group of each chunk, its padded slots never written."""
    case = gc.random_case(
        20261123 + n_pol,
        kind,
        support=7,
        oversampling=100,
        interpolation=1,
        plane=(64, 64),
        rows=(3, 300, 3, n_pol),
    )
    ref_call, fast_call, path, stats = run_both(
        case, DEGRID, DTYPES[pair[0]], DTYPES[pair[1]]
    )
    assert path == "fast"
    assert_same(ref_call, fast_call)
    assert_stats(case, DEGRID, 0, stats)
    assert stats["blocks"] == 3
    vis = fast_call.values["vis_data"]
    initial = case.model_vis.astype(vis.dtype)
    written = gc.bits(vis) != gc.bits(initial)
    assert written.any() and not written.all()


# ----------------------------------------------------------- uv imaginary bits
#: Imaginary parts with special bits: quiet and signalling NaNs (either sign,
#: with payloads), +-inf, -0.0 and subnormals.
SPECIAL_BITS = {
    np.float64: [
        0x7FF8000000000000,
        0x7FF8DEADBEEF0001,
        0xFFF8000000000123,
        0x7FF0000000000001,
        0x7FF4000000000000,
        0xFFF0000000000ABC,
        0x7FF0000000000000,
        0xFFF0000000000000,
        0x8000000000000000,
        0x0000000000000001,
        0x800FFFFFFFFFFFFF,
    ],
    np.float32: [
        0x7FC00000,
        0x7FC0BEEF,
        0xFFC00123,
        0x7F800001,
        0x7FA00000,
        0xFF800ABC,
        0x7F800000,
        0xFF800000,
        0x80000000,
        0x00000001,
        0x807FFFFF,
    ],
}


@pytest.mark.parametrize("block", [64, 0], ids=["R64", "Rformula"])
@pytest.mark.parametrize("grid_dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("kind", ["base", "mixed"])
def test_uv_imag_bits(kind, grid_dtype, block):
    """A 32 x 32 grid whose imaginary parts hold random bit patterns and, in
    every third cell, quiet or signalling NaNs, infinities, -0.0 or
    subnormals: after uv sampling every imaginary part has its bits, in the
    reference and in the fast path, and the real parts and normalizations are
    the reference's."""
    case = gc.random_case(
        20261121,
        kind,
        support=7,
        oversampling=100,
        interpolation=1,
        plane=(32, 32),
        rows=(2, 40, 3, 2),
    )
    part = np.dtype(grid_dtype).type(0).real.dtype.type
    uint = {np.float64: np.uint64, np.float32: np.uint32}[part]
    rng = np.random.default_rng(31)
    shape = case.grid.shape
    imag = rng.integers(0, np.iinfo(uint).max, shape, dtype=uint, endpoint=True)
    specials = np.array(SPECIAL_BITS[part], uint)
    flat = imag.reshape(-1)
    flat[::3] = np.resize(specials, flat[::3].size)
    grid = np.empty(shape, grid_dtype)
    parts = grid.view(uint).reshape(*shape, 2)
    parts[..., 0] = rng.standard_normal(shape).astype(part).view(uint)
    parts[..., 1] = imag
    ref_call, fast_call = case.call(UV, grid_dtype), case.call(UV, grid_dtype)
    ref_call.values["grid"], fast_call.values["grid"] = grid.copy(), grid.copy()
    ref_call, fast_call, path, _ = run_calls(ref_call, fast_call, block)
    assert path == "fast"
    assert_same(ref_call, fast_call)
    for call in (ref_call, fast_call):
        after = call.values["grid"].view(uint).reshape(*shape, 2)
        assert np.array_equal(after[..., 1], imag)
    changed = (
        fast_call.values["grid"].view(uint).reshape(*shape, 2)[..., 0] != parts[..., 0]
    )
    assert changed.sum() > 100


# --------------------------------------------------------------- signed zero
def _touched(case, entry):
    """Whether each grid cell lies in the stencil of a live (sample,
    polarization) of the gridder ``entry`` (the geometry oracle)."""
    m_time, m_chan, m_pol, m_u, m_v = case.grid.shape
    S = case.support
    g = gc.geometry(
        case.uvw,
        case.frequency_coord,
        case.delta_lm,
        (m_u, m_v),
        S,
        case.oversampling,
        case.interpolation,
        case.cgk_1D,
    )
    n_pol = case.pol_map.size
    pairs, pols = np.nonzero(gc.live(entry, g, n_pol, case.vis, case.weight))
    samples = g.index[pairs]
    t = samples // (g.n_baseline * g.n_chan)
    ch = samples % g.n_chan
    plane = (case.time_map[t] * m_chan + case.frequency_map[ch]) * m_pol + case.pol_map[
        pols
    ]
    du = np.arange(S) - S // 2
    rows = g.u_centre[samples].astype(np.int64)[:, None] + du[None, :]
    cols = g.v_centre[samples].astype(np.int64)[:, None] + du[None, :]
    cells = (
        plane[:, None, None] * (m_u * m_v) + rows[:, :, None] * m_v + cols[:, None, :]
    )
    touched = np.zeros(case.grid.size, bool)
    touched[cells.reshape(-1)] = True
    return touched.reshape(case.grid.shape)


@pytest.mark.parametrize("block", [64, 0], ids=["R64", "Rformula"])
@pytest.mark.parametrize("grid_dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("kind", ["base", "zero_weights", "mixed"])
@pytest.mark.parametrize("entry", [GRID, UV], ids=["grid", "uv"])
def test_signed_zero_untouched(entry, kind, grid_dtype, block):
    """A grid and normalization of -0.0: the cells outside every live stencil
    keep -0.0 in both parts (uv sampling: every imaginary part keeps it), and
    the others are the reference's."""
    case = gc.random_case(
        20261120,
        kind,
        support=7,
        oversampling=100,
        interpolation=1,
        plane=(64, 64),
        rows=(2, 40, 3, 2),
    )
    case.grid[...] = complex(-0.0, -0.0)
    case.normalization[...] = -0.0
    ref_call, fast_call, path, _ = run_both(case, entry, grid_dtype, block=block)
    assert path == "fast"
    assert_same(ref_call, fast_call)
    touched = _touched(case, entry)
    assert touched.any() and not touched.all()
    grid = fast_call.values["grid"]
    negative_zero = gc.bits(np.array([-0.0], grid.real.dtype))[0]
    for part in (grid.real, grid.imag):
        assert np.all(gc.bits(part[~touched]) == negative_zero)
    if entry == UV:
        assert np.all(gc.bits(grid.imag) == negative_zero)


def _nonfinite_case(name):
    """50 baselines x 4 channels (each channel its own normalization plane)
    within a few cells of the centre of a 32 x 32 grid, one polarization,
    vis = 1 + 1j, with the table and weights of ``name``."""
    m, n_bl, n_chan = 32, 50, 4
    rng = np.random.default_rng(sum(map(ord, name)))
    freq, delta_lm = gc.exact_geometry(m, m, n_chan)
    uvw = np.zeros((1, n_bl, 3))
    uvw[0, :, :2] = rng.uniform(-2.5, 2.5, (n_bl, 2))
    shape = (1, n_bl, n_chan, 1)
    weight = rng.uniform(0.1, 2.0, shape)
    table = gc.kernel_table(7, 10, 1)
    if name == "zero_table":  # norm = 0: inf * 0 = NaN in channel 1
        table[...] = 0.0
        weight[:, :, 1] = np.inf
    elif name == "nan_table":  # NaN kernel values where a stencil reads index 12
        table[12] = np.nan
    else:  # +inf in channel 1, -inf in 2, both in 3 (inf + -inf = NaN)
        weight[:, :, 1] = np.inf
        weight[:, :, 2] = -np.inf
        weight[:, ::2, 3] = np.inf
        weight[:, 1::2, 3] = -np.inf
    planes = (1, n_chan, 1, m, m)
    return gc.Case(
        name=name,
        grid=rng.standard_normal(planes) + 1j * rng.standard_normal(planes),
        normalization=rng.standard_normal(planes[:3]),
        vis=np.full(shape, 1.0 + 1.0j),
        model_vis=np.zeros(shape, complex),
        uvw=uvw,
        frequency_coord=freq,
        frequency_map=np.arange(n_chan, dtype=np.int64),
        time_map=np.zeros(1, np.int64),
        pol_map=np.zeros(1, np.int64),
        weight=weight,
        cgk_1D=table,
        delta_lm=delta_lm,
        support=7,
        oversampling=10,
        interpolation=1,
    )


@pytest.mark.parametrize("block", [64, 0], ids=["R64", "Rformula"])
@pytest.mark.parametrize("grid_dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("name", ["zero_table", "nan_table", "inf_weights"])
@pytest.mark.parametrize("entry", [GRID, UV], ids=["grid", "uv"])
def test_normalization_nan_inf(entry, name, grid_dtype, block):
    """The normalization terms weight * norm are added for every live sample,
    NaN or infinite: NaN and +-inf exactly where the reference has them."""
    case = _nonfinite_case(name)
    ref_call, fast_call, path, _ = run_both(case, entry, grid_dtype, block=block)
    assert path == "fast"
    assert_same(ref_call, fast_call)
    norm = fast_call.values["normalization"][0, :, 0]
    grid = fast_call.values["grid"]
    if name == "zero_table":
        assert np.isnan(norm[1]) and np.isfinite(norm[[0, 2, 3]]).all()
        assert np.isnan(grid[0, 1]).any() and not np.isnan(grid[0, [0, 2, 3]]).any()
    elif name == "nan_table":
        assert np.isnan(norm).any() and np.isnan(grid).any()
    else:
        assert norm[1] == np.inf and norm[2] == -np.inf and np.isnan(norm[3])
        assert np.isfinite(norm[0])


# ---------------------------------------------------------------- invariance
ISA_RUN = """
import hashlib, json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from tests.unit.kernels import grid_cases as gc
from astroviper._kernels.fast.grid import _grid_fast_ext as ext
from astroviper._kernels.fast.grid import ISA
assert ISA == ext.ISA

def digest(a):
    parts = np.ascontiguousarray(a)
    parts = parts.view(parts.real.dtype) if parts.dtype.kind == "c" else parts
    bits = gc.bits(parts).copy()
    bits[np.isnan(parts)] = 0
    return hashlib.sha256(bits.tobytes()).hexdigest()

c64, c128 = np.complex64, np.complex128
variants = [(gc.ENTRIES[0], g, v) for g in (c64, c128) for v in (c128, c64)]
variants += [(gc.ENTRIES[1], g, c128) for g in (c64, c128)]
variants += [(gc.ENTRIES[2], g, v) for g in (c64, c128) for v in (c64, c128)]
out = {}
for spec in json.loads(sys.argv[2]):
    case = gc.fast_edge_case(*spec[1:]) if spec[0] == "suite" else gc.edge_case(spec[1])
    for entry, grid_dtype, vis_dtype in variants:
        call = case.call(entry, grid_dtype, vis_dtype)
        path, _ = ext._grid_blocked(entry, *call.args, block=100, **call.kwargs)
        assert path == "fast"
        key = "/".join(map(str, [*spec, entry, np.dtype(grid_dtype).name, np.dtype(vis_dtype).name]))
        out[key] = [digest(call.values[name]) for name in gc.WRITTEN[entry]]
print(json.dumps({"isa": ISA, "digests": out}))
"""


def _has_avx2():
    """Whether this CPU announces AVX2 (Linux x86-64; False elsewhere)."""
    try:
        flags = Path("/proc/cpuinfo").read_text()
    except OSError:
        return False
    return platform.machine().lower() in ("x86_64", "amd64") and " avx2" in flags


def test_isa_invariance(run_python):
    """Every suite case and named edge case at R = 100, through every entry
    and dtype of ``test_bitwise_cases``: the bits (NaN-aware) of the default
    instruction set equal those of ``ASTROVIPER_KERNELS_ISA=generic``, each in
    its own process, and ``ISA`` is ``"avx2"`` where the CPU has it
    (``"generic"`` else) and ``"generic"`` under the override."""
    specs = [list(spec) for spec in (p.values[0] for p in CASES)]
    root = str(Path(__file__).parents[3])
    results = {}
    for name, env in (
        ("default", {}),
        ("generic", {"ASTROVIPER_KERNELS_ISA": "generic"}),
    ):
        out = run_python("-c", ISA_RUN, root, json.dumps(specs), **env)
        results[name] = json.loads(out.strip().splitlines()[-1])
    assert results["generic"]["isa"] == "generic"
    assert results["default"]["isa"] == ("avx2" if _has_avx2() else "generic")
    assert len(results["default"]["digests"]) == 10 * len(specs)
    assert results["default"]["digests"] == results["generic"]["digests"]
