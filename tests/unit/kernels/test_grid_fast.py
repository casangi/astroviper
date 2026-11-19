"""``grid=fast``: the fast gridder against the reference at one thread, bit for bit.

The oracle is the reference binding called with the same arguments and
``processing_function_threads=1`` in the same process. Results are compared
NaN-aware bitwise (the contract's NaN rule): the same NaN elements (parts), and
every other element equal as unsigned integers; every input array is
compared byte for byte (neither writes one).

``anti_alias_grid`` runs through the extension's private test entry
``_grid_blocked``, which takes the block length R of the records (0: the
design's formula), so that one call spans many blocks:

* ``test_bitwise_cases``: grid-fast's edge suite (70 cases of every kind:
  zero, -0.0 and NaN weights, NaN-heavy uvw, infinite visibilities and
  weights, a NaN in the kernel table, non-injective polarization maps; S in
  {7, 8, 9, 13}, os in {3, 10, 100, 300}, nearest and linear; random initial
  grids with -0.0 cells and nonzero initial normalizations) and the named
  edge cases of the shared corpus, on complex64 and complex128 grids, with R
  in {64, 100, 1000} and the formula's;
* ``test_signed_zero_untouched``: a grid of -0.0 keeps -0.0 in every cell
  that no live stencil touches;
* ``test_normalization_nan_inf``: NaN and infinite normalizations (a zero
  table with infinite weights, a NaN table entry, weights of +-inf) exactly
  where the reference has them;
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

ENTRY = "anti_alias_grid"
DTYPES = {"c64": np.complex64, "c128": np.complex128}
#: The block lengths: 0 is the formula of DESIGN section 4.1.
BLOCKS = {"R64": 64, "R100": 100, "R1000": 1000, "Rformula": 0}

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
    """The block length the driver takes: ``min(n, block)``, or the formula
    ``min(n, clamp(2^20 // b, 256, 65,536))`` with b bytes per record."""
    if block:
        return min(n, block)
    b = 16 + 16 * support + 25 * n_pol
    return min(n, min(max(2**20 // b, 256), 65536))


def run_both(case, grid_dtype, block):
    """The reference call (at one thread) and the fast one of ``case``:
    ``(reference call, fast call, path, stats)``."""
    ref_call = case.call(ENTRY, grid_dtype)
    fast_call = case.call(ENTRY, grid_dtype)
    with np.errstate(all="ignore"):
        ref_call.run(reference.anti_alias_grid)
    path, stats = ext._grid_blocked(
        ENTRY, *fast_call.args, block=block, **fast_call.kwargs
    )
    return ref_call, fast_call, path, stats


def assert_same(ref_call, fast_call):
    """Grid and normalization NaN-aware bitwise, every other array byte for
    byte."""
    for name in ("grid", "normalization"):
        a, b = ref_call.values[name], fast_call.values[name]
        assert gc.same_bits(a, b, nan_payload=False), name
    for name, a in ref_call.arrays().items():
        if name not in ("grid", "normalization"):
            assert gc.same_bits(a, fast_call.arrays()[name]), name


@pytest.mark.parametrize("block", list(BLOCKS.values()), ids=list(BLOCKS))
@pytest.mark.parametrize("grid_dtype", list(DTYPES.values()), ids=list(DTYPES))
@pytest.mark.parametrize("spec", CASES)
def test_bitwise_cases(spec, grid_dtype, block):
    case = _case(spec)
    ref_call, fast_call, path, stats = run_both(case, grid_dtype, block)
    assert path == "fast"
    assert_same(ref_call, fast_call)
    n, n_pol = case.samples, case.pol_map.size
    R = expected_block(n, case.support, n_pol, block)
    assert stats["threads"] == 1 and stats["bands"] == 1
    assert stats["R"] == R and stats["blocks"] == -(-n // R)
    assert stats["scratch_bytes"] == 16 * case.frequency_map.size + R * (
        16 + 16 * case.support + 25 * n_pol
    )


def _touched(case):
    """Whether each grid cell lies in the stencil of a live (sample,
    polarization) of ``anti_alias_grid`` (the geometry oracle)."""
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
    pairs, pols = np.nonzero(gc.live(ENTRY, g, n_pol, case.vis, case.weight))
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
def test_signed_zero_untouched(kind, grid_dtype, block):
    """A grid and normalization of -0.0: the cells outside every live stencil
    keep -0.0 in both parts, and the others are the reference's."""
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
    ref_call, fast_call, path, _ = run_both(case, grid_dtype, block)
    assert path == "fast"
    assert_same(ref_call, fast_call)
    touched = _touched(case)
    assert touched.any() and not touched.all()
    grid = fast_call.values["grid"]
    negative_zero = gc.bits(np.array([-0.0], grid.real.dtype))[0]
    for part in (grid.real, grid.imag):
        assert np.all(gc.bits(part[~touched]) == negative_zero)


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
def test_normalization_nan_inf(name, grid_dtype, block):
    """The normalization terms weight * norm are added for every live sample,
    NaN or infinite: NaN and +-inf exactly where the reference has them."""
    case = _nonfinite_case(name)
    ref_call, fast_call, path, _ = run_both(case, grid_dtype, block)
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

out = {}
for spec in json.loads(sys.argv[2]):
    case = gc.fast_edge_case(*spec[1:]) if spec[0] == "suite" else gc.edge_case(spec[1])
    for dtype in (np.complex64, np.complex128):
        call = case.call("anti_alias_grid", dtype)
        path, _ = ext._grid_blocked("anti_alias_grid", *call.args, block=100, **call.kwargs)
        assert path == "fast"
        key = "/".join(map(str, spec)) + "/" + np.dtype(dtype).name
        out[key] = [digest(call.values["grid"]), digest(call.values["normalization"])]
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
    """Every suite case and named edge case at R = 100 on both grid dtypes:
    the bits (NaN-aware) of the default instruction set equal those of
    ``ASTROVIPER_KERNELS_ISA=generic``, each in its own process, and ``ISA``
    is ``"avx2"`` where the CPU has it (``"generic"`` else) and ``"generic"``
    under the override."""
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
    assert len(results["default"]["digests"]) == 2 * len(specs)
    assert results["default"]["digests"] == results["generic"]["digests"]
