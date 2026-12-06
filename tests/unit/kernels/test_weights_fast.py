"""``weights=fast``: the fast imaging-weight gridder and degridder.

Every call of the corpus (``weights_cases.py``) is compared with the
reference binding called with the same arguments in the same process, on
copies of its arrays in parent buffers with guard bytes: every byte of every
buffer (the outputs, the inputs, the guards) after the fast call equals that
after the reference's, NaN payloads included.

* The calls the fast path takes return ``"fast"`` and give the reference's
  bytes at ``processing_function_threads`` in {1, 2, 3, 5, 8, 0, -1} through
  the module's entries (``bind``, with the session's ``--kernels-isa``), and
  through the private entry ``_weights_blocked`` with the thread cap by work
  off (so that the small calls really run on that many threads), block
  lengths {1, 7, 64, the default} and 1, 2 or 5 bands per thread.
* The calls of the decline corpus decline with their rule and write nothing;
  the module's entry then runs the reference, so that the outcome (the bytes,
  or the exception's type and message: for a NaN Briggs factor, after
  whatever the reference writes before it raises) is the reference's.
* Rule 4's floating-point traps (a fresh interpreter, x86-64 Linux), rule 6's
  faults, the stats and the scratch formula, and the module's ``bind``.
"""

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from tests.unit.kernels import weights_cases as wc
from tests.unit.kernels.conftest import OPTIONS

ext = pytest.importorskip(
    "astroviper._kernels.fast.weights._weights_fast_ext",
    reason="fast imaging-weight module not built",
    exc_type=ModuleNotFoundError,
)

from astroviper._kernels.fast import weights as fast  # noqa: E402
from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.grid_imaging_weights_cpp import (  # noqa: E402
    _grid_imaging_weights_ext as reference,
)

ISA = OPTIONS["isa"]
THREADS = (1, 2, 3, 5, 8, 0, -1)
TAKEN = wc.taken_cases()


def entry_of(case, isa=ISA):
    return fast.bind(case.entry, isa=isa)


def reference_run(case):
    """The reference's outcome and bytes for a fresh case, under the error
    policy of the implementations' calls (every NumPy error ignored)."""
    with np.errstate(all="ignore"):
        outcome = wc.outcome(getattr(reference, case.entry), case)
    return outcome, case.snapshot()


def _with_threads(case, threads):
    """``case`` with ``processing_function_threads=threads``, unless its row
    sets a value of its own (0, -3, a NumPy integer), which it keeps."""
    given = case.kwargs.get("processing_function_threads", 1)
    if type(given) is int and given == 1:
        case.kwargs["processing_function_threads"] = threads
    return case


def _works(case):
    """Whether a call has work for a team: samples, and (degrid) output
    polarizations."""
    samples = (
        int(np.prod(case.kwargs["uvw"].shape[:2])) * case.kwargs["frequency_coord"].size
    )
    pols = case.kwargs["pol_map"].size if case.entry == "degrid_imaging_weights" else 1
    return samples > 0 and pols > 0


#: Each taken row at each thread count of THREADS, a row that sets its own
#: ``processing_function_threads`` (0, -3, a NumPy integer) once, with it.
THREAD_ROWS = [
    (name, build, threads)
    for name, build in TAKEN
    for threads in (THREADS if "threads" not in name else (1,))
]


@pytest.mark.parametrize(
    "name,build,threads", THREAD_ROWS, ids=[f"{n}-{t}" for n, _, t in THREAD_ROWS]
)
def test_taken_calls_are_the_reference(name, build, threads):
    expected, oracle = reference_run(_with_threads(build(), threads))
    assert expected == ("ok", None), expected
    case = _with_threads(build(), threads)
    with np.errstate(all="ignore"):
        path = getattr(ext, case.entry)(*getattr(case, "positional", ()), **case.kwargs)
    assert path == "fast"
    assert wc.same_bytes(case.snapshot(), oracle) == []
    case = _with_threads(build(), threads)
    with np.errstate(all="ignore"):
        assert wc.outcome(entry_of(case), case) == ("ok", None)
    assert wc.same_bytes(case.snapshot(), oracle) == []


#: The taken rows whose builder places special values (random_case's ``special``).
SPECIAL_ROWS = [
    (name, build)
    for name, build in TAKEN
    if name.endswith(
        (
            " special",
            " misaligned",
            " large",
            " spread past the grid",
            " spread past the grid, truncate",
            " float32 data weights",
            " float32 data weights misaligned",
        )
    )
]


def _largest_reach(case):
    """The largest |u| and |v| of the case's samples, in cells, over half the
    grid's side (> 1: some samples lie past the grid)."""
    k = case.kwargs
    density = k[
        "grid" if case.entry == "grid_imaging_weights" else "grid_imaging_weight"
    ]
    m_u, m_v = density.shape[2:]
    f, dl = np.asarray(k["frequency_coord"]), np.asarray(k["delta_lm"])
    uvw = np.asarray(k["uvw"])
    with np.errstate(all="ignore"):
        u = np.nanmax(np.abs(uvw[..., None, 0] * (f * dl[0] * m_u / wc.C)))
        v = np.nanmax(np.abs(uvw[..., None, 1] * (f * dl[1] * m_v / wc.C)))
    return max(u / (m_u / 2), v / (m_v / 2))


@pytest.mark.parametrize("name,build", SPECIAL_ROWS, ids=[n for n, _ in SPECIAL_ROWS])
def test_the_corpus_reaches_its_special_values(name, build):
    """Review round 1, H1: the random rows spread over the grid (past it at a
    spread of 1.2), and their special grid words (NaN payloads, -0) and
    densities (NaN, infinite, subnormal) lie on cells that the samples reach,
    where the reference adds to or reads them."""
    case = build()
    reach = _largest_reach(case)
    assert reach > (1.0 if "past the grid" in name else 0.3), reach
    k = case.kwargs
    if case.entry == "grid_imaging_weights":
        reached = wc.reached_cells(case)
        assert reached.size > 100
        grid = k["grid"]
        flat = grid.reshape(-1)
        bits = flat.view(np.uint64 if grid.dtype == np.float64 else np.uint32)
        nan = wc.QNAN_PAYLOAD if grid.dtype == np.float64 else 0x7FC0ABCD
        negative_zeros = np.flatnonzero((flat == 0) & np.signbit(flat))
        assert np.isin(np.flatnonzero(bits == nan), reached).sum() >= 4
        assert np.isin(negative_zeros, reached).sum() >= 4
        before = bits[negative_zeros].copy()
        with np.errstate(all="ignore"):
            wc.call(reference.grid_imaging_weights, case)
        assert (bits[negative_zeros] != before).any(), "no -0 cell received a weight"
    else:
        density = k["grid_imaging_weight"].reshape(-1)
        reached = wc.reached_cells(case, tuple(sorted(set(k["pol_map"].tolist()))))
        assert reached.size > 100
        tiny = density.dtype.type(1e-45)
        for special in (np.isnan(density), np.isinf(density), density == tiny):
            assert np.isin(np.flatnonzero(special), reached).any(), name


#: The rows of the team test: each gridder row at 1, 2 and 5 bands per thread, each
#: degrid row once (it has no bands).
TEAM_ROWS = [
    (name, build, bands)
    for name, build in TAKEN
    for bands in ((1, 2, 5) if name.startswith("grid") else (2,))
]


@pytest.mark.parametrize("block", (1, 7, 64, 0))
@pytest.mark.parametrize("threads", (2, 3, 5, 8))
@pytest.mark.parametrize(
    "name,build,bands", TEAM_ROWS, ids=[f"{n}-bands{b}" for n, _, b in TEAM_ROWS]
)
def test_teams_blocks_and_bands_are_the_reference(name, build, bands, threads, block):
    _, oracle = reference_run(build())
    case = _with_threads(build(), threads)
    with np.errstate(all="ignore"):
        path, stats = ext._weights_blocked(
            case.entry,
            *getattr(case, "positional", ()),
            block=block,
            bands_per_thread=bands,
            work_cap=False,
            **case.kwargs,
        )
    assert (path, stats["reason"]) == ("fast", None)
    if _works(case):
        given = int(case.kwargs["processing_function_threads"])
        assert stats["threads"] == min(max(given, 1), _cpus())
    assert wc.same_bytes(case.snapshot(), oracle) == []


def _cpus():
    import os

    return (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count()
    )


@pytest.mark.parametrize(
    "name,rule,effect,build", wc.DECLINES, ids=[r[0] for r in wc.DECLINES]
)
def test_declined_calls_are_the_reference(name, rule, effect, build):
    case = build()
    before = case.snapshot()
    with np.errstate(all="ignore"):
        path, stats = ext._weights_blocked(
            case.entry, *getattr(case, "positional", ()), **case.kwargs
        )
        assert (
            getattr(ext, case.entry)(*getattr(case, "positional", ()), **case.kwargs)
            == "declined"
        )
    assert (path, stats["reason"]) == ("declined", rule)
    assert wc.same_bytes(case.snapshot(), before) == []
    with np.errstate(all="ignore"):
        expected, oracle = reference_run(build())
        case = build()
        got = wc.outcome(entry_of(case), case)
    assert got == expected
    assert wc.same_bytes(case.snapshot(), oracle) == []
    kind = {"raises": "raise", "writes and raises": "raise"}.get(effect, "ok")
    assert got[0] == kind, (effect, got)
    if effect == "writes and raises":
        assert got[1] == ("ValueError", "NaN in briggs_factors")


def test_every_rule_has_a_decline_row():
    """Each entry's rows cover each rule it has (rule 3's element count is
    not reachable with a NumPy array, rule 4's traps and rule 6 have tests of
    their own)."""
    common = {
        wc.BINDING,
        wc.GRID_TYPE,
        wc.OUTPUT_TYPE,
        wc.ARRAY_TYPE,
        wc.CAST,
        wc.SCALAR,
        wc.DIMENSIONS,
        wc.CONTIGUOUS,
        wc.WRITABLE,
        wc.INT_RANGE,
        wc.SHAPE,
        wc.MAP_VALUE,
        wc.OVERLAP,
        wc.SIGNALLING_NAN,
    }
    for entry in wc.ENTRIES:
        rules = {rule for name, rule, _, _ in wc.DECLINES if name.startswith(entry[:4])}
        assert rules == common | ({wc.BRIGGS} if entry.startswith("degrid") else set())


# ----------------------------------------------------------------- rule 4: signalling NaNs
@pytest.mark.parametrize("where", ["first", "last", "none"])
@pytest.mark.parametrize("threads", [1, 2, 5])
@pytest.mark.parametrize("entry", wc.ENTRIES)
def test_a_team_scans_for_a_signalling_nan(entry, threads, where):
    """Each worker scans its part of a float32 weights array before anything
    is written: a signalling NaN in any part declines the call with nothing
    written; without one the call runs and its scan time is reported."""
    case = _with_threads(wc.signalling_case(entry, where), threads)
    before = case.snapshot()
    with np.errstate(all="ignore"):
        path, stats = ext._weights_blocked(entry, work_cap=False, **case.kwargs)
    assert stats["threads"] == min(threads, _cpus())
    if where == "none":
        assert (path, stats["reason"]) == ("fast", None)
        assert stats["scan_ns"] > 0
    else:
        assert (path, stats["reason"]) == ("declined", wc.SIGNALLING_NAN)
        assert wc.same_bytes(case.snapshot(), before) == []


@pytest.mark.parametrize("policy", wc.POLICIES)
@pytest.mark.parametrize("entry", wc.ENTRIES)
def test_a_signalling_nan_follows_numpys_error_policy(entry, policy):
    """Review round 1, C1: the reference's float64 copy of float32 weights
    holding a signalling NaN warns (default), or fails with TypeError before
    writing (np.errstate(invalid="raise"), a warnings filter "error");
    weights=fast declines the call, so its outcome, warnings and bytes are the
    reference's under each policy."""
    case = wc.signalling_case(entry)
    expected, warned = wc.outcome_under(policy, getattr(reference, entry), case)
    oracle = case.snapshot()
    case = wc.signalling_case(entry)
    assert wc.outcome_under(policy, entry_of(case), case) == (expected, warned)
    assert wc.same_bytes(case.snapshot(), oracle) == []
    if policy == "default":
        assert expected == ("ok", None) and warned
    else:
        assert expected[0] == "raise" and expected[1][0] == "TypeError"


def test_signalling_nan_entry():
    """The private scan of weights=gpu: any signalling NaN, whatever its
    sign, payload or place; never a quiet NaN or an infinity; a float32
    C-contiguous native array only."""
    words = np.full(200_003, 1.0, np.float32)
    assert not ext._signalling_nan(words)
    bits = words.view(np.uint32)
    for quiet in (0x7FC00000, 0xFFC12345, 0x7F800000, 0xFF800000, 0x7FFFFFFF):
        bits[-1] = quiet
        assert not ext._signalling_nan(words)
    for at in (0, 4095, 4096, 100_000, words.size - 1):
        for value in (0x7F800001, 0xFFA00001, 0x7FBFFFFF):
            bits[:] = 0x3F800000
            bits[at] = value
            assert ext._signalling_nan(words), (at, hex(value))
    assert not ext._signalling_nan(np.empty(0, np.float32))
    ones = np.ones(8, np.float32)
    for bad in (
        ones.astype(np.float64),
        ones[::2],
        ones.byteswap().view(ones.dtype.newbyteorder()),
    ):
        with pytest.raises(ValueError, match="C-contiguous native float32"):
            ext._signalling_nan(bad)


# ----------------------------------------------------------------- rule 6
def _new_live_threads(before):
    """The tasks of this process that were not there before and have not
    exited (a joined thread's task, while the kernel still lists it, is a
    zombie or dead: state Z or X).
    Re-checked every 10 ms for up to 2 s: a joined thread may still be exiting."""
    deadline = time.monotonic() + 2.0
    while True:
        live = []
        for task in Path("/proc/self/task").iterdir():
            if task.name in before:
                continue
            try:
                state = (task / "stat").read_text().rpartition(")")[2].split()[0]
            except OSError:  # gone meanwhile
                continue
            if state not in ("Z", "X"):
                live.append((task.name, state))
        if not live or time.monotonic() >= deadline:
            return live
        time.sleep(0.01)


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="counts /proc/self/task"
)
@pytest.mark.parametrize("fault", ["fail_alloc", "fail_thread_start"])
@pytest.mark.parametrize("entry", wc.ENTRIES)
def test_rule_6_faults(entry, fault):
    """A scratch allocation that fails, or the start of the team's second
    worker that fails: declined with nothing written, and no thread of the
    call outlives it."""
    case = _with_threads(wc.random_case(50, entry), 4)
    before = case.snapshot()
    tasks = {task.name for task in Path("/proc/self/task").iterdir()}
    value = True if fault == "fail_alloc" else 2
    path, stats = ext._weights_blocked(
        entry, work_cap=False, **{fault: value}, **case.kwargs
    )
    reason = wc.SCRATCH if fault == "fail_alloc" else wc.THREAD_START
    assert (path, stats["reason"]) == ("declined", reason)
    assert wc.same_bytes(case.snapshot(), before) == []
    assert _new_live_threads(tasks) == []


def test_blocked_entry_validates_its_options():
    case = wc.random_case(51, "grid_imaging_weights")
    with pytest.raises(ValueError, match="block must be >= 0"):
        ext._weights_blocked("grid_imaging_weights", block=-1, **case.kwargs)
    with pytest.raises(ValueError, match="entry must be"):
        ext._weights_blocked("anti_alias_grid", **case.kwargs)


# ----------------------------------------------------------------- stats
@pytest.mark.parametrize("threads", (1, 3))
def test_grid_stats_and_scratch(threads):
    case = _with_threads(
        wc.random_case(52, "grid_imaging_weights", n_baseline=200), threads
    )
    path, stats = ext._weights_blocked(
        "grid_imaging_weights", block=100, work_cap=False, **case.kwargs
    )
    n = 3 * 200 * 4
    m_u = case.kwargs["grid"].shape[2]
    bin_rows = max(1, -(-threads * m_u // 65536))
    bins = -(-m_u // bin_rows)
    scratch = (
        24 * 4
        + 100 * 32
        + (threads + 1) * 4 * bins
        + 8 * (2 * threads + 1)
        + 8 * threads
    )
    assert path == "fast"
    assert stats["threads"] == threads and stats["R"] == 100
    assert stats["blocks"] == -(-n // 100)
    assert stats["bands"] == (1 if threads == 1 else 2 * threads)
    assert stats["scratch_bytes"] == scratch


def test_thread_cap_by_work():
    """A call of fewer than 2 * 2**15 samples runs on one thread whatever
    processing_function_threads asks."""
    case = _with_threads(wc.random_case(53, "grid_imaging_weights"), 8)
    _, stats = ext._weights_blocked("grid_imaging_weights", **case.kwargs)
    assert stats["threads"] == 1
    case = _with_threads(wc.random_case(53, "degrid_imaging_weights"), 8)
    _, stats = ext._weights_blocked("degrid_imaging_weights", **case.kwargs)
    assert stats["threads"] == 1 and stats["scratch_bytes"] == 24 * 4 + 8


# ----------------------------------------------------------------- bind
def test_bind():
    for entry in wc.ENTRIES:
        assert fast.bind(entry) is getattr(fast, entry)
        assert fast.bind(entry, isa="generic") is getattr(fast, entry)
    with pytest.raises(ValueError, match="not an entry"):
        fast.bind("anti_alias_grid")
    with pytest.raises(ValueError, match="isa='avx512'"):
        fast.bind("grid_imaging_weights", isa="avx512")
    with pytest.raises(TypeError):
        fast.bind("grid_imaging_weights", gpu_min_size=0)
    assert fast.ISA == "generic" and fast.DECLINED == "declined"


def test_an_isa_keyword_is_the_reference():
    """The extension's entries take no ``isa``: a call that passes one is the
    reference's, which refuses the keyword."""
    case = wc.random_case(54, "grid_imaging_weights")
    with pytest.raises(TypeError):
        fast.grid_imaging_weights(isa="generic", **case.kwargs)


# ------------------------------------------- rule 4: floating-point traps
FP_TRAPS_RUN = """
import ctypes, json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from tests.unit.kernels import weights_cases as wc
from astroviper._kernels.fast import weights as fast
from astroviper._kernels.fast.weights import _weights_fast_ext as ext
from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.grid_imaging_weights_cpp import (
    _grid_imaging_weights_ext as reference,
)

libm = ctypes.CDLL("libm.so.6")
mode = ctypes.create_string_buffer(8)  # glibc x86-64 femode_t: x87 control word, MXCSR at 4


def mxcsr(value=None):
    libm.fegetmode(mode)
    if value is not None:
        mode[4:8] = value.to_bytes(4, "little")
        libm.fesetmode(mode)
    return int.from_bytes(mode.raw[4:8], "little")


def unmasked(bit, function, *args, **kwargs):
    mxcsr(default & ~bit)
    try:
        return function(*args, **kwargs)
    finally:
        mxcsr(default)


default = mxcsr()
out = {"default_masked": default & 0x1F80 == 0x1F80, "masks": {}, "wrapper": {}}
for entry in wc.ENTRIES:
    for bit in (0x80, 0x100, 0x200, 0x400, 0x800, 0x1000):
        case = wc.random_case(60, entry)
        before = case.snapshot()
        path, stats = unmasked(bit, ext._weights_blocked, entry, **case.kwargs)
        out["masks"][f"{entry} {bit:#x}"] = [path, stats["reason"], wc.same_bytes(case.snapshot(), before)]
    # with division by zero unmasked (which these calls never make), the
    # selected entry declines and the reference runs and completes
    case, oracle = wc.random_case(61, entry), wc.random_case(61, entry)
    unmasked(0x200, getattr(fast, entry), **case.kwargs)
    getattr(reference, entry)(**oracle.kwargs)
    out["wrapper"][entry] = wc.same_bytes(case.snapshot(), oracle.snapshot())
print("RESULT", json.dumps(out))
"""


@pytest.mark.skipif(
    platform.machine().lower() not in ("x86_64", "amd64")
    or not sys.platform.startswith("linux"),
    reason="sets MXCSR through glibc's femode_t",
)
def test_floating_point_traps_decline(run_python):
    """With any one of the six exceptions unmasked in MXCSR on the calling
    thread, both entries decline (rule 4) with nothing written; the selected
    entry then runs the reference, whose bytes it gives."""
    root = str(Path(__file__).parents[3])
    result = json.loads(run_python("-c", FP_TRAPS_RUN, root).rpartition("RESULT ")[2])
    assert result["default_masked"]
    assert len(result["masks"]) == 2 * 6
    for key, row in result["masks"].items():
        assert row == ["declined", wc.TRAPS, []], key
    assert result["wrapper"] == {entry: [] for entry in wc.ENTRIES}


FP_TEAMS_RUN = (
    FP_TRAPS_RUN.partition("default = mxcsr()")[0]
    + """
default = mxcsr()
out = {}
for name, bits in (("toward zero", 0x6000), ("up", 0x4000), ("flush to zero", 0x8000),
                   ("denormals are zero", 0x40)):
    for entry in wc.ENTRIES:
        for wdtype in (np.float64, np.float32):
            cases = []
            for _ in range(2):
                case = wc.random_case(63, entry, n_time=4, n_baseline=300, n_vis_chan=8,
                                      plane=(48, 48), weights_dtype=wdtype)
                weights = case.kwargs["data_weights" if entry.startswith("grid") else "data_weight"]
                tiny = np.finfo(weights.dtype).smallest_subnormal
                weights.reshape(-1)[1::7] = tiny
                weights.reshape(-1)[3::11] = -tiny
                density = case.kwargs["grid" if entry.startswith("grid") else "grid_imaging_weight"]
                density.reshape(-1)[::5] = np.finfo(density.dtype).smallest_subnormal
                case.kwargs["processing_function_threads"] = 4
                cases.append(case)
            oracle, case = cases
            mxcsr(default | bits)
            try:
                got = wc.outcome(getattr(reference, entry), oracle)
                path, stats = ext._weights_blocked(entry, work_cap=False, block=97, **case.kwargs)
            finally:
                mxcsr(default)
            out[f"{name} {entry} {np.dtype(wdtype).name}"] = [
                got[0], path, stats["threads"], wc.same_bytes(case.snapshot(), oracle.snapshot())]
print("RESULT", json.dumps(out))
"""
)


@pytest.mark.skipif(
    platform.machine().lower() not in ("x86_64", "amd64")
    or not sys.platform.startswith("linux"),
    reason="sets MXCSR through glibc's femode_t",
)
def test_a_team_in_another_floating_point_state_is_the_reference(run_python):
    """Review round 1, H3 (a): a team of 4 threads (blocks of 97 samples) in
    MXCSR's toward-zero and upward rounding, flush-to-zero and
    denormals-are-zero, with subnormal weights and grid words, float64 and
    float32 weights: the reference's bytes in the same state (each started
    thread takes the caller's MXCSR)."""
    root = str(Path(__file__).parents[3])
    result = json.loads(run_python("-c", FP_TEAMS_RUN, root).rpartition("RESULT ")[2])
    assert len(result) == 4 * 2 * 2
    for key, (got, path, threads, differ) in result.items():
        assert (got, path, differ) == ("ok", "fast", []), key
        assert threads == min(4, _cpus()), key


def test_an_unencodable_keyword_is_the_reference(run_python):
    """A keyword name that UTF-8 cannot encode (a lone surrogate) declines
    and writes nothing; the call is then the reference's (exit status and
    standard error of a fresh interpreter)."""
    code = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[2])\n"
        "from tests.unit.kernels import weights_cases as wc\n"
        "from astroviper._kernels.fast import weights as fast\n"
        "from astroviper._kernels.fast.weights import _weights_fast_ext as ext\n"
        "from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.grid_imaging_weights_cpp "
        "import _grid_imaging_weights_ext as reference\n"
        "case = wc.random_case(62, 'grid_imaging_weights')\n"
        "kwargs = case.kwargs | {'\\udcff': 1}\n"
        "if sys.argv[1] == 'fast':\n"
        "    before = case.snapshot()\n"
        "    print(ext.grid_imaging_weights(**kwargs), flush=True)\n"
        "    assert case.snapshot() == before\n"
        "    fast.grid_imaging_weights(**kwargs)\n"
        "else:\n"
        "    reference.grid_imaging_weights(**kwargs)\n"
    )
    root = str(Path(__file__).parents[3])
    quiet = {"PYTHONFAULTHANDLER": "", "PYTHONDEVMODE": ""}
    fast_run, ref_run = (
        run_python("-c", code, name, root, check=False, **quiet)
        for name in ("fast", "ref")
    )
    assert fast_run.stdout == "declined\n" and ref_run.returncode != 0
    assert fast_run.returncode == ref_run.returncode
    assert fast_run.stderr.splitlines()[-1] == ref_run.stderr.splitlines()[-1]


# ------------------------------------------- the private entries of weights=gpu
@pytest.mark.parametrize("entry", wc.ENTRIES)
def test_accept_gives_the_arguments_as_the_reference_takes_them(entry):
    """``_accept``: rules 1-5 only; the arguments by name, the caller's own
    arrays, n_uv and delta_lm as cast, the scalars as converted."""
    case = _with_threads(wc.random_case(55, entry), 3)
    case.kwargs["delta_lm"] = list(case.kwargs["delta_lm"])
    case.kwargs["truncate_uv_cells"] = np.bool_(True)
    reason, call = ext._accept(entry, *case.args())
    assert reason is None
    for name in wc.PARAMETERS[entry][:-4]:
        assert call[name] is case.kwargs[name]
    assert (
        call["delta_lm"].dtype == np.float64
        and call["delta_lm"].tolist() == case.kwargs["delta_lm"]
    )
    assert call["n_uv"].dtype == np.int64
    assert (
        call["processing_function_threads"] == 3 and call["truncate_uv_cells"] is True
    )
    name, rule, _, build = next(
        r for r in wc.DECLINES if r[0].startswith(entry[:4]) and r[1] == wc.OVERLAP
    )
    assert ext._accept(entry, **build().kwargs) == (rule, None)


@pytest.mark.parametrize("truncate", (False, True))
def test_fold_sums_is_the_reference_chain(truncate):
    """``_fold_sums`` over the flags of the reference's own placement (a
    NumPy oracle of its cell rules) adds the reference's sum_weight bytes,
    whatever pieces the samples are cut into."""

    def build():
        return wc.random_case(
            56,
            "grid_imaging_weights",
            truncate=truncate,
            special=True,
            n_chan_g=3,
            n_vis_chan=5,
        )

    oracle = build()
    reference.grid_imaging_weights(**oracle.kwargs)
    case = build()
    flags = _flags(case)
    n = flags.size
    for a, b in ((0, 7), (7, 300), (300, n)):
        ext._fold_sums(np.ascontiguousarray(flags[a:b]), a, **case.kwargs)
    assert case.kwargs["sum_weight"].tobytes() == oracle.kwargs["sum_weight"].tobytes()
    with pytest.raises(ValueError, match="within the call's samples"):
        ext._fold_sums(flags, 1, **case.kwargs)
    with pytest.raises(ValueError, match="uint8"):
        ext._fold_sums(flags.astype(np.int16), 0, **case.kwargs)
    with pytest.raises(ValueError, match="not accepted"):
        ext._fold_sums(flags, 0, **(case.kwargs | {"isa": 1}))


def _flags(case):
    """The reference's acceptance of each sample's cells (NumPy, its
    operations in its order): bit 0 direct, bit 1 conjugate."""
    k = case.kwargs
    grid = k["grid"]
    m_u, m_v = grid.shape[2:]
    with np.errstate(all="ignore"):
        su = -(k["frequency_coord"] * k["delta_lm"][0] * m_u) / wc.C
        sv = -(k["frequency_coord"] * k["delta_lm"][1] * m_v) / wc.C
        u = k["uvw"][:, :, None, 0] * su
        v = k["uvw"][:, :, None, 1] * sv
        cu, cv = m_u // 2, m_v // 2
        trunc = k["truncate_uv_cells"]
        r = np.trunc if trunc else (lambda x: np.floor(x + 0.5))
        ud, vd, uc, vc = r(u + cu), r(v + cv), r(-u + cu), r(-v + cv)
        lo = 0 if not trunc else 1
        ok = lambda a, m: (a >= lo) & (a < m)  # noqa: E731
        direct = ok(ud, m_u) & ok(vd, m_v)
        conj = ok(uc, m_u) & ok(vc, m_v)
        if not trunc:
            direct = conj = direct & conj
        w = k["data_weights"][..., 0]
        live = ~(np.isnan(u) | np.isnan(v) | np.isnan(w))
    return (
        (direct & live).astype(np.uint8) | ((conj & live).astype(np.uint8) << 1)
    ).reshape(-1)


def test_fp_default():
    assert ext._fp_default() is True
