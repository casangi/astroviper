"""``weights=gpu``: the GPU imaging-weight gridder and degridder.

The module is called directly (``astroviper._kernels.gpu.weights``, through
its ``bind``), with the corpus of ``weights_cases``, against the reference
binding called with the same arguments in the same process, every byte of
every buffer compared (guards and NaN payloads included).

* Routing, no device needed: the decline corpus takes path ``"declined"``
  with ``weights=fast``'s rule, and the reference's outcome (a float32
  weights array with a signalling NaN also under NumPy's three error
  policies); the default floor routes the corpus's small calls (``"floor"``,
  ``cpu_path`` fast); ``"empty"``, ``"shape"``, ``"fp_environment"`` (a fresh
  interpreter whose calling thread rounds toward zero, or flushes to zero;
  a host that is not x86-64), ``"no weights=fast"``; the options of
  ``bind``; importing the module imports neither CuPy nor a fast module.
* On the GPU (skipped without CuPy or a device): every taken call of the
  corpus at a floor of 0 runs on the GPU (path ``"gpu"``) with the
  reference's bytes at ``processing_function_threads`` 1, 6, 0 and -1; chunks
  of a few rows change no bit; a busy device routes the call to the CPU path
  (``"device_busy"``) when the runtime routes busy ``weights`` calls; a
  memory limit that holds nothing, or the call's boxes but not its chunk
  buffers, routes it ``"does not fit"`` (at the limit that holds them all it
  runs within it; the process's first such call is logged once); so do the
  boxes' OutOfMemoryError, the sort's
  MemoryError, a host MemoryError and a thread that cannot start; a failing
  launch raises with nothing written, a failure while copying back with a
  note that says so; the pool holds nothing after a call; the prewarm runs
  its calls on the GPU; and the PTX of every signature is exact at each
  architecture.
"""

import itertools
import json
import logging
import platform
import sys
import threading

import numpy as np
import pytest

from astroviper._kernels.gpu import _runtime
from astroviper._kernels.gpu import weights as gpu_weights
from tests.unit.kernels import ptx_audit
from tests.unit.kernels import weights_cases as wc

pytest.importorskip(
    "astroviper._kernels.fast.weights._weights_fast_ext",
    reason="fast imaging-weight module not built (the GPU path needs it)",
    exc_type=ModuleNotFoundError,
)

from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.grid_imaging_weights_cpp import (  # noqa: E402
    _grid_imaging_weights_ext as reference,
)

LIMIT = 6442450944
ON_GPU = {"gpu_min_size": 0, "gpu_memory_limit": LIMIT}
TAKEN = wc.taken_cases()
THREADS = (1, 6, 0, -1)
#: Whether the host is x86-64. The device makes x86's NaNs (SSE2's default NaN
#: has its sign set; gpu/weights.py:12-15), so elsewhere _routing returns
#: "fp_environment" for every call past "empty" and "floor"
#: (gpu/weights.py:331), before the "shape" rules and before _call scans for
#: rule 4 (_declines, gpu/weights.py:294-297), and available() is False
#: (gpu/weights.py:266): no call runs on the GPU. A follow-up PR (the device
#: making the host's NaN convention) is to lift that routing on AArch64, and
#: these host-dependent expectations with it.
X86_64 = platform.machine().lower() in ("x86_64", "amd64")
#: The route of a call that x86-64 declines by rule 4 (see X86_64).
SIGNALLING_NAN_ROUTE = (
    ("declined", {"reason": wc.SIGNALLING_NAN, "cpu_path": "ref"})
    if X86_64
    else ("routed", {"reason": "fp_environment", "cpu_path": "ref"})
)


@pytest.fixture
def reports(monkeypatch):
    """The module's ``report_path`` calls, as ``(kernel, path, fields)``."""
    seen = []
    monkeypatch.setattr(
        gpu_weights,
        "report_path",
        lambda kernel, path, **fields: seen.append((kernel, path, fields)),
    )
    return seen


@pytest.fixture
def no_device_run(monkeypatch):
    def reached(*args, **kwargs):
        raise AssertionError("the GPU ran a call")

    monkeypatch.setattr(gpu_weights, "_run", reached)


def _final(reports):
    kernel, path, fields = reports[-1]
    assert kernel == "weights"
    return path, fields


def _reference(case):
    return wc.outcome(getattr(reference, case.entry), case), case.snapshot()


# ---------------------------------------------------------------- routing
@pytest.mark.parametrize(
    "name,rule,effect,build", wc.DECLINES, ids=[r[0] for r in wc.DECLINES]
)
def test_declined_calls_are_the_reference(
    name, rule, effect, build, reports, no_device_run
):
    with np.errstate(all="ignore"):
        expected, oracle = _reference(build())
        case = build()
        got = wc.outcome(gpu_weights.bind(case.entry, **ON_GPU), case)
    assert got == expected
    assert wc.same_bytes(case.snapshot(), oracle) == []
    if rule == wc.SIGNALLING_NAN and name.endswith("no output pol"):
        # an empty call is routed to weights=fast, whose driver declines it
        assert _final(reports) == ("routed", {"reason": "empty", "cpu_path": "ref"})
    elif rule == wc.SIGNALLING_NAN:
        # off x86-64 routed to weights=fast first, whose driver declines it
        assert _final(reports) == SIGNALLING_NAN_ROUTE
    else:
        assert _final(reports) == ("declined", {"reason": rule, "cpu_path": "ref"})


@pytest.mark.parametrize("name,build", TAKEN, ids=[n for n, _ in TAKEN])
def test_the_default_floor_routes_small_calls_to_weights_fast(
    name, build, reports, no_device_run
):
    with np.errstate(all="ignore"):
        _, oracle = _reference(build())
        case = build()
        assert wc.outcome(getattr(gpu_weights, case.entry), case) == ("ok", None)
    assert wc.same_bytes(case.snapshot(), oracle) == []
    path, fields = _final(reports)
    samples = (
        case.kwargs["uvw"].shape[0]
        * case.kwargs["uvw"].shape[1]
        * case.kwargs["frequency_coord"].size
    )
    pols = case.kwargs["pol_map"].size if case.entry.startswith("degrid") else 1
    reason = "empty" if samples == 0 or pols == 0 else "floor"
    assert (path, fields) == ("routed", {"reason": reason, "cpu_path": "fast"})


def test_routing_rules(monkeypatch):
    fast = gpu_weights._fast_entries()
    case = wc.random_case(70, "grid_imaging_weights")
    reason, call = fast._accept(case.entry, **case.kwargs)
    assert reason is None
    # off x86-64 a call above the floor is routed "fp_environment" (see X86_64)
    taken, shape = (None, "shape") if X86_64 else ("fp_environment",) * 2
    assert gpu_weights._routing(case.entry, call, 0, fast) == taken
    assert gpu_weights._routing(case.entry, call, 3 * 40 * 4, fast) == taken
    assert gpu_weights._routing(case.entry, call, 3 * 40 * 4 + 1, fast) == "floor"
    monkeypatch.setattr(gpu_weights, "CHUNK_SAMPLES", 3)
    assert gpu_weights._routing(case.entry, call, 0, fast) == shape
    monkeypatch.setattr(gpu_weights, "CHUNK_SAMPLES", 4)
    monkeypatch.setattr(gpu_weights, "_KEY_CELLS", 2 * 64 * 60 - 1)
    assert gpu_weights._routing(case.entry, call, 0, fast) == shape
    empty = wc.random_case(70, "degrid_imaging_weights", n_pol_out=0)
    reason, call = fast._accept(empty.entry, **empty.kwargs)
    assert gpu_weights._routing(empty.entry, call, 0, fast) == "empty"


def test_a_host_that_is_not_x86_64_runs_every_call_on_weights_fast(
    monkeypatch, reports, no_device_run
):
    """Review round 1, C3: the device makes x86's NaNs (SSE2's default NaN),
    so on another host every call runs on weights=fast (routed
    ``"fp_environment"``) and the default prewarm leaves weights out."""
    monkeypatch.setattr(gpu_weights, "_X86_64", False)
    assert gpu_weights.available() is False
    for entry in wc.ENTRIES:
        with np.errstate(all="ignore"):
            _, oracle = _reference(wc.random_case(79, entry, special=True))
            case = wc.random_case(79, entry, special=True)
            gpu_weights.bind(entry, **ON_GPU)(**case.kwargs)
        assert wc.same_bytes(case.snapshot(), oracle) == []
        assert _final(reports) == (
            "routed",
            {"reason": "fp_environment", "cpu_path": "fast"},
        )


@pytest.mark.parametrize("policy", wc.POLICIES)
@pytest.mark.parametrize("entry", wc.ENTRIES)
def test_a_signalling_nan_follows_numpys_error_policy(
    entry, policy, reports, no_device_run
):
    """Review round 1, C1: a call that the GPU would run whose float32 weights
    hold a signalling NaN is declined (rule 4, the host's scan), so the
    reference runs it: its warning, its TypeError and its bytes under each
    NumPy error policy."""
    case = wc.signalling_case(entry)
    expected, warned = wc.outcome_under(policy, getattr(reference, entry), case)
    oracle = case.snapshot()
    case = wc.signalling_case(entry)
    got = wc.outcome_under(policy, gpu_weights.bind(entry, **ON_GPU), case)
    assert got == (expected, warned)
    assert wc.same_bytes(case.snapshot(), oracle) == []
    assert _final(reports) == SIGNALLING_NAN_ROUTE


def test_without_weights_fast_every_call_is_the_reference(
    monkeypatch, reports, no_device_run
):
    monkeypatch.setitem(sys.modules, gpu_weights.FAST_EXTENSION, None)
    monkeypatch.setattr(gpu_weights, "_fast", None)
    for entry in wc.ENTRIES:
        _, oracle = _reference(wc.random_case(71, entry))
        case = wc.random_case(71, entry)
        gpu_weights.bind(entry, **ON_GPU)(**case.kwargs)
        assert wc.same_bytes(case.snapshot(), oracle) == []
        assert _final(reports) == (
            "routed",
            {"reason": "no weights=fast", "cpu_path": "ref"},
        )


def test_bind_options():
    for entry in wc.ENTRIES:
        assert gpu_weights.bind(entry) is getattr(gpu_weights, entry)
        assert gpu_weights.bind(entry, gpu_min_size=0) is not getattr(
            gpu_weights, entry
        )
    with pytest.raises(ValueError, match="not an entry"):
        gpu_weights.bind("anti_alias_grid")
    with pytest.raises(ValueError, match="gpu_min_size=-1"):
        gpu_weights.bind("grid_imaging_weights", gpu_min_size=-1)
    with pytest.raises(TypeError, match="gpu_min_size=1.5"):
        gpu_weights.bind("grid_imaging_weights", gpu_min_size=1.5)
    with pytest.raises(TypeError, match="gpu_min_size=True"):
        gpu_weights.bind("grid_imaging_weights", gpu_min_size=True)
    with pytest.raises((TypeError, ValueError), match="gpu_memory_limit"):
        gpu_weights.bind("grid_imaging_weights", gpu_memory_limit=-1)
    with pytest.raises(TypeError):
        gpu_weights.bind("grid_imaging_weights", isa="best")
    assert gpu_weights.DEFAULT_MIN_SIZE == 6_000_000
    assert gpu_weights.available() is X86_64  # see X86_64


IMPORTS = """
import json, sys
import astroviper._kernels
before = set(sys.modules)  # the modules that AstroVIPER's own imports bring (zarr may import CuPy)
import astroviper._kernels.gpu.weights as w
new = set(sys.modules) - before
print("RESULT", json.dumps({
    "cupy": sorted(m for m in new if m.split(".")[0] == "cupy"),
    "fast": sorted(m for m in new if m.startswith("astroviper._kernels.fast")),
}))
"""


def test_importing_the_module_imports_no_cupy_and_no_fast_module(run_python):
    out = json.loads(run_python("-c", IMPORTS).rpartition("RESULT ")[2])
    assert out == {"cupy": [], "fast": []}


FP_ENVIRONMENT = """
import ctypes, json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from tests.unit.kernels import weights_cases as wc
from astroviper._kernels.gpu import weights as w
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


reports = []
w.report_path = lambda kernel, path, **fields: reports.append((path, fields))
w._run = None  # never reached
default = mxcsr()
out = {}
for name, bits in (("toward zero", 0x6000), ("flush to zero", 0x8000), ("denormals are zero", 0x40)):
    for entry in wc.ENTRIES:
        case, oracle = wc.random_case(72, entry, special=True), wc.random_case(72, entry, special=True)
        mxcsr(default | bits)
        try:
            w.bind(entry, gpu_min_size=0)(**case.kwargs)
            getattr(reference, entry)(**oracle.kwargs)
        finally:
            mxcsr(default)
        out[f"{name} {entry}"] = [reports[-1], wc.same_bytes(case.snapshot(), oracle.snapshot())]
print("RESULT", json.dumps(out))
"""


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"),
    reason="sets x86-64 MXCSR through glibc's femode_t",
)
def test_a_thread_that_does_not_round_to_nearest_runs_on_the_cpu_path(run_python):
    """Rounding toward zero, flush-to-zero or denormals-are-zero on the calling
    thread: the call runs on weights=fast (routed ``"fp_environment"``), in
    that environment, with the reference's bytes in it."""
    from pathlib import Path

    root = str(Path(__file__).parents[3])
    out = json.loads(run_python("-c", FP_ENVIRONMENT, root).rpartition("RESULT ")[2])
    assert len(out) == 6
    for key, (report, differ) in out.items():
        assert report == ["routed", {"reason": "fp_environment", "cpu_path": "fast"}], (
            key
        )
        assert differ == [], key


# ---------------------------------------------------------------- on the GPU
@pytest.fixture(scope="module")
def device():
    """The CUDA device: the tests that use it skip without CuPy or a device,
    and off x86-64, where no call runs on the GPU (see X86_64)."""
    if not X86_64:
        pytest.skip("weights=gpu runs every call on the CPU path off x86-64")
    try:
        return _runtime.require_device()
    except RuntimeError as e:
        pytest.skip(f"no GPU: {e}")


def _on_gpu(case, threads=None):
    if (
        threads is not None
        and type(case.kwargs.get("processing_function_threads")) is int
        and case.kwargs["processing_function_threads"] == 1
    ):
        case.kwargs["processing_function_threads"] = threads
    with np.errstate(all="ignore"):
        return wc.outcome(gpu_weights.bind(case.entry, **ON_GPU), case)


def _works(case):
    samples = (
        case.kwargs["uvw"].shape[0]
        * case.kwargs["uvw"].shape[1]
        * case.kwargs["frequency_coord"].size
    )
    pols = case.kwargs["pol_map"].size if case.entry.startswith("degrid") else 1
    return samples > 0 and pols > 0


#: Each taken row at each thread count of THREADS, a row that sets its own
#: ``processing_function_threads`` once, with it.
THREAD_ROWS = [
    (name, build, threads)
    for name, build in TAKEN
    for threads in (THREADS if "threads" not in name else (1,))
]


@pytest.mark.parametrize(
    "name,build,threads", THREAD_ROWS, ids=[f"{n}-{t}" for n, _, t in THREAD_ROWS]
)
def test_taken_calls_run_on_the_gpu_with_the_reference_bytes(
    name, build, threads, device, reports
):
    with np.errstate(all="ignore"):
        _, oracle = _reference(build())
    case = build()
    assert _on_gpu(case, threads) == ("ok", None)
    assert wc.same_bytes(case.snapshot(), oracle) == []
    path, fields = _final(reports)
    if not _works(case):
        assert (path, fields) == ("routed", {"reason": "empty", "cpu_path": "fast"})
    else:
        assert path == "gpu" and "reason" not in fields
        assert (
            fields["chunks"] >= 1
            and fields["device_s"] > 0
            and fields["box_bytes"] >= 0
        )


@pytest.mark.parametrize("rows", (1, 3, 7))
@pytest.mark.parametrize("entry", wc.ENTRIES)
def test_chunks_change_no_bit(entry, rows, device, reports, monkeypatch):
    """Chunks of ``rows`` rows (2,000 to 5,000 rows a call) give the
    reference's bytes, the hot spot's included."""
    for build in (
        lambda: wc.random_case(73, entry, special=True, n_baseline=300),
        lambda: wc.hot_spot(entry),
    ):
        _, oracle = _reference(build())
        case = build()
        monkeypatch.setattr(
            gpu_weights, "CHUNK_SAMPLES", rows * case.kwargs["frequency_coord"].size
        )
        assert _on_gpu(case) == ("ok", None)
        assert wc.same_bytes(case.snapshot(), oracle) == []
        assert _final(reports)[0] == "gpu"


@pytest.mark.parametrize("entry", wc.ENTRIES)
def test_a_busy_device_routes_the_call_to_its_cpu_path(
    entry, device, reports, monkeypatch
):
    monkeypatch.setattr(
        _runtime, "ROUTE_WHEN_BUSY", _runtime.ROUTE_WHEN_BUSY | {"weights"}
    )
    held, release = threading.Event(), threading.Event()

    def hold():
        with device.lock:
            held.set()
            release.wait(60)

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert held.wait(60)
        _, oracle = _reference(wc.random_case(74, entry))
        case = wc.random_case(74, entry)
        assert _on_gpu(case) == ("ok", None)
    finally:
        release.set()
        holder.join()
    assert wc.same_bytes(case.snapshot(), oracle) == []
    assert _final(reports) == ("routed", {"reason": "device_busy", "cpu_path": "fast"})


@pytest.mark.parametrize("entry", wc.ENTRIES)
def test_a_call_that_does_not_fit_runs_on_the_cpu_path(entry, device, reports):
    _, oracle = _reference(wc.random_case(75, entry))
    case = wc.random_case(75, entry)
    with np.errstate(all="ignore"):
        gpu_weights.bind(entry, gpu_min_size=0, gpu_memory_limit=4096)(**case.kwargs)
    assert wc.same_bytes(case.snapshot(), oracle) == []
    assert _final(reports) == ("routed", {"reason": "does not fit", "cpu_path": "fast"})


@pytest.mark.parametrize("entry", wc.ENTRIES)
def test_the_first_call_that_does_not_fit_is_logged(
    entry, device, reports, monkeypatch, caplog
):
    """The process's first call routed ``"does not fit"`` is logged once,
    with the bytes it needs, those available and the limit (B-L4)."""
    monkeypatch.setattr(gpu_weights, "_warned", set())
    function = gpu_weights.bind(entry, gpu_min_size=0, gpu_memory_limit=4096)
    with caplog.at_level(logging.WARNING, logger="astroviper.kernels"):
        for _ in range(2):
            case = wc.random_case(75, entry)
            with np.errstate(all="ignore"):
                function(**case.kwargs)
            assert _final(reports) == (
                "routed",
                {"reason": "does not fit", "cpu_path": "fast"},
            )
    messages = [r.getMessage() for r in caplog.records]
    (warning,) = (m for m in messages if m.startswith("weights=gpu: a call does not"))
    assert "(needs " in warning and "a limit of 4096 bytes" in warning


def _fit_case(entry):
    """24,000 samples over 0.95 of the half grid of two 256 x 256 planes:
    boxes of most of each plane, about as large as a chunk's buffers."""
    return wc.random_case(80, entry, n_baseline=2000, plane=(256, 256), spread=0.95)


@pytest.mark.parametrize("entry", wc.ENTRIES)
def test_the_second_fit_counts_the_buffers_still_to_come(
    entry, device, reports, monkeypatch
):
    """Review round 1, R1: the fit before the boxes counts them, their table
    and the per-chunk buffers allocated after them (the gridder's keys and
    their sort's buffers, the degrid's chunk of data and imaging weights). A
    limit that holds the call's resident buffers and its boxes but not its
    chunk buffers routes it ``"does not fit"`` at that fit, having written
    nothing; at the limit that holds them all it runs on the GPU within it."""
    seen = []
    fit = gpu_weights._Worker.fit

    def recording(self, nbytes):
        seen.append((nbytes, device.pool.used_bytes()))
        return fit(self, nbytes)

    monkeypatch.setattr(gpu_weights._Worker, "fit", recording)
    base = device.pool.used_bytes()
    assert _on_gpu(_fit_case(entry)) == ("ok", None)  # within LIMIT: the sizes
    (_, _), (second, used) = seen
    box = _final(reports)[1]["box_bytes"]
    rest = second - box  # the table, the chunk buffers, the pool's rounding
    assert rest > 2**16 and box > rest // 2
    for limit, expected in (
        (used + box + rest // 2, "does not fit"),
        (used + second, None),
    ):
        seen.clear()
        with np.errstate(all="ignore"):
            _, oracle = _reference(_fit_case(entry))
            case = _fit_case(entry)
            gpu_weights.bind(entry, gpu_min_size=0, gpu_memory_limit=limit)(
                **case.kwargs
            )
        assert wc.same_bytes(case.snapshot(), oracle) == []
        path, fields = _final(reports)
        assert len(seen) == 2, seen  # the first fit passes either way
        if expected is None:
            assert path == "gpu"
            assert base + fields["device_bytes"] <= limit
        else:
            assert (path, fields) == (
                "routed",
                {"reason": expected, "cpu_path": "fast"},
            )


def _raising(error):
    def raising(*args, **kwargs):
        raise error

    return raising


#: The resource failures of each entry (the sort and the sums' thread are the
#: gridder's only).
FAILURES = [
    (entry, failure)
    for entry in wc.ENTRIES
    for failure in ("device box", "sort", "host memory", "thread start")
    if entry.startswith("grid") or failure in ("device box", "host memory")
]


@pytest.mark.parametrize(
    "entry,failure", FAILURES, ids=[f"{e[:4]}-{f}" for e, f in FAILURES]
)
def test_a_resource_failure_before_writing_runs_the_call_on_its_cpu_path(
    entry, failure, device, reports, monkeypatch
):
    """Review round 1, C2 and H3 (b): CuPy's OutOfMemoryError for the boxes,
    the sort's MemoryError (gridder), a host MemoryError, a thread that
    cannot start (the gridder's sums): nothing has been written, so the call
    is routed ``"does not fit"`` and runs on weights=fast."""
    oom = device.cp.cuda.memory.OutOfMemoryError
    if failure == "device box":
        empty = gpu_weights._Worker.empty

        def failing_box(self, shape, dtype):
            if "box_bytes" in self.stats:  # the boxes are the first after it
                raise oom(1, 0)
            return empty(self, shape, dtype)

        monkeypatch.setattr(gpu_weights._Worker, "empty", failing_box)
    elif failure == "sort":
        sort = gpu_weights._Grid._sort

        class Keys:
            size = 1

            def sort(self):
                raise MemoryError("std::bad_alloc")

        monkeypatch.setattr(
            gpu_weights._Grid, "_sort", lambda self, keys: sort(self, Keys())
        )
    elif failure == "host memory":
        monkeypatch.setattr(gpu_weights, "_scales", _raising(MemoryError()))
    else:

        class Thread(threading.Thread):
            def start(self):
                raise RuntimeError("can't start new thread")

        monkeypatch.setattr(gpu_weights.threading, "Thread", Thread)
    with np.errstate(all="ignore"):
        _, oracle = _reference(wc.random_case(81, entry))
    case = wc.random_case(81, entry)
    assert _on_gpu(case) == ("ok", None)
    assert wc.same_bytes(case.snapshot(), oracle) == []
    assert _final(reports) == ("routed", {"reason": "does not fit", "cpu_path": "fast"})


@pytest.mark.parametrize("entry", wc.ENTRIES)
def test_a_failure_while_copying_back_says_so(entry, device, monkeypatch):
    """Review round 1, H3 (c): an error while the results are copied back
    raises with the note that part of the outputs may be written; the
    degrid's chunks written before it hold the reference's bytes, the rest
    their own."""
    case = wc.random_case(82, entry, n_baseline=50)
    before = case.snapshot()
    with np.errstate(all="ignore"):
        _, oracle = _reference(wc.random_case(82, entry, n_baseline=50))
    C = case.kwargs["frequency_coord"].size
    if entry.startswith("grid"):
        copy_boxes = gpu_weights._Worker.copy_boxes

        def failing(self, table, box, grid, planes, extents, kind):
            if kind == "down":
                raise RuntimeError("injected")
            return copy_boxes(self, table, box, grid, planes, extents, kind)

        monkeypatch.setattr(gpu_weights._Worker, "copy_boxes", failing)
    else:
        monkeypatch.setattr(gpu_weights, "CHUNK_SAMPLES", 3 * C)  # 3 rows a chunk
        down, calls = gpu_weights._Worker.down, []

        def failing(self, host, device_array, offset=0, nbytes=None):
            calls.append(offset)
            if len(calls) == 3:  # the extents, chunk 0, then chunk 1 fails
                raise RuntimeError("injected")
            return down(self, host, device_array, offset, nbytes)

        monkeypatch.setattr(gpu_weights._Worker, "down", failing)
    with pytest.raises(RuntimeError, match="injected") as error:
        gpu_weights.bind(entry, **ON_GPU)(**case.kwargs)
    assert any(
        "failed while it copied its results back" in note
        for note in getattr(error.value, "__notes__", [])
    )
    if entry.startswith("degrid"):
        row = C * case.kwargs["data_weight"].shape[3] * 8
        got = case.snapshot()["imaging_weight"]
        assert got[: 3 * row] == oracle["imaging_weight"][: 3 * row]
        assert got[3 * row :] == before["imaging_weight"][3 * row :]


@pytest.mark.parametrize("entry", wc.ENTRIES)
def test_a_failing_launch_raises_with_nothing_written(entry, device, monkeypatch):
    case = wc.random_case(76, entry)
    before = case.snapshot()
    launch = gpu_weights._launch

    def failing(kernel, count, dev, args):
        if "walk" in kernel.name or "weights_degrid" in kernel.name:
            raise dev.errors[0](700)
        return launch(kernel, count, dev, args)

    monkeypatch.setattr(gpu_weights, "_launch", failing)
    with pytest.raises(RuntimeError, match="weights=gpu: CUDA error") as error:
        gpu_weights.bind(entry, **ON_GPU)(**case.kwargs)
    assert any(
        "wrote nothing" in note for note in getattr(error.value, "__notes__", [])
    )
    assert wc.same_bytes(case.snapshot(), before) == []


@pytest.mark.parametrize("entry", wc.ENTRIES)
def test_a_call_frees_its_device_memory(entry, device, reports):
    used = device.pool.used_bytes()
    case = wc.random_case(77, entry, n_baseline=500)
    assert _on_gpu(case) == ("ok", None)
    assert device.pool.used_bytes() == used
    path, fields = _final(reports)
    assert path == "gpu" and fields["device_bytes"] > 0
    assert set(fields) >= {
        "init_s",
        "device_s",
        "versions",
        "chunks",
        "box_bytes",
        "device_bytes",
    }


def test_the_prewarm_runs_its_calls_on_the_gpu(device, reports):
    gpu_weights._prewarm(("bytes", LIMIT))  # as prewarm passes it (memory_limit's form)
    calls = gpu_weights._prewarm_calls()
    assert len(calls) == 16
    gpu = [path for _, path, _ in reports if path == "gpu"]
    assert len(gpu) == 2 * len(
        calls
    )  # each call reports before and after its device run


# ---------------------------------------------------------------- the PTX
EXACT_CVT = (
    "cvt.rn.f32.f64",
    "cvt.f64.f32",
    "cvt.rmi.f64.f64",
    "cvt.rzi.f64.f64",
    "cvt.rzi.s32.f64",
    "cvt.rn.f64.s32",
)
_BOOLS, _TYPES = ("false", "true"), ("float", "double")
SIGNATURES = [f"weights_extents<{t}, {w}>" for t in _BOOLS for w in _TYPES]
SIGNATURES += [f"weights_keys<{t}>" for t in _BOOLS]
SIGNATURES += [f"weights_walk<{g}, {w}>" for g in _TYPES for w in _TYPES]
SIGNATURES += [f"degrid_extents<{t}>" for t in _BOOLS]
SIGNATURES += [
    f"weights_degrid<{g}, {t}, {w}>" for g in _TYPES for t in _BOOLS for w in _TYPES
]


def test_the_module_names_every_signature():
    names = set()
    for entry in wc.ENTRIES:
        for truncate in (False, True):
            for dtype, wdtype in itertools.product((np.float32, np.float64), repeat=2):
                case = wc.random_case(
                    78, entry, truncate=truncate, grid_dtype=dtype, weights_dtype=wdtype
                )
                _, call = gpu_weights._fast_entries()._accept(entry, **case.kwargs)
                worker = (
                    gpu_weights._Grid
                    if entry.startswith("grid")
                    else gpu_weights._Degrid
                )
                names |= set(worker.names(type("W", (), {"call": call})()))
    assert names == set(SIGNATURES)


@pytest.mark.parametrize("arch", ptx_audit.ARCHS)
def test_the_ptx_is_exact(arch):
    """No ``.ftz``, ``fma`` or ``mad``; add, mul only ``.rn``; ``div`` only
    ``div.rn.f64``; the float conversions only ``EXACT_CVT``; no float
    ``abs``, ``neg``, ``min`` or ``max``, as CuPy compiles the module."""
    ptx = ptx_audit.module_ptx(
        "weights_exact", SIGNATURES, arch, prelude="exact_fp.cuh"
    )
    assert ptx_audit.violations(ptx, allow=("div.rn.f64",), cvt=EXACT_CVT) == []
    ops = {".".join(op) for op in ptx_audit.float_ops(ptx)}
    assert {"add.rn.f64", "mul.rn.f64", "div.rn.f64"} <= ops
    assert {
        "cvt.rn.f32.f64",
        "cvt.f64.f32",
        "cvt.rmi.f64.f64",
        "cvt.rzi.f64.f64",
    } <= ops
