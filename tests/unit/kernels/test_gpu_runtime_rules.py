"""Tests of the foundation rules of the GPU kernels (INTEGRATION.md P6-P8; the
options replace P10's variables).

* The prelude (P7): ``cuda/exact_fp.cuh`` holds ``cuda/hogbom_exact.cu``'s
  section "IEEE operations, never flushed" byte for byte (both as installed);
  :func:`_runtime.module_source` puts it before a source with a ``#line``
  directive, puts a tuple of preludes (``cuda/exact_fp.cuh``, then
  ``cuda/dft_phasor.cuh``) before it in order, and refuses another prelude;
  on a device, ``Device.module(..., prelude=)`` compiles after it, keeps the
  module under its own key, and the helpers give NumPy's IEEE results
  (subnormals, signed zeros, infinities; NaN where NumPy has NaN) for float
  and double (``test_dft_phasor`` compiles after the tuple).
* The device lock (P6): :func:`_runtime.claim` lets a kernel of
  ``ROUTE_WHEN_BUSY`` (grid, asp, dft, dft_image, weights) take the lock or, when
  another call holds it, go on at once without it; the others wait for it.
* The options: a ``gpu`` module's settings are its ``bind`` options
  ``gpu_min_size`` and ``gpu_memory_limit``, validated by
  :func:`_runtime.bind_options`; ``kernels["gpu_min_size"]`` takes only the
  kernels that have a ``gpu`` implementation.
* The prewarm (P8): with no ``gpu`` kernel selected it prewarms the modules
  whose extension is available; a selection is prewarmed whatever it is, and a
  selected module that cannot run fails the prewarm loudly.
"""

import importlib.resources
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from astroviper._kernels import _switch, parse_kernels
from astroviper._kernels.gpu import _runtime, fft, prewarm
from tests.unit.kernels import grid_cases, ptx_audit

CUDA = importlib.resources.files("astroviper._kernels.gpu").joinpath("cuda")
SECTION = "IEEE operations, never flushed"


def _section(text):
    """The lines of hogbom_exact.cu from the rule of :data:`SECTION` to the
    next rule (``// ---``), the next one excluded."""
    lines = text.splitlines(keepends=True)
    start = next(
        i
        for i, line in enumerate(lines)
        if line.startswith("// ---") and SECTION in line
    )
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("// ---"))
    while not lines[end - 1].strip():
        end -= 1
    return "".join(lines[start:end])


def test_the_prelude_is_hogbom_exacts_copy_byte_for_byte():
    hogbom_source = CUDA.joinpath("hogbom_exact.cu").read_bytes().decode("utf-8")
    prelude = CUDA.joinpath("exact_fp.cuh").read_bytes().decode("utf-8")
    section = _section(hogbom_source)
    assert (
        len(section.splitlines()) > 60 and "sse_nan" in section and "key_t" in section
    )
    begin = prelude.index("// ===")
    body = prelude[prelude.index("\n", begin) + 1 : prelude.rindex("// ===")]
    assert body == section
    assert prelude.count(section) == 1 and hogbom_source.count(section) == 1


def test_module_source_puts_the_prelude_first():
    plain = _runtime.module_source("hogbom_exact")
    assert plain == CUDA.joinpath("hogbom_exact.cu").read_text(encoding="utf-8")
    prefixed = _runtime.module_source("hogbom_exact", "exact_fp.cuh")
    assert prefixed == ptx_audit.with_prelude(plain, "hogbom_exact.cu")
    assert prefixed.endswith(plain) and '\n#line 1 "hogbom_exact.cu"\n' in prefixed
    with pytest.raises(
        ValueError, match="no CUDA prelude 'other.cuh'; preludes: exact_fp.cuh"
    ):
        _runtime.module_source("hogbom_exact", "other.cuh")
    assert _runtime.PRELUDES == ("exact_fp.cuh", "dft_phasor.cuh")


def test_module_source_puts_a_tuple_of_preludes_first_in_order():
    plain = _runtime.module_source("hogbom_exact")
    preludes = ("exact_fp.cuh", "dft_phasor.cuh")
    texts = [CUDA.joinpath(h).read_text(encoding="utf-8") for h in preludes]
    prefixed = _runtime.module_source("hogbom_exact", preludes)
    assert prefixed == f'{texts[0]}{texts[1]}#line 1 "hogbom_exact.cu"\n{plain}'
    assert prefixed == ptx_audit.with_prelude(plain, "hogbom_exact.cu", preludes)
    # one header given as a tuple, or as a string: the same text
    assert _runtime.module_source(
        "hogbom_exact", ("exact_fp.cuh",)
    ) == _runtime.module_source("hogbom_exact", "exact_fp.cuh")
    for bad, named in [
        (("exact_fp.cuh", "other.cuh"), "'other.cuh'"),
        (("dft_phasor.cuh", ["exact_fp.cuh"]), r"\['exact_fp.cuh'\]"),
        ((), r"\(\)"),
    ]:
        with pytest.raises(ValueError, match=f"no CUDA prelude {named}; preludes: "):
            _runtime.module_source("hogbom_exact", bad)


@pytest.fixture(scope="module")
def device():
    try:
        return _runtime.require_device()
    except RuntimeError as e:
        pytest.skip(f"no GPU: {e}")


def _probe_inputs():
    """Triples of floats and of doubles from special values: zeros of both
    signs, subnormals, the smallest normals, huge values, infinities, NaN."""
    f = np.array(
        [
            0.0,
            -0.0,
            1e-45,
            -1e-45,
            1e-40,
            1.1754944e-38,
            3.4e38,
            -3.4e38,
            np.inf,
            -np.inf,
            np.nan,
            1.0,
            -2.5,
            0.1,
            1.5e-39,
        ],
        np.float32,
    )
    d = np.array(
        [
            0.0,
            -0.0,
            5e-324,
            -5e-324,
            2.2250738585072014e-308,
            1e-310,
            1.7e308,
            np.inf,
            -np.inf,
            np.nan,
            1.0,
            -2.5,
            0.1,
            3.5e38,
            1e-41,
        ]
    )
    n = f.size
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    triples_f = np.stack(
        [f[i.ravel()], f[j.ravel()], f[(i.ravel() + j.ravel()) % n]], axis=1
    )
    triples_d = np.stack(
        [d[i.ravel()], d[j.ravel()], d[(i.ravel() * 7 + j.ravel()) % n]], axis=1
    )
    return np.ascontiguousarray(triples_f), np.ascontiguousarray(triples_d)


def _probe_expected(tf, td):
    a, b, c = tf.T
    x, y, z = td.T
    with np.errstate(all="ignore"):
        yf = np.stack(
            [a + b, a * b, a - b * c, x.astype(np.float32), np.abs(a)], axis=1
        )
        yd = np.stack(
            [x + y, x * y, x - y * z, a.astype(np.float64), np.abs(x)], axis=1
        )
    key_a = tf[:, 0].view(np.uint32)
    key_x = td[:, 0].view(np.uint64)
    bits = [
        np.isfinite(a),
        np.isfinite(x),
        (a != 0) | np.isnan(a),
        (x != 0) | np.isnan(x),
        a > b,
        a < b,
        a <= b,
        x > y,
        x < y,
        x <= y,
        (key_a > 0x7F800000) | (key_a == 0),
        (key_x > 0x7FF0000000000000) | (key_x == 0),
    ]
    flags = sum(np.asarray(bit, np.uint32) << k for k, bit in enumerate(bits))
    return yf, yd, flags.astype(np.uint32)


def test_device_module_compiles_after_the_prelude(device, monkeypatch):
    """The probe kernel (``ptx_audit.PRELUDE_PROBE``), served as a source of
    ``cuda/`` composed by ``module_source``'s rule, compiled by
    ``Device.module`` with the prelude: its key, and NumPy's results."""
    real = _runtime.module_source

    def source(name, prelude=None):
        if name != "exact_fp_probe":
            return real(name, prelude)
        assert prelude == "exact_fp.cuh"
        return ptx_audit.with_prelude(
            ptx_audit.PRELUDE_PROBE, "exact_fp_probe.cu", prelude
        )

    monkeypatch.setattr(_runtime, "module_source", source)
    names = ("exact_fp_probe",)
    function = device.module("exact_fp_probe", names, prelude="exact_fp.cuh")[
        "exact_fp_probe"
    ]
    assert ("exact_fp_probe", names, False, "exact_fp.cuh") in device._modules
    assert ("exact_fp_probe", names, False) not in device._modules
    tf, td = _probe_inputs()
    n = tf.shape[0]
    cp = device.cp
    with cp.cuda.Device(device.id):
        f, d = cp.asarray(tf), cp.asarray(td)
        yf, yd = cp.zeros((n, 5), cp.float32), cp.zeros((n, 5), cp.float64)
        flags = cp.zeros(n, cp.uint32)
        function(((n + 127) // 128,), (128,), (f, d, yf, yd, flags, np.int32(n)))
        got_f, got_d, got_flags = yf.get(), yd.get(), flags.get()
    want_f, want_d, want_flags = _probe_expected(tf, td)
    for k in range(5):
        assert grid_cases.same_bits(got_f[:, k], want_f[:, k], nan_payload=False), (
            "float",
            k,
        )
        assert grid_cases.same_bits(got_d[:, k], want_d[:, k], nan_payload=False), (
            "double",
            k,
        )
    assert np.array_equal(got_flags, want_flags)
    # the subnormal results were not flushed
    magnitude = np.abs(got_f[:, 0])
    assert ((magnitude > 0) & (magnitude < 1.1754944e-38)).sum() > 10


# ---------------------------------------------------------------- the device lock
def _held(device, kernel, out, entered=None):
    with _runtime.claim(device, kernel) as held:
        out.append((kernel, held, time.monotonic()))
        if entered is not None:
            entered.set()


def test_route_when_busy_names_the_kernels_with_the_gpus_bits_on_the_cpu():
    assert _runtime.ROUTE_WHEN_BUSY == {"grid", "asp", "dft", "dft_image", "weights"}
    assert _runtime.DEVICE_BUSY == "device_busy"
    waiting = {"hogbom", "fft", "vis", "aw_image", "w_image"}
    assert not waiting & _runtime.ROUTE_WHEN_BUSY


def test_claim_holds_the_lock_and_releases_it():
    device = SimpleNamespace(lock=threading.Lock())
    for kernel in ("grid", "hogbom"):
        with _runtime.claim(device, kernel) as held:
            assert held and device.lock.locked()
        assert not device.lock.locked()
    with pytest.raises(KeyError), _runtime.claim(device, "asp") as held:
        assert held
        raise KeyError
    assert not device.lock.locked()


def test_a_busy_device_routes_the_kernels_that_may_and_the_others_wait():
    device = SimpleNamespace(lock=threading.Lock())
    out = []
    with _runtime.claim(device, "grid") as held:  # an enclosing call
        assert held
        _held(device, "dft", out)
        assert out == [("dft", False, out[0][2])]
    out.clear()
    device.lock.acquire()  # another thread's call
    t0 = time.monotonic()
    for kernel in sorted(_runtime.ROUTE_WHEN_BUSY):
        _held(device, kernel, out)
    assert [held for _, held, _ in out] == [False] * len(_runtime.ROUTE_WHEN_BUSY)
    assert out[-1][2] - t0 < 0.5 and device.lock.locked()
    waiting, entered = [], threading.Event()
    thread = threading.Thread(target=_held, args=(device, "hogbom", waiting, entered))
    thread.start()
    assert not entered.wait(0.3)  # hogbom waits for the lock
    released = time.monotonic()
    device.lock.release()
    assert entered.wait(10)
    thread.join(10)
    assert waiting[0][:2] == ("hogbom", True) and waiting[0][2] >= released
    assert not device.lock.locked()


# ---------------------------------------------------------------- the options
def test_every_gpu_module_takes_the_two_gpu_options():
    """The settings of a ``gpu`` implementation are the keyword options of its
    module's ``bind`` (what ``_switch._bind`` reads), ``None`` by default: the
    floor in the kernel's unit (``GPU_MIN_SIZE_UNITS``) below which a call
    runs on the CPU, ``DEFAULT_MIN_SIZE`` when ``None``, and the memory limit.
    Test options, ``_``-prefixed (D-D1), may follow."""
    assert set(prewarm.MODULES) == set(_switch.GPU_MIN_SIZE_UNITS)
    for kernel, module in prewarm.MODULES.items():
        assert _switch._REGISTRY[kernel]["gpu"] == module.__name__
        public = {k: v for k, v in module.bind.__kwdefaults__.items() if k[0] != "_"}
        assert public == {
            "gpu_min_size": None,
            "gpu_memory_limit": None,
        }
        assert type(module.DEFAULT_MIN_SIZE) is int and module.DEFAULT_MIN_SIZE >= 0


@pytest.mark.parametrize(
    "floor, limit, expected",
    [
        (None, None, (None, None)),
        (0, 6442450944, (0, ("bytes", 6442450944))),
        (33554432, "25%", (33554432, ("fraction", 0.25))),
    ],
)
def test_bind_options_validates_the_gpu_options(floor, limit, expected):
    assert _runtime.bind_options(floor, limit) == expected


@pytest.mark.parametrize(
    "floor, limit, error, message",
    [
        (-1, None, ValueError, "gpu_min_size=-1: expected an integer >= 0"),
        (
            True,
            None,
            TypeError,
            "gpu_min_size=True: expected an integer >= 0, not bool",
        ),
        (1.5, None, TypeError, "gpu_min_size=1.5: expected an integer >= 0, not float"),
        (None, 0, ValueError, "gpu_memory_limit=0: expected a byte count > 0"),
        (None, 1.5e9, TypeError, "gpu_memory_limit must be None, an int or a str"),
    ],
)
def test_bind_options_names_the_option_it_refuses(floor, limit, error, message):
    with pytest.raises(error) as raised:
        _runtime.bind_options(floor, limit)
    assert type(raised.value) is error and str(raised.value).startswith(message)


def test_a_floor_is_given_only_to_a_kernel_with_a_gpu_implementation(monkeypatch):
    """``kernels["gpu_min_size"]`` takes the kernels that have ``gpu``. Every
    registered kernel has one since ``dft_image=gpu``, so the refusal is shown
    on a name that is not registered and on a registry whose ``fft`` has lost
    its ``gpu`` for this test."""
    choice = parse_kernels({"selection": "hogbom=gpu", "gpu_min_size": {"hogbom": 0}})
    assert dict(choice.gpu_min_size) == {"hogbom": 0}
    for kernel in ("dft", "weights", "dft_image"):
        floor = parse_kernels({"gpu_min_size": {kernel: 0}}).gpu_min_size
        assert dict(floor) == {kernel: 0}

    def refusal(kernel):
        with pytest.raises(ValueError) as raised:
            parse_kernels({"gpu_min_size": {kernel: 0}})
        return str(raised.value)

    message = "kernels['gpu_min_size']: kernel {!r} has no gpu implementation; "
    assert refusal("hogbum") == message.format("hogbum") + (
        "kernels with one: asp, aw_image, dft, dft_image, fft, grid, hogbom, vis, "
        "w_image, weights"
    )
    monkeypatch.delitem(_switch._REGISTRY["fft"], "gpu")
    monkeypatch.setattr(_switch, "_choices", {})  # no choice parsed before it
    assert refusal("fft") == message.format("fft") + (
        "kernels with one: asp, aw_image, dft, dft_image, grid, hogbom, vis, w_image, "
        "weights"
    )


# ---------------------------------------------------------------- the prewarm
def test_the_default_prewarm_takes_the_available_modules(monkeypatch):
    """Without a selection of a ``gpu`` kernel, the modules whose extension is
    available; a selection is prewarmed whatever it is (no device is
    touched here)."""
    # asp's host module; dft's CuPy; weights=fast; dft_image's CuPy and fast imager; vis=fast
    asp = ["asp"] if prewarm.MODULES["asp"].available() else []
    dft = ["dft"] if prewarm.MODULES["dft"].available() else []
    fast = ["weights"] if prewarm.MODULES["weights"].available() else []
    image = ["dft_image"] if prewarm.MODULES["dft_image"].available() else []
    vis = ["vis"] if prewarm.MODULES["vis"].available() else []
    layers = ["aw_image", "w_image"]
    every = ["hogbom", "fft", *asp, "grid", *dft, *fast, *image, *vis, *layers]
    assert prewarm.prewarm_kernels() == every
    assert prewarm.prewarm_kernels("dft=fast") == every
    missing = SimpleNamespace(available=lambda: False)
    monkeypatch.setitem(prewarm.MODULES, "asp", missing)
    monkeypatch.setitem(prewarm.MODULES, "dft", missing)
    monkeypatch.setitem(prewarm.MODULES, "dft_image", missing)
    monkeypatch.setitem(prewarm.MODULES, "vis", missing)
    monkeypatch.setattr(fft, "available", lambda: False, raising=False)
    assert prewarm.prewarm_kernels() == ["hogbom", "grid", *fast, *layers]
    assert prewarm.prewarm_kernels("fft=gpu") == ["fft"]
    assert prewarm.prewarm_kernels("dft=gpu,fft=gpu") == ["dft", "fft"]
    assert prewarm.prewarm_kernels("dft_image=gpu") == ["dft_image"]
    assert prewarm.prewarm_kernels({"selection": "fft=gpu"}) == ["fft"]
    with pytest.raises(ValueError, match="kernels='fft=fast', token 'fft=fast'"):
        prewarm.prewarm_kernels("fft=fast")


def test_a_selected_module_that_cannot_run_fails_the_prewarm(monkeypatch, capsys):
    def unavailable():
        raise RuntimeError("its extension is not built")

    monkeypatch.setattr(fft, "available", lambda: False, raising=False)
    monkeypatch.setattr(fft, "check_environment", unavailable)
    assert prewarm.main(["--kernels", "fft=gpu"]) == 1
    assert (
        "GPU prewarm failed: kernels: fft=gpu: its extension is not built"
        in capsys.readouterr().err
    )
