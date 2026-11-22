"""Tests of ``gpu_s``, ``dft=gpu``'s path S on the GPU
(``astroviper._kernels.gpu._dft_s``, reached through ``gpu.bind``).

This file is the home of every ``gpu_s`` test. The calls are the builders
of ``test_dft_fast`` (``fc``), used read only, and this file's own; sizes at
most 256 x 256 pixels and 5,000 samples. The oracle is ``dft=fast``
(``astroviper._kernels.fast.dft.dft_predict``), whose path S writes the
bytes that ``gpu_s`` must write (C3). Results are compared as bytes: of
every array argument and the exception (``fc._outcome``), or of
``vis_data`` as unsigned integers (``fc._words``).

No test touches a device. The device side is :class:`Twin`, a NumPy
executor with one ufunc per IEEE operation (``np.add``, ``np.subtract``,
``np.multiply``; NumPy never fuses two of them), the oracle of the device
kernels of steps 1-2; the fixture ``twin`` puts it in place of
``_dft_s.executor``, a stub device in place of ``_runtime.require_device``
and a large ``_dft_s._available``.

1. Twin's cosine and sine are the fast extension's ``cos_sin_turns`` bit for
   bit on 2^16 structured turns: +-0, ties at k/8, one ulp either side of
   k/4 and k + 1/2, 2^47 to 2^51, subnormals, random.
2. ``_dft_s.plan`` follows ``decide()``: its planes are decide()'s S planes
   by index, each with its samples (summing to the call's), its layout that
   of ``_analyse`` at threads 1 and 0, and its multiply-adds; on a call of
   several model times and channels, with unused rows interleaved and
   permuted maps, the rows, the channels and the blocks' samples are in path
   S's order.
3. C3 with the twin, through ``gpu.bind("dft_predict", gpu_min_size=0)``:
   every case of ``fc.S_CASES`` gives ``dft=fast``'s bytes, on the path
   ``"gpu_s"`` with its trace fields (the empty trivial cases are routed,
   ``"empty"``), at threads 1, 3, 0 and -1, every ``_cpu_isa`` of the
   process, blocks of 8 and 256 samples, bands of 6 and 64 packed rows and
   both cos/sin variants.
4. Extra path S calls, each with ``dft=fast``'s bytes: an all-zero model
   plane (no components: +0.0 written, NaN kept), NaN visibilities kept and
   rows with a non-finite uvw untouched, -0.0 pixels, unpaired columns,
   2 x 2 model planes, a misaligned vis_data and a misaligned model.
5. Routes, each with ``dft=fast``'s bytes: below the default floor (no
   ``_on_gpu_s``), the fill rule (and its boundary), empty, an ndarray
   subclass, a stub ``_analyse`` without a layout, ``"fit"`` (nothing
   written before ``dft=fast`` runs; the block size halved to fit), and a
   device held by another thread.
6. Errors: a failure of the device side in a block raises ``RuntimeError``
   naming the plane and the block, with ``samples_written``; those samples
   have ``dft=fast``'s bytes and the others are untouched.
7. No environment read in ``_dft_s.py`` or in this file.
"""

import functools
import importlib
import threading
import types
from pathlib import Path

import numpy as np
import pytest

from astroviper._kernels.gpu import _dft_s, _runtime
from astroviper._kernels.gpu import dft as gpu
from tests.unit.kernels import test_dft_fast as fc

ext = pytest.importorskip(
    "astroviper._kernels.fast.dft._dft_fast_ext", reason="fast DFT module not built"
)
fastdft = importlib.import_module("astroviper._kernels.fast.dft")

#: The CPU ISAs of the routes this process can run (``_cpu_isa``).
CPU_ISAS = ("best", "generic") if ext.ISA == "generic" else ("best",)
#: The cases of fc.S_CASES with nothing to compute.
EMPTY = {
    "trivial_no_polarization",
    "trivial_no_rows",
    "trivial_no_channels",
    "trivial_empty_image",
}
#: (threads, _N_B, _B_R, _variant) of test 3: every value of each, every
#: pair of _N_B and _B_R.
CONFIGS = {
    "t1_b8_r6_g1": (1, 8, 6, "g1"),
    "t3_b256_r64_g2": (3, 256, 64, "g2"),
    "t0_b8_r64_g2": (0, 8, 64, "g2"),
    "tm1_b256_r6_g1": (-1, 256, 6, "g1"),
}
STATS = {"planes", "samples", "mac", "n_b", "band_rows", "var", "emu", "host_s"}
STATS |= {"device_s", "init_s", "compile_s", "samples_written"}


# ---------------------------------------------------------------------------------------------- the twin
_SPLITTER = 134217729.0  # 2^27 + 1
_ROUND_MAGIC = 6755399441055744.0  # 1.5 * 2^52
_TWO_PI = 6.28318530717958647692528676655900577
_SIN = (
    1.58962301576546568060e-10,
    -2.50507477628578072866e-8,
    2.75573136213857245213e-6,
    -1.98412698295895385996e-4,
    8.33333333332211858878e-3,
    -1.66666666666666307295e-1,
)
_COS = (
    -1.13585365213876817300e-11,
    2.08757008419747316778e-9,
    -2.75573141792967388112e-7,
    2.48015872888517045348e-5,
    -1.38888888888730564116e-3,
    4.16666666666665929218e-2,
)


def _round(x):
    """round_to_integer (``dft_s_kernels.inc:40-42``)."""
    return np.subtract(np.add(x, _ROUND_MAGIC), _ROUND_MAGIC)


def _horner(z, coefficients):
    """((((c0 z + c1) z + c2) z + c3) z + c4) z + c5, in that order."""
    p = np.multiply(coefficients[0], z)
    for c in coefficients[1:-1]:
        p = np.multiply(np.add(p, c), z)
    return np.add(p, coefficients[-1])


def cos_sin(turns):
    """cos_sin_of_turns (``dft_s_kernels.inc:50-65``), one ufunc per
    operation in its order."""
    reduced = np.subtract(turns, _round(turns))
    quarter = _round(np.multiply(4.0, reduced))
    x = np.multiply(_TWO_PI, np.subtract(reduced, np.multiply(0.25, quarter)))
    z = np.multiply(x, x)
    sin_x = np.add(x, np.multiply(np.multiply(x, z), _horner(z, _SIN)))
    cos_x = np.add(
        np.subtract(1.0, np.multiply(0.5, z)),
        np.multiply(np.multiply(z, z), _horner(z, _COS)),
    )
    abs_quarter = np.abs(quarter)
    cos_quarter = np.subtract(1.0, abs_quarter)
    sin_quarter = np.multiply(quarter, np.subtract(2.0, abs_quarter))
    return (
        np.subtract(np.multiply(cos_quarter, cos_x), np.multiply(sin_quarter, sin_x)),
        np.add(np.multiply(sin_quarter, cos_x), np.multiply(cos_quarter, sin_x)),
    )


def _split(x):
    """Veltkamp's split (``dft_s_kernels.inc:90-94``)."""
    t = np.multiply(_SPLITTER, x)
    hi = np.subtract(t, np.subtract(t, x))
    return hi, np.subtract(x, hi)


def reduced_turns(a, b):
    """The turns a b reduced exactly before one rounding
    (``dft_s_kernels.inc:102-107``)."""
    a_hi, a_lo = _split(a)
    b_hi, b_lo = _split(b)
    p = np.multiply(a, b)
    e = np.subtract(np.multiply(a_hi, b_hi), p)
    e = np.add(np.add(e, np.multiply(a_hi, b_lo)), np.multiply(a_lo, b_hi))
    e = np.add(e, np.multiply(a_lo, b_lo))
    return np.add(np.subtract(p, _round(p)), e)


class Twin:
    """The device side of ``gpu_s`` in NumPy: path S's operations element by
    element, one ufunc per IEEE operation (``_dft_s``'s executor
    interface)."""

    def __init__(self, device):
        self.device = device
        self.compile_s = self.device_s = 0.0
        self.blocks = []  # each block's v (column_phasors)
        self.closed = False

    def put(self, array):
        return np.array(array, copy=True)

    def zeros(self, shape):
        return np.zeros(shape)

    def get(self, array):
        return np.array(array, copy=True)

    def wait(self):
        pass

    def close(self):
        self.closed = True

    def column_phasors(self, v, m_a, n, F, var):
        """(cos, sin), each (F, n): of v_k m_f (a = v, b = m)."""
        assert v.shape == (n,) and m_a.shape == (F,) and var in (1, 2)
        self.blocks.append(v.copy())
        return cos_sin(reduced_turns(v[None, :], m_a[:, None]))

    def gemm(self, A, B, r0, r1, n, F, emu, flags=None):
        """T (r1 - r0, n): the sequential sum from +0.0 over f of RN(A(r, f)
        B[f][k]), A(r, f) at ``[r // 6, f, r % 6]`` (every EMU mask:
        ``dmul_emu`` is ``__dmul_rn`` bit for bit)."""
        assert 0 <= emu <= 15 and flags is None and B.shape == (F, n)
        r = np.arange(r0, r1)
        a = A[r // 6, :, r % 6]  # (r1 - r0, F)
        t = np.zeros((r1 - r0, n))
        for f in range(F):
            t = np.add(t, np.multiply(a[:, f : f + 1], B[f][None, :]))
        return t

    def accumulate(self, u, l_kept, t_re, t_im, r0, r1, C, x_re, x_im, n, var):
        """For r in [r0, r1) in order: the row phasor of u_k l_i (a = u, b =
        l), then x_re += c t_re - s t_im and x_im += c t_im + s t_re of
        component r % C."""
        assert u.shape == (n,) and x_re.shape == x_im.shape == (C, n)
        row = None
        for r in range(r0, r1):
            i, c = divmod(r, C)
            if i != row:
                cs, sn = cos_sin(reduced_turns(u, l_kept[i]))
                row = i
            tr, ti = t_re[r - r0], t_im[r - r0]
            x_re[c] = np.add(
                x_re[c], np.subtract(np.multiply(cs, tr), np.multiply(sn, ti))
            )
            x_im[c] = np.add(x_im[c], np.add(np.multiply(cs, ti), np.multiply(sn, tr)))

    def finalize(self, x_re, x_im, corr, n, C, n_pol):
        """The values (n, n_pol, 2): write_samples' arithmetic
        (``dft_call.hpp:97-108``); ``corr`` = (components, signs)."""
        idx, sign = corr
        assert idx.dtype == np.int64 and idx.shape == sign.shape == (n_pol, 2)
        out = np.empty((n, n_pol, 2))
        for p in range(n_pol):
            (i_re, i_im), (re_sign, im_sign) = idx[p], sign[p]
            re, im = np.zeros(n), np.zeros(n)
            if i_re >= 0:
                re = np.multiply(re_sign, x_re[i_re])
                im = np.multiply(re_sign, x_im[i_re])
            if i_im >= 0:
                re = np.subtract(re, np.multiply(im_sign, x_im[i_im]))
                im = np.add(im, np.multiply(im_sign, x_re[i_im]))
            out[:, p, 0], out[:, p, 1] = re, im
        return out


class _Device:
    """A stub of ``_runtime.Device`` for the twin."""

    def __init__(self):
        self.id, self.sm_count, self.init_s = 0, 82, 0.0
        self.lock = threading.Lock()
        self.reclaims = 0

    def reclaim(self):
        self.reclaims += 1
        return False


@pytest.fixture
def twin(monkeypatch):
    """The twin in place of the device: ``.device`` (the stub) and
    ``.executors`` (the Twin of each call), ``.kind`` (the executor's class,
    which a test may replace)."""
    state = types.SimpleNamespace(device=_Device(), executors=[], kind=Twin)

    def executor(device):
        assert device is state.device
        state.executors.append(state.kind(device))
        return state.executors[-1]

    monkeypatch.setattr(_dft_s, "executor", executor)
    monkeypatch.setattr(_runtime, "require_device", lambda: state.device)
    monkeypatch.setattr(_dft_s, "_available", lambda device, limit: (1 << 62, 0))
    return state


@pytest.fixture
def reports(monkeypatch):
    """The module's reports, ``(kernel, path, fields)`` in order."""
    seen = []
    monkeypatch.setattr(
        gpu, "report_path", lambda kernel, path, **f: seen.append((kernel, path, f))
    )
    return seen


def _sizes(monkeypatch, n_b, b_r):
    monkeypatch.setattr(_dft_s, "_N_B", n_b)
    monkeypatch.setattr(_dft_s, "_B_R", b_r)


def _route(function, make, reports):
    """``(route, outcome)`` of one call: its last report ``(path, fields)``."""
    reports.clear()
    outcome = fc._outcome(function, make)
    assert reports and {k for k, _, _ in reports} == {"dft"}
    return reports[-1][1:], outcome


def _fast(make):
    """dft=fast's outcome of the call ``make`` makes."""
    return fc._outcome(fastdft.dft_predict, make)


def _plan(args, kwargs, threads=None, options=None):
    """``(call, plan, planes)`` of a path S call: dft.py's _bind and _plan,
    then _dft_s.plan with gpu_min_size=0."""
    call, reason = gpu._bind(args, kwargs)
    assert reason is None
    if threads is not None:
        call = call._replace(threads=threads)
    plan = gpu._plan(call)
    options = options or gpu._options(0, None, "auto", "best")
    reason, planes = _dft_s.plan(ext, call, plan, options)
    assert reason is None
    return call, plan, planes


# ---------------------------------------------------------------------------------------------- 1. cos, sin
def _structured_turns():
    """2^16 turns: +-0, ties at k/8, one ulp either side of k/4 and of k +
    1/2, 2^47 to 2^51, subnormals, random."""
    k = np.arange(-64, 65, dtype=np.float64)
    parts = [np.array([0.0, -0.0]), k / 8.0]
    for x in (k / 4.0, k + 0.5):
        parts += [np.nextafter(x, np.inf), np.nextafter(x, -np.inf)]
    big = np.ldexp(1.0, np.arange(47, 52))
    parts += [big, -big, np.nextafter(big, 0.0), big + 0.5, -(big - 0.25)]
    parts += [np.array([5e-324, -5e-324, 2.2250738585072014e-308 / 3, -1e-310])]
    rng = np.random.default_rng(20261122)
    head = np.concatenate(parts)
    tail = 65536 - head.size
    scale = np.ldexp(1.0, rng.integers(-60, 51, tail))
    turns = np.concatenate([head, rng.uniform(-1.0, 1.0, tail) * scale])
    assert turns.size == 65536 and np.isfinite(turns).all()
    return turns


def test_the_twins_cos_sin_is_the_fast_extensions():
    turns = _structured_turns()
    cos, sin = cos_sin(turns)
    cos_ext, sin_ext = ext.cos_sin_turns(turns)
    np.testing.assert_array_equal(
        cos.view(np.uint64), np.asarray(cos_ext).view(np.uint64)
    )
    np.testing.assert_array_equal(
        sin.view(np.uint64), np.asarray(sin_ext).view(np.uint64)
    )


# ---------------------------------------------------------------------------------------------- 2. plan
def _same_layout(a, b):
    """Two layouts of _analyse, the arrays compared bitwise."""
    assert a.keys() == b.keys()
    for key, value in a.items():
        if isinstance(value, np.ndarray):
            assert (
                value.dtype == b[key].dtype and value.tobytes() == b[key].tobytes()
            ), key
        else:
            assert value == b[key], key


def _order_call():
    """2 model times x 3 model channels; 4 times of 7 baselines with
    time_map [1, 0, 1, 0] and five rows with a non-finite uvw interleaved; 5
    channels with frequency_map [2, 0, 2, 1, 0]."""
    call = fc._call(
        fc._sky(40, (2, 3, 2, 10, 12)),
        n_time=4,
        n_baseline=7,
        frequency=(1e11, 1.05e11, 1.1e11, 1.15e11, 1.2e11),
        frequency_map=[2, 0, 2, 1, 0],
        time_map=[1, 0, 1, 0],
    )
    uvw = call["uvw"]
    uvw[0, 1, 0], uvw[1, 3, 1], uvw[2, 0, 2] = np.nan, np.inf, np.nan
    uvw[3, 6, 0], uvw[2, 4, 1] = -np.inf, np.nan
    return call | {"vis_data": fc._vis(call)}


S_PLAN_CASES = [n for n in fc.S_CASES if n not in EMPTY] + ["order"]


def _s_make(name, threads=3):
    if name == "order":
        return fc._given(_order_call, threads=threads)
    return fc._given(fc.S_CASES[name], threads=threads)


@pytest.mark.parametrize("name", S_PLAN_CASES)
def test_the_plan_follows_decide(name):
    args, kwargs = _s_make(name)()
    path, engines = ext.decide(*args, **kwargs)
    assert path == "S"
    layouts = {}
    for threads in (1, 0):
        call, plan, planes = _plan(args, kwargs, threads)
        assert tuple(q.index for q in planes) == tuple(
            p for p, e in enumerate(engines) if e == "S"
        )
        assert sum(q.n for q in planes) == plan.total
        m_chan = call.model.shape[1]
        for q in planes:
            assert (q.a_time, q.a_chan) == divmod(q.index, m_chan)
            assert q.n == plan.samples[q.index] == q.rows.size * q.chans.size
            layout = ext._analyse(
                np.ascontiguousarray(call.model[q.a_time, q.a_chan]),
                call.pol_map,
                call.m,
                threads,
            )
            _same_layout(q.layout, layout)
            _same_layout(q.layout, layouts.setdefault(q.index, q.layout))
            C, R, F = (len(layout[k]) for k in ("components", "rows", "column_a"))
            assert (q.C, q.R, q.F, q.n_packed) == (C, R, F, R * C)
            assert q.mac == 2 * q.n * C * R * F


def test_the_rows_channels_and_samples_are_in_path_s_order(monkeypatch, twin, reports):
    """The rows of each plane are the used rows of its model time in order,
    its channels those of its model channel in order, and the blocks' v the
    scaled v of the samples (rows[s // n_chans], chans[s % n_chans]), with
    dft=fast's bytes."""
    _sizes(monkeypatch, 8, 6)
    make = _s_make("order")
    args, kwargs = make()
    call, plan, planes = _plan(args, kwargs)
    assert len(planes) == 6
    rows = call.uvw.reshape(-1, 3)
    n_baseline = call.uvw.shape[1]
    for q in planes:
        expected = [
            r
            for r in range(rows.shape[0])
            if np.isfinite(rows[r]).all() and call.time_map[r // n_baseline] == q.a_time
        ]
        assert q.rows.dtype == np.int64 and q.rows.tolist() == expected
        assert q.chans.tolist() == [
            c for c in range(call.frequency.size) if call.frequency_map[c] == q.a_chan
        ]
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert route[0] == "gpu_s" and outcome == _fast(make)
    (executor,) = twin.executors
    blocks = iter(executor.blocks)
    for q in planes:
        s = np.arange(q.n)
        r, c = q.rows[s // q.chans.size], q.chans[s % q.chans.size]
        v = np.multiply(rows[r, 1], np.divide(call.frequency[c], fc.C))
        got = np.concatenate([next(blocks) for _ in range(-(-q.n // 8))])
        np.testing.assert_array_equal(got.view(np.uint64), v.view(np.uint64))
    assert next(blocks, None) is None


# ---------------------------------------------------------------------------------------------- 3. C3
def _check_stats(fields, planes, n_b, b_r, var):
    assert set(fields) == STATS
    assert fields["planes"] == len(planes)
    assert fields["samples"] == fields["samples_written"] == sum(q.n for q in planes)
    assert fields["mac"] == sum(q.mac for q in planes)
    assert (fields["n_b"], fields["band_rows"], fields["emu"]) == (n_b, b_r, 0)
    computed = any(q.C for q in planes)
    assert fields["var"] == (var if computed else None)
    assert fields["init_s"] == fields["compile_s"] == 0.0


@pytest.mark.parametrize("cpu_isa", CPU_ISAS)
@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("name", fc.S_CASES)
def test_gpu_s_writes_path_s_bytes(monkeypatch, twin, reports, name, config, cpu_isa):
    threads, n_b, b_r, variant = CONFIGS[config]
    _sizes(monkeypatch, n_b, b_r)
    make = _s_make(name, threads)
    assert ext.decide(*make()[0])[0] == "S"
    bound = gpu.bind("dft_predict", gpu_min_size=0, _variant=variant, _cpu_isa=cpu_isa)
    route, outcome = _route(bound, make, reports)
    assert outcome == _fast(make)
    if name in EMPTY:
        assert route == ("routed", {"reason": "empty", "cpu_path": "S"})
        assert twin.executors == []
        return
    assert route[0] == "gpu_s" and len(twin.executors) == 1
    planes = _plan(*make(), threads)[2]
    _check_stats(route[1], planes, n_b, b_r, int(variant[1]))


# ---------------------------------------------------------------------------------------------- 4. extra calls
def _initial(call, value=5.0 - 1.0j):
    """A vis_data of the call's shape, every value ``value``, a few with a
    NaN part (real, imaginary, both)."""
    vis = fc._vis(call) + value
    flat = vis.reshape(-1)
    flat[[1, 7, 12]] = [np.nan, complex(1.0, np.nan), complex(np.nan, np.nan)]
    return vis


def _zero_plane():
    """Model channel 1 all zero (no components) beside a dense channel 0."""
    model = fc._sky(31, (1, 2, 2, 12, 10))
    model[0, 1] = 0.0
    call = fc._call(model, frequency=(1e11, 1.1e11), frequency_map=[0, 1])
    return call | {"vis_data": _initial(call)}


def _nan_vis_and_unused_rows():
    call = fc._call(fc._stokes_i(32, 14, 16), n_baseline=20)
    uvw = call["uvw"]
    uvw[0, 2, 0], uvw[0, 5, 1], uvw[1, 9, 2], uvw[1, 11] = (
        np.nan,
        np.inf,
        np.nan,
        -np.inf,
    )
    return call | {"vis_data": _initial(call, 2.0 + 3.0j)}


def _minus_zero_pixels():
    model = fc._sky(33, (1, 1, 2, 16, 14), complex_values=True)
    model[0, 0, :, 3] = -0.0
    model[0, 0, :, :, 5] = complex(-0.0, -0.0)
    model[0, 0, 1, 7, 2] = complex(-0.0, 0.0)
    call = fc._call(model)
    return call | {"vis_data": fc._vis(call)}


def _unpaired():
    call = fc._call(fc._sky(34, (1, 1, 2, 12, 15)), m_offset=0.3)
    return call | {"vis_data": fc._vis(call, np.complex64)}


def _planes_2x2():
    call = fc._call(
        fc._sky(35, (2, 2, 2, 10, 12), complex_values=True),
        n_time=4,
        frequency=(1e11, 1.2e11, 1.1e11),
        frequency_map=[1, 0, 1],
        time_map=[0, 1, 1, 0],
    )
    return call | {"vis_data": fc._vis(call)}


def _misaligned():
    call = fc._call(fc._sky(36, (1, 2, 2, 12, 10)), frequency=(1e11, 1.1e11))
    call |= {"frequency_map": np.arange(2, dtype=np.int64)}
    call = call | {"vis_data": fc._misaligned(_initial(call))}
    return call | {"model": fc._misaligned(call["model"])}


EXTRA = {
    "zero_plane": _zero_plane,
    "nan_vis_and_unused_rows": _nan_vis_and_unused_rows,
    "minus_zero_pixels": _minus_zero_pixels,
    "unpaired_columns": _unpaired,
    "planes_2x2": _planes_2x2,
    "misaligned_vis_and_model": _misaligned,
}


@pytest.mark.parametrize(
    "sizes", ((8, 6, "g1"), (None, None, "auto")), ids=("b8", "default")
)
@pytest.mark.parametrize("name", EXTRA)
def test_extra_calls_write_path_s_bytes(monkeypatch, twin, reports, name, sizes):
    n_b, b_r, variant = sizes
    if n_b is not None:
        _sizes(monkeypatch, n_b, b_r)
    make = fc._given(EXTRA[name])
    assert ext.decide(*make()[0])[0] == "S"
    bound = gpu.bind("dft_predict", gpu_min_size=0, _variant=variant)
    route, outcome = _route(bound, make, reports)
    assert route[0] == "gpu_s" and outcome == _fast(make)
    args = make()[0]
    planes = _plan(args, {})[2]
    _check_stats(route[1], planes, _dft_s._N_B, _dft_s._B_R, 1)
    before = make()[0][1]
    after = np.frombuffer(outcome[0][1], before.dtype).reshape(before.shape)
    nan = np.isnan(before.real) | np.isnan(before.imag)
    assert fc._words(after[nan]).tobytes() == fc._words(before[nan]).tobytes()
    if name == "zero_plane":  # channel 1: model channel 1, without components
        assert [q.C for q in planes] == [2, 0] and nan[:, :, 1].any()
        assert not fc._words(after[:, :, 1][~nan[:, :, 1]]).any()  # +0.0, +0.0
        assert fc._words(after[:, :, 0][~nan[:, :, 0]]).any()
    if name == "nan_vis_and_unused_rows":
        unused = ~np.isfinite(args[2]).all(axis=2)
        assert unused.sum() == 4
        assert fc._words(after[unused]).tobytes() == fc._words(before[unused]).tobytes()


# ---------------------------------------------------------------------------------------------- 5. routes
def _routed(reason):
    return ("routed", {"reason": reason, "cpu_path": "S"})


def _fast_with(**entries):
    """The fast extension with some entries replaced."""
    names = ("DECLINED", "ISA", "dft_predict", "decide", "_analyse", "_pack")
    return types.SimpleNamespace(**{n: getattr(ext, n) for n in names} | entries)


def test_below_the_default_floor_no_gpu_s(monkeypatch, twin, reports):
    monkeypatch.setattr(gpu, "_on_gpu_s", lambda *a: pytest.fail("_on_gpu_s"))
    make = _s_make("invariance")
    route, outcome = _route(gpu.dft_predict, make, reports)
    assert route == _routed("floor") and outcome == _fast(make)


def test_the_fill_rule(twin, reports):
    make = _s_make("invariance")
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=1), make, reports)
    assert route == _routed("fill") and outcome == _fast(make)
    assert twin.executors == []


@pytest.mark.parametrize("above", (0, 1), ids=("at_the_bound", "above_the_bound"))
def test_the_fill_rule_at_its_bound(monkeypatch, twin, reports, above):
    """With _MIN_SECONDS 1 and one thread, the CPU's work is _CPU_MAC_RATE:
    gpu_s from multiply-adds equal to it, the CPU below."""
    make = _s_make("invariance", threads=1)
    mac = sum(q.mac for q in _plan(*make())[2])
    monkeypatch.setattr(_dft_s, "_MIN_SECONDS", 1.0)
    monkeypatch.setattr(_dft_s, "_CPU_MAC_RATE", float(mac + above))
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=1), make, reports)
    assert outcome == _fast(make)
    if above:
        assert route == _routed("fill")
    else:
        assert route[0] == "gpu_s"


def test_an_empty_call(twin, reports):
    make = _s_make("trivial_no_channels")
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert route == _routed("empty") and outcome == _fast(make)


class _Subclass(np.ndarray):
    pass


def test_an_ndarray_subclass(twin, reports):
    def subclass_model():
        call = fc.S_CASES["invariance"]()
        return call | {"model": call["model"].view(_Subclass)}

    make = fc._given(subclass_model)
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert route == _routed("types") and outcome == _fast(make)


def test_no_layout(monkeypatch, twin, reports):
    fast = _fast_with(_analyse=lambda *a, **k: None)
    monkeypatch.setattr(gpu, "_fast_ext", lambda: fast)
    make = _s_make("invariance")
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert route == _routed("layout") and outcome == _fast(make)
    assert twin.executors == []


def test_a_call_that_does_not_fit(monkeypatch, twin, reports):
    """No plane fits in blocks of 8 samples: one reclaim, nothing written,
    then dft=fast runs the call."""
    seen = []

    def predict(*args, **kwargs):
        seen.append(args[1].tobytes())
        return ext.dft_predict(*args, **kwargs)

    monkeypatch.setattr(gpu, "_fast_ext", lambda: _fast_with(dft_predict=predict))
    make = _s_make("invariance")
    args, kwargs = make()
    planes = _plan(args, kwargs)[2]
    limit = min(_dft_s.need(q, 8, 3) for q in planes) - 1
    monkeypatch.setattr(_dft_s, "_available", lambda device, l: (limit, 0))
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert route == _routed("fit") and outcome == _fast(make)
    assert seen == [make()[0][1].tobytes()] and twin.device.reclaims == 1


def test_the_block_size_halves_to_fit(monkeypatch, twin, reports):
    _sizes(monkeypatch, 256, 64)
    make = _s_make("invariance")
    planes = _plan(*make())[2]
    available = max(_dft_s.need(q, 64, 3) for q in planes)
    assert available < min(_dft_s.need(q, 128, 3) for q in planes)
    monkeypatch.setattr(_dft_s, "_available", lambda device, limit: (available, 0))
    route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    assert route[0] == "gpu_s" and route[1]["n_b"] == 64 and outcome == _fast(make)
    assert twin.device.reclaims == 1


def test_a_device_held_by_another_thread(twin, reports):
    held, release = threading.Event(), threading.Event()

    def hold():
        with twin.device.lock:
            held.set()
            release.wait()

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait()
    try:
        make = _s_make("invariance")
        route, outcome = _route(gpu.bind("dft_predict", gpu_min_size=0), make, reports)
    finally:
        release.set()
        thread.join()
    assert route == _routed("device_busy") and outcome == _fast(make)
    assert twin.executors == []


# ---------------------------------------------------------------------------------------------- 6. errors
class _Failing(Twin):
    """A twin whose column phasors fail at the block ``fail_at`` of the
    call (counted from 0 over the planes with components)."""

    fail_at = None

    def column_phasors(self, v, m_a, n, F, var):
        if len(self.blocks) == self.fail_at:
            raise RuntimeError("injected")
        return super().column_phasors(v, m_a, n, F, var)


def _two_planes(first_empty):
    """Two model channels of 40 samples each (2 x 20 rows, one channel
    each), or (``first_empty``) model channel 0 without a channel."""
    call = fc._call(
        fc._sky(37, (1, 2, 2, 12, 10)),
        n_baseline=20,
        frequency=(1e11, 1.1e11),
        frequency_map=[1, 1] if first_empty else [0, 1],
    )
    return call | {"vis_data": _initial(call)}


@pytest.mark.parametrize(
    "first_empty, fail_at, where",
    [(True, 1, (1, 1)), (False, 7, (1, 2))],
    ids=("first_plane_block_1", "second_plane_block_2"),
)
def test_a_failure_keeps_the_blocks_written(
    monkeypatch, twin, reports, first_empty, fail_at, where
):
    _sizes(monkeypatch, 8, 6)
    monkeypatch.setattr(_Failing, "fail_at", fail_at)
    twin.kind = _Failing
    make = fc._given(functools.partial(_two_planes, first_empty))
    args, kwargs = make()
    call, plan, planes = _plan(args, kwargs)
    assert [q.index for q in planes] == ([1] if first_empty else [0, 1])
    with pytest.raises(RuntimeError) as e:
        gpu.bind("dft_predict", gpu_min_size=0)(*args, **kwargs)
    assert str(e.value) == (
        f"dft=gpu: gpu_s failed at plane {where[0]} block {where[1]}: injected"
    )
    assert (
        type(e.value.__cause__) is RuntimeError and str(e.value.__cause__) == "injected"
    )
    written = e.value.samples_written
    assert written == 8 * fail_at
    assert reports[-1][1] == "gpu_s" and reports[-1][2]["samples_written"] == written
    # The samples written: dft=fast's bytes; every other value untouched.
    full = make()[0]
    fastdft.dft_predict(*full)
    expected, initial = full[1], make()[0][1]
    vis = args[1].reshape(-1, call.vis.shape[2], call.vis.shape[3])
    want = initial.reshape(vis.shape).copy()
    left = written
    for q in planes:
        s = np.arange(min(left, q.n))
        r, c = q.rows[s // q.chans.size], q.chans[s % q.chans.size]
        want[r, c] = expected.reshape(vis.shape)[r, c]
        left -= s.size
    np.testing.assert_array_equal(fc._words(vis), fc._words(want))


# ---------------------------------------------------------------------------------------------- 7. no environment
def test_no_environment_read_in_the_new_files():
    banned = (
        "os." + "environ",
        "get" + "env",
        "environ" + ".get",
        "set" + "env",
        "put" + "env",
    )
    for path in (Path(_dft_s.__file__), Path(__file__)):
        text = path.read_text(encoding="utf-8")
        for name in banned:
            assert name not in text, (path.name, name)
