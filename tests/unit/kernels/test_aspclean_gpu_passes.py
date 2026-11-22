"""Tests of asp=gpu stage 2's executor and setup passes (asp-gpu DESIGN §6, §11).

asp=gpu's stage 2 runs the fast Asp model update's FFT passes on the GPU with
the exact pocketfft port (``gpu/cuda/pocketfft_exact.cu``), driven from C++
(``_kernels/fast/aspclean/src/asp_gpu_exec.cpp``) on a slot of the call's
device table. This file holds the tests of this stage's first step: the
executor and the two setup passes, ``psf`` (the padded PSF spectrum) and
``masks`` (the scale masks and their boxes), each placed on the device per
call by ``gpu.aspclean.bind``'s ``_place`` (the placement table keeps every
pass on the host).

Without a GPU (no device needed):

* ``bind`` returns the module's entries at the defaults and a wrapper of
  them at another ``_place``; it refuses another entry, a ``_place`` that is
  not a str and an unknown ``_place``, with their texts, importing neither
  CuPy nor the host module; the placement table and its resolution;
* the pass kernels' names, the stage-2 buffer sizes of the placed passes and
  the grids the engine keeps on the host;
* the PTX audit of the pass kernels (``cuda/asp_exact.cu``) at every
  architecture: no ``.ftz``, no fused or approximate operation, no float
  conversion, ``div.rn.f64`` only in the threshold kernel.

With a GPU (one slot of a table whose buffers hold the largest case):

* T15 through the executor (``_exec_check``): ``rfft2_half`` and
  ``irfft2_half`` on 1 x n, n x 1, 2 x 2, 77 x 121, 72^2 (the launches),
  567^2 and 1024 x 1536, bitwise the reference header's
  (``_pocketfft_rfft2_half``, ``_pocketfft_irfft2_half``), with the caller's
  zero-row flags and row ranges; the 1440^2 row-pruned grid; a grid of rows
  longer than the shared memory holds (the global row layout: min(lines,
  resident) blocks and a work array of 16 n B bytes); grids with a length off
  the engine stay on the host;
* T16 ``psf``: the padded PSF spectrum made on the device is the host's bit
  for bit (``_pass_check``: one cleaner's setup with the pass on the host,
  one with it on the device) on 64^2 to 1024 x 1536 planes of both dtypes;
* T16 ``masks``: the scale masks (as the host's 0.0 and 1.0) and their boxes
  are the host's on masks none, all ones, a disk, a box at the edges, two
  boxes, the fast suite's soft masks (0.5 with a box of 1, a taper, 0.995 on a
  disk), values next to 0.99 and a coverage at the mask's value, with 1, 3
  and 5 initial scales and borders past the plane's edge;
* a grid off the engine (2017 rows) keeps ``masks`` on the host while ``psf``
  runs; a stage-2 buffer one byte too small keeps its pass on the host with
  the same bits; ``_set_device`` refuses an unknown pass and negative
  thresholds and block counts.

The whole-call digests at each ``_place`` and the D2 slot sizes are in
``test_aspclean_gpu.py``.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from astroviper._kernels.gpu import aspclean as gpu_asp
from tests.unit.kernels import ptx_audit
from tests.unit.kernels import test_aspclean_fast as fast_suite

dev = pytest.importorskip(
    "astroviper._kernels.fast.aspclean._aspclean_dev_ext",
    reason="asp=gpu's host module not built",
)

REPO = Path(__file__).parents[3]
DTYPES = (np.float32, np.float64)


def words(a):
    """The words of an array: uint64 of float64 and complex128, uint32 of
    float32, uint8 of bytes."""
    a = np.ascontiguousarray(a)
    if a.dtype == np.complex128:
        return a.view(np.float64).view(np.uint64)
    if a.dtype in (np.float64, np.int64):
        return a.view(np.uint64)
    if a.dtype == np.float32:
        return a.view(np.uint32)
    return a.view(np.uint8)


def differing_words(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape, (
        a.dtype,
        b.dtype,
        a.shape,
        b.shape,
    )
    return int((words(a) != words(b)).sum())


@pytest.fixture
def record(request, record_testsuite_property):
    """record(key, value): a measured value of this test, as the junit property
    ``<test name>.<key>`` of the test suite."""
    return lambda key, value: record_testsuite_property(
        f"{request.node.name}.{key}", value
    )


# ---------------------------------------------------------------- bind and _place (no device)
def test_bind_at_the_defaults_is_the_module_entry():
    assert gpu_asp.bind("clean") is gpu_asp.clean
    assert gpu_asp.bind("clean_cube") is gpu_asp.clean_cube
    assert gpu_asp.bind("clean", _place="auto") is gpu_asp.clean


@pytest.mark.parametrize("place", ["host", "all", "psf", "masks"])
@pytest.mark.parametrize("entry", ["clean", "clean_cube"])
def test_bind_wraps_the_entry_at_another_place(entry, place):
    entry_function = getattr(gpu_asp, entry)
    bound = gpu_asp.bind(entry, _place=place)
    assert bound is not entry_function and bound.__wrapped__ is entry_function
    assert bound.__name__ == entry and bound.__doc__ == entry_function.__doc__


@pytest.mark.parametrize("entry", ["Clean", "dft_predict", "", "clean "])
def test_bind_refuses_another_entry(entry):
    message = (
        f"asp=gpu has no entry {entry!r}: its entries are 'clean' and 'clean_cube'"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        gpu_asp.bind(entry)


@pytest.mark.parametrize(
    "value, kind",
    [(0, "int"), (None, "NoneType"), (b"psf", "bytes"), (("psf",), "tuple")],
)
def test_place_must_be_a_str(value, kind):
    with pytest.raises(TypeError, match=f"^_place must be a str, not {kind}$"):
        gpu_asp.bind("clean", _place=value)


@pytest.mark.parametrize("value", ["gpu", "Psf", "", "psf,masks", "noise", " host"])
def test_place_must_be_known(value):
    message = (
        f"_place={value!r}: expected 'auto' (the placement table), 'host', 'all' "
        "or a pass: psf, masks"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        gpu_asp.bind("clean_cube", _place=value)


def test_bind_imports_neither_cupy_nor_the_host_module():
    """bind validates and wraps without importing CuPy, the host module or the
    fast module."""
    code = (
        "import json, sys\n"
        "import astroviper._kernels.gpu.aspclean as a\n"
        "errors = []\n"
        "for kwargs in ({'entry': 'x'}, {'entry': 'clean', '_place': 3},"
        " {'entry': 'clean', '_place': 'x'}):\n"
        "    try:\n"
        "        a.bind(**kwargs)\n"
        "    except (TypeError, ValueError) as e:\n"
        "        errors.append(type(e).__name__)\n"
        "bound = [a.bind('clean', _place=p) is not a.clean for p in a.PASSES]\n"
        "names = ('cupy', a.DEV_MODULE, 'astroviper._kernels.fast.aspclean')\n"
        "print(json.dumps([errors, bound, [n for n in names if n in sys.modules]]))\n"
    )
    run = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=REPO
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout.splitlines()[-1]) == [
        ["ValueError", "TypeError", "ValueError"],
        [True, True],
        [],
    ]


def test_the_placement_table():
    """Every pass stays on the host by the table until the benchmarks set it
    (D-L6b-1); "host" places none, "all" every pass from 0 pixels, a pass only
    that one."""
    assert gpu_asp.PASSES == ("psf", "masks")
    assert gpu_asp.PLACEMENT == {"psf": None, "masks": None}
    assert gpu_asp._placement("auto") == {}
    assert gpu_asp._placement("host") == {}
    assert gpu_asp._placement("all") == {"psf": 0, "masks": 0}
    assert gpu_asp._placement("masks") == {"masks": 0}


# ---------------------------------------------------------------- the host side of the passes
def test_the_pass_kernels():
    """Templates on their values' type (instantiated only by a module that
    names them: the step's module and its audit stay as they were)."""
    assert dev._pass_kernels() == [
        "asp_pad_psf<double>",
        "asp_scale_product<double>",
        "asp_scale_threshold<double>",
        "asp_scale_boxes<unsigned char>",
    ]


def test_the_pass_grids():
    """The grid of each pass (psf: the padded one, setup()'s good_fft_size((3 n +
    1) / 2); masks: the image) and whether the engine supports it."""
    r = dev._stage2_sizes(np.float64, 2017, 64)
    assert r["grids"] == {"psf": (3072, 96), "masks": (2017, 64)}
    assert r["supported"] == {"psf": True, "masks": False}
    assert "column length 2017" in r["reasons"]["masks"]
    r = dev._stage2_sizes(np.float32, 1536, 1023)
    assert r["supported"] == {"psf": True, "masks": False}
    assert r["reasons"]["masks"] == "row length 1023 has the factor 31 (above 11)"
    assert dev._stage2_sizes(np.float64, 100, 70)["buffers"] == {}


def test_the_stage2_sizes_refuse_unknown_passes():
    with pytest.raises(ValueError, match="^_stage2_sizes: no pass 'noise'"):
        dev._stage2_sizes(np.float64, 8, 8, ["noise"])
    with pytest.raises(ValueError, match="float32 or float64"):
        dev._stage2_sizes(np.int32, 8, 8, ["psf"])


# ---------------------------------------------------------------- the PTX audit of the pass kernels
def _entries(ptx):
    """The PTX of each kernel (``.entry``, ``.visible`` or, a template's,
    ``.weak``) of a module, by mangled name."""
    parts = re.split(r"(?m)(?=^[ \t]*(?:\.\w+[ \t]+)*\.entry\s)", ptx)
    found = {}
    for part in parts[1:]:
        name = re.search(r"\.entry\s+(\w+)", part).group(1)
        found[name] = part
    return found


@pytest.mark.parametrize("arch", ptx_audit.ARCHS)
def test_the_pass_kernels_are_exact(arch):
    """The pass kernels, compiled as CuPy compiles them (after the prelude): no
    ``.ftz``, no fused or approximate float operation, add, sub and mul only
    ``.rn``, no float conversion, and ``div.rn.f64`` (v / scaleSum) in the
    threshold kernel only."""
    names = tuple(dev._pass_kernels())
    ptx = ptx_audit.module_ptx(gpu_asp.SOURCE, names, arch, prelude=gpu_asp.PRELUDE)
    entries = _entries(ptx)
    # templates: the step's module (the stage-1 kernels and their audit) has none of them
    step = ptx_audit.module_ptx(
        gpu_asp.SOURCE, gpu_asp.names(np.float64), arch, prelude=gpu_asp.PRELUDE
    )
    assert not [m for m in _entries(step) if "asp_pad_psf" in m or "asp_scale_" in m]
    for expression in names:
        name = expression.partition("<")[0]
        texts = [t for mangled, t in entries.items() if name in mangled]
        assert len(texts) == 1, name
        text = texts[0]
        allow = ("div.rn.f64",) if name == "asp_scale_threshold" else ()
        assert ptx_audit.violations(text, allow=allow, cvt=()) == [], name
        ops = {".".join(op) for op in ptx_audit.float_ops(text)}
        if name == "asp_scale_threshold":
            assert "div.rn.f64" in ops
        if name == "asp_scale_product":
            assert {"mul.rn.f64", "add.rn.f64", "sub.rn.f64"} <= ops
        if name in ("asp_pad_psf", "asp_scale_boxes"):
            assert not {op for op in ops if not op.startswith(("ld.", "st.", "mov."))}


# ---------------------------------------------------------------- the device
@pytest.fixture(scope="module")
def device():
    try:
        return gpu_asp.require_device()
    except RuntimeError as e:
        pytest.skip(f"no GPU: {e}")


@pytest.fixture(scope="module")
def stage2(device):
    with device.lock:
        return gpu_asp.stage2_kernels(device)


#: The largest case of these tests: the psf pass of a 1024 x 1536 plane (its
#: padded grid 1536 x 2304) and the executor's 1440^2 grid.
LARGEST = (1024, 1536)


def _sizes(stage2, shape=LARGEST, passes=gpu_asp.PASSES):
    return gpu_asp.slot_sizes(
        np.float64,
        *shape,
        passes=passes,
        row_blocks=max(stage2.row_blocks.values()),
        shared_bytes=stage2.shared_bytes,
    )


@pytest.fixture(scope="module")
def table(device, stage2):
    """One slot whose buffers hold every case of these tests, both dtypes'
    step kernels compiled (the dev module's planes need them)."""
    kernels = [gpu_asp.kernels(device, d) for d in DTYPES]
    made = gpu_asp.Table(device, kernels, [_sizes(stage2)], stage2=stage2)
    yield made
    made.close()
    device.pool.free_all_blocks()


@pytest.fixture
def attached(table):
    with table:
        yield table


def image(rng, ny, nx):
    """Random normal values with rows of +0, -0, subnormals and +-2^1000."""
    x = rng.standard_normal((ny, nx))
    if ny > 4:
        x[1] = 0.0
        x[2] = -0.0
        x[3] = rng.integers(-1000, 1000, nx) * 5e-324
        x[4] = np.where(rng.random(nx) < 0.5, -1.0, 1.0) * 2.0**1000
    return x


def zero_row_flags(x):
    """The rows of x whose bits are all +0, as uint8."""
    return (~(words(x).reshape(x.shape) != 0).any(axis=1)).astype(np.uint8)


# ---------------------------------------------------------------- T15 through the executor
EXEC_SHAPES = [
    (1, 64),
    (1, 1000),
    (64, 1),
    (77, 1),
    (2, 2),
    (77, 121),
    (121, 77),
    (72, 72),
    (567, 567),
    (1024, 1536),
]


@pytest.mark.parametrize("shape", EXEC_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_t15_the_executor_is_the_headers(attached, shape, record):
    """rfft2_half without and with the zero-row flags, and irfft2_half on three
    row ranges, through the C++ executor: the header's bits (72^2 on the
    launches: the executor never takes the one-block path)."""
    ny, nx = shape
    rng = np.random.default_rng([ny, nx, 61])
    x = image(rng, ny, nx)
    want = dev._pocketfft_rfft2_half(x)
    total = differing = 0
    for skip in (None, zero_row_flags(x)):
        r = dev._exec_check("rfft2_half", x, skip=skip)
        assert r["path"] == "launches" and r["reason"] == "", r
        total += words(want).size
        differing += differing_words(r["result"], want)
    back = dev._pocketfft_irfft2_half(want, nx, ny)
    for r0, r1 in {(0, ny), (0, max(1, ny // 2)), (ny // 3, ny)}:
        r = dev._exec_check("irfft2_half", want, nx=nx, rows=(r0, r1))
        assert r["path"] == "launches"
        expected = np.ascontiguousarray(back[r0:r1])
        total += words(expected).size
        differing += differing_words(r["result"], expected)
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


def test_t15_the_executor_prunes_the_1440_grid(attached, record):
    """HL Tau's residual-component box grid (T15): +0 outside the rows [300,
    1100) but for a row of -0 and one with a subnormal; the forward with the
    exact flags and with the rows below the box only, the inverse of the rows
    below the box's top edge."""
    n, by = 1440, 1100
    rng = np.random.default_rng([n, 62])
    x = np.zeros((n, n))
    x[300:by, 200:1240] = rng.standard_normal((by - 300, 1040))
    x[1200] = -0.0
    x[1300, 7] = 5e-324
    flags = zero_row_flags(x)
    assert flags.sum() == n - (by - 300) - 2
    want = dev._pocketfft_rfft2_half(x)
    total = differing = 0
    for skip in (flags, (np.arange(n) < 300).astype(np.uint8)):
        r = dev._exec_check("rfft2_half", x, skip=skip)
        total += words(want).size
        differing += differing_words(r["result"], want)
    back = np.ascontiguousarray(dev._pocketfft_irfft2_half(want, n, n)[:by])
    r = dev._exec_check("irfft2_half", want, nx=n, rows=(0, by))
    total += words(back).size
    differing += differing_words(r["result"], back)
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


def test_t15_global_rows_take_the_resident_blocks(attached, stage2, record):
    """Rows of 6534 (16 n bytes above the shared memory per block): the global
    row layout launches min(lines, resident) blocks with a work array of 16 n B
    bytes (L6's S2b requirement), and gives the header's bits."""
    ny, nx = 48, 6534
    x = image(np.random.default_rng(63), ny, nx)
    want = dev._pocketfft_rfft2_half(x)
    r = dev._exec_check("rfft2_half", x, skip=zero_row_flags(x))
    resident = stage2.row_blocks["pocketfft_row_r2c<false>"]
    assert r["row_layout"] == "global" and r["resident"] == resident
    assert r["row_blocks"] == min(ny, resident) >= 1
    assert r["row_work_bytes"] == 16 * nx * r["row_blocks"]
    differing = differing_words(r["result"], want)
    b = dev._exec_check("irfft2_half", want, nx=nx, rows=(0, ny))
    assert b["row_layout"] == "global"
    assert b["resident"] == stage2.row_blocks["pocketfft_row_c2r<false>"]
    assert b["row_blocks"] == min(ny, b["resident"])
    assert b["row_work_bytes"] == 16 * nx * b["row_blocks"]
    back = dev._pocketfft_irfft2_half(want, nx, ny)
    differing += differing_words(b["result"], back)
    record("words", 2 * words(want).size)
    record("differing_words", differing)
    assert differing == 0


@pytest.mark.parametrize(
    "shape, reason",
    [
        ((1536, 1023), "row length 1023 has the factor 31 (above 11)"),
        ((1023, 1536), "column length 1023 has the factor 31 (above 11)"),
    ],
    ids=["1536x1023", "1023x1536"],
)
def test_t15_grids_off_the_engine_stay_on_the_host(attached, shape, reason):
    ny, nx = shape
    x = np.ones((ny, nx))
    r = dev._exec_check("rfft2_half", x)
    assert (r["path"], r["reason"], r["result"]) == ("host", reason, None)


def test_the_exec_check_is_checked(attached):
    with pytest.raises(ValueError, match="kind"):
        dev._exec_check("c2c", np.ones((2, 2)))
    with pytest.raises(ValueError, match="rows"):
        dev._exec_check(
            "irfft2_half", np.ones((4, 3), np.complex128), nx=4, rows=(3, 2)
        )
    with pytest.raises(ValueError, match="skip"):
        dev._exec_check("rfft2_half", np.ones((4, 4)), skip=np.zeros(3, np.uint8))


# ---------------------------------------------------------------- T16 "psf"
PSF_SHAPES = [(64, 64), (96, 160), (257, 193), (384, 384), (1024, 1536)]


def _plane_inputs(ny, nx, dtype, seed):
    """A residual (a point and a Gaussian, convolved, with noise) and a PSF
    (a Gaussian with noise around it) of ny x nx pixels."""
    rng = np.random.default_rng([ny, nx, seed])
    psf = fast_suite._psf(ny, nx, 2.5) + 1e-3 * rng.standard_normal((ny, nx))
    residual = 0.5 * fast_suite._gauss(ny, nx, ny // 2, nx // 3, 4.0)
    residual += 1e-2 * rng.standard_normal((ny, nx))
    return residual.astype(dtype), psf.astype(dtype)


def _check_arms(r, record, psf=True, masks=True):
    """The device arm's arrays are the host arm's, bit for bit."""
    host, device = r["host"], r["device"]
    total = differing = 0
    for key in ("scales", "no_clean", "pad"):
        assert host[key] == device[key], key
    assert np.array_equal(host["boxes"], device["boxes"])
    if psf:
        total += words(host["psf_xfr"]).size
        differing += differing_words(device["psf_xfr"], host["psf_xfr"])
    if masks:
        total += words(host["masks"]).size
        differing += differing_words(device["masks"], host["masks"])
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("shape", PSF_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_t16_the_padded_psf_spectrum_is_the_hosts(attached, shape, dtype, record):
    """T16 psf: setup()'s psfXfrPad_ made on the device (and copied to the host
    by the setup's own consumers or the probe) is the host's bit for bit; the
    host keeps the scale masks."""
    residual, psf = _plane_inputs(*shape, dtype, 64)
    r = dev._pass_check("psf", residual, psf)
    host, device = r["host"], r["device"]
    assert device["passes"] == {"psf": 1} and host["passes"] == {}
    assert device["psf_device"] and not host["psf_device"]
    assert not device["masks_device"]
    pad = gpu_asp.dev()._stage2_sizes(dtype, *shape)["grids"]["psf"]
    assert device["pad"] == pad and device["psf_xfr"].shape == (pad[0], pad[1] // 2 + 1)
    assert device["download_bytes"] >= device["psf_xfr"].nbytes
    _check_arms(r, record, masks=True)


# ---------------------------------------------------------------- T16 "masks"
def _edge_box(n):
    mask = np.zeros((n, n))
    mask[: n // 3, n // 2 :] = 1.0
    return mask


def _near_099(n):
    """A disk of 1.0 with pixels at 0.99 and one ulp either side of it: the
    scale-0 byte (> 0.99) is the mask test of every scale."""
    mask = fast_suite._disk(n, n, n // 2, n // 2, 0.35 * n)
    mask[n // 2, n // 4 : n // 2] = 0.99
    mask[n // 2 + 1, n // 4 : n // 2] = np.nextafter(0.99, 1.0)
    mask[n // 2 + 2, n // 4 : n // 2] = np.nextafter(0.99, 0.0)
    return mask


def _at_coverage(n):
    """0.995 on a disk, 0 elsewhere, with asp_min_mask_coverage 0.995: inside
    the disk the convolution / its sum is the coverage up to rounding."""
    return np.where(fast_suite._disk(n, n, n // 2, n // 2, 0.4 * n) > 0, 0.995, 0.0)


#: name -> (ny, nx, mask builder (None: no mask), options); the scale options are
#: added per test.
MASK_SCENES = {
    "none": (128, 128, None, {}),
    "ones": (128, 128, lambda: np.ones((128, 128)), {}),
    "disk": (160, 160, lambda: fast_suite._disk(160, 160, 80, 80, 64.0), {}),
    "edge_box": (192, 192, lambda: _edge_box(192), {}),
    "two_boxes": (256, 256, lambda: fast_suite._two_boxes()[2], {}),
    "soft_box": (128, 128, lambda: fast_suite._soft_box(1)[2], {}),
    "taper": (128, 128, lambda: fast_suite._taper()[2], {}),
    "soft_0995": (128, 128, lambda: fast_suite._soft_0995()[2], {}),
    "near_099": (144, 144, lambda: _near_099(144), {}),
    "at_coverage": (
        160,
        160,
        lambda: _at_coverage(160),
        {"asp_min_mask_coverage": 0.995},
    ),
    "low_coverage": (
        128,
        128,
        lambda: fast_suite._taper()[2],
        {"asp_min_mask_coverage": 0.25},
    ),
    "borders_past_the_edge": (
        48,
        64,
        lambda: np.ones((48, 64)),
        {"asp_psf_width": 8.0},
    ),
}
#: The initial scales S -> the options that give them (a PSF width of 4 px:
#: S = 1 with asp_largest_scale 0; S = 3 with 6 (scales 0, 4, 6); S = 5 by
#: default (0, 4, 8, 16, 32), whose borders reach past small planes).
SCALES = {
    1: {"asp_psf_width": 4.0, "asp_largest_scale": 0},
    3: {"asp_psf_width": 4.0, "asp_largest_scale": 6},
    5: {"asp_psf_width": 4.0},
}


@pytest.mark.parametrize("scales", sorted(SCALES))
@pytest.mark.parametrize("name", list(MASK_SCENES))
def test_t16_the_scale_masks_and_boxes_are_the_hosts(attached, name, scales, record):
    """T16 masks: the scale masks s >= 1 (made on the device as bytes, their
    borders and boxes too; the host's Mats of 0.0 and 1.0 made from them on
    demand) and every box are the host's; with one initial scale there is
    nothing for the device."""
    ny, nx, build, options = MASK_SCENES[name]
    residual, psf = _plane_inputs(ny, nx, np.float64, 65)
    mask = None if build is None else np.ascontiguousarray(build(), np.float64)
    options = SCALES[scales] | options
    r = dev._pass_check("masks", residual, psf, mask, options)
    host, device = r["host"], r["device"]
    assert host["scales"] == scales and not host["no_clean"]
    assert device["masks_device"] == (scales > 1)
    assert device["passes"] == ({"masks": 1} if scales > 1 else {})
    assert not device["psf_device"]
    assert host["masks"].shape == (scales, ny, nx)
    assert set(np.unique(host["masks"]).tolist()) <= {0.0, 1.0}
    _check_arms(r, record)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
def test_t16_both_passes_on_soft_masks(attached, dtype, record):
    """Both setup passes on the device at once, a float32 plane among them."""
    ny = nx = 128
    residual, psf = _plane_inputs(ny, nx, dtype, 66)
    mask = fast_suite._soft_0995()[2].astype(dtype)
    r = dev._pass_check(["psf", "masks"], residual, psf, mask, SCALES[5])
    assert r["device"]["passes"] == {"psf": 1, "masks": 1}
    _check_arms(r, record)


def test_t16_a_mask_below_the_search_threshold_has_no_masks(attached):
    """noClean_: no scale mask, on either arm, and no masks pass."""
    residual, psf = _plane_inputs(64, 64, np.float64, 67)
    r = dev._pass_check("all", residual, psf, np.full((64, 64), 0.5))
    for arm in (r["host"], r["device"]):
        assert arm["no_clean"] and arm["scales"] == 0
    assert r["device"]["passes"] == {"psf": 1}


def test_t16_a_grid_off_the_engine_keeps_masks_on_the_host(attached, record):
    """2017 rows (a prime): the image grid takes Bluestein, so masks stays on
    the host; the padded grid (3072 x 96) is 11-smooth, so psf runs."""
    residual, psf = _plane_inputs(2017, 64, np.float64, 68)
    r = dev._pass_check("all", residual, psf, None, SCALES[3])
    device = r["device"]
    assert device["passes"] == {"psf": 1}
    assert device["psf_device"] and not device["masks_device"]
    _check_arms(r, record)


@pytest.mark.parametrize("short", ["psf_xfr", "scale_masks", "arena"])
def test_t16_a_buffer_too_small_keeps_its_pass_on_the_host(
    device, stage2, short, record
):
    """A stage-2 buffer one byte under the pass's need: that pass stays on the
    host (never an error) and the bits are the same."""
    shape = (96, 160)
    sizes = _sizes(stage2, shape)
    k = gpu_asp.kernels(device, np.float64)
    made = gpu_asp.Table(
        device, [k], [dict(sizes, **{short: sizes[short] - 1})], stage2=stage2
    )
    try:
        residual, psf = _plane_inputs(*shape, np.float64, 69)
        with made:
            r = dev._pass_check("all", residual, psf, None, SCALES[5])
    finally:
        made.close()
    ran = r["device"]["passes"]
    if short == "psf_xfr":
        assert ran == {"masks": 1}
    elif short == "scale_masks":
        assert ran == {"psf": 1}
    else:  # the arena is the larger pass's need: that one stays on the host
        need = {p: _sizes(stage2, shape, (p,))["arena"] for p in gpu_asp.PASSES}
        assert ran == {p: 1 for p in gpu_asp.PASSES if need[p] < sizes["arena"]}
        assert max(need.values()) == sizes["arena"] and len(ran) < 2
    _check_arms(r, record)


# ---------------------------------------------------------------- _set_device
def test_set_device_refuses_bad_stage2_entries(table):
    """An unknown pass, a negative threshold and a negative block count are
    refused (ValueError naming them); a missing stage-2 key is not."""
    good = table.table
    bad = [
        (
            dict(good, placement={"noise": 0}),
            "_set_device: no pass 'noise' (passes: psf, masks)",
        ),
        (
            dict(good, placement={"psf": -1}),
            "_set_device: the placement of 'psf' is negative",
        ),
        (
            dict(good, row_blocks={"pocketfft_row_r2c<false>": -2}),
            "_set_device: the resident blocks of 'pocketfft_row_r2c<false>' are negative",
        ),
    ]
    try:
        for value, message in bad:
            with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
                dev._set_device(value)
        lean = {k: v for k, v in good.items() if k not in ("placement", "pass_kernels")}
        dev._set_device(lean)
        x = np.ones((8, 8))
        r = dev._exec_check(
            "rfft2_half", x
        )  # no pass kernel: the grid stays on the host
        assert r["path"] == "host" and "kernel" in r["reason"]
    finally:
        dev._set_device(None)
