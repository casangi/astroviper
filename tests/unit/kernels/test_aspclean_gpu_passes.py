"""Tests of asp=gpu stage 2's executor and passes (asp-gpu DESIGN §6, §11).

asp=gpu's stage 2 runs the fast Asp model update's FFT passes on the GPU with
the exact pocketfft port (``gpu/cuda/pocketfft_exact.cu``), driven from C++
(``_kernels/fast/aspclean/src/asp_gpu_exec.cpp``) on a slot of the call's
device table. This file holds the tests of the executor and of the passes:
the setup passes ``psf`` (the padded PSF spectrum) and ``masks`` (the scale
masks and their boxes), and the passes on the residual, ``noise`` (the noise
samples of its convolutions with the scales), ``search`` (the search of the
scales) and ``scale_update`` (a scale component's update of the residual and
the model, which then stay on the device) and ``residual_phase`` (the
residual-shaped phase's box convolutions), each placed on the device per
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
* T16 ``noise``: the samples of each scale's convolution (before their
  medians) and the noise values are the host's (``_pass_check`` with the
  significance on) on masks with pixels off them, a 1024^2 plane with a
  stride of 2 among them, both dtypes, 3 and 5 initial scales;
* T16 ``search``: the setup's search of every initial scale (extreme and
  position per scale) is the host's on T16 masks' masks, with the scale masks
  of the masks pass or the host's uploaded;
* T16 ``scale_update`` (``_update_check``: the setup, then per component a
  scale update, its peakResidualMasked and a search): the residual and the
  model, the peak and signed peak, the search after each update and the exact
  bounding-box sum made from the device's rows (the lazy sum) are the host's,
  and the host's sum of squares lies within the device sum's radius; at three
  placements, both dtypes, a prime row count among the planes (the update on
  the device, the search on the host); consecutive updates move the residual
  and the model up once;
* T16 ``residual_phase`` (``_phase_check``: the setup, then
  residualComponentPhase): with its box convolutions on the device, the
  phase's status, counts, residual fits and the residual and model after its
  write-back are the host's, on six of the fast suite's scenes, both dtypes;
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
    exc_type=ModuleNotFoundError,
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
    message = f"{entry!r} is not an entry of {gpu_asp.__name__}: clean, clean_cube"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        gpu_asp.bind(entry)


@pytest.mark.parametrize(
    "value, kind",
    [(0, "int"), (None, "NoneType"), (b"psf", "bytes"), (("psf",), "tuple")],
)
def test_place_must_be_a_str(value, kind):
    with pytest.raises(TypeError, match=f"^_place must be a str, not {kind}$"):
        gpu_asp.bind("clean", _place=value)


@pytest.mark.parametrize(
    "value", ["gpu", "Psf", "", "psf,masks", "model_sum", " host", "scale-update"]
)
def test_place_must_be_known(value):
    message = (
        f"_place={value!r}: expected 'auto' (the placement table), 'host', 'all' "
        "or a pass: psf, masks, noise, search, scale_update, residual_phase, "
        "padded_convolve, objective"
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
        [True] * 8,
        [],
    ]


#: The placement table that B4 measured (NOTES_l6b step 5, D-L6b-30): per pass
#: the least grid pixel count from which it runs on the device.
B4_PLACEMENT = {
    "psf": 9_437_184,
    "masks": 4_194_304,
    "noise": 4_194_304,
    "search": 4_194_304,
    "scale_update": 9_437_184,
    "residual_phase": 262_144,
    "padded_convolve": 9_437_184,
    "objective": 16_384,
}


def test_the_placement_table(monkeypatch):
    """The table is B4's (every pass placed from its measured least grid);
    "auto" places by it, "host" none, "all" every pass from 0 pixels, a pass
    only that one; and "auto" with the table that a place stands for is that
    place (T10's worker tables, T17)."""
    passes = gpu_asp.PASSES
    assert passes[:6] == (
        "psf",
        "masks",
        "noise",
        "search",
        "scale_update",
        "residual_phase",
    )
    assert passes[6:] == ("padded_convolve", "objective")
    assert gpu_asp.PASSES == passes
    assert gpu_asp.PLACEMENT == B4_PLACEMENT
    assert gpu_asp._placement("auto") == B4_PLACEMENT
    assert gpu_asp._placement("host") == {}
    assert gpu_asp._placement("all") == dict.fromkeys(passes, 0)
    assert gpu_asp._placement("masks") == {"masks": 0}
    assert gpu_asp._placement("scale_update") == {"scale_update": 0}
    tables = {"host": dict.fromkeys(passes), "all": dict.fromkeys(passes, 0)}
    tables |= {p: {q: (0 if q == p else None) for q in passes} for p in passes}
    for place, table in tables.items():
        monkeypatch.setattr(gpu_asp, "PLACEMENT", table)
        assert gpu_asp._placement("auto") == gpu_asp._placement(place), place


# ---------------------------------------------------------------- the host side of the passes
def test_the_pass_kernels():
    """Templates on their values' type (instantiated only by a module that
    names them: the step's module and its audit stay as they were)."""
    assert dev._pass_kernels() == [
        "asp_pad_psf<double>",
        "asp_scale_product<double>",
        "asp_scale_threshold<double>",
        "asp_scale_boxes<unsigned char>",
        "asp_widen<float>",
        "asp_row_extrema<double>",
        "asp_gather<double>",
        "asp_update_product<double>",
        "asp_scale_apply<float>",
        "asp_scale_apply<double>",
        "asp_spectrum_mul<double>",
        "asp_box_crop<double>",
        "asp_box_place<double>",
        "asp_residual_sub<float>",
        "asp_residual_sub<double>",
        "asp_objective_spectra<double>",
    ]


def test_the_pass_grids():
    """The grid of each pass (psf and scale_update: the padded one, setup()'s
    good_fft_size((3 n + 1) / 2); residual_phase: the scale-0 box's,
    good_fft_size(2 b - 1) a side, the plane's box by default; masks, noise
    and search: the image) and whether the engine supports it."""
    padded, image = (3072, 96), (2017, 64)
    r = dev._stage2_sizes(np.float64, 2017, 64)
    assert r["grids"] == {
        "psf": padded,
        "masks": image,
        "noise": image,
        "search": image,
        "scale_update": padded,
        "residual_phase": (4050, 128),  # good_fft_size(4033), good_fft_size(127)
        "padded_convolve": padded,
        "objective": padded,  # its largest grid, the padded branch's
    }
    on_image = {"masks": False, "noise": False, "search": False}
    good = dict.fromkeys(
        ("psf", "scale_update", "residual_phase", "padded_convolve", "objective"), True
    )
    assert r["supported"] == good | on_image
    for p in on_image:
        assert "column length 2017" in r["reasons"][p]
    r = dev._stage2_sizes(np.float32, 1536, 1023)
    assert r["supported"] == good | on_image
    assert r["grids"]["residual_phase"] == (3072, 2048)
    assert r["reasons"]["search"] == "row length 1023 has the factor 31 (above 11)"
    box = dev._stage2_sizes(np.float64, 2017, 64, box_rows=100, box_cols=30)
    assert box["grids"]["residual_phase"] == (200, 60)
    assert dev._stage2_sizes(np.float64, 100, 70)["buffers"] == {}


def test_the_stage2_sizes_refuse_unknown_passes():
    with pytest.raises(ValueError, match="^_stage2_sizes: no pass 'model_sum'"):
        dev._stage2_sizes(np.float64, 8, 8, ["model_sum"])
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
    stage2 = ("asp_pad_psf", "asp_scale_", "asp_widen", "asp_row_extrema", "asp_gather")
    stage2 += ("asp_update_product", "asp_box_", "asp_spectrum_mul", "asp_residual_sub")
    stage2 += ("asp_objective_spectra",)
    assert not [m for m in _entries(step) if any(s in m for s in stage2)]
    for expression in names:
        name, _, of = expression.partition("<")
        f32 = of == "float>"
        code = {"float>": "IfE", "double>": "IdE", "unsigned char>": "IhE"}[of]
        texts = [t for m, t in entries.items() if f"{name}{code}" in m]
        assert len(texts) == 1, (expression, list(entries))
        text = texts[0]
        allow = ("div.rn.f64",) if name == "asp_scale_threshold" else ()
        # the float32 kernels convert as the prelude does (cvt without .ftz), nothing else
        cvt = ptx_audit.PRELUDE_PROBE_CVT if f32 else ()
        assert ptx_audit.violations(text, allow=allow, cvt=cvt) == [], expression
        ops = {".".join(op) for op in ptx_audit.float_ops(text)}
        if name == "asp_scale_threshold":
            assert "div.rn.f64" in ops
        products = ("asp_scale_product", "asp_update_product", "asp_spectrum_mul")
        if name in (*products, "asp_objective_spectra"):
            assert {"mul.rn.f64", "add.rn.f64", "sub.rn.f64"} <= ops
        if name in (
            "asp_pad_psf",
            "asp_scale_boxes",
            "asp_gather",
            "asp_box_crop",
            "asp_box_place",
        ):
            assert not {op for op in ops if not op.startswith(("ld.", "st.", "mov."))}
        if name == "asp_widen":
            assert {op for op in ops if op.startswith("cvt")} == {"cvt.f64.f32"}
        if name == "asp_row_extrema":
            assert "mul.rn.f64" in ops
        if name == "asp_scale_apply":
            assert {"mul.rn.f64", "sub.rn.f64"} <= ops
            assert ("add.rn.f32" if f32 else "add.rn.f64") in ops
            if f32:
                assert {op for op in ops if op.startswith("cvt")} == set(cvt)
        if name == "asp_residual_sub":
            assert "sub.rn.f64" in ops and not {
                op for op in ops if op.startswith("mul")
            }
            if f32:
                assert {op for op in ops if op.startswith("cvt")} == set(cvt)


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


def test_t15_global_row_blocks_loop_over_several_lines(device, stage2, record):
    """L6b review r1 H4 (d): a table whose global row kernels hold 3 blocks at
    once, so that each block of the C++ executor's row launches loops over 16
    of the 48 lines (the row kernels' between-lines barrier): the forward with
    the zero-row flags and the inverse of every row give the header's bits."""
    ny, nx, blocks = 48, 6534, 3
    few = gpu_asp.Stage2(
        stage2.functions, dict.fromkeys(stage2.row_blocks, blocks), stage2.shared_bytes
    )
    sizes = _sizes(few, (ny, nx), ("masks",))
    k = gpu_asp.kernels(device, np.float64)
    made = gpu_asp.Table(device, [k], [sizes], stage2=few)
    try:
        x = image(np.random.default_rng(65), ny, nx)
        want = dev._pocketfft_rfft2_half(x)
        back = dev._pocketfft_irfft2_half(want, nx, ny)
        with made:
            r = dev._exec_check("rfft2_half", x, skip=zero_row_flags(x))
            b = dev._exec_check("irfft2_half", want, nx=nx, rows=(0, ny))
    finally:
        made.close()
    for info in (r, b):
        assert info["path"] == "launches" and info["row_layout"] == "global", info
        assert info["resident"] == blocks and info["row_blocks"] == blocks, info
        assert info["row_work_bytes"] == 16 * nx * blocks
    differing = differing_words(r["result"], want) + differing_words(b["result"], back)
    record("words", words(want).size + words(back).size)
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
    the host; the padded grid (3072 x 96) is 11-smooth, so psf runs, and so
    does the objective of the setup's fit (its cutout grids are 11-smooth)."""
    residual, psf = _plane_inputs(2017, 64, np.float64, 68)
    r = dev._pass_check("all", residual, psf, None, SCALES[3])
    device = r["device"]
    passes = dict(device["passes"])
    assert passes.pop("objective") > 0 and passes == {"psf": 1}
    assert device["psf_device"] and not device["masks_device"]
    _check_arms(r, record)


@pytest.mark.parametrize("short", ["psf_xfr", "scale_masks", "arena"])
def test_t16_a_buffer_too_small_keeps_its_pass_on_the_host(
    device, stage2, short, record
):
    """A stage-2 buffer one byte under the passes' need (a slot of the setup's
    passes, psf, masks and search): a pass that needs it stays on the host
    (never an error) and the bits are the same."""
    shape = (96, 160)
    setup = ("psf", "masks", "search")
    sizes = _sizes(stage2, shape, setup)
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
        assert ran == {"masks": 1, "search": 1}
    elif short == "scale_masks":  # the masks' bytes, which the search reads too
        assert ran == {"psf": 1}
    else:  # the arena is the largest pass's need: that one stays on the host
        need = {p: _sizes(stage2, shape, (p,))["arena"] for p in setup}
        assert ran == {p: 1 for p in setup if need[p] < sizes["arena"]}
        assert max(need.values()) == sizes["arena"] and len(ran) < len(setup)
    _check_arms(r, record)
    _check_search(r, record)


def test_t16_a_short_noise_idx_keeps_noise_on_the_host(device, stage2, record):
    """L6b review r1 R4: the noise samples' indices live in the slot's noise_idx
    buffer (kept per plane; D2 sizes it for the bound); a buffer of one index,
    short of the plane's samples, keeps the noise pass on the host with the
    same bits."""
    shape = (128, 128)
    sizes = _sizes(stage2, shape, ("noise",))
    # 4 scales of N samples (the stride is 1 below 400000 pixels), 8 bytes each
    assert sizes["noise_idx"] == 8 * 4 * shape[0] * shape[1]
    k = gpu_asp.kernels(device, np.float64)
    residual, psf = _plane_inputs(*shape, np.float64, 78)
    mask = np.ascontiguousarray(_disk_mask(shape[0]), np.float64)
    options = SCALES[5] | {"asp_scale_significance": True}
    for indices, ran in ((sizes["noise_idx"], {"noise": 1}), (8, {})):
        made = gpu_asp.Table(
            device, [k], [dict(sizes, noise_idx=indices)], stage2=stage2
        )
        try:
            with made:
                r = dev._pass_check("noise", residual, psf, mask, options)
        finally:
            made.close()
        assert r["device"]["passes"] == ran, (indices, r["device"]["passes"])
        assert r["device"]["index_uploads"] == len(ran)
    _check_noise(r, record)


# ---------------------------------------------------------------- T16 "noise" and "search"
def _check_search(r, record):
    """The device arm's search of the setup (every initial scale's extreme and
    its position) is the host arm's, bit for bit."""
    host, device = r["host"], r["device"]
    differing = total = 0
    for key in ("maxima", "pos_i", "pos_j"):
        assert host[key].shape == device[key].shape, key
        total += words(host[key]).size
        differing += differing_words(device[key], host[key])
    record("search.words", total)
    record("search.differing_words", differing)
    assert differing == 0


def _check_noise(r, record):
    """The device arm's noise samples (every scale's, before their medians) and
    noise values are the host arm's, bit for bit."""
    host, device = r["host"], r["device"]
    assert len(host["noise_samples"]) == len(device["noise_samples"]) > 0
    differing = total = 0
    for h, d in zip(host["noise_samples"], device["noise_samples"], strict=True):
        total += words(h).size
        differing += differing_words(d, h)
    total += words(host["noise"]).size
    differing += differing_words(device["noise"], host["noise"])
    record("noise.words", total)
    record("noise.differing_words", differing)
    assert differing == 0


#: name -> (ny, nx, mask builder (None: no mask)): the noise scenes
#: (estimateScaleNoise samples every max(1, N / 400000)-th pixel off the mask
#: and its scale's border: none without a mask), one with a stride of 2.
NOISE_SCENES = {
    "none_128": (128, 128, None),
    "disk_160": (160, 160, lambda: fast_suite._disk(160, 160, 80, 80, 64.0)),
    "two_boxes": (256, 256, lambda: fast_suite._two_boxes()[2]),
    "taper": (128, 128, lambda: fast_suite._taper()[2]),
    "edge_box_192": (192, 192, lambda: _edge_box(192)),
    "stride_2_1024": (
        1024,
        1024,
        lambda: fast_suite._disk(1024, 1024, 512, 400, 300.0),
    ),
}


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("scales", [3, 5])
@pytest.mark.parametrize("name", list(NOISE_SCENES))
def test_t16_the_noise_samples_are_the_hosts(attached, name, scales, dtype, record):
    """T16 noise: estimateScaleNoise's samples of the residual's convolutions
    with each scale s >= 1 (made on the device, gathered there in index order)
    and the noise values (the host's medians of them) are the host's; the
    other passes stay on the host."""
    ny, nx, build = NOISE_SCENES[name]
    residual, psf = _plane_inputs(ny, nx, dtype, 70)
    mask = None if build is None else np.ascontiguousarray(build(), dtype)
    options = SCALES[scales] | {"asp_scale_significance": True}
    r = dev._pass_check("noise", residual, psf, mask, options)
    host, device = r["host"], r["device"]
    assert device["passes"] == {"noise": 1} and host["passes"] == {}
    assert len(device["noise_samples"]) == scales
    sampled = sum(len(v) >= 100 for v in device["noise_samples"][1:])
    assert sampled == 0 if build is None else sampled >= 1
    _check_noise(r, record)
    _check_search(r, record)
    _check_arms(r, record)


@pytest.mark.parametrize(
    "passes", ["search", ["masks", "search"]], ids=["search", "masks_search"]
)
@pytest.mark.parametrize("scales", [3, 5])
@pytest.mark.parametrize("name", list(MASK_SCENES))
def test_t16_the_search_is_the_hosts(attached, name, scales, passes, record):
    """T16 search: the setup's search of every initial scale, the scales s >= 1
    on the device (each convolution's rows on its box, their extrema on its
    scale mask: the masks pass's bytes, or the host's uploaded), merged by the
    host, is the host's search, extreme and position, on the masks of T16
    masks."""
    ny, nx, build, options = MASK_SCENES[name]
    residual, psf = _plane_inputs(ny, nx, np.float64, 71)
    mask = None if build is None else np.ascontiguousarray(build(), np.float64)
    r = dev._pass_check(passes, residual, psf, mask, SCALES[scales] | options)
    device = r["device"]
    assert device["passes"].get("search") == 1, device["passes"]
    assert device["masks_device"] == ("masks" in passes)
    assert len(device["maxima"]) == scales
    _check_search(r, record)
    _check_arms(r, record)


#: The placements of R7's test (the search after the noise pass takes its residual spectrum; a scale update, on the
#: device or the host, makes the next search transform the new residual).
SPECTRUM_PLACES = {
    "noise_search": ["noise", "search"],
    "noise_search_update": ["noise", "search", "scale_update"],
    "all": "all",
}


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("place", list(SPECTRUM_PLACES))
def test_t16_the_search_takes_the_noise_spectrum_of_the_same_residual_only(
    attached, place, dtype, record
):
    """L6b review r1 R7: the setup's search takes the residual spectrum that its
    noise pass left in the arena (one reuse); after each scale update (the
    residual's device copy renewed, on the device or by an upload after the
    host's update) the search transforms the new residual: no stale spectrum
    is taken (one reuse in all), and every search, the residual and the model
    are the host's bit for bit."""
    ny = nx = 128
    residual, psf = _plane_inputs(ny, nx, dtype, 76)
    mask = np.ascontiguousarray(_disk_mask(ny), dtype)
    options = SCALES[5] | {"asp_scale_significance": True}
    components = [(64, 64, 4.0, 0.1), (60, 70, 2.0, 0.1), (70, 60, 8.0, -0.05)]
    r = dev._update_check(
        SPECTRUM_PLACES[place], residual, psf, mask, options, components
    )
    host, device = r["host"], r["device"]
    assert device["passes"]["search"] == len(components) + 1, device["passes"]
    assert device["passes"]["noise"] == 1 and device["spectra_reused"] == 1, device
    assert host["spectra_reused"] == 0
    differing = total = 0
    for key in ("maxima", "pos_i", "pos_j", "residual", "model"):
        total += words(host[key]).size
        differing += differing_words(device[key], host[key])
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
def test_t16_noise_and_search_on_soft_masks(attached, dtype, record):
    """Every setup pass on the device at once (psf, masks, noise, search) on
    the fast suite's soft mask, a float32 plane among them."""
    residual, psf = _plane_inputs(128, 128, dtype, 72)
    mask = fast_suite._soft_0995()[2].astype(dtype)
    options = SCALES[5] | {"asp_scale_significance": True}
    r = dev._pass_check("all", residual, psf, mask, options)
    assert r["device"]["passes"] == {"psf": 1, "masks": 1, "noise": 1, "search": 1}
    _check_noise(r, record)
    _check_search(r, record)
    _check_arms(r, record)


def _row_extrema(rows, mask, i0, i1, r0):
    """The serial row_extrema of each row (the fast's): over the columns [i0,
    i1], v = row[i] * m (m 1.0 or 0.0 from the mask's byte), the first strict
    largest and smallest v (of equal values, -0 == +0, the lowest column) with
    their columns, and v at i0."""
    out = []
    for r, row in enumerate(rows):
        m = np.where(mask[r0 + r, i0 : i1 + 1] != 0, 1.0, 0.0)
        v = row[i0 : i1 + 1] * m
        kx, kn = int(np.argmax(v)), int(np.argmin(v))
        out.append((v[kx], v[kn], v[0], i0 + kx, i0 + kn))
    return out


def test_t16_the_search_row_extrema_keep_the_first_of_equal_values(
    device, stage2, record
):
    """L6b review r1 H4 (a): the search's asp_row_extrema<double> (launched
    through CuPy) on rows with equal maxima and minima in one thread's columns
    (i and i + 256) and across threads, -0 before +0 and +0 before -0 at the
    extremes, a mask of zeros (v = row[i] * 0.0: signed zeros) and a constant
    row: per row the first strict extreme of each sign, its column and v at
    i0, bit for bit the serial scan's (Lemma L1; it kills L6b review r1's
    mutant M2, which keeps each thread's last equal extreme)."""
    cp = device.cp
    nx, i0, i1, r0 = 1100, 3, 1050, 2
    rng = np.random.default_rng(66)
    rows = rng.standard_normal((8, nx))
    rows[0, [10, 266, 522]] = 9.0  # one thread's columns (t = 7)
    rows[0, [20, 30, 276]] = -9.0  # threads 17 and 27, and 17 again
    rows[1] = -np.abs(rows[1])
    rows[1, 5], rows[1, 261] = -0.0, 0.0  # the largest, 0: -0 first (thread 2)
    rows[2] = np.abs(rows[2])
    rows[2, 7], rows[2, 263] = 0.0, -0.0  # the smallest, 0: +0 first (thread 4)
    rows[3] = 1.5  # every column equal
    rows[4, [100, 600, 356]] = 4.0  # 100 and 356: thread 97; 600: thread 85
    rows[5, [i0, i1]] = 7.0, -7.0  # at the ends of the columns
    mask = np.ones((r0 + len(rows), nx), np.uint8)
    mask[r0 + 6] = 0  # every v a signed zero
    mask[r0 + 7] = rng.integers(0, 2, nx)
    out = cp.zeros((len(rows), 6), cp.int64)  # RowExtremaOut: mx, mn, v0, mxI, mnI, pad
    f = stage2.functions["asp_row_extrema<double>"]
    with cp.cuda.Device(device.id):
        rows_d, mask_d = cp.asarray(rows), cp.asarray(mask)
        args = (
            rows_d,
            np.int32(nx),
            np.int32(i0),
            np.int32(i1),
            mask_d,
            np.int32(r0),
            out,
        )
        f((len(rows),), (256,), args)
        got = out.get()
    want = _row_extrema(rows, mask, i0, i1, r0)
    total = differing = 0
    for r, (mx, mn, v0, kx, kn) in enumerate(want):
        values = np.array([mx, mn, v0], np.float64).view(np.int64)
        total += 5
        differing += (
            int((got[r, :3] != values).sum())
            + int(got[r, 3] != kx)
            + int(got[r, 4] != kn)
        )
    record("words", total)
    record("differing_words", differing)
    assert differing == 0, (got, want)


# ---------------------------------------------------------------- T16 "scale_update"
def _disk_mask(n):
    return fast_suite._disk(n, n, n // 2, n // 2, 0.4 * n)


#: name -> (ny, nx, mask builder (None: no mask), components (posI, posJ,
#: scale, factor)): scale components at the centre, near and on the edges and
#: corners, of narrow and wide scales, both signs; 257 x 193 has a prime row
#: count (the image grid is off the engine: the search stays on the host while
#: the update, on the padded grid, runs).
UPDATE_CASES = {
    "none_96x160": (
        96,
        160,
        None,
        [(80, 48, 4.0, 0.3), (5, 90, 0.5, -0.2), (159, 0, 12.0, 0.05)],
    ),
    "disk_128": (
        128,
        128,
        lambda: _disk_mask(128),
        [(64, 64, 6.0, 0.1), (40, 70, 2.0, 0.4), (64, 64, 6.0, -0.05)],
    ),
    "edge_box_192": (
        192,
        192,
        lambda: _edge_box(192),
        [(150, 20, 8.0, 0.2), (191, 0, 1.0, 0.3), (100, 10, 30.0, -0.1)],
    ),
    "two_boxes_256": (
        256,
        256,
        lambda: fast_suite._two_boxes()[2],
        [(60, 60, 3.0, 0.2), (200, 190, 5.0, 0.15)],
    ),
    "prime_257x193": (257, 193, None, [(96, 128, 4.0, 0.25), (0, 256, 2.5, 0.1)]),
}
#: The placements of _update_check's device arm, and whether the device then
#: holds the residual at the end (a device search keeps it there; a host search
#: brings it back).
UPDATE_PLACES = {
    "scale_update": ("scale_update", False),
    "update_search": (["scale_update", "search"], True),
    "all": ("all", True),
}


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("place", list(UPDATE_PLACES))
@pytest.mark.parametrize("name", list(UPDATE_CASES))
def test_t16_the_scale_update_is_the_hosts(attached, name, place, dtype, record):
    """T16 scale update: per component, scaleUpdate on the device (the product
    with the padded PSF spectrum, the c2r of the image rows, the residual and
    model updates, then the measure of the box) gives the host's residual and
    model, the host's peakResidualMasked (peak and signed peak bit for bit; its
    sum of squares inside the device sum's radius), and the search after it is
    the host's; the exact bounding-box sum made from the device's rows (the lazy
    sum) is the host's serial sum, bit for bit."""
    ny, nx, build, components = UPDATE_CASES[name]
    passes, held = UPDATE_PLACES[place]
    residual, psf = _plane_inputs(ny, nx, dtype, 73)
    mask = None if build is None else np.ascontiguousarray(build(), dtype)
    r = dev._update_check(passes, residual, psf, mask, SCALES[5], components)
    host, device = r["host"], r["device"]
    k = len(components)
    assert device["passes"]["scale_update"] == k and host["passes"] == {}
    image_grid = gpu_asp.dev()._stage2_sizes(dtype, ny, nx)["supported"]["search"]
    searched = held and image_grid
    # the setup's search and one after each component
    assert device["passes"].get("search", 0) == (k + 1 if searched else 0), device
    assert device["device_at_end"] == searched and not host["device_at_end"]
    assert device["lazy_sums"] == (1 if searched else 0) and host["lazy_sums"] == 0
    differing = total = 0
    for key in ("peak", "peak_signed", "maxima", "pos_i", "pos_j", "residual", "model"):
        total += words(host[key]).size
        differing += differing_words(device[key], host[key])
    total += 1
    bbox = (np.float64(host["bbox_sum"]), np.float64(device["bbox_sum"]))
    differing += int(bbox[0].tobytes() != bbox[1].tobytes())
    lo, hi = device["sum"] - device["radius"], device["sum"] + device["radius"]
    assert np.all((lo <= host["sum"]) & (host["sum"] <= hi)), (host["sum"], lo, hi)
    assert np.all(host["radius"] == 0.0) and np.all(device["radius"] > 0.0)
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


def test_t16_scale_updates_keep_the_residual_and_model_on_the_device(attached):
    """Residency: consecutive device scale updates with a device search between
    them move the residual and the model up once each (b N), and the box mask
    at the first measure (R5: the PSF, 8 N, only at a first device step, which
    a scale update is not); nothing more but the 1-D inputs, the tables, the
    masks' bytes and the measures' 64 bytes go up, and only the search's row
    extrema, the measures, the lazy sum's rows and the arrays at the end come
    down."""
    ny = nx = 128
    residual, psf = _plane_inputs(ny, nx, np.float64, 74)
    components = [(64, 64, 4.0, 0.1), (60, 70, 2.0, 0.1), (70, 60, 8.0, -0.05)]
    one = dev._update_check(
        ["psf", "masks", "search", "scale_update"],
        residual,
        psf,
        None,
        SCALES[5],
        components[:1],
    )["device"]
    three = dev._update_check(
        ["psf", "masks", "search", "scale_update"],
        residual,
        psf,
        None,
        SCALES[5],
        components,
    )["device"]
    n = ny * nx
    # the residual, the model, the PSF and the arrays at the end move once per plane: two more components add
    # their own small inputs only (well under one plane's b N)
    assert three["upload_bytes"] - one["upload_bytes"] < 8 * n
    assert three["download_bytes"] - one["download_bytes"] < 8 * n
    assert one["upload_bytes"] >= 8 * n + 8 * n  # the residual, the model
    assert (one["residual_uploads"], one["psf_uploads"], one["mask_uploads"]) == (
        1,
        0,
        1,
    )
    assert (three["residual_uploads"], three["psf_uploads"], three["mask_uploads"]) == (
        1,
        0,
        1,
    )
    assert (
        one["download_bytes"] >= 8 * n + 8 * n
    )  # the residual and the model at the end


def test_t16_passes_on_the_residual_move_no_psf(attached, record):
    """L6b review r1 R5: the PSF (8 N) and the box mask go up at the first
    device step that reads them: noise and search on the device move neither
    (the residual once), a device scale update the box mask only (its
    measure), and a device step both."""
    residual, psf = _plane_inputs(128, 128, np.float64, 75)
    options = SCALES[5] | {"asp_scale_significance": True}
    r = dev._pass_check(["noise", "search"], residual, psf, None, options)
    device = r["device"]
    assert device["passes"] == {"noise": 1, "search": 1}, device["passes"]
    assert (
        device["residual_uploads"],
        device["psf_uploads"],
        device["mask_uploads"],
    ) == (1, 0, 0)
    _check_noise(r, record)
    _check_search(r, record)
    u = dev._update_check(
        "scale_update", residual, psf, None, SCALES[5], [(64, 64, 4.0, 0.1)]
    )
    device = u["device"]
    assert (
        device["residual_uploads"],
        device["psf_uploads"],
        device["mask_uploads"],
    ) == (1, 0, 1)
    n = 64
    plane = np.zeros((n, n))
    step = dev._device_step_check(
        plane,
        fast_suite._psf(n, n),
        np.ones((n, n)),
        (0, 0, n - 1, n - 1),
        [[32, 32]],
        [0.1],
    )
    assert step["steps"] == 1 and (step["psf_uploads"], step["mask_uploads"]) == (1, 1)


# ---------------------------------------------------------------- T16 "residual_phase"
#: The fast suite's scenes whose residual-shaped phase fits components (the
#: residual components on, as production has them).
PHASE_SCENES = ("two_boxes", "taper", "holes", "soft_0995", "no_mask_wide", "tight")


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("place", ["residual_phase", "all"])
@pytest.mark.parametrize("name", PHASE_SCENES)
def test_t16_the_residual_phase_is_the_hosts(attached, name, place, dtype, record):
    """T16 residual phase: residualComponentPhase with its box convolutions on
    the device (the box grid's transforms, the product with the cutout
    spectrum, the rows and columns of the box; the components with their tanh,
    the misfits, the Jacobian's scaling and every sum on the host) gives the
    host's status and counts, every residual fit (peak, fraction, epsilon,
    misfit per component) and the residual and model after the phase's
    write-back, bit for bit."""
    inputs = fast_suite._scene(name)
    if dtype is np.float32:
        inputs = fast_suite._float32(inputs)
    mask = inputs["mask"] if inputs["mask"].size else None
    options = {
        "threshold_per_cycle": float(inputs["threshold_per_cycle"]),
        "max_iter_per_cycle_updated": int(inputs["max_iter_per_cycle_updated"]),
        "asp_scale_significance": True,
        "asp_residual_component_positive_only": True,
    }
    r = dev._phase_check(place, inputs["residual"], inputs["psf"], mask, options)
    host, device = r["host"], r["device"]
    for key in ("status", "iterations", "components", "evaluations"):
        assert host[key] == device[key], key
    assert host["evaluations"] > 0 and host["passes"] == {}
    # one box convolution per misfit evaluation at least (and the final component's)
    assert device["passes"]["residual_phase"] >= host["evaluations"], device["passes"]
    differing = total = 0
    for key in ("fits", "residual", "model"):
        total += words(host[key]).size
        differing += differing_words(device[key], host[key])
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


def test_t16_pass_seconds_leave_out_their_nested_transfers(attached):
    """L6b review r1 R2: a device pass's seconds (pass_s) leave out the
    uploads, measures and downloads inside it, which upload_s, step_s and
    download_s count (pass_nested_s says how many): the trace's device_s, their
    sum, counts each second once. A device scale update makes the residual
    resident (an upload) and measures the box inside its window."""
    residual, psf = _plane_inputs(128, 128, np.float64, 77)
    components = [(64, 64, 4.0, 0.1), (60, 70, 2.0, 0.1), (70, 60, 8.0, -0.05)]
    for passes in ("scale_update", ["scale_update", "search"]):
        r = dev._update_check(passes, residual, psf, None, SCALES[5], components)
        d = r["device"]
        nested, timed = (
            d["pass_nested_s"],
            d["upload_s"] + d["step_s"] + d["download_s"],
        )
        assert d["pass_s"] > 0.0 and 0.0 < nested <= timed * (1 + 1e-9), d
        h = r["host"]
        assert h["pass_s"] == h["pass_nested_s"] == 0.0


# ---------------------------------------------------------------- T16 "padded_convolve"
def _phase_inputs(name, dtype):
    inputs = fast_suite._scene(name)
    if dtype is np.float32:
        inputs = fast_suite._float32(inputs)
    mask = inputs["mask"] if inputs["mask"].size else None
    options = {
        "threshold_per_cycle": float(inputs["threshold_per_cycle"]),
        "max_iter_per_cycle_updated": int(inputs["max_iter_per_cycle_updated"]),
        "asp_scale_significance": True,
        "asp_residual_component_positive_only": True,
    }
    return inputs["residual"], inputs["psf"], mask, options


WRITE_BACK_PLACES = {
    "padded_convolve": "padded_convolve",
    "phase_write_back": ["residual_phase", "padded_convolve"],
    "all": "all",
}


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("place", list(WRITE_BACK_PLACES))
@pytest.mark.parametrize("name", PHASE_SCENES)
def test_t16_the_write_back_is_the_hosts(attached, name, place, dtype, record):
    """T16 padded convolve: the residual phase's write-back on the device (its
    components' sum on the padded grid times the padded PSF spectrum, the c2r
    of the image rows, the residual update), then the device's measure: the
    residual and the model, the phase's fits, the peak and signed peak after it
    are the host's bit for bit, the host's sum of squares lies in the device
    sum's radius, and the exact bounding-box sum made from the device's rows is
    the host's."""
    residual, psf, mask, options = _phase_inputs(name, dtype)
    r = dev._phase_check(WRITE_BACK_PLACES[place], residual, psf, mask, options)
    host, device = r["host"], r["device"]
    for key in ("status", "iterations", "components", "evaluations"):
        assert host[key] == device[key], key
    wrote = host["components"] > 0
    assert device["passes"].get("padded_convolve", 0) == int(wrote), device["passes"]
    assert device["device_at_end"] == wrote and not host["device_at_end"]
    if wrote:
        lo, hi = device["sum"] - device["radius"], device["sum"] + device["radius"]
        assert lo <= host["sum"] <= hi and host["radius"] == 0.0
    differing = total = 0
    for key in ("fits", "residual", "model"):
        total += words(host[key]).size
        differing += differing_words(device[key], host[key])
    for key in ("peak", "peak_signed", "bbox_sum"):
        total += 1
        differing += int(
            np.float64(host[key]).tobytes() != np.float64(device[key]).tobytes()
        )
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


@pytest.mark.parametrize(
    "place", [["noise", "padded_convolve"], "all"], ids=["noise_write_back", "all"]
)
@pytest.mark.parametrize("name", ["two_boxes", "taper"])
def test_t16_the_write_back_keeps_the_residual_the_device_holds(
    attached, name, place, record
):
    """L6b review r1 R1: the residual goes up once (the setup's noise pass),
    not again at the residual phase's write-back, whose device copy is still
    the residual's (the phase writes only its own box state before it); the
    residual and the model after it are the host's."""
    residual, psf, mask, options = _phase_inputs(name, np.float64)
    r = dev._phase_check(place, residual, psf, mask, options)
    host, device = r["host"], r["device"]
    assert host["components"] > 0 and device["passes"]["padded_convolve"] == 1
    assert device["residual_uploads"] == 1 and host["residual_uploads"] == 0, device
    differing = total = 0
    for key in ("residual", "model"):
        total += words(host[key]).size
        differing += differing_words(device[key], host[key])
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


# ---------------------------------------------------------------- T16 "objective"
def _objective_points(n):
    """(amp, scale) points: narrow to wide cutout grids, both signs, a repeated
    grid (the device's cutout cache), and a scale whose box covers the plane
    (the padded branch)."""
    return [
        (1.0, 0.5),
        (0.3, 2.0),
        (-0.7, 4.0),
        (2.0, 6.0),
        (1.5, 2.0),
        (0.5, 0.4 * n),
        (-1.0, 0.45 * n),
    ]


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("place", ["objective", "all"])
@pytest.mark.parametrize("name", ["two_boxes", "taper", "holes", "no_mask_wide"])
def test_t16_the_objective_is_the_hosts(attached, name, place, dtype, record):
    """T16 objective: the setup search's objective at cutout and padded grids,
    its transforms on the device (the products with the grid's PSF spectrum:
    the host's cutout spectra in the device's cache, the padded one the psf
    pass's or the host's; the c2r of the rows and columns the sum reads), the
    sums on the host: every value and gradient is the host's bit for bit."""
    residual, psf, mask, options = _phase_inputs(name, dtype)
    points = _objective_points(min(residual.shape))
    r = dev._objective_check(place, residual, psf, mask, options, points)
    host, device = r["host"], r["device"]
    assert host["position"] == device["position"]
    assert np.array_equal(host["padded"], device["padded"])
    assert 0 < int(host["padded"].sum()) < len(points)  # both branches
    # the points, after the setup fit's own evaluations (on the device too)
    assert device["passes"]["objective"] >= len(points) and host["passes"] == {}
    differing = total = 0
    for key in ("value", "grad0", "grad1"):
        total += words(host[key]).size
        differing += differing_words(device[key], host[key])
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


def _objective_words(r):
    """(words, differing words) of the device arm's values and gradients against
    the host arm's, at the same position."""
    host, device = r["host"], r["device"]
    assert host["position"] == device["position"]
    differing = total = 0
    for key in ("value", "grad0", "grad1"):
        total += words(host[key]).size
        differing += differing_words(device[key], host[key])
    return total, differing


def _record_words(record, counts):
    total, differing = (sum(c) for c in zip(*counts, strict=True))
    record("words", total)
    record("differing_words", differing)
    assert differing == 0


def test_t16_the_objective_on_the_device_makes_no_host_padded_spectrum(
    attached, record
):
    """L6b review r1 R3: with psf and objective on the device, the padded
    branch's evaluations read the psf pass's spectrum on the device and the
    host makes no psfXfrPad_ (decided before the host's PSF spectrum is taken);
    with the objective on the host, its padded branch needs the host's copy."""
    residual, psf, mask, options = _phase_inputs("two_boxes", np.float64)
    points = _objective_points(min(residual.shape))
    r = dev._objective_check(["psf", "objective"], residual, psf, mask, options, points)
    assert r["device"]["padded"].sum() > 0 and r["device"]["passes"][
        "objective"
    ] >= len(points)
    assert not r["device"]["psf_host_copy"], r["device"]
    counts = [_objective_words(r)]
    r = dev._objective_check("psf", residual, psf, mask, options, points)
    assert r["device"]["psf_host_copy"] and "objective" not in r["device"]["passes"]
    _record_words(record, [*counts, _objective_words(r)])


# ---------------------------------------------------------------- _set_device
def test_set_device_refuses_bad_stage2_entries(table):
    """An unknown pass, a negative threshold and a negative block count are
    refused (ValueError naming them); a missing stage-2 key is not."""
    good = table.table
    bad = [
        (
            dict(good, placement={"model_sum": 0}),
            "_set_device: no pass 'model_sum' "
            "(passes: psf, masks, noise, search, scale_update, residual_phase, "
            "padded_convolve, objective)",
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


def _cutout_bytes(ny, nx, position, scale):
    """The cutout spectrum's bytes of FastObjective's grid at a scale (16 (lx/2 +
    1) ly; lx = good_fft_size(2 bx - 1) from the box of +-5 scale / 2 around the
    position, clamped to the plane, compiled_int truncating)."""
    cx, cy = position
    s5 = 5.0 * abs(scale) / 2.0
    bx = min(nx - 1, int(cx + s5)) - max(0, int(cx - s5)) + 1
    by = min(ny - 1, int(cy + s5)) - max(0, int(cy - s5)) + 1
    ly, lx = dev._stage2_sizes(np.float64, ny, nx, box_rows=by, box_cols=bx)["grids"][
        "residual_phase"
    ]
    return 16 * (lx // 2 + 1) * ly


def test_t16_the_objective_cutout_cache_starts_again_when_full(
    device, stage2, attached, record
):
    """L6b review r1 H4 (c): a slot whose cutouts buffer holds the largest of
    three cutout grids only, points cycling through them (any two of them do
    not fit together): every new grid starts the cache again from the
    buffer's head (more uploads than with the module table's cache, which
    holds them all), and every value and gradient is the host's."""
    residual, psf, mask, options = _phase_inputs("two_boxes", np.float64)
    ny, nx = residual.shape
    points = [(1.0, 4.0), (0.5, 5.0), (0.8, 6.0)] * 2
    big = dev._objective_check("objective", residual, psf, mask, options, points)
    grids = [_cutout_bytes(ny, nx, big["host"]["position"], s) for _, s in points[:3]]
    aligned = [-(-g // 256) * 256 for g in grids]
    assert len(set(grids)) == 3, grids
    assert all(
        a + b > max(grids) for i, a in enumerate(aligned) for b in aligned[i + 1 :]
    ), grids
    sizes = dict(_sizes(stage2), cutouts=max(grids))
    k = gpu_asp.kernels(device, np.float64)
    made = gpu_asp.Table(device, [k], [sizes], stage2=stage2)
    try:
        with made:
            small = dev._objective_check(
                "objective", residual, psf, mask, options, points
            )
    finally:
        made.close()
    assert not small["device"]["padded"].any()
    assert small["device"]["upload_bytes"] > big["device"]["upload_bytes"], (small, big)
    _record_words(record, [_objective_words(big), _objective_words(small)])
