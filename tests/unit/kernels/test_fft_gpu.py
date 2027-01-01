"""Tests of the GPU uv <-> lm transforms (``kernels="fft=gpu"``).

The implementation is called directly (``astroviper._kernels.impl``), so these
tests run in any session; those that need the GPU skip without CuPy or a CUDA
device. Planes of up to 127 x 131 pixels (4800 x 4800 on the DATA side). The
oracle is the shifted transform, fftshift(F(ifftshift(x))), evaluated in long
double: the shifts, then a direct DFT along each axis (twiddles of the reduced angles, the inverse
divided by the pixel count), skipped where long double is double.

* Accuracy: random, smooth and point-source planes of even, odd and mixed
  sizes (primes included), complex64 and complex128, 2-D and stacked, through
  both entries: the GPU's result and the reference's (both backends) are
  within the bound of the module docstring, ``ACCURACY * eps * log2(N) *
  ||y||_2`` per plane, in norm and element by element. The GPU's bits do not
  change from call to call, nor with a plane's place in a stack.
* Contract: the result's dtype, shape and C order, real inputs and
  ``complex_dtype``; without ``overwrite_input`` the input is kept, with it the
  result is in the input's buffer; the thread count and the backend change no
  bit; inputs at every offset below their alignment (Dask's frames) run on the
  GPU with the aligned call's bits, and the bytes around them are untouched.
* Paths: the calls the GPU entries do not take run the reference (its results,
  exceptions and input changes; ``declined``); planes below the floor or with
  an axis of one pixel, and calls that do not fit in their
  ``gpu_memory_limit`` (their buffers and the work area of their cuFFT plan,
  sized before the plan is made and counted once), run the reference
  (``routed``); the trace names each
  call's path and a GPU call's times; the options are validated; the FFT
  module's own callers run the GPU entries when their ``kernels`` selects
  them, and feather.py holds the module's own functions.
* Failures: without a device the first GPU call raises RuntimeError and the
  routed calls still run; a CUDA error raises RuntimeError, and an input given
  with ``overwrite_input`` holds the planes before the failing one; a cuFFT
  plan that cannot be allocated runs the reference; without cuFFT ``--check``,
  the prewarm and the first plan raise RuntimeError; the prewarm compiles the
  kernels and loads cuFFT.
* The test plugin's rebinding: the reference is the module's own function
  even when a test replaced the module's attribute before the first call.
* The generated code: no fused or flushed operation in the PTX.
* subtract_convolution against direct sums, with a part of the convolution
  beside the image; the calls that the reference runs, bit for bit, also when
  the device has no memory for a plan; the response of a residual with it.
"""

import collections
import importlib.resources
import importlib.util
import json
import logging
import math
import re
import socket
import sys

import numpy as np
import pytest

from astroviper._kernels import impl, resolve
from astroviper._kernels.__main__ import main as check_main
from astroviper._kernels.gpu import _layers, _runtime, fft, prewarm
from astroviper.processing_functions.imaging.model_update import subtract_response
from tests.unit.kernels.conftest import SELF_HOOKED
from tests.unit.kernels.oracles import AVAILABLE, TWO_PI

ENTRIES = ("ifft_uv_to_lm", "fft_lm_to_uv")
#: The GPU entries with a pixel floor of 0: every plane they can hold runs on
#: the GPU.
GPU = {entry: impl("fft", entry, "gpu", gpu_min_size=0) for entry in ENTRIES}
REFERENCE = {entry: impl("fft", entry, "ref") for entry in ENTRIES}
LONG = np.clongdouble
needs_oracle = pytest.mark.skipif(not AVAILABLE, reason="long double is double")


@pytest.fixture(scope="module")
def device():
    try:
        return _runtime.require_device()
    except RuntimeError as e:
        pytest.skip(f"no GPU: {e}")


@pytest.fixture
def gpu(device, monkeypatch):
    """The list of the entries of the calls that the GPU ran (``GPU``'s
    entries put every plane on it)."""
    runs, run = [], fft._run

    def counted(call, stats=None, limit=None):
        runs.append(call.entry)
        return run(call, stats, limit)

    monkeypatch.setattr(fft, "_run", counted)
    return runs


@pytest.fixture
def paths(monkeypatch):
    """The paths the GPU entries report, as (path, fields) in call order."""
    reported = []
    monkeypatch.setattr(
        fft, "report_path", lambda kernel, path, **f: reported.append((path, f))
    )
    return reported


# ---------------------------------------------------------------- the oracle
def _dft(n, sign):
    """exp(sign 2 pi i j k / n) in long double, from the angles of j k mod n."""
    jk = np.outer(np.arange(n), np.arange(n)) % n
    angle = sign * TWO_PI * jk.astype(np.longdouble) / n
    return np.cos(angle) + 1j * np.sin(angle)


def _oracle(values, inverse):
    """The shifted transform of the planes of ``values`` (the last two axes),
    fftshift(F(ifftshift(x))), in long double: the DFT along each axis
    (divided by the pixel count for the inverse) between ifftshift and
    fftshift, whatever the parities (the reference folds the shifts of even
    planes into checkerboard sign flips)."""
    x = np.fft.ifftshift(np.asarray(values).astype(LONG), axes=(-2, -1))
    n0, n1 = x.shape[-2:]
    sign = 1 if inverse else -1
    y = _dft(n0, sign) @ x @ _dft(n1, sign)  # the DFT matrices are symmetric
    if inverse:
        y /= n0 * n1
    return np.fft.fftshift(y, axes=(-2, -1))


def _ratios(result, y):
    """Per plane, the error of ``result`` from the oracle's ``y`` in norm and
    the largest error of an element, in units of the bound ACCURACY eps
    log2(N) ||y||_2 (within it: <= 1)."""
    eps = np.finfo(result.dtype).eps
    n0, n1 = y.shape[-2:]
    errors = np.abs(result.astype(LONG) - y).reshape(-1, n0 * n1)
    norms = np.sqrt((np.abs(y) ** 2).reshape(-1, n0 * n1).sum(axis=1))
    bound = fft.ACCURACY * eps * math.log2(n0 * n1) * norms
    return (
        np.sqrt((errors**2).sum(axis=1)) / bound,
        errors.max(axis=1) / bound,
    )


def _plane(shape, dtype, kind, seed=0):
    """A plane (or stack) of ``kind``: random, smooth (a Gaussian off the
    centre) or point (one pixel off the centre), complex or real."""
    rng = np.random.default_rng(seed)
    if kind == "random":
        x = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    else:
        i = np.arange(shape[-2])[:, None] - (shape[-2] // 2 + 1)
        j = np.arange(shape[-1])[None, :] - (shape[-1] // 2 - 1)
        if kind == "smooth":
            x = np.exp(-(i**2 + j**2) / 8.0) * np.exp(0.3j * (i - j))
        else:
            x = np.where((i == 0) & (j == 0), 2.5 - 1.0j, 0)
        x = np.broadcast_to(x, shape) * (1 + rng.random(shape[:-2] + (1, 1)))
    if np.dtype(dtype).kind == "f":
        x = x.real
    return np.ascontiguousarray(x, dtype=dtype)


# ---------------------------------------------------------------- accuracy
SHAPES = [  # both axes even: n0/2 + n1/2 even (8 x 8, 6 x 10) and odd (10 x 12, 6 x 8)
    (8, 8),
    (6, 10),
    (10, 12),
    (6, 8),
    (2, 90, 120),
    (64, 64),
    (9, 15),
    (8, 7),
    (13, 8),
    (127, 131),
    (2, 3, 16, 12),
    (3, 33, 31),
]


@needs_oracle
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("kind", ["random", "smooth", "point"])
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_the_gpu_and_the_reference_are_within_the_fft_bound(
    gpu, entry, dtype, kind, shape
):
    x = _plane(shape, dtype, kind, seed=sum(shape))
    kwargs = {"complex_dtype": dtype} if entry == "fft_lm_to_uv" else {}
    inverse = entry == "ifft_uv_to_lm"
    result = GPU[entry](x.copy(), **kwargs)
    assert gpu == [entry]
    y = _oracle(x, inverse)
    for norm, element in [_ratios(result, y)] + [
        _ratios(REFERENCE[entry](x.copy(), fft_backend=b, **kwargs), y)
        for b in ("pyfftw", "scipy")
    ]:
        assert norm.max() <= 1.0 and element.max() <= 1.0, (norm, element)
    again = GPU[entry](x.copy(), **kwargs)
    assert again.tobytes() == result.tobytes()


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape", [(8, 10), (2, 90, 120)], ids=str)
def test_an_image_that_is_not_centred(gpu, entry, dtype, shape):
    """With ``centred_image=False`` there are no shifts and no signs; the rows and the
    columns that count change nothing. Both the GPU and the reference are within the
    bound of the exact transform."""
    x = _plane(shape, dtype, "random", seed=sum(shape))
    kwargs = {"complex_dtype": dtype} if entry == "fft_lm_to_uv" else {}
    kwargs["centred_image"] = False
    result = GPU[entry](x.copy(), **kwargs)
    reference = REFERENCE[entry](x.copy(), fft_backend="scipy", **kwargs)
    assert result.dtype == reference.dtype and result.shape == reference.shape
    norm, element = _ratios(result, reference.astype(LONG))
    assert norm.max() <= 2.0 and element.max() <= 2.0, (norm, element)
    lines = {"image_rows": [slice(0, 3)], "uv_columns": slice(2, 7)}
    assert GPU[entry](x.copy(), **kwargs, **lines).tobytes() == result.tobytes()
    assert gpu == [entry] * 2


@needs_oracle
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_real_images_and_complex_dtypes(gpu, dtype):
    """``fft_lm_to_uv`` of a real image at either ``complex_dtype`` (cast as
    NumPy casts it), and ``ifft_uv_to_lm`` of a real grid (the complex type of
    its precision), as the reference types them."""
    x = _plane((24, 18), dtype, "random", seed=3)
    for complex_dtype in (np.complex64, np.complex128):
        result = GPU["fft_lm_to_uv"](x, complex_dtype=complex_dtype)
        reference = REFERENCE["fft_lm_to_uv"](x, complex_dtype=complex_dtype)
        assert result.dtype == reference.dtype == complex_dtype
        y = _oracle(x.astype(complex_dtype), False)
        assert max(r.max() for r in _ratios(result, y)) <= 1.0
    result = GPU["ifft_uv_to_lm"](x)
    assert result.dtype == REFERENCE["ifft_uv_to_lm"](x).dtype
    y = _oracle(x.astype(result.dtype), True)
    assert max(r.max() for r in _ratios(result, y)) <= 1.0
    assert len(gpu) == 3


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("shape", [(65538, 2), (65537, 3)], ids=str)
def test_planes_of_more_rows_than_a_launch_has_blocks(gpu, entry, dtype, shape):
    """The shift kernels loop over the rows beyond the 65535 blocks of a
    launch's y axis (the checkerboard for (65538, 2), the rolls for (65537,
    3), a prime). Too large for the oracle: the result is the reference's,
    within twice the FFT bound relative to the reference's norm (each is
    within the bound of the exact transform)."""
    x = _plane(shape, dtype, "random", seed=sum(shape))
    kwargs = {"complex_dtype": dtype} if entry == "fft_lm_to_uv" else {}
    result = GPU[entry](x.copy(), **kwargs)
    assert gpu == [entry]
    reference = REFERENCE[entry](x.copy(), fft_backend="scipy", **kwargs)
    assert result.dtype == reference.dtype and result.shape == reference.shape
    norm, element = _ratios(result, reference.astype(LONG))
    assert norm.max() <= 2.0 and element.max() <= 2.0, (norm, element)


@pytest.mark.parametrize("complex_dtype", [np.complex64, "complex64", "complex128"])
@pytest.mark.parametrize("overwrite", [False, True])
def test_complex_dtype_casts_a_complex_image(gpu, complex_dtype, overwrite):
    """``fft_lm_to_uv`` casts a complex128 image to ``complex_dtype``, given as
    a type or a string, as the reference does: complex64 (a lossy cast) keeps
    the input, with ``overwrite_input`` too; complex128 with it takes the
    input's buffer."""
    x = _plane((24, 18), np.complex128, "random", seed=15)
    dtype = np.dtype(complex_dtype)
    kwargs = {"complex_dtype": complex_dtype, "overwrite_input": overwrite}
    reference = REFERENCE["fft_lm_to_uv"](x.copy(), **kwargs)
    image = x.copy()
    result = GPU["fft_lm_to_uv"](image, **kwargs)
    assert result.dtype == reference.dtype == dtype and result.flags.c_contiguous
    if overwrite and dtype == x.dtype:
        assert result is image
    else:
        assert image.tobytes() == x.tobytes() and not np.shares_memory(result, image)
    if AVAILABLE:
        y = _oracle(x.astype(dtype), False)  # the cast first, as NumPy casts
        assert max(r.max() for r in _ratios(result, y)) <= 1.0
    same = GPU["fft_lm_to_uv"](x.copy(), complex_dtype=dtype.type)
    assert same.tobytes() == result.tobytes()
    assert len(gpu) == 2


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_planes_bits_do_not_depend_on_its_stack(gpu, entry):
    stack = _plane((2, 3, 20, 14), np.complex128, "random", seed=4)
    together = GPU[entry](stack)
    for index in np.ndindex(stack.shape[:-2]):
        alone = GPU[entry](stack[index].copy())
        assert alone.tobytes() == together[index].tobytes()


# ---------------------------------------------------------------- contract
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("shape", [(12, 10), (2, 11, 9)], ids=str)
def test_the_result_is_typed_and_laid_out_as_the_references(gpu, entry, shape):
    for dtype in (np.complex64, np.complex128, np.float32, np.float64):
        x = _plane(shape, dtype, "random", seed=5)
        original = x.copy()
        result = GPU[entry](x)
        reference = REFERENCE[entry](x.copy())
        assert (result.dtype, result.shape) == (reference.dtype, reference.shape)
        assert result.flags.c_contiguous and result.flags.writeable
        assert x.tobytes() == original.tobytes()  # without overwrite_input
        assert not np.shares_memory(result, x)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    "shape", [(12, 10), (11, 9), (3, 11, 9), (2, 2, 7, 12)], ids=str
)
def test_overwrite_input_puts_the_result_in_the_inputs_buffer(gpu, entry, shape):
    x = _plane(shape, np.complex128, "random", seed=6)
    expected = GPU[entry](x.copy())
    result = GPU[entry](x, overwrite_input=True)
    assert result is x and result.tobytes() == expected.tobytes()
    # an input of another dtype is converted, and kept
    image = _plane(shape, np.float64, "random", seed=7)
    original = image.copy()
    result = GPU[entry](image, overwrite_input=True)
    assert result.dtype == np.complex128 and image.tobytes() == original.tobytes()


#: The complex dtype of each input dtype's precision.
_PRECISION = {
    np.dtype(np.float32): np.complex64,
    np.dtype(np.float64): np.complex128,
    np.dtype(np.complex64): np.complex64,
    np.dtype(np.complex128): np.complex128,
}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128, np.float32, np.float64])
@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("shape", [(18, 24), (2, 17, 23)], ids=str)
def test_unaligned_inputs_run_on_the_gpu(
    gpu, paths, unaligned_array, entry, dtype, overwrite, shape
):
    """Inputs at every offset below their dtype's alignment, as Dask hands a
    worker its frames: the GPU runs them (path ``gpu``) with the bits of the
    aligned call, which are within the FFT bound of the reference's (and of
    the oracle); with ``overwrite_input`` and an input of the result's dtype
    the result is in the input's buffer, otherwise the input is kept; the
    bytes around the input (0xA5) are untouched. Even planes (the
    checkerboard) and odd ones (the rolls)."""
    x = _plane(shape, dtype, "random", seed=sum(shape) + 19)
    complex_dtype = _PRECISION[x.dtype]
    kwargs = {"overwrite_input": overwrite}
    if entry == "fft_lm_to_uv":
        kwargs["complex_dtype"] = complex_dtype
    aligned = GPU[entry](x.copy(), **kwargs)
    assert aligned.dtype == complex_dtype and paths[-1][0] == "gpu"
    reference = REFERENCE[entry](x.copy(), **kwargs)
    norm, element = _ratios(aligned, reference.astype(LONG))
    assert norm.max() <= 2.0 and element.max() <= 2.0, (norm, element)
    if AVAILABLE:
        y = _oracle(x.astype(complex_dtype), entry == "ifft_uv_to_lm")
        assert max(r.max() for r in _ratios(aligned, y)) <= 1.0
    in_place = overwrite and x.dtype == complex_dtype
    for offset in range(1, x.dtype.alignment):
        unaligned = unaligned_array(x, offset)
        assert not unaligned.flags.aligned
        runs = len(gpu)
        result = GPU[entry](unaligned, **kwargs)
        assert len(gpu) == runs + 1 and paths[-1][0] == "gpu", offset
        assert result.dtype == complex_dtype and result.tobytes() == aligned.tobytes()
        assert np.shares_memory(result, unaligned) == in_place, offset
        if not in_place:
            assert unaligned.tobytes() == x.tobytes(), offset
        backing = unaligned.base
        assert backing[:offset] == bytearray([0xA5]) * offset, offset
        assert backing[-1] == 0xA5, offset


@pytest.mark.parametrize("entry", ENTRIES)
def test_threads_and_backends_change_no_bit(gpu, entry):
    x = _plane((3, 16, 20), np.complex64, "random", seed=8)
    results = {
        GPU[entry](x, (-2, -1), threads, backend).tobytes()
        for threads in (1, 7)
        for backend in ("pyfftw", "scipy")
    }
    results.add(
        GPU[entry](x, fft_plane_dims=[1, 2], processing_function_threads=2).tobytes()
    )
    assert len(results) == 1 and len(gpu) == 5


# ---------------------------------------------------------------- paths
def _bytes(array):
    """The bytes of an array's values: of a long double, the 80 bits of the
    x87 format, not the padding that no operation defines."""
    array = np.ascontiguousarray(array)
    if array.dtype.kind in "fc" and np.finfo(array.dtype).nmant == 63:
        size = np.dtype(np.longdouble).itemsize
        return array.view(np.uint8).reshape(-1, size)[:, :10].tobytes()
    return array.tobytes()


def _outcome(function, make):
    """The result of ``function(*args, **kwargs)`` for ``(args, kwargs) =
    make()`` as bytes, dtype, shape and C order, or its exception, and the
    bytes of the array arguments after the call."""
    args, kwargs = make()
    try:
        result = function(*args, **kwargs)
        out = (_bytes(result), result.dtype, result.shape, result.flags.c_contiguous)
    except Exception as e:
        out = (type(e), str(e))
    arrays = [a for a in (*args, *kwargs.values()) if isinstance(a, np.ndarray)]
    return out, [_bytes(a) for a in arrays]


def _args(*args, plane=None, **kwargs):
    def make():
        x = (
            _plane((12, 10), np.complex128, "random", seed=9)
            if plane is None
            else plane()
        )
        return (x, *args), kwargs

    return make


def _readonly():
    x = _plane((12, 10), np.complex128, "random", seed=10)
    x.flags.writeable = False
    return x


#: Whether ``np.clongdouble`` is a dtype of its own (x86 Linux: the 80-bit long
#: double). Where long double is double (macOS arm64) it is complex128, which
#: the GPU takes, so the "clongdouble" calls below are not declined there.
WIDE_CLONGDOUBLE = np.dtype(np.clongdouble) != np.dtype(np.complex128)

#: Calls the GPU entries decline: the reference runs them as given.
DECLINED = {
    "fortran order": _args(
        plane=lambda: np.asfortranarray(_plane((12, 10), np.complex128, "random"))
    ),
    "strided": _args(plane=lambda: _plane((12, 20), np.complex128, "random")[:, ::2]),
    "float16": _args(plane=lambda: _plane((12, 10), np.float16, "random")),
    "int64": _args(plane=lambda: np.arange(120).reshape(12, 10)),
    "clongdouble": _args(plane=lambda: _plane((12, 10), np.clongdouble, "random")),
    "big endian": _args(plane=lambda: _plane((12, 10), ">c16", "random")),
    "list": _args(plane=lambda: _plane((4, 6), np.complex128, "random").tolist()),
    "matrix": _args(
        plane=lambda: np.asmatrix(_plane((12, 10), np.complex128, "random"))
    ),
    "one axis": _args(plane=lambda: _plane((2, 10), np.complex128, "random")[0]),
    "empty": _args(plane=lambda: np.zeros((0, 10), np.complex128)),
    "axes reversed": _args((1, 0)),
    "axes repeated": _args((0, 0)),
    "one transform axis": _args((-1,)),
    "axes out of range": _args((1, 2)),
    "first two of three axes": _args(
        (0, 1), plane=lambda: _plane((12, 10, 3), np.complex128, "random")
    ),
    "a bool axis": _args((False, True)),
    "zero threads": _args(processing_function_threads=0),
    "all threads": _args(processing_function_threads=-1),
    "threads None": _args(processing_function_threads=None),
    "float threads": _args(processing_function_threads=2.0),
    "bool threads": _args(processing_function_threads=True),
    "unknown backend": _args(fft_backend="fftw"),
    "backend not a string": _args(fft_backend=3),
    "overwrite 1": _args(overwrite_input=1),
    "overwrite None": _args(overwrite_input=None),
    "read-only, overwrite": _args(plane=_readonly, overwrite_input=True),
    "centred 0": _args(centred_image=0),
    "not centred, odd": _args(
        plane=lambda: _plane((12, 9), np.complex128, "random"), centred_image=False
    ),
    "one slice of rows": _args(image_rows=slice(0, 3)),
    "indices of columns": _args(uv_columns=[1, 2]),
    "unknown keyword": _args(threads=2),
    "too many arguments": _args((-2, -1), 1, "pyfftw", False, np.complex128, 7),
}
FORWARD_DECLINED = {
    "complex_dtype float64": _args(complex_dtype=np.float64),
    "complex_dtype clongdouble": _args(complex_dtype=np.clongdouble),
    "complex_dtype None": _args(complex_dtype=None),
    "complex_dtype not a dtype": _args(complex_dtype="complex999"),
}


@pytest.mark.parametrize(
    "entry, name",
    [(e, n) for e in ENTRIES for n in DECLINED]
    + [("fft_lm_to_uv", n) for n in FORWARD_DECLINED],
)
def test_declined_calls_are_the_reference(monkeypatch, paths, entry, name):
    """Their outcome (result or exception, and the arguments' bytes) is the
    reference's, and the GPU does not run."""
    if "clongdouble" in name and not WIDE_CLONGDOUBLE:
        pytest.skip("np.clongdouble is complex128 here (long double is double)")
    monkeypatch.setattr(fft, "_run", None)  # the GPU must not run
    make = (DECLINED | FORWARD_DECLINED)[name]
    assert _outcome(GPU[entry], make) == _outcome(REFERENCE[entry], make)
    assert [path for path, _ in paths] == ["declined"]


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_backend_the_reference_cannot_import_is_declined(monkeypatch, paths, entry):
    """Whether pyfftw can be used is decided as the reference decides it (its
    check_fft_backend imports pyfftw.interfaces.scipy_fft): where that import
    fails, even with the pyfftw package found, the call is declined and raises
    the reference's ImportError, and the GPU does not run."""
    monkeypatch.setattr(fft, "_run", None)  # the GPU must not run
    monkeypatch.setitem(sys.modules, "pyfftw.interfaces.scipy_fft", None)
    make = _args(fft_backend="pyfftw")
    outcome = _outcome(GPU[entry], make)
    assert outcome == _outcome(REFERENCE[entry], make)
    assert issubclass(outcome[0][0], ImportError)
    assert [path for path, _ in paths] == ["declined"]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    "shape, floor, reason",
    [
        ((64, 64), None, f"below gpu_min_size={fft.DEFAULT_MIN_SIZE}"),
        ((2, 100, 50), 5001, "below gpu_min_size=5001"),
        ((1, 64), 0, "an axis of one pixel"),
        ((3, 64, 1), 0, "an axis of one pixel"),
    ],
    ids=str,
)
def test_routed_calls_are_the_reference(
    monkeypatch, paths, entry, shape, floor, reason
):
    options = {} if floor is None else {"gpu_min_size": floor}  # None: the default
    monkeypatch.setattr(fft, "_run", None)  # the GPU must not run
    make = _args(plane=lambda: _plane(shape, np.complex128, "random", seed=11))
    bound = impl("fft", entry, "gpu", **options)
    assert _outcome(bound, make) == _outcome(REFERENCE[entry], make)
    ((path, fields),) = paths
    assert path == "routed" and reason in fields["reason"]


# ---------------------------------------------------------------- options of a call
def test_the_options_of_bind_are_validated():
    assert fft.bind("ifft_uv_to_lm") is fft.ifft_uv_to_lm
    with pytest.raises(ValueError, match="'clean' is not an entry of"):
        fft.bind("clean")
    for options, error, message in [
        (
            {"gpu_min_size": -1},
            ValueError,
            "gpu_min_size=-1: expected an integer >= 0",
        ),
        (
            {"gpu_min_size": 2.0},
            TypeError,
            "gpu_min_size=2.0: expected an integer >= 0, not float",
        ),
        (
            {"gpu_memory_limit": 0},
            ValueError,
            "gpu_memory_limit=0: expected a byte count > 0",
        ),
        ({"gpu_memory_limit": "50% "}, ValueError, "gpu_memory_limit='50% ': expected"),
        (
            {"gpu_memory_limit": 1.0},
            TypeError,
            "gpu_memory_limit must be None, an int or a str, not float",
        ),
    ]:
        with pytest.raises(error, match=re.escape(message)):
            fft.bind("fft_lm_to_uv", **options)


@pytest.mark.parametrize("entry", ENTRIES)
def test_gpu_min_size_sets_the_floor_of_a_call(monkeypatch, paths, entry):
    """``impl(..., "gpu", gpu_min_size=n)``, and so ``kernels["gpu_min_size"]``,
    sets the floor whatever the module's default."""
    monkeypatch.setattr(fft, "_run", None)  # the GPU must not run
    make = _args(plane=lambda: _plane((2, 100, 50), np.complex128, "random", seed=11))
    bound = impl("fft", entry, "gpu", gpu_min_size=5001)
    assert _outcome(bound, make) == _outcome(REFERENCE[entry], make)
    value = {"selection": "fft=gpu", "gpu_min_size": {"fft": 5001}}
    assert resolve(value, "fft", entry) is bound
    ((path, fields),) = paths
    assert path == "routed" and "below gpu_min_size=5001" in fields["reason"]


def test_gpu_min_size_zero_runs_small_planes_on_the_gpu(device, paths):
    """A 64 x 64 plane, below the default floor: on the CPU by default, on the
    GPU with ``gpu_min_size=0``, with the GPU's bits whichever way the floor
    is given."""
    x = _plane((64, 64), np.complex128, "random", seed=13)
    for entry in ENTRIES:
        default = impl("fft", entry, "gpu")(x.copy())  # the module's own entry
        assert default.tobytes() == REFERENCE[entry](x.copy()).tobytes()
        result = impl("fft", entry, "gpu", gpu_min_size=0)(x.copy())
        value = {"selection": "fft=gpu", "gpu_min_size": {"fft": 0}}
        assert resolve(value, "fft", entry)(x.copy()).tobytes() == result.tobytes()
        bound = fft.bind(entry, gpu_min_size=0)
        assert bound(x.copy()).tobytes() == result.tobytes()
    assert [path for path, _ in paths] == ["routed", "gpu", "gpu", "gpu"] * 2


def test_gpu_memory_limit_caps_a_call(device, monkeypatch, paths):
    """With a 1 MiB limit, as a byte count and as a percentage of the device's
    memory, a plane of 64 x 64 (64 KiB) runs on the GPU and one of 512 x 512
    (4 MiB) on the CPU, as the reference runs it; without the option it runs
    on the GPU. The pool's own limit never changes."""
    monkeypatch.setattr(fft, "_warned", False)
    pool_limit = device.pool.get_limit()
    _, total = device.cp.cuda.runtime.memGetInfo()
    rng = np.random.default_rng(14)
    planes = {
        n: rng.standard_normal((2, n, n)).astype(np.complex128) for n in (64, 512)
    }
    for limit in (2**20, f"{100 * 2**20 / total:.6f}%"):
        bound = fft.bind("ifft_uv_to_lm", gpu_min_size=0, gpu_memory_limit=limit)
        bound(planes[64].copy())
        result = bound(planes[512].copy())
        assert (
            result.tobytes() == REFERENCE["ifft_uv_to_lm"](planes[512].copy()).tobytes()
        )
        assert device.pool.get_limit() == pool_limit
    assert [path for path, _ in paths] == ["gpu", "routed"] * 2
    for _, fields in paths[1::2]:
        assert "bytes of device memory and a cuFFT plan" in fields["reason"]
        assert (
            "the smaller of gpu_memory_limit and CuPy's pool limit" in fields["reason"]
        )
    impl("fft", "ifft_uv_to_lm", "gpu", gpu_min_size=0)(planes[512].copy())
    assert paths[-1][0] == "gpu" and device.pool.get_limit() == pool_limit


def _work_area(device, shape, dtype):
    """The device memory that the work area of CuPy's plan of a plane takes
    (as ``fft=gpu`` plans it), from a plan made and dropped here."""
    from cupyx.scipy.fft import get_fft_plan

    probe = device.cp.empty(shape, dtype)
    plan = get_fft_plan(probe, axes=(0, 1))
    size = 0 if plan.work_area is None else plan.work_area.mem.size
    del plan, probe
    device.pool.free_all_blocks()
    return size


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize(
    "shape", [(16, 16), (20, 14), (1024, 1024), (1025, 1025), (500, 500), (65538, 2)]
)
def test_the_work_area_is_sized_before_the_plan_is_made(device, dtype, shape):
    """``Device.fft_work_size`` gives, without making a plan, the device memory
    that the work area of the plan of ``Device.fft_plan`` takes from the pool:
    0 for these powers of two, a pool-rounded size otherwise."""
    with device.lock, device.cp.cuda.Device(device.id):
        sized = device.fft_work_size(*shape, np.dtype(dtype))
    assert sized == _work_area(device, shape, dtype)
    if shape in ((16, 16), (1024, 1024)):
        assert sized == 0


def test_the_work_area_of_the_plan_counts_once_in_gpu_memory_limit(
    device, monkeypatch, paths
):
    """``gpu_memory_limit`` bounds a call's buffers and the work area of its
    cuFFT plan: a 1025 x 1025 complex128 plane, whose plan needs a work area
    of about half its two buffers, runs on the CPU (the reference's bits, path
    ``routed``, no plan made) when the limit holds the buffers but not the
    work area, every call alike. With a limit that holds both, the plan that
    the first call keeps is counted once: the later calls reuse it on the GPU
    (none is dropped and made again)."""
    monkeypatch.setattr(fft, "_plans", collections.OrderedDict())
    monkeypatch.setattr(fft, "_warned", False)
    made, make = [], _runtime.Device.fft_plan
    monkeypatch.setattr(
        _runtime.Device,
        "fft_plan",
        lambda self, a: made.append(a.shape) or make(self, a),
    )
    n, dtype = 1025, np.dtype(np.complex128)
    work = _work_area(device, (n, n), dtype)
    if work == 0:
        pytest.skip("this cuFFT gives the plan of 1025 x 1025 no work area")
    planes = 2 * (-(-n * n * dtype.itemsize // 512) * 512)  # two buffers: it rolls
    used = device.pool.used_bytes()  # what the pool holds already (other plans)
    x = _plane((n, n), dtype, "random", seed=17)
    expected = REFERENCE["fft_lm_to_uv"](x.copy())
    tight = fft.bind(
        "fft_lm_to_uv", gpu_min_size=0, gpu_memory_limit=used + planes + work // 2
    )
    for _ in range(3):
        assert tight(x.copy()).tobytes() == expected.tobytes()
    assert [p for p, _ in paths] == ["routed"] * 3 and made == [] and not fft._plans
    assert "for the plan's work area" in paths[0][1]["reason"]
    enough = fft.bind(
        "fft_lm_to_uv", gpu_min_size=0, gpu_memory_limit=used + planes + work
    )
    results = [enough(x.copy()) for _ in range(3)]
    assert [p for p, _ in paths[3:]] == ["gpu"] * 3 and made == [(n, n)]
    assert len({r.tobytes() for r in results}) == 1
    assert max(r.max() for r in _ratios(results[0], expected.astype(LONG))) <= 2.0


def _trace(tmp_path):
    """The entries that ``resolve`` gives for fft=gpu (the default floor) with
    a trace into tmp_path, and a function that returns the trace's records."""
    value = {"selection": "fft=gpu", "trace": str(tmp_path)}
    traced = {entry: resolve(value, "fft", entry) for entry in ENTRIES}

    def records():
        (path,) = tmp_path.glob(f"kernels-{socket.gethostname()}-*.jsonl")
        return [json.loads(line) for line in path.read_text().splitlines()]

    return traced, records


def test_the_trace_names_each_calls_path(device, tmp_path):
    wrappers, records = _trace(tmp_path)
    x = _plane((256, 192), np.complex128, "random", seed=12)
    wrappers["ifft_uv_to_lm"](x)  # 49152 pixels: on the GPU
    wrappers["fft_lm_to_uv"](x[:64, :64].copy())  # below the floor
    wrappers["fft_lm_to_uv"](np.asfortranarray(x))  # declined
    with pytest.raises(ValueError):  # the reference's error, declined
        wrappers["ifft_uv_to_lm"](x, fft_backend="fftw")
    gpu_record, routed, declined, failed = records()
    assert [r["path"] for r in records()] == ["gpu", "routed", "declined", "declined"]
    assert {r["impl"] for r in records()} == {"gpu"}
    assert gpu_record["init_s"] >= 0 and gpu_record["device_s"] > 0
    assert set(gpu_record["versions"]) == {"driver", "runtime", "nvrtc"}
    assert "below" in routed["reason"] and "init_s" not in routed
    assert (declined["error"], failed["error"]) == (None, "ValueError")


LIMITED = """
import json, logging, numpy as np
from astroviper._kernels.gpu import _runtime, fft

logging.basicConfig()
reported = []
fft.report_path = lambda kernel, path, **fields: reported.append([path, fields.get("reason")])
limited = fft.bind("ifft_uv_to_lm", gpu_min_size=0, gpu_memory_limit=1048576)
out, plans = {}, []
for n in (64, 512):
    x = np.random.default_rng(n).standard_normal((2, n, n)).astype(np.complex128)
    reference = fft.impl("fft", "ifft_uv_to_lm", "ref")(x.copy(), overwrite_input=True)
    result = limited(x, overwrite_input=True)
    out[n] = [bool(np.array_equal(result, reference)), result is x]
    plans.append(len(fft._plans))
limited(np.ones((512, 512), np.complex128))
used = _runtime.require_device().pool.used_bytes()
print("RESULT", json.dumps({"out": out, "paths": reported, "plans": plans, "used": used}))
"""


def test_a_call_that_does_not_fit_runs_the_reference(device, run_python):
    """With a ``gpu_memory_limit`` of 1 MiB a plane of 64 x 64 (64 KiB, its
    plan as much) runs on the GPU and one of 512 x 512 (4 MiB) on the CPU, as
    the reference runs it, unchanged by the attempt, which dropped the kept
    plan of 64 x 64 (no device memory is held after it); a warning is logged
    once. In a fresh process, so that no other plan is kept."""
    done = run_python("-c", LIMITED, check=False)
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout.rpartition("RESULT ")[2])
    assert result["out"]["512"] == [True, False]  # the reference's own bits
    assert result["out"]["64"][1] is True
    paths = [p for p, _ in result["paths"]]
    assert paths == ["gpu", "routed", "routed"]
    assert "bytes of device memory" in result["paths"][1][1]
    assert result["plans"] == [1, 0] and result["used"] == 0
    assert done.stderr.count("the reference runs such calls") == 1


def test_a_plan_that_cannot_be_allocated_runs_the_reference(
    gpu, device, monkeypatch, paths, caplog
):
    """cuFFT's CUFFT_ALLOC_FAILED for a new plan is device memory running out:
    the kept plans are dropped and the plan is tried again, and when it still
    fails the reference runs the call, logged once; another cuFFT error raises
    RuntimeError with the error chained."""
    cufft = pytest.importorskip("cupy.cuda.cufft")
    monkeypatch.setattr(fft, "_warned", False)
    monkeypatch.setattr(fft, "_plans", collections.OrderedDict())
    used = device.pool.used_bytes()  # the earlier tests' plans, out of reach here
    GPU["ifft_uv_to_lm"](_plane((16, 16), np.complex128, "random"))  # one kept plan
    assert len(fft._plans) == 1 and paths[-1][0] == "gpu"
    attempts = []

    def failing(self, array, code=2):  # 2: CUFFT_ALLOC_FAILED
        attempts.append(array.shape)
        raise cufft.CuFFTError(code)

    monkeypatch.setattr(_runtime.Device, "fft_plan", failing)
    x = _plane((20, 14), np.complex128, "random", seed=16)
    with caplog.at_level(logging.WARNING, logger="astroviper.kernels"):
        for _ in range(2):
            result = GPU["fft_lm_to_uv"](x.copy())
            assert result.tobytes() == REFERENCE["fft_lm_to_uv"](x.copy()).tobytes()
    # before and after dropping the kept plan, then once (none kept)
    assert attempts == [(20, 14)] * 3 and not fft._plans
    assert [p for p, _ in paths[1:]] == ["routed", "routed"]
    assert "bytes of device memory and a cuFFT plan" in paths[1][1]["reason"]
    assert len([r for r in caplog.records if "such calls" in r.getMessage()]) == 1
    monkeypatch.setattr(
        _runtime.Device, "fft_plan", lambda self, array: failing(self, array, 5)
    )
    with pytest.raises(RuntimeError, match="CUDA error: CUFFT_INTERNAL_ERROR") as e:
        GPU["fft_lm_to_uv"](x.copy())
    assert isinstance(e.value.__cause__, cufft.CuFFTError)
    assert device.pool.used_bytes() == used and not fft._plans


def test_a_failing_launch_raises_and_the_next_call_is_right(gpu, device, monkeypatch):
    """A CUDA error raises RuntimeError with the error chained, frees the
    call's buffers and leaves the device usable; an input given with
    ``overwrite_input`` holds the result in the planes before the failing one
    (in C order) and its values in the others, one given without it is kept."""
    x = _plane((3, 20, 14), np.complex128, "random", seed=14)
    expected = GPU["fft_lm_to_uv"](x.copy())  # its plan is kept
    used = device.pool.used_bytes()
    launch, launches = fft._Transform._launch, []

    def failing(self, kernel, arrays, scale, shifts=()):
        launches.append(kernel)
        if len(launches) == 3:  # the first of the second plane
            raise device.cp.cuda.driver.CUDADriverError(720)  # any error of a launch
        return launch(self, kernel, arrays, scale, shifts)

    monkeypatch.setattr(fft._Transform, "_launch", failing)
    for overwrite in (False, True):
        launches.clear()
        y = x.copy()
        with pytest.raises(RuntimeError, match="fft=gpu: CUDA error") as raised:
            GPU["fft_lm_to_uv"](y, overwrite_input=overwrite)
        error = raised.value.__cause__
        assert isinstance(error, device.cp.cuda.driver.CUDADriverError)
        assert device.pool.used_bytes() == used
        written = 1 if overwrite else 0
        assert y[:written].tobytes() == expected[:written].tobytes()
        assert y[written:].tobytes() == x[written:].tobytes()
    monkeypatch.setattr(fft._Transform, "_launch", launch)
    assert GPU["fft_lm_to_uv"](x.copy()).tobytes() == expected.tobytes()
    assert len(gpu) == 4


WITHOUT_DEVICE = """
import json, numpy as np
from astroviper._kernels.gpu import fft

x = np.ones((8, 8), np.complex128)
out = {"routed": bool(np.array_equal(fft.fft_lm_to_uv(x), fft.impl("fft", "fft_lm_to_uv", "ref")(x)))}
try:
    fft.bind("fft_lm_to_uv", gpu_min_size=0)(x)
except RuntimeError as e:
    out["error"] = str(e)
print("RESULT", json.dumps(out))
"""


def test_without_a_device_the_first_gpu_call_raises(device, run_python):
    out = run_python("-c", WITHOUT_DEVICE, CUDA_VISIBLE_DEVICES="")
    result = json.loads(out.rpartition("RESULT ")[2])
    assert result["routed"] is True
    assert result["error"].startswith("no usable CUDA device")


CALLERS = """
import json, sys, types, numpy as np, xarray as xr
from astroviper.processing_functions.imaging import feather
from astroviper.processing_functions.imaging.normalization import fourier_transform as m, normalize_image
from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
    CASA_GRIDDING_KERNEL_PARAMS, make_gridding_kernel,
)

KERNELS = json.loads(sys.argv[1])
kernel = make_gridding_kernel(CASA_GRIDDING_KERNEL_PARAMS)
names = {f"{c}.{e}": getattr(c_, e) is getattr(m, e) and type(getattr(m, e)) is types.FunctionType
         and getattr(m, e).__module__ == m.__name__ and not hasattr(getattr(m, e), "__wrapped__")
         for c, c_ in (("feather", feather),) for e in ("ifft_uv_to_lm", "fft_lm_to_uv")}
dims = ("time", "frequency", "polarization")
grid = np.random.default_rng(0).standard_normal((1, 1, 2, 40, 40)) + 0j
image = xr.Dataset(
    {"VISIBILITY": (dims + ("u", "v"), grid), "VISIBILITY_NORMALIZATION": (dims, np.full((1, 1, 2), 2.0)),
     "SKY_MODEL": (dims + ("l", "m"), np.ones((1, 1, 2, 32, 32)))},
    coords={"time": [0], "frequency": [1.5e9], "polarization": ["XX", "YY"], "l": np.arange(32), "m": np.arange(32)},
    attrs={"type": "image_dataset", "data_groups": {
        "residual": {"visibility": "VISIBILITY", "visibility_normalization": "VISIBILITY_NORMALIZATION"},
        "model": {"sky": "SKY_MODEL"}}},
)
normalize_image.ifft_norm_img_xds(image, {"image_size": [32, 32]}, image_data_group_in_name="residual",
                    image_data_group_out_name="residual", image_data_group_out_modified={"sky": "SKY_RESIDUAL"},
                    gcf_xds=kernel, kernels=KERNELS)
normalize_image.fft_norm_img_xds(image, {"image_size": [32, 32], "fft_padding": 1.25}, gcf_xds=kernel,
                   kernels=KERNELS)
print("RESULT", json.dumps(names))
"""


def test_the_modules_callers_run_the_gpu_entries_and_feather_holds_its_own(
    device, run_python, tmp_path
):
    """With ``kernels`` selecting fft=gpu (a floor of 0) the normalization's image
    and model transforms call the GPU entries, and feather.py holds
    ``fourier_transform``'s own functions (nothing is rebound)."""
    trace = tmp_path / "trace"
    kernels = {"selection": "fft=gpu", "gpu_min_size": {"fft": 0}, "trace": str(trace)}
    out = run_python("-c", CALLERS, json.dumps(kernels))
    names = json.loads(out.rpartition("RESULT ")[2])
    assert names == dict.fromkeys(names, True) and len(names) == 2
    (path,) = trace.iterdir()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["entry"], r["path"]) for r in records] == [
        ("ifft_uv_to_lm", "gpu"),
        ("ifft_uv_to_lm", "gpu"),
        ("fft_lm_to_uv", "gpu"),
        ("fft_lm_to_uv", "gpu"),
    ]
    assert {r["shapes"]["0"] == [40, 40] for r in records} == {True}
    module, entries, callers = SELF_HOOKED["fft"]
    assert entries == (
        *ENTRIES,
        "subtract_convolution",
        "subtract_weighted_convolutions",
    )
    assert callers == ("astroviper.processing_functions.imaging.feather",)


def test_the_prewarm_compiles_the_kernels_and_loads_cufft(device, monkeypatch):
    dtypes, run = [], fft._Convolution.run

    def convolution(call, *args):
        dtypes.append(call.kind)
        run(call, *args)

    monkeypatch.setattr(fft._Convolution, "run", convolution)
    assert prewarm.prewarm("fft=gpu")["kernels"] == ["fft"]
    assert dtypes == [np.float32, np.float64]
    assert ("fft_shift", fft._KERNELS, False) in device._modules
    assert {(64, 64, np.dtype(np.complex128)), (63, 65, np.dtype(np.complex64))} <= set(
        fft._plans
    )


def test_the_prewarm_reports_a_plane_that_does_not_fit(device, run_python):
    """Under a ``gpu_memory_limit`` that holds no 64 x 64 plane the prewarm
    exits with status 1 and the reason, as for its other failures."""
    value = json.dumps({"selection": "fft=gpu", "gpu_memory_limit": 4096})
    done = run_python(
        "-m", "astroviper._kernels.gpu.prewarm", "--kernels", value, check=False
    )
    assert done.returncode == 1, done.stderr
    prefix = "GPU prewarm failed: a call on planes of 64 x 64 complex64 needs 32768 "
    (line,) = (line for line in done.stderr.splitlines() if line.startswith(prefix))
    assert (
        "bytes of device memory and a cuFFT plan (32768 for its planes, 0 for the "
        "plan's work area), 4096 bytes are available"
    ) in line
    assert "Traceback" not in done.stderr


NO_CUFFT = """
import json, numpy as np
from cuda import pathfinder

load = pathfinder.load_nvidia_dynamic_lib


def no_cufft(name):
    if name == "cufft":
        raise pathfinder.DynamicLibNotFoundError("no cufft here")
    return load(name)


pathfinder.load_nvidia_dynamic_lib = no_cufft
from astroviper._kernels.gpu import fft

try:
    fft.bind("fft_lm_to_uv", gpu_min_size=0)(np.ones((8, 8), np.complex128))
    out = "no error"
except Exception as e:
    out = f"{type(e).__name__}: {e}"
print("RESULT", json.dumps(out))
"""


@pytest.mark.skipif(importlib.util.find_spec("cupy") is None, reason="no CuPy")
def test_the_check_and_the_prewarm_need_cufft(monkeypatch, capsys):
    """Where cuda.pathfinder finds no cuFFT, ``--check`` and the prewarm of
    ``fft=gpu`` fail at once, naming it, without touching the device;
    ``hogbom=gpu`` does not need it."""
    pathfinder = pytest.importorskip("cuda.pathfinder")
    try:
        _runtime.check_environment()
    except RuntimeError as e:
        pytest.skip(f"the GPU environment fails before cuFFT: {e}")
    load = pathfinder.load_nvidia_dynamic_lib

    def no_cufft(name):
        if name == "cufft":
            raise pathfinder.DynamicLibNotFoundError("no cufft here")
        return load(name)

    monkeypatch.setattr(pathfinder, "load_nvidia_dynamic_lib", no_cufft)
    assert check_main(["--check", "fft=gpu"]) == 1
    assert prewarm.main(["--kernels", "fft=gpu"]) == 1
    lines = capsys.readouterr().err.splitlines()
    message = "CuPy cannot find cuFFT, which fft=gpu loads at its first transform"
    assert len([line for line in lines if message in line]) == 2, lines
    assert all("no cufft here" in line for line in lines if message in line)
    assert check_main(["--check", "hogbom=gpu"]) == 0


def test_without_cufft_the_first_plan_raises(device, run_python):
    out = run_python("-c", NO_CUFFT)
    error = json.loads(out.rpartition("RESULT ")[2])
    assert error.startswith("RuntimeError: CuPy cannot find cuFFT"), error
    assert error.endswith("no cufft here")


# ---------------------------------------------------------------- the test plugin's rebinding
SPIED = """
import json, sys, numpy as np
from astroviper._kernels import impl
from astroviper._kernels._switch import wrap
from astroviper.processing_functions.imaging.normalization import fourier_transform as m

KERNELS = json.loads(sys.argv[1])
for entry in ("ifft_uv_to_lm", "fft_lm_to_uv"):  # as the test plugin rebinds them
    setattr(m, entry, wrap(KERNELS, "fft", getattr(m, entry)))
original, calls = m.fft_lm_to_uv, []


def tracked_fft(plane, **kwargs):  # as test_fft_plane_dimensions.py spies on it
    calls.append(plane.shape)
    return original(plane, **kwargs)


m.fft_lm_to_uv = tracked_fft  # before any call resolves the reference
x = np.random.default_rng(0).standard_normal((2, 20, 18)) + 0j
results = [m.fft_lm_to_uv(x.copy(), fft_backend="scipy") for _ in range(2)]
m.fft_lm_to_uv = original
expected = original.__wrapped__(x.copy(), fft_backend="scipy")
back = m.ifft_uv_to_lm(results[0], fft_backend="scipy")
print("RESULT", json.dumps({
    "calls": len(calls),
    "errors": [float(np.abs(r - expected).max() / np.abs(expected).max()) for r in results],
    "back": float(np.abs(back - x).max()),
    "own": impl("fft", "fft_lm_to_uv", "ref") is original.__wrapped__,
}))
"""


@pytest.mark.parametrize(
    "selection, floor", [("fft=ref", None), ("fft=gpu", None), ("fft=gpu", 0)]
)
def test_a_spy_set_before_the_first_call_is_not_the_reference(
    request, run_python, tmp_path, selection, floor
):
    """The reference of ``fourier_transform``'s entries, once the test plugin has
    rebound them (``_switch.wrap``), is the module's own function, whatever
    its attribute holds at the first call: with a spy installed first
    (calling the wrapper it replaced) fft=ref would run the spy as the
    reference, which would recurse, and fft=gpu would bind the spy's
    parameters. On the GPU (floor 0) the result is within the FFT's rounding,
    else the reference's own bits."""
    kernels = {"selection": selection, "trace": str(tmp_path)}
    if floor is not None:
        request.getfixturevalue("device")
        kernels["gpu_min_size"] = {"fft": floor}
    out = run_python("-c", SPIED, json.dumps(kernels))
    result = json.loads(out.rpartition("RESULT ")[2])
    assert result["calls"] == 2 and result["own"] is True
    tolerance = 1e-13 if floor == 0 else 0.0
    assert max(result["errors"]) <= tolerance and result["back"] < 1e-13
    (path,) = tmp_path.iterdir()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    expected = "gpu" if floor == 0 else ("routed" if "gpu" in selection else "ref")
    assert [(r["entry"], r["path"], r["error"]) for r in records] == [
        ("fft_lm_to_uv", expected, None),
        ("fft_lm_to_uv", expected, None),
        ("ifft_uv_to_lm", expected, None),
    ]


# ---------------------------------------------------------------- the generated code
def _ptx(arch):
    """The PTX of cuda/fft_shift.cu for compute_<arch>, compiled by NVRTC with
    the options CuPy gives it; no device is needed."""
    cp = pytest.importorskip("cupy", reason="no CuPy")
    try:
        cp.cuda.nvrtc.getVersion()
    except Exception as e:  # cuda.pathfinder's DynamicLibNotFoundError
        pytest.skip(f"no NVRTC: {e}")
    nvrtc = cp.cuda.nvrtc
    source = (
        importlib.resources.files("astroviper._kernels.gpu")
        .joinpath("cuda", "fft_shift.cu")
        .read_text(encoding="utf-8")
    )
    program = nvrtc.createProgram(source, "fft_shift.cu", [], [])
    try:
        for name in fft._KERNELS:
            nvrtc.addNameExpression(program, name)
        options = ("-ftz=true", "--device-as-default-execution-space")
        nvrtc.compileProgram(
            program, (*_runtime.OPTIONS, *options, f"-arch=compute_{arch}")
        )
        ptx = nvrtc.getPTX(program)
    finally:
        nvrtc.destroyProgram(program)
    return ptx.decode() if isinstance(ptx, bytes) else ptx


@pytest.mark.parametrize("arch", (75, 86, 100, 120))
def test_the_kernels_compile_without_fused_or_flushed_operations(arch):
    """CuPy compiles with -ftz=true: no float operation of the shifts may
    flush a subnormal, be fused or approximate, and the products of the
    scaling round to nearest."""
    ptx = _ptx(arch)
    ops = re.findall(r"^\s*(?:@!?%p\d+\s+)?([a-z][\w.]*)\s", ptx, re.M)
    floats = [op.split(".") for op in ops if re.search(r"\.f(16|32|64)\b", op)]
    assert ".ftz" not in ptx
    exact = ("fma", "mad", "div", "rcp", "sqrt", "abs", "neg", "min", "max")
    assert not [".".join(op) for op in floats if op[0] in exact]
    products = [op for op in floats if op[0] in ("add", "sub", "mul")]
    assert products and all(op == ["mul", "rn", "f64"] for op in products)


# ---------------------------------------------------------------- convolutions
def _convolution_inputs(dtype, first=(-3, 40)):
    """Two images, their planes and one PSF, of odd and even sizes."""
    rng = np.random.default_rng(20)
    images, planes = (
        rng.normal(size=s).astype(dtype) for s in ((2, 47, 60), (2, 6, 9))
    )
    psf = rng.normal(size=(23, 30)).astype(dtype)
    return {
        "images": list(images),
        "planes": list(planes),
        "psf": psf,
        "first": np.array(first),
        "processing_function_threads": 2,
    }


def _subtract_directly(images, planes, psf, first, **_):
    """The convolution as a sum over the pixels of the planes, in double precision."""
    beside = 60
    results = []
    for image, plane in zip(images, planes, strict=True):
        padded = np.pad(np.float64(image), beside)
        for pixel in np.ndindex(plane.shape):
            l, m = np.add(first, pixel) + beside
            padded[l : l + psf.shape[0], m : m + psf.shape[1]] -= (
                np.float64(psf) * plane[pixel]
            )
        results.append(padded[beside:-beside, beside:-beside])
    return results


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "first", [(5, 7), (-3, 40), (-20, -31), (30, -4), (40, 50), (20, 65)], ids=str
)
def test_a_convolution_is_subtracted_on_the_gpu(device, monkeypatch, dtype, first):
    """Inside the image, over its edges and corners, and beside it, which leaves
    nothing to do: the reference runs this call."""
    paths = []
    monkeypatch.setattr(_layers, "report_path", lambda _, path, **f: paths.append(path))
    inputs = _convolution_inputs(dtype, first)
    expected, used = _subtract_directly(**inputs), device.pool.used_bytes()
    impl("fft", "subtract_convolution", "gpu", gpu_min_size=0)(**inputs)
    norms = np.linalg.norm(inputs["planes"], axis=(1, 2)) * np.linalg.norm(
        inputs["psf"]
    )
    for image, exact, norm in zip(inputs["images"], expected, norms, strict=True):
        assert np.abs(image - exact).max() <= np.finfo(dtype).eps * norm
        assert image.dtype == dtype
    assert paths == ["routed" if first == (20, 65) else "gpu"]
    assert device.pool.used_bytes() == used  # nothing stays on the device


@pytest.mark.parametrize("case", ["floor", "limit", "no memory for a plan", "integers"])
def test_a_convolution_that_the_reference_subtracts(device, monkeypatch, case):
    options = {"gpu_min_size": 0}
    if case == "floor":
        options = {}
    elif case == "limit":
        options["gpu_memory_limit"] = 4096
    elif case == "no memory for a plan":

        def failing(self, array):
            raise self.cp.cuda.memory.OutOfMemoryError(1, 1)

        monkeypatch.setattr(_runtime.Device, "fft_plan", failing)
    paths = []
    monkeypatch.setattr(
        _layers, "report_path", lambda _, path, **f: paths.append((path, *f.values()))
    )
    inputs, expected = _convolution_inputs(np.float32), _convolution_inputs(np.float32)
    if case == "integers":
        inputs["psf"] = expected["psf"] = np.int32(100 * inputs["psf"])
    impl("fft", "subtract_convolution", "gpu", **options)(**inputs)
    impl("fft", "subtract_convolution", "ref")(**expected)
    np.testing.assert_array_equal(inputs["images"], expected["images"])
    reason = {"floor": "floor", "integers": None}.get(case, "does not fit")
    assert paths[-1] == (("declined",) if reason is None else ("routed", reason))


def test_a_convolution_with_an_unknown_backend_is_the_error_of_the_reference():
    """The GPU does not use it, but the images must not change either."""
    inputs, before = _convolution_inputs(np.float32), _convolution_inputs(np.float32)
    subtract = impl("fft", "subtract_convolution", "gpu", gpu_min_size=0)
    with pytest.raises(ValueError, match="Unknown FFT backend 'fftw'"):
        subtract(**inputs, fft_backend="fftw")
    np.testing.assert_array_equal(inputs["images"], before["images"])


@pytest.mark.parametrize("first", [(-2, -3), (-2, 50), (41, -3), (41, 50)], ids=str)
def test_the_response_of_a_residual_is_that_of_the_cpu(
    device, tmp_path, monkeypatch, first
):
    """A window at each corner of the image: a plane with many components, whose response
    the GPU subtracts, and one with two in a row of pixels."""
    inputs = _convolution_inputs(np.float32, first)
    components, psfs = np.array(inputs["planes"]), inputs["psf"][None]
    components[1] = 0
    components[1, 3, [2, 7]] = 2, -1
    kernels = {
        "selection": "fft=gpu",
        "gpu_min_size": {"fft": 0},
        "trace": str(tmp_path),
    }
    results = []
    for n_direct_per_pixel, value in ((0.1, kernels), (0.1, None), (100, None)):
        monkeypatch.setattr(
            subtract_response, "_N_DIRECT_PER_PIXEL", n_direct_per_pixel
        )
        residual = np.array(inputs["images"])
        subtract_response.subtract_response(
            residual, components, np.array(first), psfs, 2, kernels=value
        )
        results.append(residual)
    (path,) = tmp_path.iterdir()
    (record,) = (json.loads(line) for line in path.read_text().splitlines())
    assert (record["entry"], record["path"]) == ("subtract_convolution", "gpu")
    on_gpu, by_fft, direct = results
    assert not np.array_equal(on_gpu[0], by_fft[0])
    np.testing.assert_allclose(on_gpu, direct, rtol=0, atol=3e-5)
    np.testing.assert_allclose(by_fft, direct, rtol=0, atol=3e-5)


@pytest.mark.parametrize("dtype, tolerance", [(np.float32, 1e-6), (np.float64, 1e-13)])
@pytest.mark.parametrize("limit", [None, 4096])
def test_weighted_convolutions(device, monkeypatch, dtype, tolerance, limit):
    """Independent sums for three PSFs, including a call that must fall back before any write."""
    paths = []
    monkeypatch.setattr(_layers, "report_path", lambda _, path, **f: paths.append(path))
    data = _convolution_inputs(dtype)
    rng = np.random.default_rng(398)
    psfs = rng.normal(size=(3, *data.pop("psf").shape)).astype(dtype)
    weights = rng.normal(size=(2, 2, 3))
    weights[:, 1, 0] = 0
    original = np.array(data["images"], dtype=float)
    expected = np.zeros_like(original)
    for i, j, k in np.ndindex(weights.shape):
        (value,) = _subtract_directly(
            [np.zeros_like(original[i])], [data["planes"][j]], psfs[k], data["first"]
        )
        expected[i] += weights[i, j, k] * value
    used = device.pool.used_bytes()
    impl(
        "fft",
        "subtract_weighted_convolutions",
        "gpu",
        gpu_min_size=0,
        gpu_memory_limit=limit,
    )(**data, psfs=psfs, weights=weights)
    np.testing.assert_allclose(
        data["images"] - original,
        expected,
        rtol=0,
        atol=tolerance * np.abs(expected).max(),
    )
    # A call that reaches the GPU but cannot allocate its buffers then
    # reports the route taken for the computation.
    assert paths == (["gpu"] if limit is None else ["gpu", "routed"])
    assert device.pool.used_bytes() == used
