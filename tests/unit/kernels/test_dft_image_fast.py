"""Tests of the fast DFT imager (``astroviper._kernels.fast.dft_image``).

The module is called directly (its entries, ``bind`` and its private
functions), so these tests run in any session; the reference is the
extension module's entry, never the shim (which a routing plugin may
rebind). The cases are the shared corpus and decline corpus
(``dft_image_cases.py``), with its predicate, and the oracle of every bitwise
test is the twin (``dft_image_twin.py``), itself the reference bit for bit in
its mode ``"R"`` (``test_dft_image_twin.py``). Small inputs only.

* Engine IR is ``ir_twin(small_angle="P")`` bit for bit (uint views of the
  image and the normalization) on every corpus case, at both instruction
  sets and at every thread count, and the reference's bytes on every element
  that no small-angle term reaches (so on every call without a w != 0 kept
  sample); ``small_angle_tiles`` counts the tiles where they can differ.
* Acceptance and declines: ``decide()`` declines exactly the calls the
  predicate declines, for its reason, and gives the path that the entry
  takes; a declined call writes nothing and the entry then gives the
  reference's result or exception (the binding's errors, pybind11's
  TypeErrors, converted arguments, aliased outputs, the range and value
  checks); n_m = 0 declines without running the reference (a subprocess);
  a keyword ``isa`` or a private option of a public call is refused as the
  reference refuses it; the trace line names the path and the small-angle
  mode.
* ``bind``, the constants, ``_pack`` (the reference's stored samples),
  ``_image_part`` (any partition of the rows into parts starting on a
  reference tile is the whole call), misaligned inputs and outputs, the GIL,
  the vector ``cos_sin_of_turns`` (the reference's bits), and the sources:
  no truncated series and no environment read.
"""

import json
import re
import sys
import threading
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from astroviper._kernels import _switch
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform_cpp import (
    _direct_fourier_transform_ext as reference,
)
from tests.unit.kernels import dft_image_cases as cases
from tests.unit.kernels import dft_image_twin as twin

ext = pytest.importorskip(
    "astroviper._kernels.fast.dft_image._dft_image_fast_ext",
    reason="fast DFT imager module not built",
)
from astroviper._kernels.fast import dft_image as fast  # noqa: E402

REPO = Path(__file__).parents[3]
MODULE = REPO / "src/astroviper/_kernels/fast/dft_image"
#: The instruction sets of the bitwise cases: "generic" only where "best"
#: selects other routines.
ISAS = ["best", "generic"] if fast.ISA == "avx2" else ["best"]
ERRORS = {"RuntimeError": RuntimeError, "TypeError": TypeError}
#: The declines that are run (n_m = 0 kills the process in the reference).
RUN_DECLINES = sorted(k for k, d in cases.DECLINES.items() if d.label != cases.CRASHES)


# ----------------------------------------------------------------- helpers
def _words(array):
    array = np.ascontiguousarray(array)
    parts = (array.real, array.imag) if array.dtype.kind == "c" else (array,)
    return [np.ascontiguousarray(p).view(f"u{p.dtype.itemsize}") for p in parts]


def _differs(a, b):
    """Per element, whether any part of ``a`` and ``b`` differs in its bits."""
    return np.logical_or.reduce(
        [x != y for x, y in zip(_words(a), _words(b), strict=True)]
    )


def _same_bits(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and not _differs(a, b).any()


def _outputs(call):
    return call.values["image"].copy(), call.values["normalization"].copy()


def _run(call, function):
    with np.errstate(all="ignore"):
        result = call.run(function)
    return result, *_outputs(call)


def _fast_path(call, isa="best"):
    """The path of the extension's entry, which writes the call's outputs."""
    entry = getattr(ext, call.entry)
    with np.errstate(all="ignore"):
        return entry(*call.args, isa=isa, **call.kwargs)


@cache
def _twin_p(name):
    """``(image, normalization, mask)`` of ``ir_twin("P")`` on the corpus
    case ``name``."""
    call = cases.case(name)
    with np.errstate(all="ignore"):
        mask = twin.ir_twin(call.entry, *call.args, small_angle="P", **call.kwargs)
    return (*_outputs(call), mask)


@cache
def _reference_outputs(name):
    call = cases.case(name)
    return _run(call, getattr(reference, call.entry))[1:]


def _tiles_reached(mask):
    """The (plane, reference tile) pairs where the mask is set."""
    m_time, m_chan, _, n_l, n_m = mask.shape
    tiles = cases.reference_tiles(n_l, n_m)
    return sum(
        bool(mask[t, c, :, rows, columns].any())
        for t in range(m_time)
        for c in range(m_chan)
        for rows, columns in tiles
    )


def _misaligned(array):
    """A copy of ``array`` at an odd address (as Dask's deserialised arrays)."""
    buffer = np.zeros(array.nbytes + 1, np.uint8)
    copy = buffer[1:].view(array.dtype).reshape(array.shape)
    copy[...] = array
    assert not copy.flags.aligned or array.nbytes == 0
    return copy


# --------------------------------------------------------------- constants
def test_constants():
    assert fast.SMALL_ANGLE == "P"
    assert fast.DECLINED == "declined"
    assert fast.ISA in ("avx2", "generic")
    assert fast.ENTRIES == cases.ENTRIES
    assert set(fast.RATES) == {"I"}
    assert ext.ISA == fast.ISA and ext.SMALL_ANGLE == fast.SMALL_ANGLE


@pytest.mark.parametrize("entry", cases.ENTRIES)
def test_bind(entry):
    best = fast.bind(entry)
    assert best is getattr(fast, entry) and fast.bind(entry, isa="best") is best
    generic = fast.bind(entry, isa="generic")
    assert generic is not best and generic.__wrapped__ is best
    assert generic.__name__ == entry and generic.__doc__ == best.__doc__


@pytest.mark.parametrize("isa", ["avx2", "Best", "", None, 1])
def test_bind_refuses_another_isa(isa):
    message = (
        f"isa={isa!r}: expected 'best' (the best instruction set of the CPU) "
        "or 'generic' (the baseline routines)"
    )
    with pytest.raises(ValueError) as error:
        fast.bind("dft_image", isa=isa)
    assert str(error.value) == message


def test_bind_refuses_another_entry():
    with pytest.raises(ValueError, match="'dft_predict' is not an entry of"):
        fast.bind("dft_predict")
    with pytest.raises(TypeError):
        fast.bind("dft_image", "generic")  # the option is keyword-only


def test_the_extension_refuses_another_isa_and_engine():
    call = cases.case("complex128_zero")
    with pytest.raises(ValueError, match=r"^isa='avx512': expected 'best'"):
        ext.dft_image(*call.args, isa="avx512", **call.kwargs)
    with pytest.raises(ValueError, match=r"^engine='X': expected 'auto'"):
        fast.decide("dft_image", *call.args, engine="X", **call.kwargs)
    with pytest.raises(ValueError, match=r"^engine='X': expected 'auto'"):
        ext.decide("dft_image", call.args, call.kwargs, "X")
    with pytest.raises(ValueError, match="is not an entry"):
        fast.decide("dft_predict", *call.args, **call.kwargs)
    with pytest.raises(ValueError, match=r"^entry='uv': expected 'dft_image'"):
        ext.pack("uv", call.args, call.kwargs, True)
    assert not call.values["image"].any()  # nothing written


# --------------------------------------------------------- engine IR, bits
@pytest.mark.parametrize("isa", ISAS)
@pytest.mark.parametrize("name", sorted(cases.CORPUS))
def test_engine_ir_is_the_twin_in_mode_p_and_the_reference_where_exact(name, isa):
    call = cases.case(name)
    path, info = fast.decide(call.entry, *call.args, **call.kwargs)
    assert _fast_path(call, isa) == path == "I"
    image, normalization = _outputs(call)
    twin_image, twin_normalization, mask = _twin_p(name)
    assert _same_bits(normalization, twin_normalization)
    assert _same_bits(image, twin_image)
    ref_image, ref_normalization = _reference_outputs(name)
    assert _same_bits(normalization, ref_normalization)
    assert not (_differs(image, ref_image) & ~mask).any()
    assert info["small_angle_tiles"] == _tiles_reached(mask)
    if info["small_angle_tiles"] == 0:
        assert _same_bits(image, ref_image)


THREAD_CASES = ["shape_33x17", "planes_2x3", "uv_shape_7x131", "pol6_repeated"]


@pytest.mark.parametrize("threads", [1, 2, 3, 7, 0, -1, 24])
@pytest.mark.parametrize("name", THREAD_CASES)
def test_engine_ir_bits_do_not_depend_on_the_threads(name, threads):
    call = cases.case(name).replace(processing_function_threads=threads)
    for isa in ISAS:
        fresh = call.replace(**_fresh_outputs(name))
        assert _fast_path(fresh, isa) == "I"
        image, normalization = _outputs(fresh)
        twin_image, twin_normalization, _ = _twin_p(name)
        assert _same_bits(image, twin_image) and _same_bits(
            normalization, twin_normalization
        )


def _fresh_outputs(name):
    fresh = cases.case(name)
    return {k: fresh.values[k] for k in cases.WRITTEN}


def test_the_public_entries_write_engine_irs_bits():
    for name in ("complex64_mixed", "uv_float64_mixed"):
        for isa in ISAS:
            call = cases.case(name)
            result, image, normalization = _run(call, fast.bind(call.entry, isa=isa))
            twin_image, twin_normalization, _ = _twin_p(name)
            assert result is None
            assert _same_bits(image, twin_image)
            assert _same_bits(normalization, twin_normalization)


# ------------------------------------------------------ decide, declines
def _classes(x):
    """Classes of an axis: bitwise opposite non-zero pairs count once."""
    pairs = 0
    for value in {abs(v) for v in x if v != 0.0}:
        positive = int(np.sum(x == value))
        negative = int(np.sum(x == -value))
        pairs += min(positive, negative)
    return len(x) - pairs


@pytest.mark.parametrize("name", sorted(cases.CORPUS))
def test_decide_takes_the_corpus_and_reports_what_it_found(name):
    call = cases.case(name)
    before = _outputs(call)
    path, info = fast.decide(call.entry, *call.args, **call.kwargs)
    assert (path, info["engine"], info["reason"]) == ("I", "I", None)
    for array, initial in zip(_outputs(call), before, strict=True):
        assert _same_bits(array, initial)  # nothing written
    samples = twin.collect_samples(
        call.entry,
        cases.named(call.entry, call.args, call.kwargs),
        call.values["normalization"].copy(),
    )
    assert info["planes_with_samples"] == np.count_nonzero(np.diff(samples.plane_start))
    assert type(info["samples"]) is int
    assert info["samples"] == samples.u.size == samples.plane_start[-1]
    l, m = call.values["l"], call.values["m"]
    assert info["F"] == len(l) * len(m) / (_classes(l) * _classes(m))
    assert fast.decide(call.entry, *call.args, engine="I", **call.kwargs) == (
        path,
        info,
    )


@pytest.mark.parametrize("name", RUN_DECLINES)
def test_decide_and_the_entries_decline_what_the_predicate_declines(name):
    """Through the extension's functions, which take the call's arguments as
    a tuple and a dict (the Python functions' own options, such as
    ``engine``, would take a keyword of that name from the call)."""
    call, d = cases.decline(name)
    assert call.reason() == d.reason
    args, kwargs = call.args, call.kwargs
    before = _outputs(call)
    with np.errstate(all="ignore"):
        path, info = ext.decide(call.entry, args, kwargs, "auto")
        assert path == "declined" and info["reason"] == d.reason
        assert set(info.values()) == {None, d.reason}
        assert ext.decide(call.entry, args, kwargs, "I") == (path, info)
        assert ext.image_part(call.entry, args, kwargs, 0, 0, True, "I", "best") == path
        assert ext.pack(call.entry, args, kwargs, True) is None
        if "isa" not in kwargs:  # the public entry's own option
            assert getattr(ext, call.entry)(*args, **kwargs) == path
    for array, initial in zip(_outputs(call), before, strict=True):
        assert _same_bits(array, initial)  # nothing written


def _outcome(call, function):
    """``("raises", type name, message)`` or ``("runs", image, normalization)``."""
    try:
        _, image, normalization = _run(call, function)
    except (RuntimeError, TypeError) as error:
        return ("raises", type(error).__name__, str(error))
    return ("runs", image, normalization)


@pytest.mark.parametrize("isa", ISAS)
@pytest.mark.parametrize("name", RUN_DECLINES)
def test_a_declined_call_is_the_reference(name, isa):
    call, d = cases.decline(name)
    expected = _outcome(call, getattr(reference, call.entry))
    call, _ = cases.decline(name)  # fresh arrays
    got = _outcome(call, fast.bind(call.entry, isa=isa))
    assert got[0] == expected[0] == ("raises" if d.label == cases.RAISES else "runs")
    if got[0] == "raises":
        assert got[1:] == expected[1:]
        error_type, pattern = d.error
        assert got[1] == error_type
        if pattern is not None:
            assert re.search(pattern, got[2])
    else:
        assert _same_bits(got[1], expected[1]) and _same_bits(got[2], expected[2])


N_M_ZERO = """
import sys
from astroviper._kernels.fast import dft_image as fast
from astroviper._kernels.fast.dft_image import _dft_image_fast_ext as ext
from tests.unit.kernels import dft_image_cases as cases
call, _ = cases.decline(sys.argv[1])
path, info = fast.decide(call.entry, *call.args, **call.kwargs)
print(path, info["reason"])
print(getattr(ext, call.entry)(*call.args, **call.kwargs))
print(fast._image_part(call.entry, *call.args, rows=(0, 0), **call.kwargs))
print(fast._pack(call.entry, *call.args, **call.kwargs))
"""


def test_n_m_zero_declines_without_running_the_reference(run_python):
    """The reference dies of SIGFPE on n_m = 0 (a recorded reference bug):
    the fast entries decline the call and divide by nothing."""
    out = run_python("-c", N_M_ZERO, "n_m_zero").split("\n")
    assert out[:4] == ["declined empty", "declined", "declined", "None"]


@pytest.mark.parametrize(
    "option, value",
    [("isa", "best"), ("engine", "I"), ("rows", (0, 4)), ("write_normalization", True)],
)
def test_a_public_call_with_a_private_option_is_refused_as_the_reference_does(
    option, value
):
    def with_option(function):
        return lambda *args, **kwargs: function(*args, **kwargs, **{option: value})

    expected = _outcome(
        cases.case("complex128_small"), with_option(reference.dft_image)
    )
    assert expected[:2] == ("raises", "TypeError")
    for isa in ISAS:
        call = cases.case("complex128_small")
        assert _outcome(call, with_option(fast.bind("dft_image", isa=isa))) == expected
        assert not call.values["image"].any()  # nothing written


@pytest.mark.parametrize(
    "name, path", [("complex64_small", "I"), ("weight_inf", "declined")]
)
def test_the_trace_names_the_path_and_the_small_angle_mode(name, path, tmp_path):
    call = cases.case(name) if name in cases.CORPUS else cases.decline(name)[0]
    target = fast.bind(call.entry)
    with np.errstate(all="ignore"):
        _switch._call_traced(
            str(tmp_path),
            "dft_image",
            call.entry,
            "fast",
            target,
            call.args,
            call.kwargs,
        )
    (trace,) = tmp_path.glob("kernels-*.jsonl")
    record = json.loads(trace.read_text().splitlines()[-1])
    assert (record["kernel"], record["entry"], record["impl"]) == (
        "dft_image",
        call.entry,
        "fast",
    )
    assert (record["path"], record["small_angle"], record["error"]) == (path, "P", None)


# ----------------------------------------------------- _pack, _image_part
@pytest.mark.parametrize("name", sorted(cases.CORPUS))
def test_pack_is_the_references_stored_samples(name):
    call = cases.case(name)
    expected_normalization = call.values["normalization"].copy()
    samples = twin.collect_samples(
        call.entry,
        cases.named(call.entry, call.args, call.kwargs),
        expected_normalization,
    )
    initial = call.values["normalization"].copy()
    packed = fast._pack(
        call.entry, *call.args, write_normalization=False, **call.kwargs
    )
    assert _same_bits(call.values["normalization"], initial)
    plane_start, u, v, w, values = packed
    assert plane_start.dtype == np.int64
    assert np.array_equal(plane_start, samples.plane_start)
    for got, want in zip((u, v, w, values), samples[1:], strict=True):
        assert _same_bits(got, np.asarray(want, np.float64))
    again = fast._pack(call.entry, *call.args, **call.kwargs)
    assert all(_same_bits(a, b) for a, b in zip(again, packed, strict=True))
    assert _same_bits(call.values["normalization"], expected_normalization)
    assert _same_bits(call.values["image"], cases.case(name).values["image"])


def _partitions(n_l, rng):
    """Partitions of [0, n_l) into parts that start on a reference tile's
    first row: the whole, every tile alone, empty parts beside the whole, and
    random cuts."""
    tiles = list(range(0, n_l, 4)) + [n_l]
    yield [(0, n_l)]
    yield list(zip(tiles[:-1], tiles[1:], strict=True))
    yield [(0, 0), (0, n_l), (tiles[-2], tiles[-2])]
    for _ in range(3):
        cuts = sorted(rng.choice(tiles[1:-1], min(2, len(tiles) - 2), replace=False))
        bounds = [0, *cuts, n_l]
        yield list(zip(bounds[:-1], bounds[1:], strict=True))


PART_CASES = ["shape_33x17", "shape_7x131", "planes_2x3", "uv_shape_7x131", "shape_5x3"]


@pytest.mark.parametrize("engine", ["auto", "I"])
@pytest.mark.parametrize("name", PART_CASES)
def test_image_parts_are_the_whole_call(name, engine):
    twin_image, twin_normalization, _ = _twin_p(name)
    n_l = twin_image.shape[3]
    rng = np.random.default_rng(len(name))
    for partition in _partitions(n_l, rng):
        call = cases.case(name)
        for i, (r0, r1) in enumerate(partition):
            isa = ISAS[i % len(ISAS)]
            with np.errstate(all="ignore"):
                path = fast._image_part(
                    call.entry,
                    *call.args,
                    rows=(r0, r1),
                    write_normalization=i == 0,
                    engine=engine,
                    isa=isa,
                    **call.kwargs,
                )
            assert path == "I"
        image, normalization = _outputs(call)
        assert _same_bits(normalization, twin_normalization), partition
        assert _same_bits(image, twin_image), partition


def test_an_image_part_writes_only_its_rows():
    name = "shape_33x17"
    prior = cases.case(name).values["image"]
    twin_image, twin_normalization, _ = _twin_p(name)
    call = cases.case(name)
    initial_normalization = call.values["normalization"].copy()
    with np.errstate(all="ignore"):
        assert (
            fast._image_part(call.entry, *call.args, rows=(8, 18), **call.kwargs) == "I"
        )
    image, normalization = _outputs(call)
    assert _same_bits(normalization, initial_normalization)
    assert _same_bits(image[..., 8:18, :], twin_image[..., 8:18, :])
    assert _same_bits(image[..., :8, :], prior[..., :8, :])
    assert _same_bits(image[..., 18:, :], prior[..., 18:, :])


@pytest.mark.parametrize(
    "rows, message",
    [
        ((2, 8), r"rows=\(2, 8\): expected \(r0, r1\)"),
        ((-4, 8), r"rows=\(-4, 8\): expected"),
        ((8, 4), r"rows=\(8, 4\): expected"),
        ((0, 13), r"rows=\(0, 13\): r1 is beyond the image's 12 rows"),
    ],
)
def test_image_part_refuses_rows_outside_the_rule(rows, message):
    call = cases.case("complex128_small")
    with pytest.raises(ValueError, match=message):
        fast._image_part(call.entry, *call.args, rows=rows, **call.kwargs)
    assert not call.values["image"].any()


# ------------------------------------------------- layouts and the GIL
@pytest.mark.parametrize("name", ["complex64_mixed", "uv_float32_true", "planes_2x3"])
def test_misaligned_inputs_and_outputs_are_read_and_written_in_place(name):
    twin_image, twin_normalization, _ = _twin_p(name)
    call = cases.case(name)
    misaligned = {
        k: _misaligned(v) if isinstance(v, np.ndarray) else v
        for k, v in call.values.items()
    }
    call = call.replace(**misaligned)
    for isa in ISAS:
        fresh = call.replace(**{k: _misaligned(call.values[k]) for k in cases.WRITTEN})
        fresh.values["image"][...] = cases.case(name).values["image"]
        fresh.values["normalization"][...] = cases.case(name).values["normalization"]
        assert fast.decide(fresh.entry, *fresh.args, **fresh.kwargs)[0] == "I"
        assert _fast_path(fresh, isa) == "I"
        image, normalization = _outputs(fresh)
        assert _same_bits(image, twin_image) and _same_bits(
            normalization, twin_normalization
        )


def test_the_gil_is_released_during_a_call():
    """Another Python thread runs while a call computes: with a switch
    interval longer than the call, it could not if the call held the GIL."""
    call = cases.synth(n_l=64, n_m=64, n_time=10, n_baseline=60, w="mixed", seed=5)
    started, done = threading.Event(), threading.Event()

    def image():
        started.set()
        _fast_path(call)  # tens of milliseconds
        done.set()

    interval = sys.getswitchinterval()
    sys.setswitchinterval(30.0)
    try:
        worker = threading.Thread(target=image)
        worker.start()
        started.wait()
        during = not done.is_set()
        worker.join()
    finally:
        sys.setswitchinterval(interval)
    assert during and done.is_set()


# ------------------------------------------------------- the phasors
def _turns():
    rng = np.random.default_rng(7)
    k = np.arange(-64, 65, dtype=np.float64)
    edges = np.concatenate([k / 8, k / 4])
    edges = np.concatenate(
        [edges, np.nextafter(edges, np.inf), np.nextafter(edges, -np.inf)]
    )
    tiny = np.array([0.0, -0.0, 5e-324, -5e-324, 2.2250738585072014e-308, 1e-300])
    large = np.concatenate([2.0**50 + rng.integers(0, 2**50, 1000), [2.0**51 - 1]])
    return np.concatenate(
        [
            rng.uniform(-0.5, 0.5, 100_000),
            rng.uniform(-1e6, 1e6, 100_000),
            rng.uniform(-(2.0**50), 2.0**50, 100_000),
            edges,
            tiny,
            large,
            -large,
        ]
    )


@pytest.mark.parametrize("isa", ISAS)
def test_the_vector_phasors_are_the_references(isa):
    turns = _turns()
    assert turns.size >= 300_000
    got = fast._cos_sin_turns(turns, isa=isa)
    expected = reference.cos_sin_turns(turns)
    for a, b in zip(got, expected, strict=True):
        assert np.array_equal(a.view(np.uint64), b.view(np.uint64))
    for count in range(1, 38):  # every tail of the 4-lane loop
        part = fast._cos_sin_turns(turns[:count], isa=isa)
        for a, b in zip(part, expected, strict=True):
            assert np.array_equal(a.view(np.uint64), b[:count].view(np.uint64))


# ------------------------------------------------------------ the sources
def _code(path):
    """A C++ source without its comments."""
    text = re.sub(r"/\*.*?\*/", "", path.read_text(), flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def _sources():
    return sorted(
        p for p in MODULE.rglob("*") if p.suffix in (".cpp", ".hpp", ".inc", ".txt")
    )


def test_the_engine_has_no_truncated_series():
    """No series constants or small-angle function in the module's C++: the
    only polynomials are the Cephes trees of cos_sin_of_turns, whose
    coefficients come from the fast dft's verbatim copy of the reference's
    (``fast/dft/src/dft_s_kernels.inc``, text-tested in ``test_dft_fast.py``)."""
    series = re.compile(
        r"1\.0\s*/\s*(?:720|120|24|6|2)\.0|small_angle\s*\(|constexpr\s+double\s+k(?:Sin|Cos)\d"
    )
    for path in _sources():
        if path.suffix != ".txt":
            assert not series.search(_code(path)), path.name
    included = _code(MODULE / "src/dft_image_generic.cpp") + _code(
        MODULE / "src/dft_image_avx2.cpp"
    )
    assert included.count('#include "../../dft/src/dft_s_kernels.inc"') == 2
    tree = _code(MODULE / "src/dft_image_ir.inc")
    for name in [f"kSin{i}" for i in range(6)] + [f"kCos{i}" for i in range(6)]:
        assert tree.count(f"splat({name})") == 1, name


def test_the_new_files_read_no_environment():
    words = ["os." + "environ", "get" + "env", "set" + "env", "environ" + ".get"]
    pattern = re.compile("|".join(re.escape(w) for w in words))
    files = [*_sources(), MODULE / "__init__.py"]
    files += [REPO / "src/astroviper/_kernels/fast/common/pyaccept.hpp", Path(__file__)]
    for path in files:
        assert not pattern.search(path.read_text()), path.name
