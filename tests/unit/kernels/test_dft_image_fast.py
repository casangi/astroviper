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
  The same holds for every value of ``_image``'s work-cutting options alone
  (band rows, sample block, column ranges, the w core) and for a seeded
  sample of their combinations at every thread count; the reduction-free
  core is ``cos_sin_of_turns`` bit for bit where engine IR uses it.
* Chains and the fused path-0 kernel: the corpus with and without shared
  chains, in sample blocks of 1, 7 and 64 (blocks whose samples all have
  w == 0 take the fused kernel); the chain cases of FD 9.1 item 10 (a PSF
  with equal weights, XY = YX = 0 over a -0 prior, -0 values, a repeated
  ``pol_map``, equal on all samples but one) have the chains named and the
  bits of a chain per polarization; every register block's row and vector
  remainders (images of 1-7 rows by 1-9 columns) give the reference's bits.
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


def _check_engine_ir(name, call, label):
    """The call's outputs are ``ir_twin("P")``'s and, outside the twin's
    mask, the reference's."""
    image, normalization = _outputs(call)
    twin_image, twin_normalization, mask = _twin_p(name)
    assert _same_bits(normalization, twin_normalization), label
    assert _same_bits(image, twin_image), label
    ref_image, _ = _reference_outputs(name)
    assert not (_differs(image, ref_image) & ~mask).any(), label


def _image(call, **options):
    with np.errstate(all="ignore"):
        return fast._image(call.entry, *call.args, **options, **call.kwargs)


#: Each work-cutting option of ``_image`` alone (the others at their production
#: values): none of them changes a bit.
KNOBS = [
    *(("band_rows", rows) for rows in (4, 8, 16, 64)),
    *(("block", samples) for samples in (1, 7, 64)),
    *(("c_tile", vectors) for vectors in (1, 3, 6)),
    *(("core", core) for core in ("auto", "full")),
    *(("share_chains", share) for share in (True, False)),
]


@pytest.mark.parametrize("isa", ISAS)
@pytest.mark.parametrize("knob, value", KNOBS)
def test_each_knob_alone_keeps_engine_irs_bits(knob, value, isa):
    for name in sorted(cases.CORPUS):
        call = cases.case(name)
        assert _image(call, isa=isa, **{knob: value}) == "I", name
        _check_engine_ir(name, call, (name, knob, value, isa))


def _combinations():
    """A seeded sample of the options' combinations, a few per thread count
    (not their product), each run on the whole corpus."""
    rng = np.random.default_rng(20261121)
    for threads in (1, 2, 3, 7, 0, -1, 24):
        for i in range(3):
            yield pytest.param(
                threads,
                {
                    "band_rows": int(rng.choice([0, 4, 8, 16, 64])),
                    "block": int(rng.choice([0, 1, 7, 64])),
                    "c_tile": int(rng.choice([0, 1, 3, 6])),
                    "core": str(rng.choice(["auto", "full"])),
                    "share_chains": bool(rng.choice([True, False])),
                    "engine": str(rng.choice(["auto", "I"])),
                },
                ISAS[i % len(ISAS)],
                id=f"threads{threads}-{i}",
            )


@pytest.mark.parametrize("threads, options, isa", list(_combinations()))
def test_combinations_of_knobs_and_threads_keep_engine_irs_bits(threads, options, isa):
    for name in sorted(cases.CORPUS):
        call = cases.case(name).replace(processing_function_threads=threads)
        assert _image(call, isa=isa, **options) == "I", name
        _check_engine_ir(name, call, (name, threads, options, isa))


def test_the_64x64_grid_in_3_column_ranges_is_the_whole_call():
    """A 64-column grid is one reference column tile of 16 vectors, which
    ``c_tile=6`` cuts into column ranges of 6, 6 and 4 vectors."""
    name = "shape_64x64"
    assert {(c.start, c.stop) for _, c in cases.reference_tiles(64, 64)} == {(0, 64)}
    for isa in ISAS:
        for band_rows in (0, 16):
            call = cases.case(name)
            assert _image(call, c_tile=6, band_rows=band_rows, isa=isa) == "I"
            _check_engine_ir(name, call, (isa, band_rows))
            whole = cases.case(name)
            assert _fast_path(whole, isa) == "I"
            assert all(
                _same_bits(a, b)
                for a, b in zip(_outputs(call), _outputs(whole), strict=True)
            )


# ------------------------------------------------------------------ chains
@pytest.mark.parametrize("isa", ISAS)
@pytest.mark.parametrize("share_chains", [True, False])
@pytest.mark.parametrize("block", [1, 7, 64])
def test_chains_and_blocks_keep_engine_irs_bits(block, share_chains, isa):
    """The corpus with and without shared chains, in blocks of 1, 7 and 64
    samples: a block whose samples all have w == 0 takes the fused kernel,
    the others stage P and A (blocks of 1 and 7 mix them in one unit)."""
    for name in sorted(cases.CORPUS):
        call = cases.case(name)
        assert _image(call, isa=isa, block=block, share_chains=share_chains) == "I"
        _check_engine_ir(name, call, (name, block, share_chains, isa))


def _chains(plane_start, values):
    """FD 3.2.3's chains of each plane from ``_pack``'s stored values: per
    polarization its chain (``None``: stored as +-0 on every sample), a chain
    being the first earlier polarization's whose words are equal on every
    sample."""
    words = values.view(np.uint64)
    planes = []
    for k0, k1 in zip(plane_start[:-1], plane_start[1:], strict=True):
        plane = words[k0:k1]
        first, chain = [], []
        for p in range(plane.shape[1]):
            own = plane[:, p]
            if not (own & np.uint64(0x7FFFFFFFFFFFFFFF)).any():
                chain.append(None)
                continue
            equal = [h for h, q in enumerate(first) if np.array_equal(own, plane[:, q])]
            chain.append(equal[0] if equal else len(first))
            if not equal:
                first.append(p)
        planes.append(chain)
    return planes


#: FD 9.1 item 10: corpus cases whose polarizations share chains or need none,
#: with their chains (one plane each).
CHAIN_CASES = {
    "uv_float64_zero_equal": [[0, 0, 0, 0]],  # a PSF with equal weights
    "chains_uv_psf_float32": [[0, 0, 0, 0]],
    "chains_uv_one_flag": [[0, 0, 1, 0]],  # one flag on one sample
    "chains_stokes_i": [[0, 0, 0, 0]],
    "chains_stokes_i_float64": [[0, 0, 0, 0]],
    "chains_cross_zero": [[0, None, None, 1]],  # XY = YX = 0
    "chains_cross_zero_float32": [[0, None, None, 1]],
    "chains_negative_zero": [[0, 1, 2, None]],  # 1 = 0 but for zero signs; 3 = -0
    "chains_pol6_shared": [[0, 1, 1, 2, 0, 3]],  # pol_map (0, 1, 1, 3, 0, 2)
    "pol6_repeated": [[0, 1, 2, 3, 4, 5]],
    "chains_three": [[0, 1, 0, 2]],
    "pols_equal": [[0, 1, 2, 0]],
    "pols_equal_but_last": [[0, 1, 2, 3]],  # L10's: equal on all samples but the last
}


@pytest.mark.parametrize("name", sorted(CHAIN_CASES))
def test_shared_and_missing_chains_change_no_bit(name):
    """The cases' stored values give the chains named, and engine IR writes
    the same bits with them as with a chain per polarization (and the twin's,
    and the reference's where exact). A polarization without a chain is
    still written: its -0 prior becomes +0, as in the reference."""
    call = cases.case(name)
    plane_start, *_, values = fast._pack(
        call.entry, *call.args, write_normalization=False, **call.kwargs
    )
    assert _chains(plane_start, values) == CHAIN_CASES[name]
    pol_map = call.values["pol_map"]
    for isa in ISAS:
        for share_chains in (True, False):
            run = cases.case(name)
            prior = run.values["image"].copy()
            assert _image(run, isa=isa, share_chains=share_chains) == "I"
            _check_engine_ir(name, run, (name, isa, share_chains))
            image = run.values["image"]
            for p, chain in enumerate(CHAIN_CASES[name][0]):
                if chain is None:
                    target = pol_map[p]
                    assert (prior[:, :, target] == 0).all()
                    assert not any(w.any() for w in _words(image[:, :, target]))


#: The fused kernel's register blocks (FD 3.2.4 item 4), w == 0 everywhere:
#: synth() options giving 4, 3, 2 or 1 chains for a complex image, a real
#: image or the uv sampling.
REGISTER_BLOCKS = {
    "complex_4_chains": dict(dtype="complex128"),
    "complex_3_chains": dict(dtype="complex64", edits=("pols_three_chains",)),
    "complex_2_chains": dict(dtype="complex128", n_pol=2),
    "complex_1_chain": dict(dtype="complex128", edits=("pols_all_equal",)),
    "real_4_chains": dict(dtype="float64"),
    "real_1_chain": dict(dtype="float32", edits=("pols_all_equal",)),
    "uv_2_chains": dict(entry=cases.UV, dtype="float32", n_pol=2),
    "uv_1_chain": dict(entry=cases.UV, dtype="float64", edits=("pols_all_equal",)),
    "complex_6_chains": dict(
        dtype="complex128", n_pol=6, m_pol=4, pol_map=(0, 1, 1, 3, 0, 2)
    ),
}


@pytest.mark.parametrize("config", sorted(REGISTER_BLOCKS))
def test_register_block_remainders_keep_the_references_bits(config):
    """Every image of 1-7 rows by 1-9 columns, in bands of 4 rows (rows 1-4
    of a band) and of 8 (1-7), and in column ranges of 1 vector or of the
    whole tile (1-3 vectors): the row and vector remainders of each register
    block give the reference's bits (w == 0: no small-angle term)."""
    options = REGISTER_BLOCKS[config] | dict(
        n_time=2, n_baseline=5, w="zero", prior="random"
    )
    for n_l in range(1, 8):
        for n_m in range(1, 10):
            shape = dict(n_l=n_l, n_m=n_m, seed=97 * n_l + n_m)
            entry = getattr(reference, options.get("entry", cases.IMAGE))
            reference_outputs = _run(cases.synth(**options, **shape), entry)[1:]
            for isa in ISAS:
                for band_rows in (0, 8):
                    for c_tile in (0, 1):
                        call = cases.synth(**options, **shape)
                        knobs = dict(isa=isa, band_rows=band_rows, c_tile=c_tile)
                        assert _image(call, **knobs) == "I"
                        label = (config, n_l, n_m, knobs)
                        assert all(
                            _same_bits(a, b)
                            for a, b in zip(
                                _outputs(call), reference_outputs, strict=True
                            )
                        ), label


def test_image_is_not_reported_and_takes_the_reference_arguments():
    call = cases.case("keywords")  # every argument by name
    assert call.args == () and set(call.kwargs) == set(cases.PARAMETERS[call.entry])
    assert _image(call, block=7) == "I"
    _check_engine_ir("keywords", call, "keywords")
    declined, _ = cases.decline("weight_inf")
    before = _outputs(declined)
    assert _image(declined) == "declined"
    assert all(
        _same_bits(a, b) for a, b in zip(_outputs(declined), before, strict=True)
    )


@pytest.mark.parametrize(
    "option, value",
    [
        ("band_rows", 2),
        ("band_rows", 6),
        ("band_rows", 68),
        ("band_rows", -4),
        ("band_rows", True),
        ("band_rows", 4.0),
        ("block", 65),
        ("block", -1),
        ("block", "64"),
        ("c_tile", 65),
        ("c_tile", -1),
        ("c_tile", 1.5),
        ("share_chains", 1),
        ("share_chains", None),
        ("core", "fast"),
        ("core", None),
        ("engine", "X"),
        ("isa", "avx512"),
    ],
)
def test_image_refuses_options_outside_their_ranges(option, value):
    call = cases.case("complex128_small")
    with pytest.raises(ValueError) as error:
        fast._image(call.entry, *call.args, **{option: value}, **call.kwargs)
    assert str(error.value).startswith(f"{option}={value!r}: expected ")
    assert not call.values["image"].any()  # nothing written


@pytest.mark.parametrize(
    "position, value",
    [(4, 6), (4, 68), (5, 65), (5, -1), (7, 65), (7, -1), (8, "fast"), (3, "X")],
)
def test_the_extension_checks_the_options_too(position, value):
    """``image(entry, args, kwargs, engine, band_rows, block, share_chains,
    c_tile, core, isa)``: the same messages as ``_image``."""
    call = cases.case("complex128_small")
    arguments = [
        "dft_image",
        call.args,
        call.kwargs,
        "auto",
        0,
        0,
        True,
        0,
        "auto",
        "best",
    ]
    arguments[position] = value
    name = ["engine", "band_rows", "block", "share_chains", "c_tile", "core"][
        position - 3
    ]
    with pytest.raises(ValueError) as error:
        ext.image(*arguments)
    assert str(error.value).startswith(f"{name}={value!r}: expected ")
    assert not call.values["image"].any()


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


def _core_turns():
    """10^6 turns with |t| <= 2^-7 (uniform, and log-uniform magnitudes of
    either sign), the bound itself and the edge values."""
    rng = np.random.default_rng(13)
    bound = 2.0**-7
    sign = rng.choice([-1.0, 1.0], 500_000)
    edges = [0.0, -0.0, 5e-324, -5e-324, 2.2250738585072014e-308]
    edges += [-2.2250738585072014e-308, bound, -bound, np.nextafter(bound, 0.0)]
    return np.concatenate(
        [
            rng.uniform(-bound, bound, 500_000),
            sign * np.exp(rng.uniform(np.log(1e-300), np.log(bound), 500_000)),
            edges,
        ]
    )


@pytest.mark.parametrize("isa", ISAS)
def test_the_core_is_cos_sin_of_turns_where_engine_ir_uses_it(isa):
    """Engine IR's w term on the reference's small-angle tiles, where
    |fl(w (n - 1))| <= 2^-7 / (2 pi) (1 + 3 eps): the reduction-free core is
    the reference's cos_sin_turns there, bit for bit (and +0 for t = -0)."""
    turns = _core_turns()
    assert turns.size >= 1_000_000 and np.abs(turns).max() == 2.0**-7
    got = fast._core(turns, isa=isa)
    expected = reference.cos_sin_turns(turns)
    for a, b in zip(got, expected, strict=True):
        assert np.array_equal(a.view(np.uint64), b.view(np.uint64))
    (minus_zero,) = np.flatnonzero((turns == 0.0) & np.signbit(turns))
    assert not np.signbit(got[1][minus_zero]) and not np.signbit(
        expected[1][minus_zero]
    )
    # beyond a quarter turn the core is not the full function: it reduces nothing
    far = np.array([0.3, -0.45, 3.0])
    assert not np.array_equal(
        fast._core(far, isa=isa)[0], reference.cos_sin_turns(far)[0]
    )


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


def test_the_core_is_the_cephes_trees_without_their_reduction():
    """The reduction-free core is fl(2 pi t) through the one copy of
    cos_sin_of_turns's Cephes trees, which the full function shares, and the
    engine's only floating constants are the reference's (its small-angle
    tile bound 2^-7 and those of cos_sin_of_turns' reduction and trees): no
    series coefficient anywhere."""
    tree = _code(MODULE / "src/dft_image_ir.inc")
    functions = re.findall(r"inline void (\w+)\(Vec", tree)
    assert functions == ["cos_sin_of_x", "cos_sin_lanes", "core_lanes"]
    core = re.search(r"inline void core_lanes\(Vec turns[^{]*\{(.*?)\n\}", tree, re.S)
    assert (
        core.group(1).split()
        == "cos_sin_of_x(splat(kTwoPi) * turns, cos_value, sin_value);".split()
    )
    full = re.search(
        r"inline void cos_sin_lanes\(Vec turns[^{]*\{(.*?)\n\}", tree, re.S
    )
    assert "cos_sin_of_x(x, cos_x, sin_x);" in full.group(1)
    assert "kSin" not in full.group(1) and "kCos" not in full.group(1)
    literals = re.findall(r"(?<![\w.])\d+\.\d*(?:e[+-]?\d+)?", tree)
    assert set(literals) <= {"0.0078125", "0.0", "0.25", "0.5", "1.0", "2.0", "4.0"}
    uses = re.findall(r"(?<!void )core_lanes\(([^,]*),", tree)
    assert uses == ["load(in)", "splat(w[k]) * nm1"]  # the test entry, path 1


def test_the_new_files_read_no_environment():
    words = ["os." + "environ", "get" + "env", "set" + "env", "environ" + ".get"]
    pattern = re.compile("|".join(re.escape(w) for w in words))
    files = [*_sources(), MODULE / "__init__.py"]
    files += [REPO / "src/astroviper/_kernels/fast/common/pyaccept.hpp", Path(__file__)]
    for path in files:
        assert not pattern.search(path.read_text()), path.name
